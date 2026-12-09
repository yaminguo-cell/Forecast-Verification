"""Spatial image sharpness, standard SSIM, and Grad-Mag-based Gaussian blur equivalence.

Pixel-coordinate diagnostics: no physical-distance gradients or area weighting.
Boundary adaptation for global grids: longitude wraps; latitude uses whole-sample
reflection (SciPy 'mirror', equivalent to reflect101 for a single-pixel Sobel stencil).
"""
import numpy as np
import xarray as xr
from scipy import ndimage as ndi
from skimage.metrics import structural_similarity

METHOD_VERSION = 'spatial-sharpness-v1'
GBE_STATUS = {
    0: 'matched', 1: 'sharper_than_reference', 2: 'outside_range',
    3: 'invalid', 4: 'nonmonotonic_curve', 5: 'uninformative_curve',
}
MODES = ('mirror', 'wrap')


def _field(image):
    image = np.asarray(image, dtype=np.float64)
    if image.ndim != 2 or min(image.shape) < 3:
        raise ValueError('Expected a 2D spatial field with at least three cells per axis.')
    return image


def neighborhood_valid(mask, radius):
    """Require every contributing cell to be valid; mirror/wrap at domain boundaries."""
    if radius < 0 or int(radius) != radius:
        raise ValueError('radius must be a nonnegative integer')
    output = np.asarray(mask, dtype=np.uint8)
    if radius == 0:
        return output.astype(bool)
    for axis, mode in enumerate(MODES):
        output = ndi.minimum_filter1d(output, size=2*int(radius)+1, axis=axis, mode=mode)
    return output.astype(bool)


def gradient_magnitude(image):
    """Unnormalized 3x3 Sobel magnitude; invalid stencils return NaN."""
    image = _field(image)
    valid = np.isfinite(image)
    # Internal placeholder only: every stencil touching a missing cell is excluded.
    filled = np.where(valid, image, 0.)
    gx = ndi.sobel(filled, axis=1, mode=MODES)
    gy = ndi.sobel(filled, axis=0, mode=MODES)
    gradient = np.hypot(gx, gy)
    return np.where(neighborhood_valid(valid, 1), gradient, np.nan)


def _spatial_mean(values, mask):
    keep = np.asarray(mask, dtype=bool) & np.isfinite(values)
    return float(np.mean(values[keep])) if np.any(keep) else np.nan


def mean_gradient_magnitude(image, support=None):
    """Equal-pixel spatial mean of the Sobel magnitude (not a per-km derivative)."""
    gradient = gradient_magnitude(image)
    support = np.isfinite(gradient) if support is None else np.asarray(support, dtype=bool)
    return _spatial_mean(gradient, support)


def gradient_rmse(forecast, observation, support=None):
    """RMSE between gradient MAGNITUDES, not vector gradients."""
    gf, go = gradient_magnitude(forecast), gradient_magnitude(observation)
    if gf.shape != go.shape:
        raise ValueError('Forecast and observation shapes must match.')
    mask = np.isfinite(gf) & np.isfinite(go)
    if support is not None:
        mask &= np.asarray(support, dtype=bool)
    mse = _spatial_mean((gf-go)**2, mask)
    return float(np.sqrt(mse))


def spatial_ssim(forecast, observation, data_range, window=7, support=None):
    """Standard SSIM averaged over valid window centers, with global-edge padding.

    Uniform window, sample covariance, K1=.01, K2=.03. Negative SSIM is possible.
    A single fixed data_range must be shared by all images in the experiment.
    """
    f, o = _field(forecast), _field(observation)
    if f.shape != o.shape:
        raise ValueError('Forecast and observation shapes must match.')
    if not np.isfinite(data_range) or data_range <= 0:
        raise ValueError('SSIM data_range must be finite and positive.')
    if window < 3 or window % 2 != 1 or window > min(f.shape):
        raise ValueError('SSIM window must be odd, >=3, and fit the grid.')
    radius = window//2
    valid = neighborhood_valid(np.isfinite(f) & np.isfinite(o), radius)
    if support is not None:
        valid &= np.asarray(support, dtype=bool)
    if not valid.any():
        return np.nan
    def padded(a):
        a = np.where(np.isfinite(a), a, 0.)
        a = np.pad(a, ((radius, radius), (0,0)), mode='reflect')
        return np.pad(a, ((0,0), (radius,radius)), mode='wrap')
    _, score_map = structural_similarity(
        padded(f), padded(o), data_range=float(data_range), win_size=window,
        gaussian_weights=False, use_sample_covariance=True, K1=.01, K2=.03,
        full=True,
    )
    score_map = score_map[radius:-radius, radius:-radius]
    return _spatial_mean(score_map, valid)


def gaussian_blur(image, sigma, truncate=4.):
    """Gaussian blur in pixel coordinates; missing-input support is handled separately."""
    image = _field(image)
    if not np.isfinite(sigma) or sigma < 0 or truncate <= 0:
        raise ValueError('Invalid Gaussian parameters.')
    return ndi.gaussian_filter(
        np.where(np.isfinite(image), image, 0.), sigma=float(sigma),
        mode=MODES, truncate=float(truncate),
    )


def gbe_calibration(observation, sigmas, model_valid=None, truncate=4.):
    """Blur-reference Grad-Mag curve on ONE fixed support for all sigmas and targets.

    Gaussian erosion applies to the observation only. Models are not blurred.
    Save support and target scores: GBE support can be stricter than ordinary Grad-Mag.
    """
    observation = _field(observation)
    sigmas = np.asarray(sigmas, dtype=float)
    if (sigmas.ndim != 1 or len(sigmas)<2 or sigmas[0]!=0 or
            np.any(~np.isfinite(sigmas)) or np.any(np.diff(sigmas)<=0)):
        raise ValueError('sigmas must start at zero and be finite and strictly increasing.')
    # SciPy Gaussian support radius = int(truncate*sigma + .5), plus Sobel radius.
    radius = int(float(truncate)*float(sigmas[-1]) + .5) + 1
    support = neighborhood_valid(np.isfinite(observation), radius)
    if model_valid is not None:
        support &= neighborhood_valid(model_valid, 1)
    curve = np.array([
        mean_gradient_magnitude(gaussian_blur(observation, s, truncate), support)
        for s in sigmas
    ])
    return curve, support


def invert_gbe(sigmas, curve, target, rtol=1e-6, atol=1e-12):
    """First linear-interpolated crossing; returns (sigma, status).

    No extrapolation, no clamping sharper targets to zero. Nonmonotonic and
    uninformative curves return NaN. GBE is metric-specific, not a spatial error.
    """
    sigmas, curve = np.asarray(sigmas, float), np.asarray(curve, float)
    if (sigmas.ndim != 1 or curve.shape != sigmas.shape or len(sigmas)<2 or
            sigmas[0]!=0 or np.any(np.diff(sigmas)<=0)):
        raise ValueError('Invalid GBE sigma coordinates.')
    if not np.isfinite(target) or not np.all(np.isfinite(curve)):
        return np.nan, 3
    tolerance = atol + rtol*max(float(np.max(np.abs(curve))), abs(float(target)))
    if np.ptp(curve) <= tolerance:
        return np.nan, 5
    if np.any(np.diff(curve)>tolerance):
        return np.nan, 4
    if target > curve[0]+tolerance:
        return np.nan, 1
    if abs(target-curve[0]) <= tolerance:
        return float(sigmas[0]), 0
    for i in range(1,len(sigmas)):
        if abs(target-curve[i]) <= tolerance:
            return float(sigmas[i]), 0
        if curve[i-1] >= target >= curve[i]:
            width = curve[i-1]-curve[i]
            if width > 0:
                fraction = (curve[i-1]-target)/width
                return float(sigmas[i-1]+fraction*(sigmas[i]-sigmas[i-1])), 0
    return np.nan, 2


def evaluate_spatial(ensemble, observation, data_range, sigmas, window=7,
                     truncate=4., progress=False):
    """Evaluate one initialization-month/lead on raw, paired fields.

    ensemble(year,M,lat,lon), observation(year,lat,lon). Output metrics are
    computed spatially first, retaining year and member. NaNs use a common mask
    across ALL members and observation within each target year.
    """
    if set(ensemble.dims) != {'year','M','lat','lon'}:
        raise ValueError('Expected ensemble(year,M,lat,lon).')
    if set(observation.dims) != {'year','lat','lon'}:
        raise ValueError('Expected observation(year,lat,lon).')
    ensemble, observation = xr.align(ensemble, observation, join='exact')
    for name in ('lat','lon'):
        coord=ensemble[name].values
        if len(coord)<3 or not np.all(np.diff(coord)>0):
            raise ValueError('Spatial coordinates must increase monotonically.')
        if not np.allclose(np.diff(coord),np.diff(coord)[0]):
            raise ValueError('This pixel-grid implementation requires a regular grid.')
    lon=ensemble.lon.values
    if not np.isclose((lon[1]-lon[0])*len(lon),360.):
        raise ValueError('Longitude wrap assumes a complete global grid without a duplicate seam.')
    years, members = ensemble.year.values, ensemble.M.values
    if len(years)==0 or len(np.unique(years))!=len(years):
        raise ValueError('Require nonempty, unique verification years.')
    if not np.isfinite(data_range) or data_range<=0:
        raise ValueError('data_range must be positive and finite.')
    sigmas=np.asarray(sigmas,float)
    ny,nm=len(years),len(members)
    raw = ensemble.transpose('year','M','lat','lon').values.astype(float)
    obs = observation.transpose('year','lat','lon').values.astype(float)
    member_keys=['grad_mag_member','ssim_member','grad_rmse_member','gbe_member',
                 'gbe_target_member','intensity_mean_member','intensity_min_member','intensity_max_member']
    scalar_keys=['grad_mag_mean','grad_mag_observation','ssim_mean','grad_rmse_mean',
                 'gbe_mean','gbe_target_mean','gbe_reference_zero',
                 'valid_fraction_grad','valid_fraction_ssim','valid_fraction_gbe',
                 'intensity_mean_observation','intensity_min_observation','intensity_max_observation',
                 'intensity_mean_ensemble_mean','intensity_min_ensemble_mean','intensity_max_ensemble_mean']
    values={k:np.full((ny,nm),np.nan) for k in member_keys}
    values.update({k:np.full(ny,np.nan) for k in scalar_keys})
    values['gbe_status_member']=np.full((ny,nm),3,dtype=np.int16)
    values['gbe_status_mean']=np.full(ny,3,dtype=np.int16)
    curves=np.full((ny,len(sigmas)),np.nan)
    monotonic=np.zeros(ny,dtype=np.int8)
    iterator=enumerate(years)
    if progress:
        from tqdm.auto import tqdm
        iterator=tqdm(iterator,total=ny,desc='Spatial scores',leave=False)
    for iy,year in iterator:
        fields, o = raw[iy], obs[iy]
        model_valid=np.all(np.isfinite(fields),axis=0)
        common=model_valid & np.isfinite(o)
        grad_support=neighborhood_valid(common,1)
        ssim_support=neighborhood_valid(common,window//2)
        gf=np.stack([gradient_magnitude(f) for f in fields])
        go=gradient_magnitude(o)
        mean_field=np.mean(fields,axis=0)
        gm=gradient_magnitude(mean_field)
        curve,gbe_support=gbe_calibration(o,sigmas,model_valid,truncate)
        curves[iy]=curve
        tol=1e-12+1e-6*float(np.nanmax(np.abs(curve))) if np.isfinite(curve).any() else 1e-12
        monotonic[iy]=int(np.isfinite(curve).all() and np.all(np.diff(curve)<=tol))
        values['valid_fraction_grad'][iy]=grad_support.mean()
        values['valid_fraction_ssim'][iy]=ssim_support.mean()
        values['valid_fraction_gbe'][iy]=gbe_support.mean()
        values['grad_mag_observation'][iy]=_spatial_mean(go,grad_support)
        values['grad_mag_mean'][iy]=_spatial_mean(gm,grad_support)
        values['grad_rmse_mean'][iy]=np.sqrt(_spatial_mean((gm-go)**2,grad_support))
        values['ssim_mean'][iy]=spatial_ssim(mean_field,o,data_range,window,ssim_support)
        values['gbe_target_mean'][iy]=_spatial_mean(gm,gbe_support)
        values['gbe_reference_zero'][iy]=curve[0]
        values['gbe_mean'][iy],values['gbe_status_mean'][iy]=invert_gbe(
            sigmas,curve,values['gbe_target_mean'][iy])
        for image,suffix in [(o,'observation'),(mean_field,'ensemble_mean')]:
            sample=image[common]
            if sample.size:
                for stat,func in [('mean',np.mean),('min',np.min),('max',np.max)]:
                    values[f'intensity_{stat}_{suffix}'][iy]=func(sample)
        for im,f in enumerate(fields):
            values['grad_mag_member'][iy,im]=_spatial_mean(gf[im],grad_support)
            values['grad_rmse_member'][iy,im]=np.sqrt(_spatial_mean((gf[im]-go)**2,grad_support))
            values['ssim_member'][iy,im]=spatial_ssim(f,o,data_range,window,ssim_support)
            values['gbe_target_member'][iy,im]=_spatial_mean(gf[im],gbe_support)
            values['gbe_member'][iy,im],values['gbe_status_member'][iy,im]=invert_gbe(
                sigmas,curve,values['gbe_target_member'][iy,im])
            sample=f[common]
            if sample.size:
                for stat,func in [('mean',np.mean),('min',np.min),('max',np.max)]:
                    values[f'intensity_{stat}_member'][iy,im]=func(sample)
    ds=xr.Dataset(coords={'year':years,'M':members,'sigma':sigmas})
    for k,v in values.items():
        ds[k]=(('year','M') if v.ndim==2 else ('year',),v)
    ds['gbe_reference_curve']=(('year','sigma'),curves)
    ds['gbe_curve_monotonic']=('year',monotonic)
    ds['ssim_data_range']=xr.DataArray(float(data_range))
    ds.sigma.attrs['units'] = 'pixels (Gaussian sigma)'
    for name in ds:
        if name.startswith(('grad_mag','grad_rmse','gbe_target','gbe_reference')):
            ds[name].attrs['units']='mm/day times unnormalized Sobel pixel-gradient scale'
        elif name.startswith('intensity_'):
            ds[name].attrs['units']='mm/day'
        elif name in ('gbe_member','gbe_mean'):
            ds[name].attrs['units']='pixels (Gaussian sigma)'
        else:
            ds[name].attrs['units']='1'
    ds['ssim_data_range'].attrs['units'] = 'mm/day'
    for name in ['gbe_status_member','gbe_status_mean']:
        ds[name].attrs.update(flag_values=np.array(list(GBE_STATUS),dtype=np.int16),
                             flag_meanings=' '.join(GBE_STATUS.values()))
    ds.attrs.update(
        method_version=METHOD_VERSION,
        input='raw seasonal precipitation in mm/day; no drift removal or detrending',
        gradients='unnormalized 3x3 Sobel; pixel coordinates, not per km',
        boundaries='longitude wrap; latitude whole-sample reflection (mirror/reflect101)',
        spatial_aggregation='equal pixels; no area weighting',
        ssim=f'window={window}; uniform; sample covariance; K1=.01,K2=.03; fixed data_range={data_range}',
        gaussian_truncate=float(truncate),
        gbe='first interpolated Grad-Mag crossing on fixed valid support; no extrapolation',
        missing_policy='common finite mask across all model members and observation; complete operator stencils',
        reference='Ebert-Uphoff et al. 2025, doi:10.1175/AIES-D-24-0083.1',
    )
    return ds
