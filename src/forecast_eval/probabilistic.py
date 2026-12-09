"""Empirical ensemble CRPS and CRPSS; raw physical quantities."""
import numpy as np
import xarray as xr


def _empirical_crps(members, observation):
    # Sorted-ensemble identity equivalent to the full pairwise CRPS formula.
    m = members.shape[-1]
    if m == 0:
        return np.full(np.broadcast_shapes(members.shape[:-1], observation.shape), np.nan)
    ordered = np.sort(members, axis=-1)
    weights = 2 * np.arange(1, m + 1) - m - 1
    return (np.mean(np.abs(members - observation[..., None]), axis=-1)
            - np.sum(ordered * weights, axis=-1) / m**2)


def crps_ensemble(ensemble, observation, member_dim='M'):
    """Standard equally weighted empirical CRPS, not fair CRPS.

    Retains sample dimensions. Any missing member or observation gives NaN.
    Inputs must have exactly matching non-member dimensions and coordinates.
    """
    if member_dim not in ensemble.dims or ensemble.sizes[member_dim] < 1:
        raise ValueError('A nonempty member dimension is required.')
    if set(ensemble.dims) - {member_dim} != set(observation.dims):
        raise ValueError('Non-member dimensions must match observation dimensions.')
    ensemble, observation = xr.align(ensemble, observation, join='exact')
    result = xr.apply_ufunc(
        _empirical_crps, ensemble, observation,
        input_core_dims=[[member_dim], []], output_core_dims=[[]],
        dask='parallelized', output_dtypes=[float],
        dask_gufunc_kwargs={'allow_rechunk': True})
    result = result.rename('crps')
    result.attrs.update(units=ensemble.attrs.get('units', 'mm/day'),
                        estimator='standard empirical ensemble CRPS')
    return result


def crpss(model_scores, reference_scores, dim='year'):
    """Ratio of mean scores on identical finite sample pairs."""
    model_scores, reference_scores = xr.align(model_scores, reference_scores, join='exact')
    valid = np.isfinite(model_scores) & np.isfinite(reference_scores)
    model_mean = model_scores.where(valid).mean(dim, skipna=True)
    reference_mean = reference_scores.where(valid).mean(dim, skipna=True)
    return (1 - model_mean/reference_mean.where(reference_mean > 0)).rename('crpss')


def evaluate_raw_loo(ensemble, observations):
    """Score one init-month/lead group against leave-one-verification-year-out climate.

    Inputs: ensemble(year,M,lat,lon), observations(year,lat,lon).
    The reference pool is exactly the common verification years for this group.
    Missing training values invalidate the reference score at that grid cell.
    """
    ensemble, observations = xr.align(ensemble, observations, join='exact')
    years = observations.year.values
    if len(np.unique(years)) != len(years) or len(years) < 3:
        raise ValueError('At least three unique verification years are required.')
    model = crps_ensemble(ensemble, observations)
    refs = []
    for year in years:
        training = observations.sel(year=years[years != year]).rename(year='reference_member')
        target = observations.sel(year=year, drop=True)
        refs.append(crps_ensemble(training, target, 'reference_member').expand_dims(year=[year]))
    reference = xr.concat(refs, dim='year').rename('reference_crps')
    valid = np.isfinite(model) & np.isfinite(reference)
    paired_model, paired_ref = model.where(valid), reference.where(valid)
    result = xr.Dataset({
        'model_crps': model,
        'reference_crps': reference,
        'mean_crps': paired_model.mean('year', skipna=True),
        'mean_reference_crps': paired_ref.mean('year', skipna=True),
        'crpss': crpss(model, reference),
        'n_samples': valid.sum('year'),
    })
    result['crpss'].attrs.update(units='1', long_name='CRPS skill score')
    result['n_reference_members'] = xr.DataArray(len(years)-1)
    result.attrs.update(
        preprocessing='raw seasonal precipitation; no drift removal or detrending',
        reference='same-season GPCP; leave one target year out of common verification years',
        missing_policy='all ensemble and training members required per score; paired valid years for means',
        units='mm/day for CRPS; dimensionless CRPSS')
    return result
