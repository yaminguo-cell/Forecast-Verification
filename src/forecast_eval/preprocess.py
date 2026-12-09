"""Shared units, seasonal averaging, and conservative regridding."""
import hashlib
import numpy as np
import xarray as xr
import cftime

def grid(da):
    lat, lon = da.lat.values, da.lon.values
    def edges(a, latitude=False):
        b = np.r_[a[0]-(a[1]-a[0])/2, (a[:-1]+a[1:])/2,
                  a[-1]+(a[-1]-a[-2])/2]
        return np.clip(b,-90,90) if latitude else b
    return xr.Dataset(coords={'lat':lat,'lon':lon,
        'lat_b':edges(lat,True),'lon_b':edges(lon)})

def standardize(da):
    rename = {k:v for k,v in [('latitude','lat'),('longitude','lon')] if k in da.dims}
    da = da.rename(rename)
    return da.assign_coords(lon=da.lon % 360).sortby('lon').sortby('lat')

def monthly_units(da, model=False):
    u = str(da.attrs.get('units','')).lower().replace(' ','').replace('**','^')
    if u in ['m/s','ms-1','ms^-1']:
        factor = 86400000.
    elif u in ['mm/day','mm/d','mmday-1','mmd-1','mmday^-1']:
        factor = 1.
    elif u in ['kgm-2s-1','kgm^-2s^-1','kg/m^2/s']:
        factor = 86400.
    else:
        raise ValueError(f'Unrecognized units; confirm the conversion: {u}')
    result = da * factor
    result.attrs['units'] = 'mm/day'
    return result

def seasonal(da):
    # Equivalent seasonal weighting to cal.mon_to_seas: weight by days per month and retain complete three-month seasons.
    w = da.time.dt.days_in_month
    rs = (da*w).resample(time='QS-DEC')
    result = rs.sum(skipna=True, min_count=3) / w.resample(time='QS-DEC').sum()
    count = xr.ones_like(w).resample(time='QS-DEC').sum()
    result = result.isel(time=np.flatnonzero(count.values == 3))
    result = result.assign_coords(time=[cftime.DatetimeNoLeap(
        t.year+int(t.month==12), 1 if t.month==12 else t.month+1, 15)
        for t in result.time.values])
    return result

def to_5deg(da, target_grid, regridders, obs=False):
    import esmpy.api
    import esmpy.api.locstream
    import xesmf as xe
    src = grid(da)
    key = hashlib.sha256(b''.join(
        ds[name].values.tobytes()
        for ds in (src, target_grid)
        for name in ('lat', 'lon', 'lat_b', 'lon_b')
    )).hexdigest()
    if key not in regridders:
        regridders[key] = xe.Regridder(src, target_grid, 'conservative', periodic=True)
    # For GPCP, use a 90% missing-data threshold; retain the original default behavior for model data.
    return regridders[key](da, skipna=obs, na_thres=0.9).astype('float32')


def make_target_grid():
    return xr.Dataset(coords={'lat': np.arange(-90., 95., 5.),
                              'lon': np.arange(0., 360., 5.),
                              'lat_b': np.r_[-90., np.arange(-87.5,90,5), 90.],
                              'lon_b': np.arange(-2.5, 360., 5.)})
