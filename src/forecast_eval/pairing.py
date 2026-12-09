"""Select a target season and align forecasts with observed years."""
import numpy as np
import xarray as xr


def pair_lead(anomalies, valid_time, observation, lead, baseline):
    times = valid_time.sel(L=lead)
    center_month = int(times.dt.month.values[0])
    model = (anomalies.sel(L=lead, drop=True).rename(Y='year')
             .assign_coords(year=times.dt.year.values))
    observed = observation.isel(time=np.flatnonzero(
        observation.time.dt.month.values == center_month))
    observed = (observed.assign_coords(year=('time',observed.time.dt.year.values))
                .swap_dims({'time':'year'}).drop_vars('time'))
    observed = observed - observed.sel(year=slice(*baseline)).mean('year')
    model, observed = xr.align(model, observed, join='inner')
    if model.sizes['year'] < 10:
        raise ValueError('Fewer than 10 common verification years.')
    return model, observed, center_month
