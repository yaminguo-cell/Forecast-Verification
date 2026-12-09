"""Climatology removal and retrospective linear detrending."""
import xarray as xr


def model_anomalies(data, valid_time, baseline):
    """Remove climatology separately for each lead and grid cell."""
    base = ((valid_time.dt.year >= baseline[0]) &
            (valid_time.dt.year <= baseline[1]))
    climatology = data.where(base).mean('M').mean('Y')
    return data - climatology


def detrend_linear(data, dim='year'):
    """Fit and remove a line over the supplied verification sample."""
    coef = data.polyfit(dim=dim, deg=1).polyfit_coefficients
    return data - xr.polyval(data[dim], coef)
