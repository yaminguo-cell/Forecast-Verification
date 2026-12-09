"""GPCP V2.3 reader, excluding invalid unused time bounds."""
import numpy as np
import xarray as xr
import cftime
from ..preprocess import standardize, monthly_units


def read_monthly_precipitation(path):
    # Read only precipitation and its valid time coordinate before decoding dates.
    # This GPCP file contains invalid time_bnds values (~9.96921e36).
    # Dropping unused bounds prevents xarray from trying to decode those values.
    with xr.open_dataset(path, decode_times=False) as raw:
        print('Dataset:', raw.attrs.get('title'))
        print('Version:', raw.attrs.get('version'))
        print('Data comment:', raw.attrs.get('data_comment'))
        if str(raw.attrs.get('version', '')).upper() != 'V2.3':
            raise ValueError('Expected GPCP V2.3; inspect the dataset metadata.')
        subset = raw[['precip']].copy()
        subset.time.attrs.pop('bounds', None)
        decoded = xr.decode_cf(subset)
        obs = standardize(decoded['precip']).load()
        print('Precipitation attributes:', obs.attrs)

    # Preserve the decoded observation year/month; use the model no-leap calendar
    # for consistent seasonal weighting. Do not shift observation months backward.
    years = obs.time.dt.year.values
    months = obs.time.dt.month.values
    month_index = years * 12 + months
    if not np.all(np.diff(month_index) == 1):
        raise ValueError('Observation months are missing, duplicated, or unordered.')
    obs = obs.assign_coords(time=[cftime.DatetimeNoLeap(int(y), int(m), 15)
                                 for y, m in zip(years, months)])
    obs = monthly_units(obs)
    return obs
