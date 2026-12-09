"""SMYLE file inventory, CAM timestamps, and seasonal cache loading."""
from pathlib import Path
import re
import numpy as np
import xarray as xr
import cftime
from ..preprocess import standardize, monthly_units

def build_index(data_dir, years, months, members):
    data_dir = Path(data_dir)
    # Check the file inventory: select original BSMYLE files, excluding XT.
    pattern = re.compile(r'^b\.e21\.BSMYLE\.f09_g17\.(\d{4})-(\d{2})\.(\d{3})\.cam\.h0\.PRECT\.(\d{6})-(\d{6})\.nc$')
    index = {}
    for path in data_dir.rglob('*.nc'):
        match = pattern.match(path.name)
        if match:
            y, m, member = map(int, match.groups()[:3])
            key = (y, m, member)
            if key in index:
                raise ValueError(f'Duplicate files: {key}: {index[key]} and {path}')
            index[key] = path
    missing = [(y,m,e) for y in years for m in months for e in members
               if (y,m,e) not in index]
    print('Selected files:', sum((y,m,e) in index for y in years for m in months for e in members))
    if missing:
        raise ValueError(f'Missing {len(missing)} files, e.g. {missing[:10]}. Supply them or explicitly change the analysis range.')

    return index

def read_monthly_precipitation(path, year, month):
    """Load 24 CAM monthly means and shift end timestamps back one month."""
    with xr.open_dataset(path) as ds:
        yy, mm = ds.time.dt.year.values, ds.time.dt.month.values
        corrected = [cftime.DatetimeNoLeap(int(y)-(int(m)==1),
            12 if int(m)==1 else int(m)-1, 15) for y,m in zip(yy,mm)]
        if len(corrected) != 24:
            raise ValueError(f'{path}: expected 24 months')
        if (corrected[0].year, corrected[0].month) != (year,month):
            raise ValueError('Unexpected CAM timestamps: inspect time_bnds; avoid shifting twice.')
        return monthly_units(standardize(ds.PRECT.assign_coords(time=corrected))).load()


def load_cached_month(cache_dir, years, month):
    """Combine existing seasonal caches along initialization year Y."""
    annual = []
    for year in years:
        path = Path(cache_dir) / f'SMYLE_{year}_{month:02d}_20members.nc'
        with xr.open_dataset(path) as ds:
            annual.append(ds.load().expand_dims(Y=[year]))
    return xr.concat(annual, dim='Y', data_vars='all',
                     coords='minimal', compat='override')
