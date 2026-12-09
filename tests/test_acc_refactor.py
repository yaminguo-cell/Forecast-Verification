import numpy as np
import xarray as xr
import cftime
import pytest
from forecast_eval import calibration, pairing, preprocess, metrics


def test_seasonal_weights_and_incomplete_tail():
    time = [cftime.DatetimeNoLeap(2002,m,15) for m in [6,7,8,9,10]]
    da = xr.DataArray([1.,2.,3.,4.,5.],dims='time',coords={'time':time})
    result = preprocess.seasonal(da)
    assert result.sizes['time'] == 1
    np.testing.assert_allclose(result.item(), (30+62+93)/92)
    assert result.time.item() == cftime.DatetimeNoLeap(2002,7,15)


def test_lead_climatology_and_detrend_match_baseline():
    rng = np.random.default_rng(4)
    a = xr.DataArray(rng.normal(size=(15,3,2)),dims=['Y','M','L'],
        coords={'Y':range(2000,2015),'M':[1,2,3],'L':[1,2]})
    time = xr.DataArray([[cftime.DatetimeNoLeap(y,7,15),
                         cftime.DatetimeNoLeap(y+1,1,15)] for y in range(2000,2015)],
                        dims=['Y','L'],coords={'Y':a.Y,'L':a.L})
    mask = (time.dt.year>=2002)&(time.dt.year<=2010)
    expected = a-a.where(mask).mean('M').mean('Y')
    actual = calibration.model_anomalies(a,time,(2002,2010))
    xr.testing.assert_identical(actual,expected)
    series = actual.sel(L=1,drop=True).rename(Y='year')
    fit = series.polyfit(dim='year',deg=1).polyfit_coefficients
    xr.testing.assert_identical(calibration.detrend_linear(series),
                               series-xr.polyval(series.year,fit))


def test_pairing_matches_baseline():
    years = np.arange(2000,2015)
    a = xr.DataArray(np.arange(30.).reshape(15,2,1),dims=['Y','M','L'],
                    coords={'Y':years,'M':[1,2],'L':[1]})
    time = xr.DataArray([[cftime.DatetimeNoLeap(int(y),7,15)] for y in years],
                        dims=['Y','L'],coords={'Y':years,'L':[1]})
    times = [cftime.DatetimeNoLeap(int(y),m,15) for y in years for m in [1,7]]
    obs = xr.DataArray(np.arange(30.),dims='time',coords={'time':times})
    model,observed,month = pairing.pair_lead(a,time,obs,1,(2002,2010))
    expected=obs.isel(time=np.flatnonzero(obs.time.dt.month.values==7))
    expected=expected.assign_coords(year=('time',expected.time.dt.year.values)).swap_dims({'time':'year'}).drop_vars('time')
    expected=expected-expected.sel(year=slice(2002,2010)).mean('year')
    xr.testing.assert_identical(observed,expected)
    np.testing.assert_array_equal(model.year,years)
    assert month==7


def test_acc_and_pvalue_match_original():
    xs=pytest.importorskip('xskillscore')
    rng=np.random.default_rng(2)
    a=xr.DataArray(rng.normal(size=(30,2)),dims=['year','lat'],
                   coords={'year':range(1990,2020),'lat':[0,5]})
    b=a*0.5+xr.DataArray(rng.normal(size=(30,2)),dims=a.dims,coords=a.coords)
    xr.testing.assert_identical(metrics.acc(a,b),xs.pearson_r(a,b,dim='year'))
    xr.testing.assert_identical(metrics.acc_pvalue(a,b),xs.pearson_r_eff_p_value(a,b,dim='year'))
    np.testing.assert_allclose(metrics.acc(a,a),1.)
    with pytest.raises(ValueError):
        metrics.acc(a.assign_coords(year=range(1991,2021)),b)
