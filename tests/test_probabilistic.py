import numpy as np
import xarray as xr
from forecast_eval.probabilistic import crps_ensemble, crpss, evaluate_raw_loo


def test_formula():
    x=xr.DataArray([0.,1.,4.],dims='M')
    y=xr.DataArray(2.)
    expected=np.abs(x.values-2).mean()-np.abs(x.values[:,None]-x.values[None,:]).mean()/2
    np.testing.assert_allclose(crps_ensemble(x,y),expected)
    np.testing.assert_allclose(crps_ensemble(xr.DataArray([3.],dims='M'),y),1.)


def test_loo_and_ratio():
    obs=xr.DataArray([1.,2.,4.,8.],dims='year',coords={'year':[2000,2001,2002,2003]})
    model=xr.concat([obs,obs],dim='M')
    ds=evaluate_raw_loo(model,obs)
    np.testing.assert_allclose(ds.mean_crps,0.)
    np.testing.assert_allclose(ds.crpss,1.)
    for i in range(4):
        train=np.delete(obs.values,i);target=obs.values[i]
        expected=np.abs(train-target).mean()-np.abs(train[:,None]-train[None,:]).mean()/2
        np.testing.assert_allclose(ds.reference_crps[i],expected)
    assert ds.n_samples.item()==4
    assert np.isnan(crpss(xr.zeros_like(obs),xr.zeros_like(obs)))


def test_missing_pairs():
    obs=xr.DataArray([1.,2.,3.,4.],dims='year',coords={'year':range(4)})
    model=xr.concat([obs,obs],dim='M').copy()
    model[0,0]=np.nan
    ds=evaluate_raw_loo(model,obs)
    assert ds.n_samples.item()==3
    assert np.isnan(ds.model_crps[0])
