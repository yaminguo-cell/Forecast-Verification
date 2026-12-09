"""ACC and its effective-sample-size significance test."""
import xarray as xr


def _align(prediction, observation, dim):
    if dim not in prediction.dims or dim not in observation.dims:
        raise ValueError(f'Both inputs must contain {dim!r}.')
    if set(prediction.dims) != set(observation.dims):
        raise ValueError('Pass the ensemble mean with matching observation dimensions.')
    return xr.align(prediction, observation, join='exact')


def acc(prediction, observation, dim='year'):
    """Compute ACC from prepared anomalies; no implicit detrending or member averaging."""
    import xskillscore as xs
    prediction, observation = _align(prediction, observation, dim)
    return xs.pearson_r(prediction, observation, dim=dim)


def acc_pvalue(prediction, observation, dim='year'):
    """Use the original lag-one-autocorrelation-adjusted significance test."""
    import xskillscore as xs
    prediction, observation = _align(prediction, observation, dim)
    return xs.pearson_r_eff_p_value(prediction, observation, dim=dim)
    
    
def nrmse(prediction, observation, dim="year"):
    """Normalize RMSE by the observation standard deviation.

    Inputs must already be aligned and preprocessed.
    Use population standard deviation (ddof=0).
    Missing values propagate; zero observation variance returns NaN.
    """
    prediction, observation = _align(prediction, observation, dim)

    error = prediction - observation
    rmse = (error**2).mean(dim=dim, skipna=False) ** 0.5
    obs_std = observation.std(dim=dim, ddof=0, skipna=False)

    return (rmse / obs_std.where(obs_std > 0)).rename("nrmse")