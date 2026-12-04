""" Deterministic forecast verification metrics."""

import xarray as xr


def acc(prediction, observation, dim="year"):
    """ Calculate Pearson correlation across paired verification samples.

    Inputs must already be aligned and preprocessed.
    For ensemble forecasts, pass the ensemble mean.
    """
    prediction, observation = xr.align(
        prediction, observation, join="exact"
    )

    return xr.corr(prediction, observation, dim=dim).rename("acc")
