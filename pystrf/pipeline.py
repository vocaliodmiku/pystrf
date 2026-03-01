"""High-level pipeline convenience functions."""

from __future__ import annotations

import os
import numpy as np

from ._strf import strfSetup, trnDirectFit
from ._strf.srdata import SRData


def fit_strf(
    sr_data: SRData,
    strf_length: int = 20,
    result_dir: str | None = None,
    display: int = 1,
) -> tuple[dict, dict]:
    """Initialise, flatten, and fit a linear STRF model in one call.

    Parameters
    ----------
    sr_data:
        Assembled :class:`~pystrf.SRData` dataset (see package docstring for
        an example of how to construct one).
    strf_length:
        Number of delay frames for the model (default 20).
    result_dir:
        Directory for intermediate outputs and saved arrays.
        Defaults to a temporary directory if not provided.
    display:
        Verbosity level passed to training options (0 = silent, 1 = verbose).

    Returns
    -------
    model_params : dict
        Trained model with fitted weights (``'w1'``) and bias (``'b1'``).
    options : dict
        Training options used, including ``'outputDir'`` for loading saved arrays.
    """
    n_stim_channels = sr_data.n_stim_channels
    strf_delays = np.arange(strf_length)

    # Initialise linear model
    model_params = strfSetup.linInit(n_stim_channels, strf_delays)

    # Flatten SRData into stacked stim/resp arrays
    allstim, allresp, group_index = strfSetup.srdata2strflab(sr_data, useRaw=False)
    glob_dat = strfSetup.strfData(allstim, allresp, group_index)

    # Build training options
    opt_options = trnDirectFit.get_default_trnDirectFit_options(outputDir=result_dir)
    opt_options["display"] = display
    dat_idx = np.arange(len(allresp))

    # Train
    model_params, options = trnDirectFit.trnDirectFit(
        model_params, dat_idx, opt_options, glob_dat
    )

    return model_params, options
