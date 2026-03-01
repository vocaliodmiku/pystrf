"""pystrf - public API for spectro-temporal receptive field analysis.

Usage example
-------------
>>> import numpy as np
>>> import pystrf
>>> from pystrf import SRData, Dataset, Stim, Resp, TFRep
>>>
>>> n_freqs, n_times = 30, 500
>>> freqs = np.linspace(250, 8000, n_freqs)
>>> t     = np.arange(n_times) / 100.0
>>>
>>> datasets = []
>>> for _ in range(4):
...     tfrep   = TFRep(t=t, f=freqs, spec=np.random.rand(n_freqs, n_times))
...     stim    = Stim(tfrep=tfrep, sample_rate=100.0, n_stim_channels=n_freqs)
...     resp    = Resp(psth=np.random.rand(n_times), sample_rate=100.0)
...     datasets.append(Dataset(stim=stim, resp=resp))
>>>
>>> sr_data = SRData(stim_sample_rate=100.0, resp_sample_rate=100.0,
...                  n_stim_channels=n_freqs, datasets=datasets)
>>> sr_data.stim_avg, sr_data.resp_avg, sr_data.tv_resp_avg = \\
...     pystrf.compute_srdata_means(sr_data, max_resp_len=n_times)
>>>
>>> model, opts = pystrf.pipeline.fit_strf(sr_data, strf_length=20)
>>> pystrf.viz.plot_strf(model, np.arange(20), freqs, save_path="strf.png")
"""

from . import pipeline, viz
from ._strf.preprocSound import compute_srdata_means
from .srdata import Dataset, Resp, SRData, Stim, TFRep

__all__ = [
    "compute_srdata_means",
    "pipeline",
    "viz",
    "SRData",
    "Dataset",
    "Stim",
    "Resp",
    "TFRep",
]
