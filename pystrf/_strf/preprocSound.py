"""Dataset-wide averaging utilities for SRData."""

from __future__ import annotations

import numpy as np
from scipy.signal import convolve

from .srdata import SRData


def compute_srdata_means(
    sr_data: SRData, max_resp_len: int
) -> tuple[np.ndarray, float, np.ndarray]:
    """Compute per-channel stimulus mean, scalar response mean, and leave-one-out
    time-varying response average for JN statistics."""
    pair_count = len(sr_data.datasets)

    stim_sum = np.zeros((sr_data.n_stim_channels,))
    stim_count_sum = 0
    resp_sum = np.zeros((1, max_resp_len))
    mean_sum = 0.0
    tv_resp_count = np.zeros((pair_count, max_resp_len))

    for k in range(pair_count):
        ds = sr_data.datasets[k]
        if ds is None:
            continue
        spec = ds.stim.tfrep.spec
        stim_sum += np.sum(spec, axis=1)
        stim_count_sum += spec.shape[1]

        psth = ds.resp.psth
        rlen = max_resp_len - len(psth)
        nresp = np.append(psth, np.zeros((1, rlen)))
        resp_sum = resp_sum + nresp
        tv_resp_count[k, np.arange(len(psth))] = 1
        mean_sum += psth.mean()

    tv_resp_count_sum = np.sum(tv_resp_count, axis=0)
    tv_resp_avg = np.zeros((pair_count, max_resp_len))

    smooth_tau = 41
    hwin = np.hanning(smooth_tau)
    hwin = hwin / np.sum(hwin)
    half_tau = smooth_tau // 2
    coff = smooth_tau % 2

    for k in range(pair_count):
        ds = sr_data.datasets[k]
        if ds is None:
            continue
        psth = ds.resp.psth
        rlen = max_resp_len - len(psth)
        nresp = np.append(psth, np.zeros((1, rlen)))

        tvcnts = tv_resp_count_sum - tv_resp_count[k, :]
        tvcnts[tvcnts < 1] = 1
        tv_resp_avg[k, :] = (resp_sum - nresp) / tvcnts

        pprod = convolve(tv_resp_avg[k, :], hwin, mode="full")
        sindx = half_tau + coff
        eindx = round(len(pprod) - half_tau) + 1
        tv_resp_avg[k, :] = pprod[sindx:eindx]

    stim_avg = stim_sum / stim_count_sum
    resp_avg = mean_sum / pair_count

    return stim_avg, float(resp_avg), tv_resp_avg



