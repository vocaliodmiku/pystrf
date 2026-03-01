"""Visualisation helpers for STRF analysis results."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from .srdata import SRData


def plot_stim_resp(
    sr_data: SRData,
    pair_idx: int = 0,
    save_path: str | None = None,
) -> plt.Figure:
    """Plot the spectrogram and PSTH for one stim/response pair.

    Parameters
    ----------
    sr_data:
        Preprocessed dataset.
    pair_idx:
        Index of the pair to display (default 0).
    save_path:
        If given, save the figure to this path instead of showing it.

    Returns
    -------
    matplotlib.figure.Figure
    """
    ds = sr_data.datasets[pair_idx]
    tfrep = ds.stim.tfrep
    psth = ds.resp.psth

    time_stim = np.arange(tfrep.spec.shape[1]) / sr_data.stim_sample_rate
    time_resp = np.arange(len(psth)) / sr_data.resp_sample_rate

    fig, axes = plt.subplots(2, 1, figsize=(10, 4))

    axes[0].imshow(
        tfrep.spec, aspect="auto", origin="lower",
        extent=[time_stim[0], time_stim[-1], tfrep.f[0], tfrep.f[-1]],
    )
    fig.colorbar(axes[0].images[0], ax=axes[0], label="Power/Frequency (dB/Hz)")
    axes[0].set_title("Stimulus Spectrogram")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Frequency (Hz)")

    axes[1].plot(time_resp, psth)
    axes[1].set_title("Response PSTH")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Firing Rate (spikes/s)")

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path)
        plt.close(fig)
    return fig


def plot_sta(
    cross_corr: np.ndarray,
    delays: np.ndarray,
    freqs: np.ndarray,
    save_path: str | None = None,
) -> plt.Figure:
    """Display the stimulus–response cross-correlation (spike-triggered average).

    Parameters
    ----------
    cross_corr:
        2-D cross-correlation array ``(n_freqs, n_delays * 2 - 1)``.
    delays:
        1-D array of delay indices (frames) used during model fitting.
    freqs:
        1-D array of centre frequencies (Hz) for each spectrogram channel.
    save_path:
        If given, save the figure to this path.

    Returns
    -------
    matplotlib.figure.Figure
    """
    maxabs = np.max(np.abs(cross_corr))

    fig, ax = plt.subplots(figsize=(3, 2), dpi=100)
    ax.imshow(
        cross_corr, origin="lower", cmap="jet", aspect="auto",
        extent=[
            -delays[-1], delays[-1],
            freqs[0] * 1e-3, freqs[-1] * 1e-3,
        ],
        vmin=-maxabs, vmax=maxabs,
    )
    ax.set_xlabel("Delay (ms)")
    ax.set_ylabel("Frequency (kHz)")
    ax.set_title("STA")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path)
        plt.close(fig)
    return fig


def plot_strf(
    model_params: dict,
    delays: np.ndarray,
    freqs: np.ndarray,
    save_path: str | None = None,
) -> plt.Figure:
    """Display the best fitted STRF.

    Parameters
    ----------
    model_params:
        Trained model parameter dict (must contain key ``'w1'``).
    delays:
        1-D array of delay indices (frames).
    freqs:
        1-D array of centre frequencies (Hz) for each spectrogram channel.
    save_path:
        If given, save the figure to this path.

    Returns
    -------
    matplotlib.figure.Figure
    """
    strf = np.real(model_params["w1"])
    maxabs = np.max(np.abs(strf))

    fig, ax = plt.subplots(figsize=(3, 2), dpi=100)
    ax.imshow(
        strf, origin="lower", cmap="jet", aspect="auto",
        extent=[
            delays[0], delays[-1],
            freqs[0] * 1e-3, freqs[-1] * 1e-3,
        ],
        vmin=-maxabs, vmax=maxabs,
    )
    ax.set_xlabel("Delay (ms)")
    ax.set_ylabel("Frequency (kHz)")
    ax.set_title("Best STRF")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path)
        plt.close(fig)
    return fig
