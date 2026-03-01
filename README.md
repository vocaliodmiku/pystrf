# pystrf

`pystrf` is a Python toolkit for **spectro-temporal receptive field (STRF)** analysis of auditory neural data. It provides a general-purpose data model, a high-level fitting pipeline, and visualization helpers.

It is modified from multiple repositories from [Theunissen Lab on GitHub](https://github.com/theunissenlab). Although `mne.decoding.ReceptiveField` also exists, it didn't work for my project, and I don't have time to compare them.

---

## Installation

### From source (development install)

```bash
git clone <repo-url>
cd pystrf_pkg
pip install -e .
```

The `-e` (editable) flag lets you modify the source and have changes reflected immediately without reinstalling.

### From a built wheel

```bash
pip install dist/pystrf-0.1.0-py3-none-any.whl
```

`pystrf` is fully self-contained. All computation code is bundled under `pystrf._strf`; no external `strf` library is required.

---

## Package structure

```
pystrf_pkg/
├── pystrf/
│   ├── __init__.py      # Public API re-exports
│   ├── pipeline.py      # High-level STRF fitting pipeline
│   ├── srdata.py        # SRData dataclass re-exports
│   ├── viz.py           # Visualisation helpers
│   └── _strf/           # Bundled computation core (internal, do not import directly)
│       ├── srdata.py
│       ├── preprocSound.py
│       ├── strfSetup.py
│       ├── trnDirectFit.py
│       ├── DirectFit.py
│       ├── calcBestStrf.py
│       ├── calcAutoCorr.py
│       ├── calcAvg.py
│       ├── calcCrossCorr.py
│       ├── calcStrf.py
│       ├── timeFreq.py
│       └── timefreq_utils.py
├── pyproject.toml       # Build & metadata
└── README.md
```

---

## Quick start

`pystrf` does not impose a specific preprocessing pipeline. You bring your own spectrograms and PSTHs and wrap them in the `SRData` dataclass hierarchy.

The example below uses randomly generated data so you can run it immediately.

```python
import numpy as np
import pystrf
from pystrf import SRData, Dataset, Stim, Resp, TFRep

# --- Synthetic data dimensions ---
n_freqs  = 30       # number of spectrogram frequency channels
n_times  = 500      # number of time frames (at 100 Hz => 5 s)
n_pairs  = 4        # number of stim/response pairs

freqs = np.linspace(250, 8000, n_freqs)   # centre frequencies in Hz
t     = np.arange(n_times) / 100.0       # time axis in seconds

# --- 1. Build one Dataset per stimulus/response pair ---
datasets = []
for _ in range(n_pairs):
    spec    = np.random.rand(n_freqs, n_times)  # shape: (n_freqs, n_times)
    psth    = np.random.rand(n_times)           # shape: (n_times,)
    tfrep   = TFRep(t=t, f=freqs, spec=spec)
    stim    = Stim(tfrep=tfrep, sample_rate=100.0, n_stim_channels=n_freqs)
    resp    = Resp(psth=psth, sample_rate=100.0)
    datasets.append(Dataset(stim=stim, resp=resp))

# --- 2. Assemble the full dataset ---
sr_data = SRData(
    stim_sample_rate=100.0,
    resp_sample_rate=100.0,
    n_stim_channels=n_freqs,
    datasets=datasets,
)

# --- 3. Compute dataset-wide averages (required before fitting) ---
max_resp_len = max(len(ds.resp.psth) for ds in sr_data.datasets)
sr_data.stim_avg, sr_data.resp_avg, sr_data.tv_resp_avg = \
    pystrf.compute_srdata_means(sr_data, max_resp_len)

# --- 4. Fit a linear STRF model ---
model, opts = pystrf.pipeline.fit_strf(sr_data, strf_length=20)

# --- 5. Visualise results ---
delays = np.arange(20)
pystrf.viz.plot_stim_resp(sr_data, save_path="stim_resp.png")
pystrf.viz.plot_strf(model, delays, freqs, save_path="strf.png")
```

---

## API reference

### Data model

All data is structured around the following hierarchy:

```
SRData
└── datasets : List[Dataset]
    ├── stim : Stim
    │   └── tfrep : TFRep
    └── resp : Resp
```

#### `TFRep`

Time-frequency representation (e.g. a spectrogram) of one stimulus.

| Field | Type | Default | Description |
|---|---|---|---|
| `spec` | `np.ndarray (n_freqs, n_times)` | `np.array([])` | Spectrogram values |
| `f` | `np.ndarray (n_freqs,)` | `np.array([])` | Centre frequencies (Hz) |
| `t` | `np.ndarray (n_times,)` | `np.array([])` | Time axis (s) |
| `type` | `str` | `'ft'` | Representation type. Currently only `'ft'` (Gaussian STFT) is implemented. |
| `params` | `dict` | `{}` | Additional spectrogram parameters |

#### `Stim`

Stimulus metadata for one stim/response pair.

| Field | Type | Default | Description |
|---|---|---|---|
| `tfrep` | `TFRep` | `TFRep()` | Time-frequency representation |
| `sample_rate` | `float` | `100.0` | Stimulus sample rate after downsampling (Hz) |
| `n_stim_channels` | `int` | `0` | Number of frequency channels |
| `raw_sample_rate` | `float` | `0.0` | Original waveform sample rate (Hz) |
| `stim_length` | `float` | `0.0` | Stimulus duration (s) |
| `max_stim_amp` | `float` | `0.0` | Peak amplitude of the spectrogram |

#### `Resp`

Neural response for one stim/response pair.

| Field | Type | Default | Description |
|---|---|---|---|
| `psth` | `np.ndarray (n_times,)` | `np.array([])` | Peri-stimulus time histogram |
| `sample_rate` | `float` | `100.0` | Response sample rate (Hz) |
| `raw_spike_times` | `list` | `[]` | Raw spike times per trial (optional) |
| `raw_spike_indices` | `list` | `[]` | Raw spike sample indices per trial (optional) |

#### `Dataset`

A single stim/response pair.

| Field | Type | Default | Description |
|---|---|---|---|
| `stim` | `Stim` | `Stim()` | Stimulus |
| `resp` | `Resp` | `Resp()` | Response |

#### `SRData`

Top-level container for a full recording session.

| Field | Type | Default | Description |
|---|---|---|---|
| `datasets` | `List[Dataset]` | `[]` | One entry per stim/response pair |
| `stim_sample_rate` | `float` | `100.0` | Stimulus sample rate (Hz) |
| `resp_sample_rate` | `float` | `100.0` | Response sample rate (Hz) |
| `n_stim_channels` | `int` | `0` | Number of frequency channels |
| `stim_avg` | `np.ndarray (n_freqs,)` | `np.array([])` | Per-channel stimulus mean (set by `compute_srdata_means`) |
| `resp_avg` | `float` | `0.0` | Mean firing rate (set by `compute_srdata_means`) |
| `tv_resp_avg` | `np.ndarray (n_pairs, max_resp_len)` | `np.array([])` | Leave-one-out PSTH average (set by `compute_srdata_means`) |

---

### `pystrf.compute_srdata_means`

```python
pystrf.compute_srdata_means(sr_data: SRData, max_resp_len: int)
    -> tuple[np.ndarray, float, np.ndarray]
```

Computes dataset-wide statistics from an assembled `SRData` object:

| Return value | Shape | Description |
|---|---|---|
| `stim_avg` | `(n_freqs,)` | Per-channel stimulus mean across all time |
| `resp_avg` | scalar | Mean firing rate across all pairs |
| `tv_resp_avg` | `(n_pairs, max_resp_len)` | Leave-one-out smoothed PSTH average |

Assign the results back to `sr_data` before calling `fit_strf`:

```python
sr_data.stim_avg, sr_data.resp_avg, sr_data.tv_resp_avg = \
    pystrf.compute_srdata_means(sr_data, max_resp_len)
```

---

### `pystrf.pipeline.fit_strf`

```python
pystrf.pipeline.fit_strf(
    sr_data: SRData,
    strf_length: int = 20,
    result_dir: str | None = None,
    display: int = 1,
) -> tuple[dict, dict]
```

Initialises a linear STRF model, converts the dataset to the internal format, and trains it via direct-fit regression.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `sr_data` | `SRData` | — | Assembled `SRData` dataset |
| `strf_length` | `int` | `20` | Number of delay frames |
| `result_dir` | `str \| None` | `None` | Output directory for saved arrays |
| `display` | `int` | `1` | Verbosity (`0` = silent) |

Returns `(model_params, options)` where `model_params['w1']` is the fitted STRF weight matrix.

---

### `pystrf.viz`

| Function | Description |
|---|---|
| `plot_stim_resp(sr_data, pair_idx, save_path)` | Plot spectrogram + PSTH for one stim/response pair |
| `plot_sta(cross_corr, delays, freqs, save_path)` | Display spike-triggered average (STA) |
| `plot_strf(model_params, delays, freqs, save_path)` | Display fitted STRF weight map |

All functions return a `matplotlib.figure.Figure` and optionally save to `save_path`.

---

## Dependencies

| Package | Version |
|---|---|
| Python | ≥ 3.9 |
| numpy | ≥ 1.24 |
| matplotlib | ≥ 3.7 |
| scipy | ≥ 1.10 |
| pandas | ≥ 1.5 |

---

## Building a distribution

```bash
cd pystrf_pkg
pip install build
python -m build          # produces dist/pystrf-0.1.0.tar.gz and .whl
```

---

## License

MIT License. See the `LICENSE` file for details.
