"""
Dataclasses for the SRData structure.

Hierarchy
---------
SRData
└── datasets : List[Dataset]
    ├── stim  : Stim
    │   └── tfrep : TFRep
    └── resp  : Resp
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


# ---------------------------------------------------------------------------
# Time-frequency representation
# ---------------------------------------------------------------------------

@dataclass
class TFRep:
    """Time-frequency representation (e.g. Gaussian STFT spectrogram)."""

    type: str = "ft"
    t: np.ndarray = field(default_factory=lambda: np.array([]))
    f: np.ndarray = field(default_factory=lambda: np.array([]))
    spec: np.ndarray = field(default_factory=lambda: np.array([]))
    params: Dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------
    @classmethod
    def from_dict(cls, d: dict) -> "TFRep":
        return cls(
            type=d.get("type", "ft"),
            t=np.asarray(d.get("t", [])),
            f=np.asarray(d.get("f", [])),
            spec=np.asarray(d.get("spec", [])),
            params=dict(d.get("params", {})),
        )

    def to_dict(self) -> dict:
        return {
            "type": self.type,
            "t": self.t,
            "f": self.f,
            "spec": self.spec,
            "params": self.params,
        }


# ---------------------------------------------------------------------------
# Stimulus
# ---------------------------------------------------------------------------

@dataclass
class Stim:
    """Preprocessed stimulus for a single stim/response pair."""

    type: str = "tfrep"
    raw_file: str = ""
    tfrep: TFRep = field(default_factory=TFRep)
    raw_sample_rate: float = 0.0
    sample_rate: float = 100.0
    stim_length: float = 0.0
    n_stim_channels: int = 0
    max_stim_amp: float = 0.0

    # ------------------------------------------------------------------
    @classmethod
    def from_dict(cls, d: dict) -> "Stim":
        return cls(
            type=d.get("type", "tfrep"),
            raw_file=d.get("rawFile", ""),
            tfrep=TFRep.from_dict(d["tfrep"]) if "tfrep" in d else TFRep(),
            raw_sample_rate=float(d.get("rawSampleRate", 0.0)),
            sample_rate=float(d.get("sampleRate", 100.0)),
            stim_length=float(d.get("stimLength", 0.0)),
            n_stim_channels=int(d.get("nStimChannels", 0)),
            max_stim_amp=float(d.get("maxStimAmp", 0.0)),
        )

    def to_dict(self) -> dict:
        return {
            "type": self.type,
            "rawFile": self.raw_file,
            "tfrep": self.tfrep.to_dict(),
            "rawSampleRate": self.raw_sample_rate,
            "sampleRate": self.sample_rate,
            "stimLength": self.stim_length,
            "nStimChannels": self.n_stim_channels,
            "maxStimAmp": self.max_stim_amp,
        }


# ---------------------------------------------------------------------------
# Response
# ---------------------------------------------------------------------------

@dataclass
class Resp:
    """Preprocessed neural response for a single stim/response pair."""

    type: str = "psth"
    sample_rate: float = 100.0
    raw_spike_times: List[Any] = field(default_factory=list)
    raw_spike_indices: List[Any] = field(default_factory=list)
    psth: np.ndarray = field(default_factory=lambda: np.array([]))

    # ------------------------------------------------------------------
    @classmethod
    def from_dict(cls, d: dict) -> "Resp":
        return cls(
            type=d.get("type", "psth"),
            sample_rate=float(d.get("sampleRate", 100.0)),
            raw_spike_times=list(d.get("rawSpikeTimes", [])),
            raw_spike_indices=list(d.get("rawSpikeIndicies", [])),
            psth=np.asarray(d.get("psth", [])),
        )

    def to_dict(self) -> dict:
        return {
            "type": self.type,
            "sampleRate": self.sample_rate,
            "rawSpikeTimes": self.raw_spike_times,
            "rawSpikeIndicies": self.raw_spike_indices,
            "psth": self.psth,
        }


# ---------------------------------------------------------------------------
# Dataset (one stim/response pair)
# ---------------------------------------------------------------------------

@dataclass
class Dataset:
    """A single stimulus/response pair."""

    stim: Stim = field(default_factory=Stim)
    resp: Resp = field(default_factory=Resp)

    # ------------------------------------------------------------------
    @classmethod
    def from_dict(cls, d: dict) -> "Dataset":
        return cls(
            stim=Stim.from_dict(d["stim"]) if "stim" in d else Stim(),
            resp=Resp.from_dict(d["resp"]) if "resp" in d else Resp(),
        )

    def to_dict(self) -> dict:
        return {
            "stim": self.stim.to_dict(),
            "resp": self.resp.to_dict(),
        }


# ---------------------------------------------------------------------------
# Top-level SRData
# ---------------------------------------------------------------------------

@dataclass
class SRData:
    """
    Container for all stimulus/response data for a recording session.

    Attributes
    ----------
    stim_sample_rate : float
        Sampling rate of the stimulus representation (Hz).
    resp_sample_rate : float
        Sampling rate of the neural response (Hz).
    n_stim_channels : int
        Number of frequency channels in the stimulus representation.
    datasets : List[Dataset]
        One entry per stim/response pair.
    stim_avg : np.ndarray, shape (n_stim_channels,)
        Mean stimulus amplitude across all time points and pairs.
    resp_avg : float
        Mean response firing rate across all pairs.
    tv_resp_avg : np.ndarray, shape (n_pairs, max_resp_len)
        Time-varying leave-one-out average PSTH.
    tfrep_type : str
        Time-frequency representation type ('ft', 'wavelet', 'lyons').
    """

    stim_sample_rate: float = 100.0
    resp_sample_rate: float = 100.0
    n_stim_channels: int = 0
    datasets: List[Optional[Dataset]] = field(default_factory=list)
    stim_avg: np.ndarray = field(default_factory=lambda: np.array([]))
    resp_avg: float = 0.0
    tv_resp_avg: np.ndarray = field(default_factory=lambda: np.array([]))
    tfrep_type: str = "ft"

    # ------------------------------------------------------------------
    # Convenience properties that mirror the legacy dict key names
    # ------------------------------------------------------------------

    @property
    def stimSampleRate(self) -> float:  # noqa: N802
        return self.stim_sample_rate

    @property
    def respSampleRate(self) -> float:  # noqa: N802
        return self.resp_sample_rate

    @property
    def nStimChannels(self) -> int:  # noqa: N802
        return self.n_stim_channels

    @property
    def stimAvg(self) -> np.ndarray:  # noqa: N802
        return self.stim_avg

    @property
    def respAvg(self) -> float:  # noqa: N802
        return self.resp_avg

    @property
    def tvRespAvg(self) -> np.ndarray:  # noqa: N802
        return self.tv_resp_avg

    # ------------------------------------------------------------------
    @classmethod
    def from_dict(cls, d: dict) -> "SRData":
        """Construct an ``SRData`` from the legacy plain-dict format."""
        raw_datasets = d.get("datasets", [])
        datasets: List[Optional[Dataset]] = [
            Dataset.from_dict(ds) if ds is not None else None
            for ds in raw_datasets
        ]
        return cls(
            stim_sample_rate=float(d.get("stimSampleRate", 100.0)),
            resp_sample_rate=float(d.get("respSampleRate", 100.0)),
            n_stim_channels=int(d.get("nStimChannels", 0)),
            datasets=datasets,
            stim_avg=np.asarray(d.get("stimAvg", [])),
            resp_avg=float(d.get("respAvg", 0.0)),
            tv_resp_avg=np.asarray(d.get("tvRespAvg", [])),
            tfrep_type=str(d.get("type", "ft")),
        )

    def to_dict(self) -> dict:
        """Convert back to the legacy plain-dict format for downstream compatibility."""
        return {
            "stimSampleRate": self.stim_sample_rate,
            "respSampleRate": self.resp_sample_rate,
            "nStimChannels": self.n_stim_channels,
            "datasets": [
                ds.to_dict() if ds is not None else None for ds in self.datasets
            ],
            "stimAvg": self.stim_avg,
            "respAvg": self.resp_avg,
            "tvRespAvg": self.tv_resp_avg,
            "type": self.tfrep_type,
        }

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.datasets)

    def __getitem__(self, idx: int) -> Optional[Dataset]:
        return self.datasets[idx]
