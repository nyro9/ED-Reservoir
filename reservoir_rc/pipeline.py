"""Feature sets (memristor and baselines) for one sample, computed in a single pass.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from . import baselines
from .device import AgSiOxParams
from .encoder import EncodedSample, EncoderConfig, encode
from .reservoir import AgSiOxReservoir

MIX_KINDS = ("time_surface_mix", "leaky_mix", "memristor_mix")


@dataclass
class FeatureSet:
    name: str                       # unique label, used in result tables
    kind: str                       # counts | log_counts | time_surface | leaky | memristor | *_mix
    tau: Optional[float] = None
    a: Optional[float] = None
    reservoir: Optional[AgSiOxReservoir] = field(default=None, repr=False)
    n_snapshots: int = 1
    parts: Optional[List[str]] = None   # for *_mix: names of the sets that are concatenated


def build_feature_sets(n_channels: int, taus: Sequence[float], a_values: Sequence[float] = (0.05,),
                       device_kwargs: Optional[dict] = None, n_snapshots: int = 1,
                       seed: int = 0, mix: bool = False) -> List[FeatureSet]:
    """The full ladder: counts, log_counts, and for each tau: time_surface, leaky, memristor(a).

    With mix=True also time_surface_mix, leaky_mix and memristor_mix_a{a} (all taus together).
    """
    device_kwargs = device_kwargs or {}
    K = n_snapshots
    sets = [FeatureSet("counts", "counts", n_snapshots=K), FeatureSet("log_counts", "log_counts", n_snapshots=K)]
    for tau in taus:
        sets.append(FeatureSet(f"time_surface_tau{tau:g}", "time_surface", tau=tau, n_snapshots=K))
        sets.append(FeatureSet(f"leaky_tau{tau:g}", "leaky", tau=tau, n_snapshots=K))
        for a in a_values:
            params = AgSiOxParams(tau=tau, a=a, **device_kwargs)
            res = AgSiOxReservoir(n_channels, params, n_snapshots=K, seed=seed)
            sets.append(FeatureSet(f"memristor_tau{tau:g}_a{a:g}", "memristor", tau=tau, a=a,
                                   reservoir=res, n_snapshots=K))
    if mix and len(taus) > 1:
        sets.append(FeatureSet("time_surface_mix", "time_surface_mix", n_snapshots=K,
                               parts=[f"time_surface_tau{t:g}" for t in taus]))
        sets.append(FeatureSet("leaky_mix", "leaky_mix", n_snapshots=K,
                               parts=[f"leaky_tau{t:g}" for t in taus]))
        for a in a_values:
            sets.append(FeatureSet(f"memristor_mix_a{a:g}", "memristor_mix", a=a, n_snapshots=K,
                                   parts=[f"memristor_tau{t:g}_a{a:g}" for t in taus]))
    return sets


def _baseline_once(kind, dev, t, n_channels, tau, t_read):
    if kind == "counts":
        return baselines.counts(dev, n_channels)
    if kind == "log_counts":
        return baselines.log_counts(dev, n_channels)
    if kind == "time_surface":
        return baselines.time_surface(dev, t, n_channels, tau, t_read)
    if kind == "leaky":
        return baselines.leaky_integrator(dev, t, n_channels, tau, t_read)
    raise ValueError(f"unknown feature kind {kind!r}")


def features_for(fs: FeatureSet, s: EncodedSample, n_channels: int, sample_index: int = 0) -> np.ndarray:
    if fs.kind == "memristor":
        return fs.reservoir.transform(s.dev, s.t, s.t_end, sample_index=sample_index)
    if fs.n_snapshots <= 1:
        return _baseline_once(fs.kind, s.dev, s.t, n_channels, fs.tau, s.t_end)
    # read the baseline at the same K moments as the reservoir: only events up to that moment count
    out = []
    for frac in np.linspace(1.0 / fs.n_snapshots, 1.0, fs.n_snapshots):
        t_read = frac * s.t_end
        k = np.searchsorted(s.t, t_read, side="right")
        out.append(_baseline_once(fs.kind, s.dev[:k], s.t[:k], n_channels, fs.tau, t_read))
    return np.concatenate(out).astype(np.float32)


def compute_features(events: dict, feature_sets: List[FeatureSet], enc_cfg: EncoderConfig,
                     sample_index: int = 0):
    """events = {'x','y','t','p'} -> ({name: feature_vector}, EncodedSample)."""
    s = encode(events["x"], events["y"], events["t"], events["p"], enc_cfg)
    feats: Dict[str, np.ndarray] = {}
    for fs in feature_sets:
        if fs.parts is None:
            feats[fs.name] = features_for(fs, s, enc_cfg.n_channels, sample_index)
    for fs in feature_sets:                      # mixes reuse the per-tau vectors: no extra simulation
        if fs.parts is not None:
            feats[fs.name] = np.concatenate([feats[p] for p in fs.parts])
    return feats, s
