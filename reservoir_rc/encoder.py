"""Fixed encoder: DVS events -> (device index, pulse time).

128 x 128 pixels -> 16 x 16 cells, ON/OFF split -> 512 devices; one event is one pulse.
"""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np


@dataclass(frozen=True)
class EncoderConfig:
    sensor_size: int = 128      # CIFAR10-DVS sensor is 128 x 128
    grid: int = 16              # output grid is grid x grid cells
    use_polarity: bool = True   # True -> separate ON/OFF devices
    normalize_time: bool = True # True -> map each sample onto t in [0, 1]

    def __post_init__(self):
        if self.sensor_size % self.grid != 0:
            raise ValueError("grid must divide sensor_size exactly "
                             f"(got {self.sensor_size} / {self.grid})")

    @property
    def cell(self) -> int:
        """Pixels per cell edge (8 for 128/16)."""
        return self.sensor_size // self.grid

    @property
    def n_channels(self) -> int:
        """Number of devices the reservoir needs."""
        n = self.grid * self.grid
        return 2 * n if self.use_polarity else n


class EncodedSample(NamedTuple):
    dev: np.ndarray        # int64, device index of each pulse, time-sorted
    t: np.ndarray          # float64, pulse time (normalised to [0,1] if enabled)
    t_end: float           # time at which the reservoir is read (1.0 if normalised)
    duration_us: float     # original sample duration in microseconds
    n_events: int


def encode(x, y, t, p, cfg: EncoderConfig = EncoderConfig()) -> EncodedSample:
    """Map one sample's events onto reservoir devices.

    x, y : pixel coordinates, 0 .. sensor_size-1
    t    : timestamps (microseconds for CIFAR10-DVS)
    p    : polarity, 0 (OFF) or 1 (ON)
    """
    x = np.asarray(x)
    y = np.asarray(y)
    t = np.asarray(t, dtype=np.float64)
    p = np.asarray(p)

    if t.size == 0:
        raise ValueError("sample has no events")
    if x.min() < 0 or y.min() < 0 or x.max() >= cfg.sensor_size or y.max() >= cfg.sensor_size:
        raise ValueError("pixel coordinates outside the sensor - check the loader's bit layout")

    if np.any(np.diff(t) < 0):
        order = np.argsort(t, kind="stable")
        x, y, t, p = x[order], y[order], t[order], p[order]

    cx = x.astype(np.int64) // cfg.cell
    cy = y.astype(np.int64) // cfg.cell
    dev = cy * cfg.grid + cx

    if cfg.use_polarity:
        dev = dev + p.astype(np.int64) * (cfg.grid * cfg.grid)

    t0, t1 = t[0], t[-1]
    duration = float(t1 - t0)
    if cfg.normalize_time:
        tn = (t - t0) / duration if duration > 0 else np.zeros_like(t)
        t_end = 1.0
    else:
        tn = t - t0
        t_end = duration

    return EncodedSample(dev=dev, t=tn, t_end=t_end,
                         duration_us=duration, n_events=int(t.size))
