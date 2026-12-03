"""Comparison features: same encoder and readout, no memristor.

counts, log_counts, time_surface and leaky form a ladder; each rung adds one ingredient.
"""

import math

import numpy as np
from numba import njit


def counts(dev, n_dev) -> np.ndarray:
    """Events per device. Identical to an un-normalised event-count image."""
    return np.bincount(np.asarray(dev, dtype=np.int64), minlength=n_dev).astype(np.float32)


def log_counts(dev, n_dev) -> np.ndarray:
    """log(1 + counts): a compressive nonlinearity with NO temporal information."""
    return np.log1p(counts(dev, n_dev)).astype(np.float32)


@njit(cache=True)
def _time_surface(dev, t, n_dev, tau, t_end):
    last = np.full(n_dev, -1.0)
    for i in range(t.shape[0]):
        last[dev[i]] = t[i]
    out = np.zeros(n_dev)
    for d in range(n_dev):
        if last[d] >= 0.0:
            out[d] = math.exp(-(t_end - last[d]) / tau)
    return out


def time_surface(dev, t, n_dev, tau, t_end) -> np.ndarray:
    """Exponential time-surface (as in HOTS, Lagorce et al. 2017) read at t_end."""
    return _time_surface(np.asarray(dev, np.int64), np.asarray(t, np.float64),
                         n_dev, float(tau), float(t_end)).astype(np.float32)


@njit(cache=True)
def _leaky(dev, t, n_dev, tau, t_end):
    v = np.zeros(n_dev)
    t_last = np.zeros(n_dev)
    for i in range(t.shape[0]):
        d = dev[i]
        v[d] = v[d] * math.exp(-(t[i] - t_last[d]) / tau) + 1.0
        t_last[d] = t[i]
    for d in range(n_dev):
        v[d] = v[d] * math.exp(-(t_end - t_last[d]) / tau)
    return v


def leaky_integrator(dev, t, n_dev, tau, t_end) -> np.ndarray:
    """Linear leaky integrator = memristor model WITHOUT saturation.

    Mathematically the a -> 0 limit of the device (up to a 1/a scale factor).
    """
    return _leaky(np.asarray(dev, np.int64), np.asarray(t, np.float64),
                  n_dev, float(tau), float(t_end)).astype(np.float32)
