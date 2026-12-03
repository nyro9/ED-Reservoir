"""Behavioural model of one Ag:SiOx diffusive (volatile) memristor.

    between pulses   w <- w * exp(-(dt / tau) ** beta)
    on a pulse       w <- w + a * (1 - w)

w in [0, 1] is the normalised conductance. See docs/library/device.md.
"""

import math
from dataclasses import dataclass

import numpy as np
from numba import njit


@dataclass(frozen=True)
class AgSiOxParams:
    """All knobs of the device model in one place.

    Time units: whatever the event timestamps are in. In this project the
    encoder normalises every sample to t in [0, 1], so tau = 0.1 means
    "the device forgets on a timescale of 10 % of the sample duration".
    """

    tau: float = 0.1        # relaxation time constant
    a: float = 0.05         # per-pulse increment (0 < a <= 1)
    beta: float = 1.0       # stretched-exponential exponent (1 = exponential)
    w_init: float = 0.0     # state at t = 0 (analogue of Midya's excitatory pre-pulse)
    sigma_c2c: float = 0.0  # cycle-to-cycle noise: relative std of `a` on every pulse
    sigma_d2d: float = 0.0  # device-to-device spread: lognormal std of tau across devices
    sigma_read: float = 0.0 # additive Gaussian read noise on the final state

    def __post_init__(self):
        if self.tau <= 0:
            raise ValueError("tau must be > 0")
        if not (0.0 < self.a <= 1.0):
            raise ValueError("a must be in (0, 1]")
        if self.beta <= 0:
            raise ValueError("beta must be > 0")
        if not (0.0 <= self.w_init <= 1.0):
            raise ValueError("w_init must be in [0, 1]")


@njit(cache=True)
def relax(w, dt, tau, beta):
    """Filament dissolving: state after `dt` with no pulse applied."""
    if dt <= 0.0:
        return w
    if beta == 1.0:
        return w * math.exp(-dt / tau)
    # Stretched exponential, applied interval by interval. NOTE: for beta != 1
    # this is an approximation - a stretched exponential is not memoryless, so
    # chaining it across intervals is not identical to one long relaxation.
    return w * math.exp(-((dt / tau) ** beta))


@njit(cache=True)
def pulse(w, a):
    """Filament growth: one identical voltage pulse. Saturates at w = 1."""
    return w + a * (1.0 - w)


def simulate_trace(pulse_times, t_end, params: AgSiOxParams, n_points=2000):
    """Continuous w(t) for one device driven by pulses at `pulse_times`.

    Returns (t_grid, w_grid). Pulses are instantaneous, so the trace shows a
    vertical jump at each pulse followed by an exponential decay.
    """
    pulse_times = np.sort(np.asarray(pulse_times, dtype=np.float64))
    grid = np.linspace(0.0, t_end, n_points)
    t_all = np.unique(np.concatenate([grid, pulse_times, pulse_times - 1e-9 * t_end]))
    t_all = t_all[(t_all >= 0) & (t_all <= t_end)]

    w_out = np.empty_like(t_all)
    w = params.w_init
    t_last = 0.0
    k = 0
    for i, t in enumerate(t_all):
        while k < len(pulse_times) and pulse_times[k] <= t:
            w = relax(w, pulse_times[k] - t_last, params.tau, params.beta)
            w = pulse(w, params.a)
            t_last = pulse_times[k]
            k += 1
        w_out[i] = relax(w, t - t_last, params.tau, params.beta)
    return t_all, w_out


def state_after_pattern(bits, slot, params: AgSiOxParams, read_delay=None):
    """State read after a bit pattern, one pulse per '1' bit, one slot per bit.

    Mirrors Midya et al. 2019, Fig. 2: '1' = pulse, '0' = no pulse, device is
    read `read_delay` after the last slot (default: one slot later).
    """
    times = [i * slot for i, b in enumerate(bits) if b == "1"]
    t_read = len(bits) * slot if read_delay is None else (len(bits) - 1) * slot + read_delay
    w = params.w_init
    t_last = 0.0
    for t in times:
        w = relax(w, t - t_last, params.tau, params.beta)
        w = pulse(w, params.a)
        t_last = t
    return relax(w, t_read - t_last, params.tau, params.beta)
