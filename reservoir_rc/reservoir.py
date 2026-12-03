"""An array of independent Ag:SiOx devices driven by the encoder's pulses.

Each device sees only its own pulses; the states are read at one or more snapshot times.
"""

import numpy as np
from numba import njit

from .device import AgSiOxParams, pulse, relax


@njit(cache=True)
def _run_reservoir(dev, t, n_dev, tau_dev, a, beta, w_init, sigma_c2c,
                   snap_times, seed):
    """Compiled event loop. Returns states, shape (n_snap * n_dev,)."""
    n_snap = snap_times.shape[0]
    out = np.empty((n_snap, n_dev))
    w = np.full(n_dev, w_init)
    t_last = np.zeros(n_dev)
    if sigma_c2c > 0.0:
        np.random.seed(seed)

    k = 0
    for i in range(t.shape[0]):
        ti = t[i]
        # take any snapshots that fall before this event (read is non-destructive)
        while k < n_snap and snap_times[k] < ti:
            for d in range(n_dev):
                out[k, d] = relax(w[d], snap_times[k] - t_last[d], tau_dev[d], beta)
            k += 1

        d = dev[i]
        w[d] = relax(w[d], ti - t_last[d], tau_dev[d], beta)
        a_eff = a
        if sigma_c2c > 0.0:
            a_eff = a * (1.0 + sigma_c2c * np.random.normal())
            a_eff = min(max(a_eff, 0.0), 1.0)
        w[d] = pulse(w[d], a_eff)
        t_last[d] = ti

    while k < n_snap:
        for d in range(n_dev):
            out[k, d] = relax(w[d], snap_times[k] - t_last[d], tau_dev[d], beta)
        k += 1
    return out.ravel()


class AgSiOxReservoir:
    """512 independent Ag:SiOx devices + a read-out schedule.

    Device-to-device variation (sigma_d2d) is drawn ONCE here, with `seed`, and
    reused for every sample - it represents one fabricated chip.
    """

    def __init__(self, n_devices: int, params: AgSiOxParams = AgSiOxParams(),
                 n_snapshots: int = 1, seed: int = 0):
        if n_snapshots < 1:
            raise ValueError("n_snapshots must be >= 1")
        self.n_devices = n_devices
        self.params = params
        self.n_snapshots = n_snapshots
        self.seed = seed

        rng = np.random.default_rng(seed)
        if params.sigma_d2d > 0:
            self.tau_dev = params.tau * np.exp(params.sigma_d2d * rng.standard_normal(n_devices))
        else:
            self.tau_dev = np.full(n_devices, params.tau)

        self.snap_fractions = np.linspace(1.0 / n_snapshots, 1.0, n_snapshots)

    @property
    def n_features(self) -> int:
        return self.n_devices * self.n_snapshots

    def transform(self, dev, t, t_end, sample_index: int = 0) -> np.ndarray:
        """Run one encoded sample through the reservoir -> feature vector (float32)."""
        p = self.params
        snap_times = self.snap_fractions * t_end
        # per-sample seed so noisy runs are reproducible but not identical across samples
        seed = (self.seed * 1_000_003 + sample_index) % (2**31 - 1)
        feats = _run_reservoir(np.asarray(dev, dtype=np.int64),
                               np.asarray(t, dtype=np.float64),
                               self.n_devices, self.tau_dev, p.a, p.beta,
                               p.w_init, p.sigma_c2c, snap_times, seed)
        if p.sigma_read > 0:
            rng = np.random.default_rng(seed + 7)
            feats = feats + p.sigma_read * rng.standard_normal(feats.shape)
        return feats.astype(np.float32)

    def __repr__(self):
        p = self.params
        return (f"AgSiOxReservoir(n={self.n_devices}, tau={p.tau}, a={p.a}, "
                f"beta={p.beta}, snaps={self.n_snapshots})")
