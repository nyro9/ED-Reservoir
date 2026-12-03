"""Synthetic events with a known answer: classes differ in timing, not in counts.

A test of the pipeline, not evidence about CIFAR10-DVS. See docs/library/synthetic.md.
"""

import numpy as np

CLASS_NAMES = ("A_then_B", "B_then_A", "steady", "bursty")


def _region_pixels(rng, n, region, sensor=128):
    x = rng.integers(0, sensor // 2, n) + (0 if region == "A" else sensor // 2)
    y = rng.integers(0, sensor, n)
    return x, y


def _times(rng, n, mode, T, n_bursts=4, burst_width=0.01):
    if mode == "early":
        return rng.uniform(0, 0.5 * T, n)
    if mode == "late":
        return rng.uniform(0.5 * T, T, n)
    if mode == "uniform":
        return rng.uniform(0, T, n)
    if mode == "bursty":
        centres = rng.uniform(burst_width * T, (1 - burst_width) * T, n_bursts)
        which = rng.integers(0, n_bursts, n)
        t = centres[which] + rng.normal(0, burst_width * T, n)
        return np.clip(t, 0, T)
    raise ValueError(mode)


def make_sample(label, rng, mean_events_per_region=4000, background=500,
                T_us=1_000_000.0, sensor=128):
    """One synthetic sample -> dict(x, y, t, p) with t in microseconds."""
    schedule = {0: ("early", "late"), 1: ("late", "early"),
                2: ("uniform", "uniform"), 3: ("bursty", "bursty")}[label]
    xs, ys, ts = [], [], []
    for region, mode in zip(("A", "B"), schedule):
        n = rng.poisson(mean_events_per_region)
        x, y = _region_pixels(rng, n, region, sensor)
        xs.append(x); ys.append(y); ts.append(_times(rng, n, mode, T_us))
    nb = rng.poisson(background)
    xs.append(rng.integers(0, sensor, nb)); ys.append(rng.integers(0, sensor, nb))
    ts.append(rng.uniform(0, T_us, nb))

    x = np.concatenate(xs); y = np.concatenate(ys); t = np.concatenate(ts)
    p = rng.integers(0, 2, t.size)
    order = np.argsort(t, kind="stable")
    return {"x": x[order], "y": y[order], "t": t[order], "p": p[order]}


def make_dataset(n_per_class=200, seed=0, **kwargs):
    """Returns (list of event dicts, labels array, class names)."""
    rng = np.random.default_rng(seed)
    samples, labels = [], []
    for label in range(len(CLASS_NAMES)):
        for _ in range(n_per_class):
            samples.append(make_sample(label, rng, **kwargs))
            labels.append(label)
    return samples, np.asarray(labels), list(CLASS_NAMES)
