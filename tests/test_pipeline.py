"""Automatic checks that the code does what the docs say.

    python -m pytest tests -q        or        python tests/test_pipeline.py
"""

import math
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reservoir_rc import baselines
from reservoir_rc.aedat_loader import find_dataset, load_aedat, parse_aedat4, write_aedat, write_aedat4
from reservoir_rc.device import AgSiOxParams, pulse, relax
from reservoir_rc.encoder import EncoderConfig, encode
from reservoir_rc.reservoir import AgSiOxReservoir
from reservoir_rc.synthetic import make_sample


def _sample(seed=0):
    return make_sample(0, np.random.default_rng(seed), mean_events_per_region=800, background=100)


def test_single_pulse_decays_by_e_after_one_tau():
    w = pulse(0.0, 0.3)
    assert math.isclose(relax(w, 2.0, 2.0, 1.0), 0.3 * math.exp(-1))


def test_state_stays_in_unit_interval():
    w = 0.0
    for _ in range(1000):
        w = pulse(w, 0.9)
    assert 0.0 <= w <= 1.0


def test_memristor_small_a_equals_leaky_integrator():
    ev = _sample()
    s = encode(ev["x"], ev["y"], ev["t"], ev["p"], EncoderConfig())
    a = 1e-6
    m = AgSiOxReservoir(512, AgSiOxParams(tau=0.1, a=a)).transform(s.dev, s.t, s.t_end)
    lk = baselines.leaky_integrator(s.dev, s.t, 512, 0.1, s.t_end)
    assert np.allclose(m / a, lk, rtol=1e-3, atol=1e-3)


def test_encoder_mapping():
    cfg = EncoderConfig()
    s = encode(np.array([0, 127, 8]), np.array([0, 127, 0]), np.array([0., 5., 10.]),
               np.array([0, 1, 0]), cfg)
    assert list(s.dev) == [0, 255 + 256, 1]
    assert s.t[0] == 0.0 and s.t[-1] == 1.0


def test_aedat_roundtrip():
    ev = _sample(1)
    t_int = np.round(ev["t"]).astype(np.int64)
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "airplane" / "x.aedat"
        f.parent.mkdir()
        write_aedat(f, ev["x"], ev["y"], t_int, ev["p"])
        back = load_aedat(f)
        paths, labels, names = find_dataset(d)
    order = np.argsort(t_int, kind="stable")
    assert np.array_equal(back["x"], ev["x"][order])
    assert np.array_equal(back["y"], ev["y"][order])
    assert np.array_equal(back["p"], ev["p"][order])
    assert names == ["airplane"] and len(paths) == 1


def test_aedat4_roundtrip_raw_and_remap():
    ev = _sample(2)
    t_int = np.round(ev["t"]).astype(np.int64)
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "x.aedat4"
        write_aedat4(f, ev["x"], ev["y"], t_int, ev["p"], events_per_packet=700)
        raw = parse_aedat4(f.read_bytes(), apply_cifar10dvs_remap=False)
        rem = load_aedat(f)
    assert np.array_equal(raw["x"], ev["x"]) and np.array_equal(raw["y"], ev["y"])
    assert np.array_equal(raw["p"], ev["p"]) and np.array_equal(raw["t"], t_int.astype(float))
    assert np.array_equal(rem["x"], ev["y"]) and np.array_equal(rem["y"], 127 - ev["x"])  # 90 deg rotation


def test_reads_samples_straight_from_zip():
    import zipfile
    ev = _sample(3)
    t_int = np.round(ev["t"]).astype(np.int64)
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "s.aedat4"
        write_aedat4(src, ev["x"], ev["y"], t_int, ev["p"])
        with zipfile.ZipFile(Path(d) / "airplane.zip", "w") as z:
            for i in range(3):
                z.write(src, f"airplane/cifar10_airplane_{i}.aedat4")
        src.unlink()                                   # only the zip should remain
        refs, labels, names = find_dataset(d)
        back = load_aedat(refs[0])
    assert names == ["airplane"] and len(refs) == 3 and labels.tolist() == [0, 0, 0]
    assert back["t"].size == t_int.size


def test_counts_baseline_matches_bincount():
    dev = np.array([3, 3, 5])
    c = baselines.counts(dev, 8)
    assert c[3] == 2 and c[5] == 1 and c.sum() == 3


def test_snapshots_and_mix_shapes():
    from reservoir_rc.pipeline import build_feature_sets, compute_features
    cfg = EncoderConfig()
    fsets = build_feature_sets(cfg.n_channels, [0.1, 0.3], [0.05], n_snapshots=3, mix=True)
    feats, s = compute_features(_sample(), fsets, cfg)
    n = cfg.n_channels
    assert feats["counts"].size == 3 * n and feats["memristor_tau0.1_a0.05"].size == 3 * n
    assert feats["memristor_mix_a0.05"].size == 2 * 3 * n
    # last read of the snapshotted counts = plain counts of the whole clip
    assert np.array_equal(feats["counts"][-n:], baselines.counts(s.dev, n))
    # a mix is exactly the per-tau vectors side by side
    assert np.array_equal(feats["leaky_mix"], np.concatenate([feats["leaky_tau0.1"], feats["leaky_tau0.3"]]))


def test_auto_C_never_sees_test_fold():
    from reservoir_rc.readout import evaluate
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 20)); y = np.repeat([0, 1, 2], 20)
    r = evaluate(X, y, folds=3, C="auto")
    assert r["test_acc_mean"] < 0.6          # pure noise must stay near chance (1/3)
    assert "C_median" in r


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn(); print(f"PASS  {name}")
            except Exception as e:  # noqa: BLE001
                fails += 1; print(f"FAIL  {name}: {e!r}")
    sys.exit(1 if fails else 0)
