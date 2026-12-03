"""The whole pipeline on synthetic data with a known answer.

    python scripts/02_synthetic_test.py [--n 400]
"""

import argparse
import time

import numpy as np
from _paths import RESULTS

from reservoir_rc.encoder import EncoderConfig
from reservoir_rc.pipeline import build_feature_sets, compute_features
from reservoir_rc.readout import evaluate
from reservoir_rc.reporting import plot_tau_sweep, save_results_csv
from reservoir_rc.synthetic import make_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200, help="samples per class")
    ap.add_argument("--taus", default="0.03,0.1,0.3,1.0")
    ap.add_argument("--a-values", default="0.05,0.3")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-snapshots", type=int, default=1)
    ap.add_argument("--no-mix", action="store_true")
    ap.add_argument("--C", default="auto")
    args = ap.parse_args()
    taus = [float(v) for v in args.taus.split(",")]
    a_values = [float(v) for v in args.a_values.split(",")]
    out = RESULTS

    t0 = time.time()
    samples, labels, names = make_dataset(args.n, seed=args.seed)
    print(f"generated {len(samples)} synthetic samples, classes = {names}")

    cfg = EncoderConfig()
    fsets = build_feature_sets(cfg.n_channels, taus, a_values, n_snapshots=args.n_snapshots,
                               seed=args.seed, mix=not args.no_mix)
    C = args.C if args.C == "auto" else float(args.C)
    X = {}
    for i, ev in enumerate(samples):
        feats, _ = compute_features(ev, fsets, cfg, sample_index=i)
        for k, v in feats.items():
            if k not in X:
                X[k] = np.empty((len(samples), v.size), np.float32)
            X[k][i] = v
    print(f"features for {len(fsets)} feature sets in {time.time() - t0:.1f}s")

    rows = []
    for fs in fsets:
        r = evaluate(X[fs.name], labels, folds=args.folds, C=C, seed=args.seed, return_confusion=True,
                     n_jobs=-1)
        cm = r.pop("confusion")
        per_class = (np.diag(cm) / cm.sum(1)).round(3)
        rows.append({"name": fs.name, "kind": fs.kind, "tau": fs.tau, "a": fs.a, **r,
                     **{f"acc_{n}": v for n, v in zip(names, per_class)}})
        print(f"  {fs.name:28s} test {r['test_acc_mean']:.3f} ± {r['test_acc_std']:.3f}   "
              f"per-class {per_class}")

    save_results_csv(rows, out / "02_synthetic_results.csv")
    plot_tau_sweep([r for r in rows if not r["kind"].endswith("_mix")], out / "02_synthetic_tau_sweep.png",
                   "Synthetic order/burst task: does each method see timing?",
                   chance=1 / len(names))
    print(f"\nsaved results/02_synthetic_results.csv and results/02_synthetic_tau_sweep.png "
          f"({time.time() - t0:.0f}s total)")

    get = {r["name"]: r["test_acc_mean"] for r in rows}
    chance = 1 / len(names)
    ok_counts = get["counts"] < chance + 0.1
    best_temporal = max(v for k, v in get.items() if k.startswith(("leaky", "memristor")))
    print("\nSANITY CHECKS")
    if args.n_snapshots == 1:
        print(f"  counts near chance ({get['counts']:.2f} vs {chance:.2f}):        "
              f"{'PASS' if ok_counts else 'FAIL - class info leaking into counts?'}")
    else:
        print(f"  counts check skipped: with {args.n_snapshots} reads per clip, counts see coarse timing "
              f"too ({get['counts']:.2f}), as expected")
    print(f"  temporal features well above chance ({best_temporal:.2f}): "
          f"{'PASS' if best_temporal > chance + 0.3 else 'FAIL - timing not reaching the readout?'}")


if __name__ == "__main__":
    main()
