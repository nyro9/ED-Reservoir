"""The classification experiment on CIFAR10-DVS.

Every feature set and every tau / a in one pass per file, in parallel; features are cached in results/.

    python scripts/04_run_experiment.py --data /path/to/CIFAR10-DVS --max-per-class 100
    python scripts/04_run_experiment.py --data /path/to/CIFAR10-DVS
    python scripts/04_run_experiment.py --data /path/to/CIFAR10-DVS --sigma-c2c 0.2 --tag c2c0.2
"""

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from _paths import RESULTS

from reservoir_rc.aedat_loader import find_dataset, load_aedat
from reservoir_rc.encoder import EncoderConfig
from reservoir_rc.pipeline import build_feature_sets, compute_features
from reservoir_rc.readout import evaluate
from reservoir_rc.reporting import plot_tau_sweep, save_results_csv

_FSETS = None
_CFG = None


def _init(cfg_dict, taus, a_values, device_kwargs, n_snapshots, seed, mix):
    global _FSETS, _CFG
    _CFG = EncoderConfig(**cfg_dict)
    _FSETS = build_feature_sets(_CFG.n_channels, taus, a_values, device_kwargs, n_snapshots, seed, mix=mix)


def _work(job):
    index, path = job
    ev = load_aedat(path)
    feats, s = compute_features(ev, _FSETS, _CFG, sample_index=index)
    return index, feats, s.n_events, s.duration_us


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/CIFAR10-DVS")
    ap.add_argument("--max-per-class", type=int, default=None)
    ap.add_argument("--grid", type=int, default=16)
    ap.add_argument("--no-polarity", action="store_true")
    ap.add_argument("--taus", default="0.01,0.03,0.1,0.3,1.0")
    # from 05_saturation.csv (1000 airplanes): a=0.2 suits short tau, 0.05 tau~0.1, 0.01 long tau
    ap.add_argument("--a-values", default="0.01,0.05,0.2")
    ap.add_argument("--n-snapshots", type=int, default=1,
                    help="read every feature at K moments of the clip (applies to all methods)")
    ap.add_argument("--no-mix", action="store_true",
                    help="skip the mixed-memory feature sets (all taus together)")
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--w-init", type=float, default=0.0)
    ap.add_argument("--sigma-c2c", type=float, default=0.0)
    ap.add_argument("--sigma-d2d", type=float, default=0.0)
    ap.add_argument("--sigma-read", type=float, default=0.0)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--C", default="auto",
                    help='readout regularisation: "auto" (chosen inside each training fold) or a number')
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="", help="label added to output file names")
    args = ap.parse_args()

    taus = [float(v) for v in args.taus.split(",")]
    a_values = [float(v) for v in args.a_values.split(",")]
    device_kwargs = {"beta": args.beta, "w_init": args.w_init, "sigma_c2c": args.sigma_c2c,
                     "sigma_d2d": args.sigma_d2d, "sigma_read": args.sigma_read}
    cfg_dict = {"grid": args.grid, "use_polarity": not args.no_polarity}
    cfg = EncoderConfig(**cfg_dict)
    out = RESULTS

    paths, labels, names = find_dataset(args.data, args.max_per_class, seed=args.seed)
    if len(names) < 2:
        raise SystemExit(f"found only {len(names)} class ({names}); a classifier needs at least 2.\n"
                         "Add another class (e.g. automobile.zip next to airplane.zip), or use "
                         "05_reservoir_on_real_data.py to look at a single class.")
    print(f"{len(paths)} files, {len(names)} classes, {cfg.n_channels} devices "
          f"({args.grid}x{args.grid}{'' if args.no_polarity else ' x2 polarity'})")

    # cache key = everything that changes the features
    key_src = json.dumps({"files": [str(p) for p in paths], "cfg": cfg_dict, "taus": taus,
                          "a": a_values, "dev": device_kwargs, "snap": args.n_snapshots, "mix": not args.no_mix,
                          "seed": args.seed}, sort_keys=True)
    key = hashlib.sha1(key_src.encode()).hexdigest()[:10]
    tag = f"_{args.tag}" if args.tag else ""
    cache = out / f"04_features_{key}{tag}.npz"

    mix = not args.no_mix
    fsets_local = build_feature_sets(cfg.n_channels, taus, a_values, device_kwargs,
                                     args.n_snapshots, args.seed, mix=mix)
    meta = {fs.name: fs for fs in fsets_local}
    C = args.C if args.C == "auto" else float(args.C)

    t0 = time.time()
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        X = {k[2:]: z[k] for k in z.files if k.startswith("X_")}
        n_events, durations = z["n_events"], z["durations"]
        print(f"loaded cached features from {cache.name}")
    else:
        X = {}
        n_events = np.empty(len(paths), np.int64)
        durations = np.empty(len(paths), np.float64)
        jobs = list(enumerate(paths))
        init_args = (cfg_dict, taus, a_values, device_kwargs, args.n_snapshots, args.seed, mix)
        done = 0
        if args.workers <= 1:
            _init(*init_args)
            results = map(_work, jobs)
        else:
            pool = ProcessPoolExecutor(args.workers, initializer=_init, initargs=init_args)
            results = pool.map(_work, jobs, chunksize=8)
        for i, feats, ne, du in results:
            for k, v in feats.items():
                if k not in X:
                    X[k] = np.empty((len(paths), v.size), np.float32)
                X[k][i] = v
            n_events[i], durations[i] = ne, du
            done += 1
            if done % 200 == 0 or done == len(jobs):
                el = time.time() - t0
                print(f"  {done}/{len(jobs)} files  ({el:.0f}s, ~{el / done * (len(jobs) - done):.0f}s left)")
        if args.workers > 1:
            pool.shutdown()
        np.savez_compressed(cache, n_events=n_events, durations=durations, labels=labels,
                            **{f"X_{k}": v for k, v in X.items()})
        print(f"features computed in {time.time() - t0:.0f}s, cached to {cache.name}")

    print(f"median events/sample {np.median(n_events):,.0f}, median duration "
          f"{np.median(durations) / 1000:.0f} ms")

    print(f"\nlinear readout, {args.folds}-fold CV, C={C}")
    rows = []
    for name, Xi in X.items():
        fs = meta[name]
        r = evaluate(Xi, labels, folds=args.folds, C=C, seed=args.seed, n_jobs=args.workers)
        rows.append({"name": name, "kind": fs.kind, "tau": fs.tau, "a": fs.a, **r})
        print(f"  {name:30s} test {r['test_acc_mean']:.3f} ± {r['test_acc_std']:.3f}   "
              f"(train {r['train_acc_mean']:.3f})")

    stem = f"04_results{tag}"
    save_results_csv(rows, out / f"{stem}.csv")
    plot_tau_sweep([r for r in rows if not r["kind"].endswith("_mix")], out / f"{stem}_tau_sweep.png",
                   f"CIFAR10-DVS, {len(paths)} samples: linear readout on each feature set",
                   chance=1 / len(names))
    with open(out / f"{stem}_config.json", "w") as f:
        json.dump(vars(args) | {"n_files": len(paths), "classes": names, "cache": cache.name}, f, indent=2)

    best = max(rows, key=lambda r: r["test_acc_mean"])
    ref = {r["kind"]: r for r in rows if r["kind"] in ("counts", "log_counts")}
    print(f"\nbest: {best['name']}  {best['test_acc_mean']:.3f} ± {best['test_acc_std']:.3f}")
    for k, r in ref.items():
        print(f"  vs {k:10s} {r['test_acc_mean']:.3f} ± {r['test_acc_std']:.3f}")
    print(f"saved results/{stem}.csv, {stem}_tau_sweep.png, {stem}_config.json")


if __name__ == "__main__":
    main()
