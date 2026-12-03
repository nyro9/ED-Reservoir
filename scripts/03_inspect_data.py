"""Check the real CIFAR10-DVS files before running experiments.

    python scripts/03_inspect_data.py --data /path/to/CIFAR10-DVS --n 50
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from _paths import RESULTS

from reservoir_rc.aedat_loader import find_dataset, load_aedat, ref_name
from reservoir_rc.encoder import EncoderConfig, encode
from reservoir_rc.reporting import save_results_csv, style


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/CIFAR10-DVS")
    ap.add_argument("--n", type=int, default=3, help="files per class to inspect")
    args = ap.parse_args()
    out = RESULTS

    paths, labels, names = find_dataset(args.data, max_per_class=args.n)
    print(f"found classes: {names}")
    cfg = EncoderConfig()

    rows, images = [], {}
    for path, lab in zip(paths, labels):
        ev = load_aedat(path)
        s = encode(ev["x"], ev["y"], ev["t"], ev["p"], cfg)
        per_dev = np.bincount(s.dev, minlength=cfg.n_channels)
        rows.append({
            "file": ref_name(path), "class": names[lab], "n_events": s.n_events,
            "duration_ms": round(s.duration_us / 1000, 2),
            "x_min": int(ev["x"].min()), "x_max": int(ev["x"].max()),
            "y_min": int(ev["y"].min()), "y_max": int(ev["y"].max()),
            "frac_ON": round(float(ev["p"].mean()), 3),
            "events_per_device_mean": round(float(per_dev.mean()), 1),
            "events_per_device_max": int(per_dev.max()),
            "active_devices": int((per_dev > 0).sum()),
        })
        if names[lab] not in images:
            img = np.zeros((128, 128))
            np.add.at(img, (ev["y"], ev["x"]), 1)
            images[names[lab]] = img

    save_results_csv(rows, out / "03_stats.csv")

    dur = np.array([r["duration_ms"] for r in rows])
    nev = np.array([r["n_events"] for r in rows])
    epd = np.array([r["events_per_device_mean"] for r in rows])
    print(f"\n{len(rows)} files inspected")
    print(f"  duration      : median {np.median(dur):.0f} ms   (range {dur.min():.0f}-{dur.max():.0f})")
    print(f"  events/sample : median {np.median(nev):,.0f}   (range {nev.min():,}-{nev.max():,})")
    print(f"  events/device : median {np.median(epd):.0f} over the whole sample")
    print(f"  coordinates   : x {min(r['x_min'] for r in rows)}-{max(r['x_max'] for r in rows)}, "
          f"y {min(r['y_min'] for r in rows)}-{max(r['y_max'] for r in rows)}  (must be within 0-127)")

    # guidance for choosing a (see device.md): steady-state of the saturating device
    print("\nGUIDE FOR PICKING a  (rough steady state w* ≈ x/(1+x), x = a · events-within-τ)")
    n = np.median(epd)
    for tau in (0.03, 0.1, 0.3, 1.0):
        k = n * tau
        line = "  ".join(f"a={a:<4g}→w*≈{(a*k)/(1+a*k):.2f}" for a in (0.01, 0.05, 0.2))
        print(f"  τ={tau:<5g} (~{k:.0f} events/device inside τ):  {line}")
    print("  aim for w* roughly 0.2-0.8: near 0 = no saturation (≈ leaky), near 1 = everything saturated")

    med = np.median(dur)
    print(f"\nPHYSICAL TIME: with median duration {med:.0f} ms, τ=0.1 corresponds to {0.1*med:.0f} ms of "
          f"real time.\n  An Ag:SiOx device relaxing in ~100 µs would need the stream replayed "
          f"~{0.1*med*1000/100:.0f}× faster.")

    style()
    k = len(images)
    fig, axs = plt.subplots(1, k, figsize=(2.2 * k, 2.6))
    axs = np.atleast_1d(axs)
    for ax, (name, img) in zip(axs, images.items()):
        ax.imshow(np.log1p(img), cmap="Greys", origin="upper")
        ax.set_title(name, fontsize=9)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    fig.suptitle("Accumulated events, first file per class (log scale) - objects should look upright",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "03_samples.png")
    print("\nsaved results/03_samples.png and results/03_stats.csv")


if __name__ == "__main__":
    main()
