"""What the reservoir does with real clips (one class is enough).

    python scripts/05_reservoir_on_real_data.py --data /path/to/CIFAR10-DVS --n-stats 200
"""

import argparse
import time

import matplotlib.pyplot as plt
import numpy as np
from _paths import RESULTS

from reservoir_rc import baselines
from reservoir_rc.aedat_loader import find_dataset, load_aedat, ref_name
from reservoir_rc.device import AgSiOxParams, simulate_trace
from reservoir_rc.encoder import EncoderConfig, encode
from reservoir_rc.reporting import INK, MUTED, SERIES, save_results_csv, style
from reservoir_rc.reservoir import AgSiOxReservoir


def grid_img(vec, cfg, polarity):
    """512-vector -> 16x16 image of the ON (1) or OFF (0) devices."""
    n = cfg.grid * cfg.grid
    return np.asarray(vec[polarity * n:(polarity + 1) * n]).reshape(cfg.grid, cfg.grid)


def pick_devices(dev, cfg):
    """Three ON devices: busiest, median-active and quiet-but-active."""
    n = cfg.grid * cfg.grid
    c = np.bincount(dev, minlength=cfg.n_channels)[n:]
    active = np.flatnonzero(c > 0)
    order = active[np.argsort(c[active])]
    picks = [order[-1], order[len(order) // 2], order[max(0, len(order) // 10)]]
    return [n + d for d in picks], ["busiest", "median", "quiet"]


def heat(ax, img, title, cmap="Blues", vmax=None):
    im = ax.imshow(img, cmap=cmap, vmin=0, vmax=vmax)
    ax.set_title(title, fontsize=9, loc="left")
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/CIFAR10-DVS")
    ap.add_argument("--file-index", type=int, default=0, help="which sample to visualise")
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--a", type=float, default=0.05)
    ap.add_argument("--n-stats", type=int, default=200, help="samples per class for the saturation table")
    ap.add_argument("--taus", default="0.01,0.03,0.1,0.3,1.0")
    ap.add_argument("--a-values", default="0.005,0.01,0.02,0.05,0.2")
    args = ap.parse_args()
    out = RESULTS
    style()
    cfg = EncoderConfig()
    P = AgSiOxParams(tau=args.tau, a=args.a)

    refs, labels, names = find_dataset(args.data)
    ref = refs[args.file_index]
    cls = names[labels[args.file_index]]
    ev = load_aedat(ref)
    s = encode(ev["x"], ev["y"], ev["t"], ev["p"], cfg)
    print(f"sample: {ref_name(ref)} ({cls}) - {s.n_events:,} events over {s.duration_us / 1e3:.0f} ms")

    devs, dev_names = pick_devices(s.dev, cfg)
    n_cell = cfg.grid * cfg.grid

    fig = plt.figure(figsize=(12, 7.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1], width_ratios=[1, 1.6, 1.6])
    ax = fig.add_subplot(gs[0, 0])
    img = np.zeros((128, 128)); np.add.at(img, (ev["y"], ev["x"]), 1)
    ax.imshow(np.log1p(img), cmap="Greys")
    for k in range(1, cfg.grid):
        ax.axhline(k * cfg.cell - 0.5, color=SERIES[0], lw=0.3, alpha=0.5)
        ax.axvline(k * cfg.cell - 0.5, color=SERIES[0], lw=0.3, alpha=0.5)
    for d, nm, c in zip(devs, dev_names, SERIES[1:]):
        cy, cx = divmod(d - n_cell, cfg.grid)
        ax.add_patch(plt.Rectangle((cx * cfg.cell - 0.5, cy * cfg.cell - 0.5), cfg.cell, cfg.cell,
                                   fill=False, ec=c, lw=1.8))
    ax.set_title(f"(a) {ref_name(ref)}\nall events, with the 16×16 device grid", fontsize=9, loc="left")
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)

    ax = fig.add_subplot(gs[0, 1:])
    bins = np.linspace(0, 1, 201)
    for pol, nm, c in ((1, "ON events", SERIES[0]), (0, "OFF events", SERIES[1])):
        h, _ = np.histogram(s.t[(s.dev >= n_cell) == bool(pol)], bins)
        ax.plot(bins[:-1] * s.duration_us / 1e3, h / (np.diff(bins)[0] * s.duration_us / 1e3), color=c, label=nm)
    ax.set(xlabel="time (ms)", ylabel="events per ms (whole sensor)",
           title="(b) Event rate over the recording - the image was moved in front of the camera")
    ax.title.set_ha("left"); ax.title.set_x(0); ax.title.set_fontsize(10)
    ax.legend(loc="upper right")

    ax = fig.add_subplot(gs[1, :])
    for row, (d, nm, c) in enumerate(zip(devs, dev_names, SERIES[1:])):
        tt = s.t[s.dev == d] * s.duration_us / 1e3
        ax.vlines(tt, row + 0.1, row + 0.9, color=c, lw=0.4)
        ax.text(-5, row + 0.5, f"{nm} cell\n{tt.size} pulses", ha="right", va="center", fontsize=8, color=INK)
    ax.set(xlim=(0, s.duration_us / 1e3), ylim=(0, 3), xlabel="time (ms)", yticks=[])
    ax.set_title("(c) Encoder output: the pulse train each of three ON devices receives (1 event = 1 pulse)",
                 loc="left", fontsize=10)
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(out / "05_input.png")
    plt.close(fig)

    res = AgSiOxReservoir(cfg.n_channels, P)
    w_final = res.transform(s.dev, s.t, s.t_end)
    snap = AgSiOxReservoir(cfg.n_channels, P, n_snapshots=5).transform(s.dev, s.t, s.t_end).reshape(5, -1)
    lk = baselines.leaky_integrator(s.dev, s.t, cfg.n_channels, args.tau, s.t_end)
    ts = baselines.time_surface(s.dev, s.t, cfg.n_channels, args.tau, s.t_end)
    cnt = baselines.log_counts(s.dev, cfg.n_channels)

    fig = plt.figure(figsize=(12.5, 10))
    gs = fig.add_gridspec(3, 5, height_ratios=[1.25, 1, 1])
    ax = fig.add_subplot(gs[0, :])
    for d, nm, c in zip(devs, dev_names, SERIES[1:]):
        t, w = simulate_trace(s.t[s.dev == d], 1.0, P, n_points=3000)
        ax.plot(t * s.duration_us / 1e3, w, color=c, lw=1.2, label=f"{nm} cell")
    ax.axhline(1.0, color=MUTED, lw=0.8, ls=":")
    ax.set(xlim=(0, s.duration_us / 1e3), ylim=(0, 1.2), xlabel="time (ms)",
           ylabel="device state w", yticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_title(f"(a) Ag:SiOx device state during the sample   (τ = {args.tau:g} × duration "
                 f"= {args.tau * s.duration_us / 1e3:.0f} ms,  a = {args.a:g})", loc="left", fontsize=10)
    ax.legend(loc="upper center", ncol=3)

    panels = [(cnt, "log(1+count)", "Greys", None), (lk, "leaky integrator", "Oranges", None),
              (ts, "time-surface", "Greens", 1), (w_final, "Ag:SiOx final w", "Blues", 1)]
    for i, (vec, title, cmap, vmax) in enumerate(panels):
        heat(fig.add_subplot(gs[1, i]), grid_img(vec, cfg, 1), f"(b{i + 1}) {title}, ON", cmap, vmax)
    im = heat(fig.add_subplot(gs[1, 4]), grid_img(w_final, cfg, 0), "(b5) Ag:SiOx final w, OFF", "Blues", 1)
    fig.colorbar(im, ax=fig.axes[-1], fraction=0.046, pad=0.04)

    for k in range(5):
        frac = (k + 1) / 5
        heat(fig.add_subplot(gs[2, k]), grid_img(snap[k], cfg, 1),
             f"(c{k + 1}) w at t = {frac * s.duration_us / 1e3:.0f} ms", "Blues", 1)
    fig.suptitle("Reservoir output on a real CIFAR10-DVS sample:  row (b) = the 512 numbers the linear "
                 "readout sees (ON half shown);  row (c) = fading memory over time",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "05_reservoir.png")
    plt.close(fig)

    corr = np.corrcoef(w_final, cnt)[0, 1]
    print(f"final states: mean w = {w_final.mean():.3f}, max = {w_final.max():.3f}, "
          f"devices > 0.9: {(w_final > 0.9).sum()}/512, corr(w, log_count) = {corr:.3f}")

    taus = [float(v) for v in args.taus.split(",")]
    a_values = [float(v) for v in args.a_values.split(",")]
    stat_refs, _, _ = find_dataset(args.data, max_per_class=args.n_stats)
    resv = {(tau, a): AgSiOxReservoir(cfg.n_channels, AgSiOxParams(tau=tau, a=a)) for tau in taus for a in a_values}
    acc = {k: [] for k in resv}
    durations, n_events = [], []
    t0 = time.time()
    for i, r in enumerate(stat_refs):
        e = load_aedat(r)
        es = encode(e["x"], e["y"], e["t"], e["p"], cfg)
        durations.append(es.duration_us / 1e3); n_events.append(es.n_events)
        active = np.bincount(es.dev, minlength=cfg.n_channels) > 0
        for k, rv in resv.items():
            acc[k].append(rv.transform(es.dev, es.t, es.t_end)[active])
    print(f"\nsaturation stats over {len(stat_refs)} samples ({time.time() - t0:.0f}s): "
          f"duration median {np.median(durations):.0f} ms (range {min(durations):.0f}-{max(durations):.0f}), "
          f"events median {np.median(n_events):,.0f} (range {min(n_events):,}-{max(n_events):,})")
    rows = []
    for (tau, a), lst in acc.items():
        w = np.concatenate(lst)
        rows.append({"tau": tau, "a": a, "mean_w": round(float(w.mean()), 3),
                     "median_w": round(float(np.median(w)), 3),
                     "frac_saturated_gt0.9": round(float((w > 0.9).mean()), 3),
                     "frac_silent_lt0.05": round(float((w < 0.05).mean()), 3)})
    save_results_csv(rows, out / "05_saturation.csv")

    print("\nmedian device state w at read-out (active devices)   [aim: ~0.2-0.8]")
    print("  tau \\ a  " + "".join(f"{a:>8g}" for a in a_values))
    for tau in taus:
        print(f"  {tau:<8g}" + "".join(f"{next(r['median_w'] for r in rows if r['tau'] == tau and r['a'] == a):>8.2f}"
                                       for a in a_values))
    print("\nsaved results/05_input.png, results/05_reservoir.png, results/05_saturation.csv")


if __name__ == "__main__":
    main()
