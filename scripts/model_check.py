"""21 checks that the device, encoder and reservoir maths is correct, in the terminal.

    python scripts/model_check.py
    python scripts/model_check.py --data /path/to/CIFAR10-DVS --clip 25
"""

import argparse
import math
import sys
import time

import _paths  # noqa: F401
import numpy as np

from reservoir_rc import baselines
from reservoir_rc.device import AgSiOxParams, pulse, relax, state_after_pattern
from reservoir_rc.encoder import EncoderConfig, encode
from reservoir_rc.reservoir import AgSiOxReservoir

USE_COLOR = sys.stdout.isatty()
RESULTS = []


def c(text, code):
    return f"\033[{code}m{text}\033[0m" if USE_COLOR else text


def header(n, title, idea):
    print()
    print(c(f"[{n}] {title}", "1"))
    print(c(f"    {idea}", "2"))


def check(label, ok, detail=""):
    RESULTS.append(ok)
    tag = c(" PASS ", "30;42") if ok else c(" FAIL ", "37;41")
    print(f"    {tag} {label}" + (c(f"   ({detail})", "2") if detail else ""))


def row(*cols, widths):
    print("    " + "".join(str(v).rjust(w) for v, w in zip(cols, widths)))


def bar(v, width=30):
    n = int(round(max(0.0, min(1.0, v)) * width))
    return "█" * n + "·" * (width - n)


def reference_reservoir(dev, t, n_dev, tau, a, t_reads):
    """Independent slow implementation written only from the two device equations."""
    w = [0.0] * n_dev
    last = [0.0] * n_dev
    out, k = [], 0
    for ti, d in zip(t, dev):
        while k < len(t_reads) and t_reads[k] < ti:
            out.extend(w[j] * math.exp(-(t_reads[k] - last[j]) / tau) for j in range(n_dev))
            k += 1
        w[d] = w[d] * math.exp(-(ti - last[d]) / tau)
        w[d] = w[d] + a * (1.0 - w[d])
        last[d] = ti
    while k < len(t_reads):
        out.extend(w[j] * math.exp(-(t_reads[k] - last[j]) / tau) for j in range(n_dev))
        k += 1
    return np.array(out)


def main():
    global USE_COLOR
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="dataset folder or class zip, for the real-clip check")
    ap.add_argument("--clip", type=int, default=0, help="which clip to use in the real-clip check")
    ap.add_argument("--no-color", action="store_true")
    args = ap.parse_args()
    if args.no_color:
        USE_COLOR = False

    print(c("Ag:SiOx volatile-memristor reservoir: model verification", "1"))
    print("Device model, per memristor, state w in [0, 1]:")
    print("    between pulses   w <- w * exp(-dt / tau)        (filament dissolves: fading memory)")
    print("    on a pulse       w <- w + a * (1 - w)           (filament grows, saturates at 1)")
    print("Encoder: 128x128 events -> 16x16 grid x {OFF, ON} = 512 devices, 1 event = 1 pulse, t -> [0, 1]")

    tau, a = 0.1, 0.3
    P = AgSiOxParams(tau=tau, a=a)

    header(1, "Decay law", "With no input, w must fall to 1/e = 36.8% of itself every tau.")
    row("dt / tau", "theory", "code", "error", widths=(12, 14, 14, 12))
    errs = []
    for k in (0.5, 1, 2, 3, 5):
        th = 0.5 * math.exp(-k)
        got = relax(0.5, k * tau, tau, 1.0)
        errs.append(abs(th - got))
        row(f"{k:g}", f"{th:.6f}", f"{got:.6f}", f"{abs(th - got):.1e}", widths=(12, 14, 14, 12))
    check("relax() matches w0 * exp(-dt/tau)", max(errs) < 1e-12, f"max error {max(errs):.1e}")

    header(2, "Pulse law and saturation",
           f"n back-to-back pulses (a = {a}) must give 1 - (1 - a)^n, never above 1. A linear counter gives n*a.")
    row("pulses", "linear n*a", "theory", "code", "", widths=(8, 12, 10, 10, 34))
    errs, w = [], 0.0
    for n in range(1, 21):
        w = pulse(w, a)
        if n in (1, 2, 3, 5, 10, 20):
            th = 1 - (1 - a) ** n
            errs.append(abs(th - w))
            row(n, f"{n * a:.2f}", f"{th:.4f}", f"{w:.4f}", "  " + bar(w), widths=(8, 12, 10, 10, 34))
    check("pulse() matches 1 - (1 - a)^n", max(errs) < 1e-12, f"max error {max(errs):.1e}")
    w = 0.0
    for _ in range(10_000):
        w = pulse(w, 1.0)
    check("state never exceeds 1, even at a = 1", 0.0 <= w <= 1.0, f"w = {w}")

    header(3, "Fading memory: the same pulses, different timing",
           "Two pulses, read one tau after the second. Closer pulses must leave a higher state.")
    row("gap / tau", "theory", "code", widths=(12, 12, 12))
    vals, errs = [], []
    for g in (0.1, 0.5, 1, 2, 5):
        w1 = a * math.exp(-g)
        th = (w1 + a * (1 - w1)) * math.exp(-1)
        got = relax(pulse(relax(pulse(0.0, a), g * tau, tau, 1.0), a), tau, tau, 1.0)
        vals.append(got)
        errs.append(abs(th - got))
        row(f"{g:g}", f"{th:.5f}", f"{got:.5f}", widths=(12, 12, 12))
    check("two-pulse state matches closed form", max(errs) < 1e-12, f"max error {max(errs):.1e}")
    check("state falls as the gap grows (timing is encoded)", all(np.diff(vals) < 0))

    header(4, "Temporal pattern separation (Midya et al. 2019, Fig. 2 test)",
           "All 16 four-slot pulse patterns, read after the last slot. No training involved.")
    slot = tau
    pats = [format(i, "04b") for i in range(16)]
    vals = {b: state_after_pattern(b, slot=slot, params=P, read_delay=slot) for b in pats}
    for b in sorted(pats, key=vals.get):
        print(f"    {b}   {vals[b]:.4f}  {bar(vals[b] / max(vals.values()), 34)}")
    srt = sorted(vals.values())
    gap = min(np.diff(srt))
    check("all 16 patterns give different states", gap > 1e-6, f"smallest gap {gap:.4f}")
    same_count = [b for b in pats if b.count("1") == 2]
    spread = max(vals[b] for b in same_count) - min(vals[b] for b in same_count)
    check("patterns with the SAME pulse count are told apart by order", spread > 1e-3,
          f"2-pulse patterns span {spread:.4f}")

    header(5, "Encoder", "device = (y // 8) * 16 + (x // 8) + 256 * polarity;  t -> (t - t_first) / duration")
    cfg = EncoderConfig()
    x = np.array([0, 127, 40, 40, 64, 7])
    y = np.array([0, 127, 20, 20, 64, 8])
    p = np.array([0, 1, 1, 0, 1, 0])
    t = np.array([5_000, 1_305_000, 300_000, 700_000, 1_000_000, 9_000])
    expect_dev = [(yy // 8) * 16 + xx // 8 + 256 * pp for xx, yy, pp in zip(x, y, p)]
    s = encode(x, y, t, p, cfg)
    order = np.argsort(t, kind="stable")
    row("x", "y", "pol", "t (us)", "expected dev", "encoder dev", "t norm", widths=(6, 6, 6, 11, 14, 13, 10))
    for j, i in enumerate(order):
        row(x[i], y[i], "ON" if p[i] else "OFF", t[i], expect_dev[i], s.dev[j], f"{s.t[j]:.4f}",
            widths=(6, 6, 6, 11, 14, 13, 10))
    check("device indices match the formula", list(s.dev) == [expect_dev[i] for i in order])
    check("events re-sorted into time order", bool(np.all(np.diff(s.t) >= 0)))
    check("time normalised to [0, 1], duration kept", s.t[0] == 0.0 and s.t[-1] == 1.0 and s.t_end == 1.0,
          f"duration {s.duration_us / 1e3:.0f} ms")
    check("512 channels, all indices in range", cfg.n_channels == 512 and int(s.dev.max()) < 512)

    header(6, "Reservoir = 512 copies of the device equations",
           "Fast compiled reservoir vs an independent slow re-implementation, on 20,000 random events.")
    rng = np.random.default_rng(0)
    dev = rng.integers(0, 512, 20_000)
    tt = np.sort(rng.random(20_000))
    tt[0], tt[-1] = 0.0, 1.0
    AgSiOxReservoir(512, P).transform(dev[:10], tt[:10], 1.0)        # compile once, so timings are fair
    for K in (1, 4):
        res = AgSiOxReservoir(512, P, n_snapshots=K)
        t0 = time.perf_counter()
        fast = res.transform(dev, tt, 1.0).astype(np.float64)
        ms = (time.perf_counter() - t0) * 1e3
        ref = reference_reservoir(dev, tt, 512, tau, a, list(res.snap_fractions))
        err = float(np.max(np.abs(fast - ref)))
        check(f"{K} read(s) per clip: {fast.size} outputs agree", err < 1e-6,
              f"max error {err:.1e} (float32), {ms:.1f} ms")

    header(7, "One event is stored in exactly one device",
           "A single ON event at pixel (40, 20), time 0.7. Expected: only device 37 non-zero, w = a*exp(-0.3/tau).")
    out2 = AgSiOxReservoir(512, P).transform(np.array([37]), np.array([0.7]), 1.0)
    th = a * math.exp(-0.3 / tau)
    nz = [int(i) for i in np.flatnonzero(out2)]
    print(f"    non-zero devices: {nz}   level {out2[37]:.6f}   theory {th:.6f}")
    check("only the addressed device responds", nz == [37])
    check("its level matches a * exp(-(t_read - t_event)/tau)", abs(out2[37] - th) < 1e-6,
          f"error {abs(out2[37] - th):.1e}")

    header(8, "Limiting cases", "The model must reduce to known simpler systems at its extremes.")
    lk = baselines.leaky_integrator(dev, tt, 512, tau, 1.0).astype(np.float64)
    small = AgSiOxReservoir(512, AgSiOxParams(tau=tau, a=1e-6)).transform(dev, tt, 1.0) / 1e-6
    rel = float(np.max(np.abs(small - lk) / np.maximum(lk, 1e-12)))
    check("a -> 0: memristor / a = linear leaky integrator (no saturation)", rel < 1e-3,
          f"max relative error {rel:.1e}")
    cnt = np.bincount(dev, minlength=512)
    big = AgSiOxReservoir(512, AgSiOxParams(tau=1e12, a=a)).transform(dev, tt, 1.0)
    err = float(np.max(np.abs(big - (1 - (1 - a) ** cnt))))
    check("tau -> infinity: memristor = saturating counter 1 - (1 - a)^count", err < 1e-5,
          f"max error {err:.1e}")
    one = AgSiOxReservoir(512, P, n_snapshots=1).transform(dev, tt, 1.0)
    four = AgSiOxReservoir(512, P, n_snapshots=4).transform(dev, tt, 1.0)
    check("last of 4 reads = the single end-of-clip read", float(np.max(np.abs(four[-512:] - one))) == 0.0)

    header(9, "Physical sanity", "Bounded, deterministic, and noise is reproducible.")
    heavy = rng.integers(0, 512, 300_000)
    th_ = np.sort(rng.random(300_000))
    r = AgSiOxReservoir(512, AgSiOxParams(tau=1.0, a=0.5), n_snapshots=4).transform(heavy, th_, 1.0)
    check("300,000 events, strong pulses: every level stays in [0, 1]",
          bool(np.all((r >= 0) & (r <= 1)) and np.isfinite(r).all()), f"max {r.max():.4f}")
    check("same input twice -> identical output",
          np.array_equal(AgSiOxReservoir(512, P).transform(dev, tt, 1.0),
                         AgSiOxReservoir(512, P).transform(dev, tt, 1.0)))
    Pn = AgSiOxParams(tau=tau, a=a, sigma_c2c=0.2, sigma_d2d=0.3, sigma_read=0.01)
    n1 = AgSiOxReservoir(512, Pn, seed=3).transform(dev, tt, 1.0)
    n2 = AgSiOxReservoir(512, Pn, seed=3).transform(dev, tt, 1.0)
    n3 = AgSiOxReservoir(512, Pn, seed=4).transform(dev, tt, 1.0)
    check("device noise: same chip seed reproduces, a new chip differs",
          np.array_equal(n1, n2) and not np.array_equal(n1, n3))

    if args.data:
        from reservoir_rc.aedat_loader import find_dataset, load_aedat, ref_name
        header(10, "One real CIFAR10-DVS clip", "Loader -> encoder -> reservoir on real camera data.")
        refs, labels, names = find_dataset(args.data)
        ref = refs[min(args.clip, len(refs) - 1)]
        t0 = time.perf_counter()
        ev = load_aedat(ref)
        t_load = (time.perf_counter() - t0) * 1e3
        s = encode(ev["x"], ev["y"], ev["t"], ev["p"], cfg)
        Pr = AgSiOxParams(tau=0.1, a=0.05)
        t0 = time.perf_counter()
        wv = AgSiOxReservoir(512, Pr).transform(s.dev, s.t, s.t_end)
        t_res = (time.perf_counter() - t0) * 1e3
        lbl = names[labels[min(args.clip, len(refs) - 1)]]
        print(f"    clip {ref_name(ref)}  (class: {lbl})")
        print(f"    {s.n_events:,} events over {s.duration_us / 1e6:.2f} s   "
              f"load {t_load:.0f} ms, reservoir {t_res:.1f} ms   (tau = 10% of clip, a = 0.05)")
        on = wv[256:].reshape(16, 16)
        off = wv[:256].reshape(16, 16)
        shades = " .:-=+*#%@"
        top = max(float(wv.max()), 1e-9)
        print("    final device levels   ON (got brighter)                OFF (got darker)")
        for r_ in range(16):
            l1 = "".join(shades[min(9, int(v / top * 9.999))] * 2 for v in on[r_])
            l2 = "".join(shades[min(9, int(v / top * 9.999))] * 2 for v in off[r_])
            print(f"                          {l1}   {l2}")
        q = np.percentile(wv, [50, 90, 99])
        print(f"    levels: median {q[0]:.3f}, 90th pct {q[1]:.3f}, 99th pct {q[2]:.3f}, max {wv.max():.3f}; "
              f"{np.mean(wv > 0.9) * 100:.1f}% of devices above 0.9")
        check("all 512 levels finite and in [0, 1]", bool(np.isfinite(wv).all() and wv.min() >= 0 and wv.max() <= 1))
        check("devices respond to real input (not all zero)", int(np.sum(wv > 1e-3)) > 0,
              f"{int(np.sum(wv > 1e-3))} of 512 devices active")

    n_ok = sum(RESULTS)
    print()
    msg = f"{n_ok} / {len(RESULTS)} checks passed"
    print(c(f" {msg} ", "30;42" if n_ok == len(RESULTS) else "37;41"))
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
