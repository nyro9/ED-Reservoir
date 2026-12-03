"""Simulated I-V curve of the Ag:SiOx model, with every parameter taken from the papers.

[M] Midya et al., Adv. Intell. Syst. 1, 1900084 (2019)
[W] Wang et al., Nat. Mater. 16, 101 (2017)

    dw/dt = r(V) (1 - w) - w / tau,   r(V) = (1 / tau) exp((|V| - V_th) / V0)
    I = G(w) V,   G = G_off + w (G_on - G_off)

    python scripts/iv_curve.py              -> results/iv_curve.png
"""


import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from _paths import RESULTS

from reservoir_rc.device import relax

V_WRITE = 1.25                  # V   [M] write pulse "1.25 V" -> sweep amplitude
V_READ = 0.10                   # V   [M] read pulse "0.1 V" (must not switch the device)
V_TH = 0.75                     # V   [W] lowest voltage reported to switch it ("0.75 V, 5 ms" pulse)
SLOPE = 0.010                   # V/decade [W] "sharp turn-on slopes of ~10 mV/decade"
V0 = SLOPE / np.log(10)         # V   -> growth rate x10 per 10 mV
ON_OFF = 1e5                    # [W] "resistance ratio ... 5-orders of magnitude"
TAU = 100e-6                    # s   [M] state survives the 100 us gaps, relaxed by the ~300 us slow read
PULSE_W = 100e-6                # s   [M] "100 us, 1.25 V pulses"
G_ON = 1.0 / V_TH               # normalised: formed filament reaches compliance (I/I_cc = 1) at threshold
G_OFF = G_ON / ON_OFF
DT = 0.02e-6                    # s   time step
EXP_CAP = 40.0                  # numerical cap on the growth exponent


def step(w, v):
    w = relax(w, DT, TAU, 1.0)
    rate = np.exp(min((abs(v) - V_TH) / V0, EXP_CAP)) / TAU
    return 1.0 - (1.0 - w) * np.exp(-rate * DT)


def current(w, v):
    return np.clip((G_OFF + w * (G_ON - G_OFF)) * v, -1.0, 1.0)


def sweep(period, cycles=2):
    """Triangular sweep 0 -> +V_WRITE -> 0 -> -V_WRITE -> 0. Returns V, I/I_cc, w for the last cycle."""
    n = int(round(period * cycles / DT))
    t = np.arange(n) * DT
    ph = (t / period) % 1.0
    v = V_WRITE * np.where(ph < 0.25, 4 * ph, np.where(ph < 0.75, 2 - 4 * ph, 4 * ph - 4))
    w, ws = 0.0, np.empty(n)
    for i in range(n):
        w = step(w, v[i])
        ws[i] = w
    keep = t >= period * (cycles - 1)
    return v[keep], current(ws, v)[keep], ws[keep]


def crossing(v, w, rising):
    d = np.diff(v)
    if rising:
        idx = np.flatnonzero((d > 0) & (v[1:] > 0) & (w[:-1] < 0.5) & (w[1:] >= 0.5))
    else:
        idx = np.flatnonzero((d < 0) & (v[1:] > 0) & (w[:-1] >= 0.5) & (w[1:] < 0.5))
    return v[idx[0] + 1] if len(idx) else float("nan")


def main():
    periods = {"0.4 ms": 0.4e-3, "4 ms": 4e-3, "40 ms": 40e-3}
    runs = {k: sweep(p) for k, p in periods.items()}
    v, i_, w = runs["4 ms"]

    print()
    print("Ag:SiOx diffusive memristor - simulated I-V, parameters from the papers")
    print("  [M] Midya et al. 2019   [W] Wang et al. 2017")
    rows = [
        ("sweep amplitude", f"{V_WRITE} V", "[M] write pulse 1.25 V"),
        ("threshold V_th", f"{V_TH} V", "[W] lowest switching pulse, 0.75 V"),
        ("turn-on slope", f"{SLOPE * 1e3:.0f} mV/decade", "[W] ~10 mV/decade"),
        ("ON/OFF ratio", f"{ON_OFF:.0e}", "[W] 5 orders of magnitude"),
        ("relaxation tau", f"{TAU * 1e6:.0f} us", "[M] survives 100 us gaps, relaxed by ~300 us read"),
        ("read voltage", f"{V_READ} V", "[M] 0.1 V read pulse"),
        ("current scale", "I / I_cc", "compliance I_cc is an instrument setting, not stated"),
    ]
    for a, b, c in rows:
        print(f"  {a:<17}{b:<16}{c}")

    lo = np.abs(v - V_READ) < 0.005
    off_read = np.abs(i_[lo & (w < 0.01)])
    print("\n  Result (4 ms sweep)")
    print(f"  switches ON  at {crossing(v, w, True):.3f} V on the way up")
    print(f"  switches OFF at {crossing(v, w, False):.3f} V on the way down - relaxes by itself (volatile)")
    print(f"  current at 0 V: {abs(i_[np.argmin(np.abs(v))]):.0e} x I_cc   (loop pinched at the origin)")
    if off_read.size:
        print(f"  at the 0.1 V read voltage the OFF device stays OFF ({off_read.mean():.0e} x I_cc): reading does not switch it")

    n = int(600e-6 / DT)
    tt = np.arange(n) * DT
    t_on, t_off = 50e-6, 50e-6 + PULSE_W
    vp = np.where((tt >= t_on) & (tt < t_off), V_WRITE, V_READ)
    wp, ww = 0.0, np.empty(n)
    for k in range(n):
        wp = step(wp, vp[k])
        ww[k] = wp
    ip = current(ww, vp)
    at = lambda us: ip[int((t_off + us * 1e-6) / DT)]
    print(f"  one 1.25 V / 100 us pulse, then 0.1 V read: {at(5):.1e} x I_cc after 5 us, "
          f"{at(300):.1e} after 300 us")
    print(f"    -> the fast read sees {at(5) / at(300):.0f}x more current than the slow read: the state fades,"
          " which is why [M] uses fast and slow reads")

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    blue = "#2f6db5"

    a = ax[0]
    a.plot(v, i_, color=blue, lw=1.8)
    for f in (0.12, 0.38, 0.62, 0.88):
        k = int(f * len(v))
        a.annotate("", xy=(v[k + 1], i_[k + 1]), xytext=(v[k], i_[k]),
                   arrowprops=dict(arrowstyle="-|>", color=blue, lw=1.2, mutation_scale=14))
    a.axhline(0, color="#bbbbbb", lw=0.8)
    a.axvline(0, color="#bbbbbb", lw=0.8)
    a.set(xlabel="Voltage (V)", ylabel="Current / compliance", title="I–V: pinched hysteresis loop (4 ms sweep)")

    a = ax[1]
    a.semilogy(v, np.abs(i_) + 1e-12, color=blue, lw=1.8)
    for x in (V_TH, -V_TH):
        a.axvline(x, color="#999999", lw=0.8, ls="--")
    a.axvline(V_READ, color="#c0504d", lw=0.8, ls=":")
    a.text(V_TH + 0.03, 3e-8, f"V_th {V_TH} V", color="#666666", fontsize=9)
    a.text(V_READ + 0.02, 3e-8, "read 0.1 V", color="#c0504d", fontsize=9)
    a.set(xlabel="Voltage (V)", ylabel="|Current| / compliance", ylim=(1e-8, 3),
          title="Log scale: 5-decade switch, ~10 mV/decade")

    a = ax[2]
    shades = {"0.4 ms": "#9ec3ea", "4 ms": blue, "40 ms": "#163a63"}
    for k, (vv, ii, _) in runs.items():
        a.plot(vv, ii, color=shades[k], lw=1.6, label=f"sweep period {k}")
    a.axhline(0, color="#bbbbbb", lw=0.8)
    a.axvline(0, color="#bbbbbb", lw=0.8)
    a.legend(frameon=False, loc="upper left")
    a.set(xlabel="Voltage (V)", ylabel="Current / compliance", title="Loop depends on sweep speed")

    fig.suptitle("Ag:SiOx diffusive memristor model: simulated I–V, parameters derived from "
                 "Midya et al. 2019 and Wang et al. 2017", fontsize=11, y=1.02)
    fig.tight_layout()
    out = RESULTS / "iv_curve.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    print(f"\n  saved {out.relative_to(out.parent.parent)}\n")


if __name__ == "__main__":
    main()
