"""What one Ag:SiOx device does. No dataset needed.

    python scripts/01_device_demo.py        -> results/01_device_behaviour.png
"""

import math

import matplotlib.pyplot as plt
import numpy as np
from _paths import RESULTS

from reservoir_rc.device import AgSiOxParams, simulate_trace, state_after_pattern
from reservoir_rc.reporting import MUTED, SERIES, style

OUT = RESULTS
TAU_US = 100.0
A = 0.3


def main():
    OUT.mkdir(exist_ok=True)
    style()
    P = AgSiOxParams(tau=TAU_US, a=A)
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.4))

    ax = axs[0, 0]
    t, w = simulate_trace([50.0], 600.0, P)
    ax.plot(t, w, color=SERIES[0])
    ax.axvline(50 + TAU_US, color=MUTED, lw=0.8, ls=":")
    ax.text(50 + TAU_US, A * math.exp(-1) + 0.02, "  after 1 τ: w = a·e⁻¹", color=MUTED, fontsize=8)
    ax.set(title="(a) One pulse, then the filament dissolves", xlabel="time (µs)",
           ylabel="device state w (normalised conductance)", ylim=(0, 0.4))
    ax.title.set_ha("left"); ax.title.set_x(0)

    ax = axs[0, 1]
    pulses = np.arange(20.0, 420.0, 10.0)
    t, w = simulate_trace(pulses, 700.0, P)
    lin = np.zeros_like(t)
    for ti in pulses:
        lin += np.where(t >= ti, A * np.exp(-(t - ti) / TAU_US), 0.0)
    ax.plot(t, w, color=SERIES[0], label="Ag:SiOx model (saturates at 1)")
    ax.plot(t, lin, color=SERIES[1], lw=1.2, label="linear leaky integrator (no cap)")
    ax.axhline(1.0, color=MUTED, lw=0.8, ls=":")
    ax.set(title="(b) A pulse train builds up and saturates", xlabel="time (µs)",
           ylabel="state", ylim=(0, 4.4))
    ax.title.set_ha("left"); ax.title.set_x(0)
    ax.legend(loc="upper left")

    ax = axs[1, 0]
    t_last, t_read = 400.0, 450.0
    for c, gap in zip(SERIES, (5.0, 30.0, 80.0)):
        pulses = t_last - gap * np.arange(5)[::-1]
        t, w = simulate_trace(pulses, t_read, P)
        ax.plot(t, w, color=c, label=f"5 pulses, {gap:g} µs apart  → read {w[-1]:.3f}")
    ax.axvline(t_read, color=MUTED, lw=0.8, ls=":")
    ax.text(t_read, 0.93, "read ", ha="right", color=MUTED, fontsize=8)
    ax.set(title="(c) Same count, same last pulse, different spacing → different state",
           xlabel="time (µs)", ylabel="state", xlim=(0, 470), ylim=(0, 1.0))
    ax.title.set_ha("left"); ax.title.set_x(0)
    ax.legend(loc="upper left")

    ax = axs[1, 1]
    patterns = [format(i, "04b") for i in range(16)]
    vals = [state_after_pattern(b, slot=100.0, params=P, read_delay=105.0) for b in patterns]
    ax.bar(range(16), vals, color=SERIES[0], width=0.7)
    ax.set_xticks(range(16)); ax.set_xticklabels(patterns, rotation=60, fontsize=8)
    ax.set(title="(d) 16 four-bit pulse patterns → 16 distinct states",
           xlabel="pattern (first bit = earliest pulse)", ylabel="state at read")
    ax.title.set_ha("left"); ax.title.set_x(0)

    fig.suptitle(f"Ag:SiOx behavioural model   (illustrative: τ = {TAU_US:g} µs, a = {A})",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "01_device_behaviour.png")
    print(f"saved {OUT / '01_device_behaviour.png'}")

    print("\n4-bit pattern -> state (sorted):")
    for b, v in sorted(zip(patterns, vals), key=lambda z: z[1]):
        print(f"  {b}  {v:.4f}")
    gaps = np.diff(sorted(vals))
    print(f"smallest gap between two patterns: {gaps.min():.4f} "
          "(how much read noise the device could tolerate before patterns merge)")


if __name__ == "__main__":
    main()
