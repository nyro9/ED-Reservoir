"""Figure of the synthetic timing task: one example clip per class.

    python scripts/synthetic_classes_figure.py      -> results/02_synthetic_classes.png
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from _paths import RESULTS

from reservoir_rc.reporting import INK, MUTED, SERIES, style
from reservoir_rc.synthetic import CLASS_NAMES, make_sample

TITLES = {
    "A_then_B": "A then B: left half early, right half late",
    "B_then_A": "B then A: right half early, left half late",
    "steady": "Steady: both halves fire evenly",
    "bursty": "Bursty: both halves fire in 4 short bursts",
}


def main():
    style()
    rng = np.random.default_rng(3)
    bins = np.linspace(0, 1, 101)
    fig, axes = plt.subplots(4, 2, figsize=(11, 8.2), gridspec_kw={"width_ratios": [3.2, 1]})
    for row, (label, name) in enumerate(zip(range(4), CLASS_NAMES)):
        s = make_sample(label, rng)
        t = s["t"] / 1e6
        left = s["x"] < 64
        ax = axes[row, 0]
        ax.hist(t[left], bins=bins, histtype="step", lw=1.7, color=SERIES[0], label="left half (A)")
        ax.hist(t[~left], bins=bins, histtype="step", lw=1.7, color=SERIES[1], label="right half (B)")
        ax.set_title(TITLES[name], loc="left", fontsize=10.5, color=INK)
        ax.set_xlim(0, 1)
        ax.set_ylabel("events / 10 ms", color=MUTED)
        if row == 3:
            ax.set_xlabel("time in clip (s)")
        ax2 = axes[row, 1]
        ax2.bar(["A", "B"], [left.sum(), (~left).sum()], color=[SERIES[0], SERIES[1]], width=0.55)
        ax2.set_ylim(0, 5600)
        ax2.set_title("events per half", fontsize=9.5, color=MUTED)
        for i, v in enumerate([left.sum(), (~left).sum()]):
            ax2.text(i, v + 120, f"{v:,}", ha="center", fontsize=9, color=INK)
    fig.suptitle("Synthetic task: the classes differ only in when events occur, not in how many",
                 x=0.01, ha="left", fontsize=12.5, color=INK)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False, bbox_to_anchor=(0.99, 0.995))
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    out = RESULTS / "02_synthetic_classes.png"
    fig.savefig(out, dpi=160)
    print(f"saved {out.relative_to(RESULTS.parent)}")


if __name__ == "__main__":
    main()
