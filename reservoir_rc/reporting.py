"""Result tables (CSV) and the standard tau-sweep figure.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK = "#2b2b2b"
MUTED = "#6b6b6b"
GRID = "#e4e3df"

LEAKY = "#eb6834"
TSURF = "#1baf7a"
REF_COUNTS = "#8a8a86"
REF_LOG = "#b5b4af"
_BLUE_STEPS = ["#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf",
               "#1c5cab", "#184f95", "#104281"]


def style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "lines.linewidth": 1.8, "lines.markersize": 6,
        "legend.frameon": False,
    })


def save_results_csv(rows, path):
    """rows: list of dicts with identical keys."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _blues(n):
    if n == 1:
        return [_BLUE_STEPS[4]]
    idx = np.linspace(0, len(_BLUE_STEPS) - 1, n).round().astype(int)
    return [_BLUE_STEPS[i] for i in idx]


def _series(rows):
    """Group result rows into plot series: (label, colour, sorted rows)."""
    out = []
    for kind, label, colour in (("time_surface", "time-surface", TSURF), ("leaky", "leaky integrator", LEAKY)):
        r = sorted((x for x in rows if x["kind"] == kind), key=lambda x: x["tau"])
        if r:
            out.append((label, colour, r))
    a_vals = sorted({x["a"] for x in rows if x["kind"] == "memristor"})
    for a, colour in zip(a_vals, _blues(len(a_vals))):
        r = sorted((x for x in rows if x["kind"] == "memristor" and x["a"] == a), key=lambda x: x["tau"])
        out.append((f"Ag:SiOx  a={a:g}", colour, r))
    return out


def plot_tau_sweep(rows, path, title, chance=None):
    """Results figure.

    Top   : small multiples - one panel per method, accuracy vs tau, shared y axis.
            The method is drawn in colour with a +/-1 std band; every other method
            is a faint grey line for context; counts / log_counts / chance are the
            grey reference lines. The best point of each method is marked.
    Bottom: every method at its best tau, sorted - the headline comparison.
    rows need: kind, tau, a, test_acc_mean, test_acc_std, folds
    """
    style()
    series = _series(rows)
    refs = {x["kind"]: x for x in rows if x["kind"] in ("counts", "log_counts")}
    taus = sorted({x["tau"] for x in rows if x["tau"] is not None})
    n = max(1, len(series))

    fig = plt.figure(figsize=(max(11.5, 2.6 * n + 1.5), 8.6))
    gs = fig.add_gridspec(2, n, height_ratios=[1.0, 0.95], hspace=0.55, wspace=0.12)

    vals = [x["test_acc_mean"] for x in rows] + ([chance] if chance else [])
    lo = min(vals) - 0.04
    hi = max(x["test_acc_mean"] + x["test_acc_std"] for x in rows) + 0.04

    axes = []
    for j, (label, colour, r) in enumerate(series):
        ax = fig.add_subplot(gs[0, j], sharey=axes[0] if axes else None)
        axes.append(ax)
        for _, _, other in series:
            if other is r:
                continue
            ax.plot([v["tau"] for v in other], [v["test_acc_mean"] for v in other],
                    color="#d3d2cd", lw=1.0, zorder=1)
        if "counts" in refs:
            ax.axhline(refs["counts"]["test_acc_mean"], color=REF_COUNTS, lw=1.2, ls=(0, (5, 3)), zorder=1)
        if "log_counts" in refs:
            ax.axhline(refs["log_counts"]["test_acc_mean"], color=REF_LOG, lw=1.4, ls=(0, (1.5, 2.5)), zorder=1)
        if chance is not None:
            ax.axhline(chance, color=MUTED, lw=0.7, zorder=1)

        x = np.array([v["tau"] for v in r])
        m = np.array([v["test_acc_mean"] for v in r])
        s = np.array([v["test_acc_std"] for v in r])
        ax.fill_between(x, m - s, m + s, color=colour, alpha=0.18, lw=0, zorder=2)
        ax.plot(x, m, color=colour, lw=2.2, marker="o", ms=6, mec="white", mew=1.2, zorder=3)
        b = int(np.argmax(m))
        ax.plot(x[b], m[b], marker="o", ms=10, mfc="none", mec=INK, mew=1.1, zorder=4)
        ax.annotate(f"{m[b]:.3f}", (x[b], m[b]), xytext=(0, 9), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8.5, color=INK, zorder=5)

        ax.set_title(label, loc="left", fontsize=10)
        ax.set_xscale("log")
        if taus:
            ax.set_xticks(taus)
            ax.set_xticklabels([f"{t:g}" for t in taus], fontsize=8.5)
            ax.minorticks_off()
            ax.set_xlim(taus[0] / 1.5, taus[-1] * 1.5)
        ax.set_ylim(lo, hi)
        if j == 0:
            ax.set_ylabel("test accuracy")
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
            ax.tick_params(axis="y", length=0)
        ax.set_xlabel("τ", fontsize=9)

    if axes:
        handles = [plt.Line2D([], [], color="#d3d2cd", lw=1.0, label="other methods")]
        if "counts" in refs:
            handles.append(plt.Line2D([], [], color=REF_COUNTS, lw=1.2, ls=(0, (5, 3)),
                                      label=f"counts ({refs['counts']['test_acc_mean']:.2f})"))
        if "log_counts" in refs:
            handles.append(plt.Line2D([], [], color=REF_LOG, lw=1.4, ls=(0, (1.5, 2.5)),
                                      label=f"log-counts ({refs['log_counts']['test_acc_mean']:.2f})"))
        if chance is not None:
            handles.append(plt.Line2D([], [], color=MUTED, lw=0.7, label=f"chance ({chance:.2f})"))
        handles.append(plt.Line2D([], [], ls="none", marker="o", ms=9, mfc="none", mec=INK, label="best τ"))
        fig.text(0.01, 0.948, "Top: accuracy vs memory length τ (fraction of sample duration), one panel per "
                 "method, same y axis.   Bottom: each method at its best τ.",
                 fontsize=10, color=INK, ha="left", va="top")
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.005, 0.925), ncol=len(handles),
                   fontsize=8.5, handlelength=2.2, columnspacing=1.6, borderaxespad=0)

    bx = fig.add_subplot(gs[1, :])
    best = []
    for label, colour, r in series:
        b = max(r, key=lambda v: v["test_acc_mean"])
        best.append((f"{label}   (best τ = {b['tau']:g})", b["test_acc_mean"], b["test_acc_std"], colour))
    for kind, nm, colour in (("log_counts", "log-counts", REF_LOG), ("counts", "counts", REF_COUNTS)):
        if kind in refs:
            best.append((nm, refs[kind]["test_acc_mean"], refs[kind]["test_acc_std"], colour))
    best.sort(key=lambda b: b[1])
    yy = np.arange(len(best))
    bx.barh(yy, [b[1] for b in best], height=0.62, color=[b[3] for b in best], zorder=2)
    bx.errorbar([b[1] for b in best], yy, xerr=[b[2] for b in best], fmt="none",
                ecolor=INK, elinewidth=0.9, capsize=2.5, zorder=3)
    for y, b in zip(yy, best):
        bx.text(b[1] + b[2] + 0.006, y, f"{b[1]:.3f} ± {b[2]:.3f}", va="center", fontsize=8.5, color=INK)
    bx.set_yticks(yy)
    bx.set_yticklabels([b[0] for b in best], fontsize=9)
    bx.tick_params(axis="y", length=0)
    xmax = max(b[1] + b[2] for b in best)
    bx.set_xlim(0, min(1.0, xmax * 1.18 + 0.02))
    bx.grid(axis="y", visible=False)
    if chance is not None:
        bx.axvline(chance, color=MUTED, lw=0.8, ls=":", zorder=1)
        bx.text(chance, len(best) - 0.45, " chance", fontsize=8, color=MUTED, va="bottom")
    bx.set_xlabel("test accuracy at each method's best τ")
    bx.set_title("Each method at its best τ, sorted", loc="left", fontsize=10.5)

    fig.suptitle(title, x=0.01, y=0.995, ha="left", fontsize=12.5, fontweight="bold")
    n_folds = rows[0].get("folds", "?")
    fig.text(0.01, 0.005,
             f"Bands and whiskers: ±1 std over {n_folds} CV folds. Same encoder, same folds and the same linear "
             "readout for every method. Best-τ is picked on the test folds, which flatters\n"
             "every method equally: use it to compare methods, not as a final accuracy.",
             fontsize=8, color=MUTED, ha="left", va="bottom")
    fig.subplots_adjust(left=0.2 if n <= 3 else 0.17, right=0.98, top=0.83, bottom=0.11)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
