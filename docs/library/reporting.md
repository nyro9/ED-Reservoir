# reporting.py: tables and figures

## What this file is
Shared output code, so every script writes results the same way.

| Function | Output |
|---|---|
| `save_results_csv(rows, path)` | One row per feature set: name, kind, τ, a, test accuracy mean/std, train accuracy, feature count. Open it in Excel or Numbers. |
| `plot_tau_sweep(rows, path, title, chance)` | **The main results figure**, used by scripts 02 and 04 (layout below). |
| `style()` | Common matplotlib style: thin lines, light grid, no top/right box lines. |

## The results figure
**Top row: small multiples, one panel per method** (time-surface, leaky integrator, and one Ag:SiOx panel per `a`), all on the **same y-axis**:
- The method itself is a thick coloured line, with a **shaded band of ±1 std** across CV folds.
- Every *other* method appears as a faint grey line, for context without clutter.
- `counts` (dashed), `log_counts` (dotted) and chance (thin) are grey reference lines.
- The best τ of each method is circled and labelled with its accuracy.

**Bottom row: each method at its best τ, sorted.** Bars show the mean, whiskers ±1 std, and the value is written beside each bar. This is the headline comparison.

### Why this layout
The earlier version drew every method on one axis with error bars. When methods perform similarly, which is exactly the interesting case (memristor vs leaky), the lines and error bars landed on top of each other and nothing could be read. With small multiples each method gets its own panel, so overlaps can't hide anything, and the shared y-axis keeps them comparable at a glance.

### Colours mean something, and stay fixed across figures
| Method | Colour |
|---|---|
| Ag:SiOx memristor | **blue family**: light → dark = small → large `a` |
| leaky integrator | orange |
| time-surface | aqua/green |
| counts, log-counts, chance | greys |

## How to read it
- **Overlapping bands mean "not distinguishable".** A difference smaller than about one standard deviation should not be interpreted as one method being better.
- **The grey dashed and dotted lines are the bars to clear.** A memristor that never rises clearly above `log_counts` adds nothing over a compressive counter.
- **Where the peak τ sits** is the memory length the task needs. Small τ means only the last moments of the sample matter. τ ≥ 1 means the device effectively counts everything. Convert it to physical time with script 03/05.
- **Best-τ is chosen on the test folds.** That flatters every method equally, so it is fine for *comparing* methods. A final reported accuracy should pick τ inside the training folds (nested CV).
