# 05_reservoir_on_real_data.py: the reservoir on real CIFAR10-DVS

## Run
```bash
python scripts/05_reservoir_on_real_data.py --data /path/to/CIFAR10-DVS/airplane.zip --n-stats 1000   # ~35 s
python scripts/05_reservoir_on_real_data.py --data /path/to/CIFAR10-DVS --file-index 5 --tau 0.3 --a 0.02
```
It **works with a single class**, because no classifier is involved. It shows what the pipeline does to real data before any accuracy number exists.

## Outputs
| File | Shows |
|---|---|
| `results/05_input.png` | **What goes in.** (a) all events of one sample with the 16×16 device grid and three example cells marked; (b) event rate over time; (c) the pulse train each example device receives |
| `results/05_reservoir.png` | **What comes out.** (a) device state w(t) of the three example devices; (b) the 512 final states (ON half) next to log-count, leaky and time-surface; (c) the reservoir state at 5 moments |
| `results/05_saturation.csv` | how saturated the devices end up for every (τ, a), over N samples |

## What the first real run shows (airplane_0, τ = 0.1 × duration = 129 ms, a = 0.05)

**Input (05_input.png)**
- 178,090 events in 1,294 ms. The event rate is **a regular train of bursts**, not a steady stream. That fits how the dataset was recorded: static CIFAR images moved on a monitor in front of the DVS (Li et al. 2017). Each burst is one movement.
- Activity per device is very uneven: the busiest cell gets **2,019 pulses**, a median cell 134, a quiet cell 31.

**Reservoir (05_reservoir.png)**
- **(a) The devices behave as designed on real input.** The busiest device rides near saturation (0.7–1.0) and dips between bursts. The median device climbs on each burst and fades between them, which is visible fading memory. The quiet device decays almost to zero.
- **(b) What the readout sees.** The Ag:SiOx state map shows the airplane edge clearly. It is strongly related to the event count: the correlation across the 512 devices of this sample is **r = 0.83** with log(1+count). Most of what the device reports is a compressed count, and whatever timing information exists lives in the remainder.
- **The time-surface map (b3) is nearly saturated everywhere** at τ = 0.1, because almost every cell receives *some* event (often noise) near the end of the recording. This is the opposite of the synthetic test, where time-surface was the best method. **Prediction to test:** time-surface will be weaker on real CIFAR10-DVS.
- **(c) Snapshots** at 259 / 518 / … / 1,294 ms show the edge pattern shifting and refreshing as the image moves. That is the reservoir's memory of the motion.

## Saturation table: all 1,000 airplanes (median w of active devices at read-out)
| τ \ a | 0.005 | 0.01 | 0.02 | 0.05 | 0.2 |
|---|---|---|---|---|---|
| 0.01 | 0.00 | 0.01 | 0.01 | 0.03 | 0.09 |
| 0.03 | 0.01 | 0.03 | 0.05 | 0.11 | 0.28 |
| 0.1 | 0.07 | 0.14 | 0.23 | **0.38** | 0.61 |
| 0.3 | 0.21 | 0.35 | 0.51 | 0.68 | 0.83 |
| 1 | 0.43 | 0.63 | 0.78 | 0.88 | 0.94 |

**How to read it:** near 0 means the device barely saturates (it acts like the leaky baseline). Near 1 means everything is pinned at the top (no information). The useful band is about 0.2–0.8.
- **τ = 0.1, a = 0.05 (default) → 0.38.** That's a good operating point.
- Short memory (τ ≤ 0.03) needs a big kick (`a ≈ 0.2`). Long memory (τ = 1) needs a small one (`a ≈ 0.01`).
- So **no single `a` works for all τ**. Script 04 therefore now sweeps `a = 0.01, 0.05, 0.2` by default.

**Device meaning:** `a` is how far one pulse moves the filament. Physically it is set by pulse amplitude and width (Midya used 1.25 V, 50–100 µs). The table is therefore a **pulse-programming requirement**: shorter-memory devices need stronger pulses to stay in their useful range.

## Caveats
- Single class. **No accuracy number can come from this script.** The r = 0.83 and the time-surface observation come from one sample. They are hypotheses for script 04 to test, not results.
- Statistics are for airplanes only. Other classes may have different event rates; re-run with all classes once available.
