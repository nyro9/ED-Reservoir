# 02_synthetic_test.py: whole pipeline on fake data

## Run
```bash
python scripts/02_synthetic_test.py                 # 200 samples/class, about 15 s
python scripts/02_synthetic_test.py --n 400         # more samples, tighter error bars
python scripts/02_synthetic_test.py --a-values 0.05,0.3,0.6 --taus 0.03,0.1,0.3,1
python scripts/02_synthetic_test.py --n-snapshots 4   # read every method 4 times per clip
python scripts/02_synthetic_test.py --C 1 --no-mix     # the old, un-tuned behaviour
```

## What it does
1. Generates fake event samples with a **known answer** (`reservoir_rc/synthetic.py`): 4 classes with identical event counts and different timing.
2. Runs every sample through the encoder and **all** feature sets: counts, log_counts, and time_surface / leaky / memristor at each τ (and each `a` for the memristor).
3. Trains and tests the linear readout with 5-fold CV for each feature set.
4. Prints overall and per-class accuracy, saves a CSV and the τ-sweep plot.
5. Runs two automatic **sanity checks**:
   - counts must be near chance (otherwise class information is leaking, which means a bug)
   - temporal features must be well above chance (otherwise timing isn't reaching the readout, which also means a bug)

## Outputs
| File | Content |
|---|---|
| `results/02_synthetic_results.csv` | one row per feature set: τ, a, test mean/std, train acc, per-class accuracy |
| `results/02_synthetic_tau_sweep.png` | accuracy vs τ; counts and log_counts as reference lines |

## First-run results and what they mean
See the table in `docs/library/synthetic.md`. Short version:
- The code is correct: counts are at chance, order is detected at ~100%, and memristor(a→0) = leaky.
- Saturation helps: memristor with `a = 0.3` beats leaky on steady vs bursty.
- **time_surface beat everything.** That was not predicted. Bursty devices go silent between bursts, which time-surface detects directly. Keep it as a serious baseline on real data.

## Effect of the accuracy upgrades (150 clips per class, best τ per method)
| Setting | counts | log_counts | time-surface | leaky | memristor | memristor, mixed memory |
|---|---|---|---|---|---|---|
| old: `--C 1 --no-mix` | 21.8% | 22.5% | 79.5% | 76.5% | 78.3% | – |
| `C auto` | 22.8% | 24.2% | 93.0% | 77.7% | 89.0% | 84.8% |
| `C auto`, 4 reads | 73.5% | 76.8% | 98.3% | 75.2% | 96.8% | 96.0% |

- **Auto-tuned regularisation** is the main win. The old readout scored 100% on its training clips: it was overfitting.
- **Several reads per clip** push the memristor to ~97%, but also lift counts from chance to 74%, because several reads expose coarse timing to any method. The counts sanity check is skipped then.
- **Time-surface remains the best method** on this task in every setting.

## What this script does NOT tell you
Anything about CIFAR10-DVS. We built this task so timing matters and counts don't. On the real dataset it could be the other way round.
