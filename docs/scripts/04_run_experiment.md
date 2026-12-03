# 04_run_experiment.py: the real experiment

## Run
```bash
# 1) quick first run: 100 files per class (1,000 samples), a few minutes
python scripts/04_run_experiment.py --data data/CIFAR10-DVS --max-per-class 100

# 2) full dataset: 10,000 samples
python scripts/04_run_experiment.py --data data/CIFAR10-DVS

# 3) sweep the per-pulse increment too (pick values from script 03's guide)
python scripts/04_run_experiment.py --data data/CIFAR10-DVS --a-values 0.01,0.05,0.2

# 4) non-idealities (each run gets its own tag so files don't overwrite)
python scripts/04_run_experiment.py --data data/CIFAR10-DVS --sigma-c2c 0.2 --tag c2c0.2
python scripts/04_run_experiment.py --data data/CIFAR10-DVS --sigma-d2d 0.3 --tag d2d0.3

# 5) other ablations
python scripts/04_run_experiment.py --data data/CIFAR10-DVS --grid 8 --tag grid8
python scripts/04_run_experiment.py --data data/CIFAR10-DVS --n-snapshots 4 --tag snap4
```

`--data` can be a folder of class folders, a folder of class zips (e.g. `/path/to/CIFAR10-DVS` with `airplane.zip`, `automobile.zip`, …), or a single zip. Zips are read directly, without extracting. With only one class the script stops and tells you so, because a classifier needs at least two.

## What happens, step by step
1. **Find files.** `find_dataset` locates every `.aedat` file and labels it by folder name. `--max-per-class N` randomly picks N per class (seeded, so the same N files every time).
2. **One pass over the data, in parallel.** Each worker process loads a file, encodes it, and computes **every** feature set: counts, log_counts, and time_surface / leaky / memristor for each τ (and each `a`). Workers default to *CPU cores − 1*.
3. **Cache.** All features are saved to `results/04_features_<hash>.npz`. The hash covers every setting that affects the features. Re-running with the same settings skips straight to step 4, which makes it cheap to try different `--folds` or `--C`.
4. **Readout.** For each feature set: standardise, logistic regression, 5-fold stratified CV, all on the same folds.
5. **Report.** It prints a table, then saves:

| File | Content |
|---|---|
| `results/04_results<tag>.csv` | one row per feature set: τ, a, test mean ± std, train acc |
| `results/04_results<tag>_tau_sweep.png` | **the main figure**: accuracy vs τ, with counts and log_counts as reference lines |
| `results/04_results<tag>_config.json` | the exact settings used, for reproducibility |

## Reading the output
- **Train ≫ test accuracy** means overfitting. The default `--C auto` now picks the regularisation inside each training fold (nested CV, see `docs/library/readout.md`), which fixed a train-100%/test-much-lower overfit. `--C 1` restores the old behaviour.
- **`*_mix` rows** (mixed memory: all τ together) are the fairest numbers in the table, because no τ is picked using the test folds.
- **Compare against the right line.** The claim "the device helps" needs `memristor > leaky` (saturation matters) **and** `memristor ≥ time_surface` (it beats the standard event feature), by more than the error bars.
- **Where the peak τ is** tells you the memory length the task needs. Convert it to physical time with script 03's output.

## Settings (all flags)
| Flag | Default | Meaning |
|---|---|---|
| `--data` | `data/CIFAR10-DVS` | dataset folder |
| `--max-per-class` | all | subsample N files per class |
| `--grid` | 16 | pooling grid (must divide 128) |
| `--no-polarity` | off | merge ON/OFF into one device per cell |
| `--taus` | 0.01,0.03,0.1,0.3,1.0 | τ values (fraction of sample) |
| `--a-values` | 0.01,0.05,0.2 | per-pulse increments for the memristor (chosen from `05_saturation.csv`: no single `a` keeps devices in range at every τ) |
| `--n-snapshots` | 1 | read **every** method K times per clip (512·K features). The biggest accuracy lever on synthetic data, but it lets counts see coarse timing too, so compare against the snapshotted baselines. About K× slower readout |
| `--no-mix` | off | skip the mixed-memory sets (`time_surface_mix`, `leaky_mix`, `memristor_mix_a*`) |
| `--beta` / `--w-init` | 1.0 / 0.0 | relaxation shape / initial state |
| `--sigma-c2c / -d2d / -read` | 0 | device non-idealities (see `device.md`) |
| `--folds` | 5 | CV folds (1 = single 80/20 split) |
| `--C` | auto | readout regularisation: `auto` (nested CV, no leakage) or a number (smaller = stronger) |
| `--workers` | cores − 1 | parallel processes (1 = no multiprocessing, easier debugging) |
| `--tag` | none | suffix for output file names |

## Performance notes
The slow part is reading `.aedat` files, not the devices. Feature cost scales with (number of feature sets) × (events), and numba compiles once per worker on the first file. Cache files for the full dataset are roughly 20 MB per feature set before compression.
