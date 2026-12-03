# pipeline.py: connecting the boxes

## What this file is
The glue that turns one sample's raw events into **every** feature vector we want to compare, in one pass:

```
events ─► encode() ─► EncodedSample ─┬─► counts
                                     ├─► log_counts
                                     ├─► time_surface (τ₁, τ₂, …)
                                     ├─► leaky        (τ₁, τ₂, …)
                                     └─► memristor    (τ₁, τ₂, … × a₁, a₂, …)
```

## Why compute everything in one pass
Loading and decoding an `.aedat` file is the slow part. Running the devices is fast (numba). If each sweep setting re-read the dataset, a 5-τ sweep would read 10k files 17 times. Here each file is read and encoded **once**, and all feature sets are computed from the same `EncodedSample`. This also guarantees every method sees *exactly* the same pulses.

## Key pieces

### `FeatureSet`
A named recipe. `name` (e.g. `memristor_tau0.1_a0.05`) is what appears in results tables and plots. `kind` selects the method, and `tau` / `a` are its parameters. Memristor sets hold their own `AgSiOxReservoir`, so the device-to-device variation is drawn once per setting and reused for every sample.

### `build_feature_sets(n_channels, taus, a_values, device_kwargs, n_snapshots, seed, mix)`
Builds the comparison ladder from `baselines.md`:
- `counts`, `log_counts` (no τ)
- for each τ: `time_surface`, `leaky`, and a `memristor` for each `a`

`device_kwargs` passes the non-ideality knobs (`sigma_c2c`, `sigma_d2d`, `sigma_read`, `beta`, `w_init`) through to every memristor, for example `{"sigma_c2c": 0.2}`.

### Two accuracy options (applied to every method, so the comparison stays fair)
| Option | What it does | Physical meaning |
|---|---|---|
| `n_snapshots=K` | Each feature is read at K moments (1/K, 2/K … 1 of the clip) and the reads are concatenated: K × 512 numbers | The chip is read periodically. Reads are non-destructive. The baselines are read at the same moments, using only the events up to then |
| `mix=True` | Adds `time_surface_mix`, `leaky_mix`, `memristor_mix_a{a}`: all τ values side by side | One chip with devices of several relaxation times (e.g. several Ag doses). **No τ has to be picked**, so the "best τ chosen on the test folds" bias disappears |

Mixes reuse the per-τ vectors already computed, so they cost no extra simulation.

### `compute_features(events, feature_sets, enc_cfg, sample_index)`
One sample in, `{name: vector}` out. `sample_index` seeds the per-sample noise, so noisy runs are reproducible.

## How to add a new method
1. Write the feature function, e.g. in `baselines.py`.
2. Add a branch for its `kind` in `features_for`.
3. Append a `FeatureSet` to the list (or extend `build_feature_sets`).

Everything downstream (readout, tables, plots) picks it up automatically by name.
