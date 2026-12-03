# synthetic.py: fake data with a known answer

## What this file is
A generator of fake event-camera samples where **we know exactly what each method should be able to see**. It lets us test the whole pipeline before the real dataset arrives. If the code has a bug (wrong time order, wrong device mapping, broken decay), the results here will not match the expected pattern.

## The four classes
The sensor is split into region **A** (left half) and region **B** (right half). Every class draws the **same number of events per region** (Poisson, mean 4000), plus 500 random background "noise" events. Only the timing differs:

| Class | Region A fires | Region B fires | What distinguishes it |
|---|---|---|---|
| 0 `A_then_B` | first half | second half | order |
| 1 `B_then_A` | second half | first half | order (reversed) |
| 2 `steady` | uniformly | uniformly | spread-out timing |
| 3 `bursty` | 4 short bursts | 4 short bursts | clumped timing |

## What each method *should* do (the predictions)
| Method | Expected | Reason |
|---|---|---|
| `counts`, `log_counts` | ~25% (chance) | Counts are identical in distribution across all classes. |
| `leaky`, `time_surface` | good on 0 vs 1, weak on 2 vs 3 (wrong for time_surface, see below) | They see *which region was active recently*. Steady vs bursty with random burst times has the same average leaky value. |
| `memristor` | good on 0 vs 1, **better** on 2 vs 3 | Inside a burst the device saturates, so many events add little. Bursty samples therefore end with lower states than steady ones, which a linear readout can use. |

If counts score well above chance, something is leaking class information and there is a bug. If `memristor` does not beat `leaky` on 2 vs 3, the saturation is not doing what we think.

## Results (200 clips per class, 5-fold cross-validation)
| | counts | log_counts | leaky (τ=0.3) | memristor a=0.05 (τ=0.3) | memristor a=0.3 (τ=0.3) | time_surface (τ=0.3) |
|---|---|---|---|---|---|---|
| overall | 0.25 | 0.25 | 0.73 | 0.74 | **0.80** | **0.85** |
| steady vs bursty (classes 2, 3) | chance | chance | 0.46 / 0.45 | 0.46 / 0.50 | 0.53 / 0.65 | 0.65 / 0.77 |

- **Confirmed:** counts sit at chance, every temporal method gets order (classes 0/1) at ~100%, and memristor with small `a` equals leaky (the `a → 0` limit). Memristor with `a = 0.3` beats leaky on steady vs bursty, so **the saturation does real work** when `a` is large enough.
- **The prediction for `time_surface` was wrong.** It was expected to perform poorly on steady vs bursty, but it is the best method on those classes. In a bursty sample a device is silent between bursts, so the time since its last event is longer than in a steady sample, and the time surface measures exactly this. `time_surface` is therefore a strong baseline for the real data.

## Limitations
- This is a **unit test of the code**, not evidence for CIFAR10-DVS. We designed the classes so timing matters and counts don't. Real CIFAR10-DVS may be the opposite.
- The regions are large and fixed. Real objects are smaller, vary in position and overlap.
- The "bursty" advantage depends on `a` and τ: with small `a` the device barely saturates and behaves like the leaky integrator. The script reports what actually happens; it is not guaranteed.

## Functions
| Function | Returns |
|---|---|
| `make_sample(label, rng, ...)` | one `{x, y, t, p}` dict (t in µs over 1 s) |
| `make_dataset(n_per_class=200, seed=0)` | `(samples, labels, class_names)` |
