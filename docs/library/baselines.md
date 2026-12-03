# baselines.py: what the memristor has to beat

## What this file is
The **control experiments**. Each baseline uses the **same encoder** (same 512 channels) and the **same linear readout** as the memristor. Only the box in the middle changes, so any accuracy difference is caused by that box.

## The ladder
Each rung adds exactly **one** ingredient compared with the rung above:

| Rung | Feature per device | Uses timing? | Nonlinear? | Question it answers |
|---|---|---|---|---|
| `counts` | number of events | no | no | How far does a plain event-count image get? |
| `log_counts` | `log(1 + count)` | no | **yes** | Is a compressive nonlinearity alone enough? |
| `time_surface` | `exp(−(t_end − t_last)/τ)` | last event only | yes | Does recency of activity help? |
| `leaky` | `Σᵢ exp(−(t_end − tᵢ)/τ)` | **all events** | no | Does fading memory help? |
| `memristor` | Ag:SiOx state (`reservoir.py`) | all events | **saturating** | Does the device's nonlinearity add anything beyond fading memory? |

### How to read the results
- **memristor > leaky:** saturation (the `(1 − w)` term) adds value. This is the claim we would like to make.
- **memristor ≈ leaky:** the device behaves like an ideal leaky integrator on this task. That is still a valid result: the hardware gives you that integrator for free.
- **memristor ≈ log_counts:** the device is effectively a compressive counter and timing doesn't matter on this dataset. This is plausible for CIFAR10-DVS, whose motion is imposed by moving static images in front of the camera.
- **everything ≈ counts:** the dataset has no temporal structure that a linear readout can use.

## Why these specific baselines
- **log_counts is the important trap.** The memristor's saturation is a compressive nonlinearity, roughly like a log of the event rate. If we only compared against raw counts, a memristor win could just mean "compression helps", not "device dynamics help". log_counts closes that loophole.
- **leaky is the memristor without saturation.** Mathematically it is the `a → 0` limit of the device model, scaled by 1/a. It is the most direct ablation.
- **time_surface** is the standard event-vision feature (HOTS, Lagorce et al., IEEE TPAMI 2017). It provides a comparison with an established method from the field.

## Fairness rules (enforced by the scripts)
- The same τ values are swept for `time_surface`, `leaky` and `memristor`.
- The same train/test folds and the same readout hyperparameters are used for every feature set.
- Features are standardised inside the readout, so scale differences between methods don't matter.

## Functions
| Function | Compiled | Returns |
|---|---|---|
| `counts(dev, n_dev)` | numpy | float32[n_dev] |
| `log_counts(dev, n_dev)` | numpy | float32[n_dev] |
| `time_surface(dev, t, n_dev, tau, t_end)` | numba | float32[n_dev] |
| `leaky_integrator(dev, t, n_dev, tau, t_end)` | numba | float32[n_dev] |
