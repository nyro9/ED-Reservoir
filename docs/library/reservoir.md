# reservoir.py: the device array

## What this file is
The **reservoir** box: 512 copies of the device from `device.py`, one per encoder channel, each driven only by the pulses addressed to it.

```
encoder output (dev_id, t)  →  [512 × Ag:SiOx]  →  read all states  →  feature vector
```

## How it runs (the event loop)
The events of one sample are processed in time order. For each event at time `tᵢ` on device `d`:

1. **Decay** `w[d]` from its last pulse time to `tᵢ` (`relax`).
2. **Pulse** it (`pulse`), optionally with cycle-to-cycle noise on `a`.
3. Remember `t_last[d] = tᵢ`.

Devices that receive no event are not touched in that step. Their decay is applied lazily the next time they are needed, which is exact because decay depends only on elapsed time. That lazy trick is why the cost is **O(number of events)** and not O(events × devices).

At the end, every device is decayed to the read time `t_end` and its state is recorded. Those 512 numbers are the features.

The loop is compiled with numba (`@njit`), so a sample with ~10⁵ events takes on the order of a millisecond.

## Reading the reservoir: snapshots
- `n_snapshots = 1` (default): read once at the end, giving **512 features**.
- `n_snapshots = K`: read at t = 1/K, 2/K, …, 1, giving **512·K features**.

**Why snapshots?** A single end-of-sample read only sees what the devices remember at the end. Reading several times gives the readout a coarse time course. This is the standard "virtual node" idea in physical RC. It costs nothing physically, since reads at 0.1 V are non-destructive, but more features means more risk of overfitting. Use it as a sweep, not a default.

## Non-idealities
| Knob (in `AgSiOxParams`) | Where it acts | Note |
|---|---|---|
| `sigma_c2c` | every pulse: `a_eff = a·(1 + σ·N(0,1))` | filament growth is stochastic |
| `sigma_d2d` | per device: `τᵢ = τ·exp(σ·N(0,1))`, **drawn once** | one fabricated chip, so the same spread for every sample |
| `sigma_read` | added to the final features | sensing / ADC noise |

**Why d2d is frozen:** device-to-device variation is a property of the chip, not of the input. Redrawing it per sample would model a different chip for every image, which is physically wrong and would act like data augmentation.

## Important modelling assumption: no coupling between devices
Each device evolves alone. So this is strictly a **bank of nonlinear temporal filters**, and the "mixing" a classical reservoir does happens only in the linear readout. Many memristor reservoir-computing papers use the same structure (Du et al. 2017, Midya et al. 2019). Interaction between nodes could be added later, for example by virtual-node time multiplexing or by a fixed random input-mixing matrix before the devices.

## API
```python
res = AgSiOxReservoir(n_devices=512, params=AgSiOxParams(tau=0.1, a=0.05))
features = res.transform(sample.dev, sample.t, sample.t_end, sample_index=i)   # float32, length 512
```
