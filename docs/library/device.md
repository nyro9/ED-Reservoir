# device.py: the Ag:SiOx memristor model

## What this file is
The **physics of one reservoir node**. Every one of the 512 devices in the reservoir runs these same two update rules. `reservoir.py` and `baselines.py` import them, so changing the device here changes it everywhere.

## Why a "behavioural" model
Midya et al. (2019) measured an Ag-doped SiOx diffusive memristor (Pt/Ti bottom electrode, ~16 nm SiOx:Ag, ~25 nm Pd top electrode). They describe its behaviour but do not give a governing equation:

- A voltage pulse grows a silver filament, so conductance goes up.
- Pulses close together give a thicker filament and higher conductance.
- With no pulses the filament dissolves by itself and the device returns to its resting state.
- The authors compare it to "a node with a recurrent connection with a weight less than 1".

When a paper gives behaviour but not equations, the standard move is to write the simplest model that reproduces that behaviour. That is a **behavioural (phenomenological) model**. It is best described as *a behavioural abstraction of an Ag:SiOx volatile memristor*, not a physical model.

## The model

State `w ∈ [0, 1]` is normalised conductance: `G = G_off + w·(G_on − G_off)`. Because G is linear in w, the readout can use w directly.

| Situation | Update | Physical meaning |
|---|---|---|
| No pulse for time `Δt` | `w ← w · exp(−(Δt/τ)^β)` | filament dissolving (volatility / fading memory) |
| One pulse arrives | `w ← w + a·(1 − w)` | filament growth, with a cap (saturation) |

### Why these two rules give a reservoir
A reservoir node needs two properties:
1. **Fading memory**, from the `exp(−Δt/τ)` term. Old events fade and recent ones dominate, so the final state depends on **when** events happened, not just how many.
2. **Nonlinearity**, from the `(1 − w)` term. Ten pulses in a burst do not give 10× the effect of one pulse, because the device saturates. The order and spacing of events therefore change the result in a way a plain counter cannot reproduce.

Note that `a·(1 − w)` is exactly a node whose recurrent weight is below 1 with a bounded input. That is the analogy Midya et al. use.

### Why this is exact (not a numerical approximation)
Pulses are identical and treated as instantaneous, so between two events the equation `dw/dt = −w/τ` has the closed-form solution `w·e^{−Δt/τ}`. No ODE solver is needed, so there are no time-step errors, and it is fast. Each event costs one `exp` and one multiply-add.

## Parameters (`AgSiOxParams`)

| Name | Default | Meaning | How to pick it |
|---|---|---|---|
| `tau` | 0.1 | relaxation time constant | Swept. Time is normalised to [0, 1] per sample, so 0.1 means "forgets in 10% of the sample". |
| `a` | 0.05 | per-pulse increment | Swept. Keep it small: 64 pixels feed each device, so a large `a` saturates every device to w ≈ 1 and erases information. |
| `beta` | 1.0 | stretched-exponential exponent | Jaafar et al. fit Ag-filament relaxation with `I(t)=I₀·exp[−(t/τ)^β]`. All reported results use β = 1. For β ≠ 1, chaining the decay interval by interval is an approximation (stated in the code). |
| `w_init` | 0.0 | state at t = 0 | Analogue of Midya's 0.8 V / 700 µs excitatory pre-pulse, which put the device in a partly conductive state before the data. |
| `sigma_c2c` | 0.0 | cycle-to-cycle noise on `a` | Non-ideality sweep. Midya report that filament rupture is "substantially random". |
| `sigma_d2d` | 0.0 | device-to-device spread of τ (lognormal) | Non-ideality sweep. It is frozen per chip: same for every sample. |
| `sigma_read` | 0.0 | read noise on the final state | Non-ideality sweep. |

### Connecting to physical units
The paper's device relaxes on a timescale of roughly 100 µs. This is **our inference** from their timings, not a stated value: the device is read "~5 µs after" a pattern and has partly relaxed by "~300 µs". Their pulses were 1.25 V, 50–100 µs wide. If a CIFAR10-DVS sample lasts `T` seconds and the best normalised `tau` is `τ_n`, a physical chip would need events replayed time-compressed so that `τ_n · T ≈ 100 µs`. This conversion is stated explicitly wherever results are discussed.

## Functions

| Function | Compiled? | Used by | What it does |
|---|---|---|---|
| `relax(w, dt, tau, beta)` | yes (numba) | reservoir, plots | decay over `dt` with no pulse |
| `pulse(w, a)` | yes (numba) | reservoir, plots | one pulse; saturating increment |
| `simulate_trace(...)` | no | `01_device_demo.py` | continuous w(t) curve for plotting |
| `state_after_pattern(bits, slot, ...)` | no | `01_device_demo.py` | reproduces Midya's 4-bit pattern experiment |

## Limitations
- **Not fitted to measured data.** τ and `a` are swept, not extracted. If we can digitise a relaxation curve from a paper figure, we can fit τ and β properly.
- **Instantaneous pulses.** Real pulses are 50–100 µs wide, but events in one 8×8 cell can arrive µs apart, so real pulses would overlap. The `(1 − w)` saturation is our stand-in for "driving the device hard".
- **Relaxes to 0, not to a non-zero resting conductance.** That only offsets G and does not affect a linear readout.
- **Deterministic by default.** The real device is noisy. The three `sigma_*` knobs exist so we can show how much noise the pipeline tolerates.
