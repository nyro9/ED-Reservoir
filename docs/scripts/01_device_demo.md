# 01_device_demo.py: what one device does

## Run
```bash
python scripts/01_device_demo.py
```
It needs no dataset and runs in a few seconds. It writes `results/01_device_behaviour.png` and prints the 16 pattern states.

## What it shows (four panels)

| Panel | Experiment | What it demonstrates |
|---|---|---|
| **(a)** | One pulse, then nothing | **Fading memory.** The state jumps by `a` and decays exponentially. After one τ it is `a·e⁻¹`, which the dotted line marks. This is the filament dissolving. |
| **(b)** | 40 pulses, 10 µs apart, compared with a linear leaky integrator | **Saturation.** The device levels off below 1 (blue) while the linear integrator keeps climbing (orange). That gap is the nonlinearity a linear readout can exploit. |
| **(c)** | 5 pulses ending at the *same* time, spaced 5 / 30 / 80 µs | **Timing → state.** Same count and same last pulse, but different spacing gives a different read-out (≈0.47 / 0.36 / 0.27). A plain counter would give the same value for all three. |
| **(d)** | All 16 four-bit pulse patterns, one 100 µs slot per bit | **Patterns → distinct states**, the same experiment as Midya et al. 2019, Fig. 2. Recent bits (on the right) dominate, because older pulses have faded. |

## Parameters and how they were chosen
- Units are **physical (µs)** so the figure connects to the paper.
- `τ = 100 µs` is **our order-of-magnitude reading** of Midya's timings (read ~5 µs vs ~300 µs after the pattern). It is not a fitted value.
- `a = 0.3` is chosen for visibility. With `a = 0.05` (the dataset default) every effect is the same but smaller.
- The **title says "illustrative"** for this reason. Keep that word on any slide that uses this figure.

## The printed numbers
The script prints the 16 states sorted, and the **smallest gap** between any two. That gap is a useful device-requirements number: if read noise (or cycle-to-cycle variation) is larger than the gap, two patterns become indistinguishable. With these parameters it is about 0.002, because the oldest bit has almost completely faded by read time. That is fading memory working as intended, but it means a 4-slot history is at the edge of this τ.

## Things to try
- Change `TAU_US` to 300: older bits survive, the gaps widen, and the 16 bars spread out.
- Change `A` to 0.05: saturation in (b) appears much later.
