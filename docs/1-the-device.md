# 1. The device

A diffusive memristor is a resistor whose resistance falls sharply when silver atoms form a bridge between its two electrodes, and rises again by itself when the bridge breaks up. This page describes the device and explains why it suits reservoir computing.

---

## 1.1 Structure

The device is a thin insulating film containing a small amount of silver, placed between two metal electrodes.

| Layer | Midya et al. (2019) | Wang et al. (2017) |
|---|---|---|
| top electrode | Pd, about 25 nm | Au |
| switching layer | SiOx doped with Ag, about 16 nm | SiOxNy containing Ag nanoclusters |
| bottom electrode | Pt/Ti | Au |

In this project the device is referred to as **Ag:SiOx**.

## 1.2 How it works

1. **Formation.** When a voltage pulse is applied, the electric field moves silver through the oxide, and the silver forms a thin metallic filament connecting the electrodes. The resistance drops by about five orders of magnitude.
2. **Growth and saturation.** Further pulses make the filament thicker. Each pulse adds less than the previous one, because there is less of the filament left to form. The conductance therefore rises and then levels off.
3. **Spontaneous relaxation.** When no voltage is applied, the filament is not stable. A thin wire has a large surface area for its volume, and the silver atoms reduce this surface energy by gathering into rounded clusters. Wang et al. observed this directly with in situ transmission electron microscopy: the silver disperses under bias and regroups spontaneously at zero bias, a process they attribute to interfacial-energy minimisation. Once the filament breaks, the device returns to its high-resistance state.

Because the device does not retain its state, it is called **volatile**. Most memristors are designed to keep their state for years; this one loses it within about 100 µs.

## 1.3 Why this device was chosen

| Property | Value | Relevance |
|---|---|---|
| Volatility | relaxes in about 100 µs | provides fading memory without extra circuitry |
| Threshold switching | switches above about 0.75 V | below the threshold the device can be read without changing it (Midya et al. read at 0.1 V) |
| Steep switching | about 10 mV per decade of current | a small change in voltage gives a large change in growth rate |
| Large on/off ratio | about 10⁵ | the state is easy to read |
| Saturation | conductance is bounded | a burst of events cannot drive the state without limit |
| Prior use | reservoir computing by Midya et al. (2019) | measured behaviour is available to build on |

Wang et al. also compare the device to calcium dynamics in a biological synapse: activity raises the internal state, which then decays. This kind of short-term memory is what a reservoir requires.

## 1.4 The relaxation time τ

The rate of forgetting is described by a single time constant, τ. After one τ without pulses, a fraction $e^{-1} \approx 0.368$ (36.8 %) of the state remains; after two, about 13.5 %; after five, less than 1 %.

Midya et al. do not report τ directly. We estimate **τ ≈ 100 µs** from their measurements: the device state survives the 100 µs gaps between pulses, and has largely relaxed by their delayed read about 300 µs later. This value is an estimate and is treated as such throughout the project.

## 1.5 Scope of the model

The model does not simulate atoms, ion transport, temperature or filament geometry. It describes how the conductance changes in response to pulses and time, in agreement with the published measurements. This is a *behavioural* (phenomenological) model. It is derived in the next section.

Next: [2. The model](2-the-model.md)

---

**Sources**
- Z. Wang et al., "Memristors with diffusive dynamics as synaptic emulators for neuromorphic computing," *Nature Materials* 16, 101–108 (2017). Mechanism, in situ TEM observations, on/off ratio, switching slope, threshold pulse.
- R. Midya et al., "Reservoir computing using diffusive memristors," *Advanced Intelligent Systems* 1, 1900084 (2019). Device structure, 1.25 V / 100 µs write pulses, 0.1 V reads, the 4-bit pattern experiment, and the timings used to estimate τ.
