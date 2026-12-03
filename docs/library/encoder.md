# encoder.py: raw events to device pulses

## What this file is
The **encoder** box in the pipeline:

```
CIFAR10-DVS events  →  [ENCODER]  →  Ag:SiOx reservoir  →  linear readout
```

It is **fixed: no parameters are learned.** That matters for the argument. If the encoder were trained, someone could say the encoder did the work and not the reservoir. Here it is just bookkeeping: *which device does each event go to, and when.*

## The three steps

### 1. Spatial pooling (128×128 → 16×16)
Each 8×8 block of pixels shares one device:

```
cell_x = x // 8        cell_y = y // 8        cell = cell_y * 16 + cell_x    (0..255)
```

**Why pool at all?** One device per pixel would be 128·128·2 = 32,768 devices. That is unrealistic to argue for as hardware, and it gives the linear readout 32k features from only ~10k samples, which invites overfitting. Pooling to 16×16 keeps 512 devices, a small and plausible crossbar.

**Trade-off:** 64 pixels now drive one device, so the device sees many more pulses and saturates sooner. That is why the default `a` is small (0.05).

### 2. Polarity split (ON / OFF)
`device = cell + polarity * 256`, giving 512 devices in total.

**Why separate them?** ON (brighter) and OFF (darker) events carry different information, for example the leading and trailing edge of a moving object. A unipolar device (one that only responds to positive voltage) cannot tell them apart on one terminal, so each polarity gets its own device and both are driven with identical positive pulses.

### 3. Event → pulse
Every event becomes **one identical pulse** at its timestamp. There is no amplitude coding and no binning. The device's own dynamics do the temporal processing.

## Time normalisation (important)
With `normalize_time=True`, each sample's timestamps are mapped onto [0, 1]:

```
t_norm = (t − t_first) / (t_last − t_first)
```

**Why:**
- It makes `tau` mean *"fraction of the sample"* (τ = 0.1 means memory of about 10% of the sample), which is easy to sweep and to interpret.
- It removes duration as a nuisance variable, so a sample that happens to be longer does not change the device behaviour.
- It makes explicit the time rescaling needed to match the device to the dataset. `duration_us` is kept, so we can always convert back to physical time (see `device.md`, "Connecting to physical units").

**Side effect to be aware of:** after normalisation, the absolute speed of the stimulus is gone. For CIFAR10-DVS that is fine, because the motion is the same imposed camera movement for every image. If a dataset had class-dependent speed, we would turn this off.

## Output: `EncodedSample`

| Field | Meaning |
|---|---|
| `dev` | device index of each pulse (int, time-sorted) |
| `t` | pulse time (normalised) |
| `t_end` | when the reservoir is read: 1.0 if normalised, otherwise the duration |
| `duration_us` | original duration, for unit conversion and reporting |
| `n_events` | number of events |

## Sanity checks built in
- It raises if the grid does not divide 128 exactly.
- It raises if any pixel coordinate is outside the sensor. That almost always means the AEDAT bit layout was decoded wrongly, so the error points you to the loader.
- It sorts events by time if they arrive out of order, because a device must see pulses in order.

## Knobs to try later
- `grid` (8, 16, 32) trades device count against spatial detail. This is one of the planned sweeps.
- `use_polarity=False` merges ON and OFF onto 256 devices (an ablation).
