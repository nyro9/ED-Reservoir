# device_terminal.py: the device model in the terminal

Shows `reservoir_rc/device.py` working without the app: four short experiments, printed as plain text.

```bash
python scripts/device_terminal.py
```

| Part | What it shows |
|---|---|
| 1. Pulses | each pulse closes a share `a` of the gap to 1, so the steps shrink: saturation |
| 2. Decay | after one τ with no pulses, 36.8 % of the level is left (e⁻¹), checked against the formula |
| 3. Timing | the same pulses at different spacings end at different levels |
| 4. Patterns | the 16 four-slot patterns of Midya et al. 2019 end at 16 different levels |
