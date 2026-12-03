# 03_inspect_data.py: check the real data before trusting any result

## Run
```bash
python scripts/03_inspect_data.py --data data/CIFAR10-DVS --n 3     # 3 files per class
```
`--data` can also point at a folder of class zips, e.g. `python scripts/03_inspect_data.py --data /path/to/CIFAR10-DVS --n 50`, which reads the zips without extracting them.

Run this **first**, as soon as the `.aedat` files are on your machine. Even 3 files per class is enough. You don't need the full dataset for this step.

## What it checks and why

| Check | Why it matters |
|---|---|
| **Files decode** and coordinates stay within 0–127 | If the bit layout were wrong, coordinates would be garbage. The encoder would also raise an error. |
| **`results/03_samples.png`**: accumulated events per class | The objects (plane, car, horse…) must look **upright and not mirrored**. If they don't, fix the remap line in `aedat_loader.py`. |
| **Duration per sample** | Converts the normalised τ back into physical time (printed at the end). |
| **Events per device** | Decides a sensible range for `a` (next section). |
| **Active devices, ON fraction** | Shows whether some devices never fire (wasted features) and whether ON and OFF are balanced. |

## The "guide for picking a"
A device driven by `k` pulses within one τ settles near `w* ≈ x/(1+x)` with `x = a·k`. That is a rough rule, not exact. The script prints `w*` for a few combinations of τ and `a`, using the measured events per device:
- `w*` close to 0: the device barely saturates and behaves like the `leaky` baseline.
- `w*` close to 1: every device is pinned at the top, so the features carry little information.
- **Aim for roughly 0.2–0.8.** Pick the `--a-values` for script 04 from this table.

## Physical-time line
It prints what τ = 0.1 means in milliseconds for the real samples, and how much faster the event stream would need to be replayed to match an Ag:SiOx device relaxing in ~100 µs. The ~100 µs figure is our reading of Midya et al., not a measured value. This number links the simulation to the time scale of a real device.

## Outputs
- `results/03_samples.png`: one accumulated-event image per class
- `results/03_stats.csv`: per-file stats (events, duration, coordinate ranges, events/device)
