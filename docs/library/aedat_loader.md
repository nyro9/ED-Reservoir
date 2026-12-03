# aedat_loader.py: reading CIFAR10-DVS files

## What this file is
It turns raw CIFAR10-DVS recordings into four arrays per sample: `x, y` (pixel, 0–127), `t` (µs), `p` (0 = OFF, 1 = ON). It also finds every sample in a dataset location and labels it by class. **It reads straight out of `.zip` files**, so the ~10 GB dataset never has to be extracted.

## Two formats exist; ours is AEDAT 4.0
CIFAR10-DVS (Li et al., *Front. Neurosci.* 2017) was released as **AEDAT 2.0** (`.aedat`) and later converted to **AEDAT 4.0** (`.aedat4`). The figshare copy used in this project (one zip per class, 1,000 files each) is **AEDAT 4.0**. The format is detected automatically from the first bytes, so both work.

### AEDAT 4.0 (`.aedat4`), what's inside
```
#!AER-DAT4.0\r\n                         text magic line
int32 header size                       
IOHeader  ("IOHE" flatbuffer)           compression = LZ4_HIGH, data-table position, XML stream list
packet: int32 stream_id, int32 size, payload      ← repeated
   payload = LZ4-frame-compressed, size-prefixed flatbuffer
             "EVTS" → vector of 16-byte events {int64 t_µs, int16 x, int16 y, bool on, 3 pad}
data table (index of packets)           ← we stop before this
```
- The XML header declares two streams: **events** and **frames** ("FRME"). Only "EVTS" packets are decoded and everything else is skipped.
- Flatbuffers are parsed by hand with `struct`, about 30 lines and no extra library. Decompression uses the `lz4` package.

**Verified:** on 11 real airplane files, our raw decode is **identical** (every t, x, y, p) to the reference decoder `aedat` (neuromorphicsystems), checked 2026-11-09.

### Orientation fix
The `.aedat4` recordings are stored **rotated 90°**. We apply `x' = y, y' = 127 − x`. This was decided **visually** by comparing four candidate orientations on 10 airplanes. Only this one shows planes level with the tail fin up. A linear classifier doesn't care about orientation, so this only affects how figures look. `apply_cifar10dvs_remap=False` gives the raw sensor coordinates.

### AEDAT 2.0 (`.aedat`), original release
`#` header lines, then big-endian uint32 pairs `[address, timestamp]`, with
`x = (addr & 0xFE) >> 1`, `y = (addr & 0x7F00) >> 8`, `p = addr & 1`, then `x' = 127 − y, y' = 127 − x, p' = 1 − p`.
The masks and remap come from SpikingJelly's `datasets/cifar10_dvs.py`. This path is tested with synthetic files only, since we don't have real `.aedat` files.

## Where the data can live
`find_dataset(root)` accepts any mix of these:
```
root/airplane/*.aedat4        extracted class folders
root/airplane.zip             zips containing airplane/*.aedat4
root = .../airplane.zip       a single zip
```
- **Class label = the folder name inside the zip/folder.** The 10 CIFAR names are put in standard order.
- File references inside zips look like `/path/to/CIFAR10-DVS/airplane.zip::airplane/cifar10_airplane_0.aedat4`.
- macOS `._*` junk files (created on FAT/exFAT drives) are ignored.

## Functions
| Function | What it does |
|---|---|
| `load_aedat(ref)` | Reads one sample (path or zip reference) and returns `{"x","y","t","p"}`, time-sorted. |
| `find_dataset(root, max_per_class=None, seed=0)` | Finds and labels every sample, optionally subsampling N per class (seeded). |
| `parse_aedat4(raw)` / `parse_aedat2(raw)` | Decode bytes of each format. |
| `ref_name(ref)` | Short display name, e.g. `cifar10_airplane_0.aedat4`. |
| `write_aedat4(...)` / `write_aedat(...)` | Write test files in each format. Used only by `tests/`. |

## Real numbers (1,000 airplanes, from script 05)
| | median | range |
|---|---|---|
| duration | 1,296 ms | 1,151 – 1,408 ms |
| events per sample | 176,678 | 62,753 – 364,702 |
