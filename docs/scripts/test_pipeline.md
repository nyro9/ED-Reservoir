# tests/test_pipeline.py: automatic correctness checks

## Run
```bash
python tests/test_pipeline.py          # no extra packages needed
# or, if you have pytest:
python -m pytest tests -q
```
Run it after installing, and again after changing anything in `reservoir_rc/`.

## What each test proves

| Test | Proves |
|---|---|
| `test_single_pulse_decays_by_e_after_one_tau` | The decay law is exactly `w·e^{−Δt/τ}`. |
| `test_state_stays_in_unit_interval` | 1,000 strong pulses never push w above 1, so saturation works. |
| `test_memristor_small_a_equals_leaky_integrator` | With `a → 0` the device (÷a) equals the leaky baseline. This ties the device and the baseline together mathematically, so "memristor vs leaky" really isolates the saturation. |
| `test_encoder_mapping` | Pixel (0,0) OFF goes to device 0, pixel (127,127) ON goes to device 511, pixel x=8 goes to cell 1, and time is normalised to [0, 1]. |
| `test_aedat_roundtrip` | Writing events in the CIFAR10-DVS byte layout and reading them back gives identical x, y, p, and the folder name becomes the class label. |
| `test_aedat4_roundtrip_raw_and_remap` | An AEDAT 4.0 file written in several packets decodes back to identical events, and the 90° orientation fix is exactly `x' = y, y' = 127 − x`. |
| `test_reads_samples_straight_from_zip` | Samples inside `airplane.zip` are found, labelled `airplane`, and loaded without extraction. |
| `test_counts_baseline_matches_bincount` | The counts baseline counts correctly. |

The AEDAT4 reader was also checked against the reference `aedat` decoder on 11 **real** airplane files (identical output). That check isn't in the test file, because it needs the real data and an extra package.

## What the tests can't prove
That the AEDAT 2.0 bit layout matches real `.aedat` files. We only have `.aedat4` files, so the 2.0 path is tested against synthetic files only.
