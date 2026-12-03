# model_check.py: terminal proof that the maths is correct

A terminal-only check of the encoder and the Ag:SiOx reservoir, which demonstrates the model without the graphical interface. It imports the project's own `device.py`, `encoder.py` and `reservoir.py` unchanged. Every check prints the theory, what the code gave, and **PASS / FAIL**.

```bash
python scripts/model_check.py                         # checks 1-9, ~15 s, no dataset needed
python scripts/model_check.py --data /path/to/CIFAR10-DVS   # + check 10 on one real clip
python scripts/model_check.py --data /path/to/CIFAR10-DVS --clip 25   # pick another clip
python scripts/model_check.py --no-color              # plain text, e.g. to paste into a report
```

## The checks
| # | Check | What it proves |
|---|---|---|
| 1 | Decay law | `relax()` gives exactly w₀·e^(−Δt/τ): 36.8% left after one τ |
| 2 | Pulse law + saturation | n pulses give exactly 1 − (1 − a)ⁿ, never above 1, vs n·a for a linear counter |
| 3 | Fading memory | Two pulses closer together leave a higher state: timing is stored. Matches the closed form |
| 4 | Pattern separation | All 16 four-slot pulse patterns give different states, the Midya et al. 2019 Fig. 2 test. Patterns with the same number of pulses are told apart by their order |
| 5 | Encoder | Hand-made events land on device (y÷8)·16 + x÷8 + 256·polarity, get re-sorted into time order, and time is normalised to [0, 1] |
| 6 | Reservoir correctness | The fast compiled reservoir matches an independent slow re-implementation written in the script from the two equations, on 20,000 random events, with 1 and 4 reads. Error ~3×10⁻⁸, which is float32 rounding |
| 7 | One event | A single event changes only its own device, by exactly a·e^(−(t_read − t)/τ) |
| 8 | Limiting cases | a → 0 gives the linear leaky integrator; τ → ∞ gives a pure saturating counter; the last of 4 reads equals the single end read |
| 9 | Physical sanity | 300,000 strong pulses stay within [0, 1]; same input gives same output; device noise is reproducible per chip seed |
| 10 | Real clip (with `--data`) | Loader → encoder → reservoir on a real CIFAR10-DVS clip: event count, timings, an ASCII map of the 512 final levels (ON and OFF grids), level percentiles |

## Why these checks are convincing
- **Closed forms (1–3, 7):** the model has exact analytic answers in simple cases, and the code hits them to machine precision.
- **An independent re-implementation (6):** two separate pieces of code agree, so the fast numba version has no indexing or ordering bug.
- **Limits (8):** a correct model must collapse to known simpler systems at its extremes.
- **A known physical behaviour (4):** the same test the device paper uses to show temporal processing.

## What it does not show
It shows the model is **implemented correctly**, not that it **classifies well**. Accuracy comes from `04_run_experiment.py`. It also doesn't show the model matches a real device's measured I–V curve: the model is behavioural and its parameters aren't fitted.
