# iv_curve.py: the simulated I–V curve

Draws the current–voltage loop of the Ag:SiOx model, with every parameter taken from a value stated in the papers. It extends the pulse model in `device.py` to a continuous voltage.

```bash
python scripts/iv_curve.py        # prints the parameter table, saves results/iv_curve.png
```

## Model
- State: `dw/dt = r(V)(1 − w) − w/τ`, with `r(V) = (1/τ)·exp((|V| − V_th)/V0)`. Growth equals decay exactly at `V_th`, which is how the threshold is defined.
- Current: `I = G(w)·V`, `G = G_off + w(G_on − G_off)`, clipped at the compliance limit.
- Each time step applies the decay exactly (`relax()` from `device.py`), then the growth.

## Where each number comes from
| Parameter | Value | Source |
|---|---|---|
| sweep amplitude | 1.25 V | Midya et al. 2019 (write pulse) |
| read voltage | 0.10 V | Midya et al. 2019 |
| threshold `V_th` | 0.75 V | Wang et al. 2017 |
| turn-on slope | 10 mV / decade | Wang et al. 2017 |
| on/off ratio | 10⁵ | Wang et al. 2017 |
| τ, pulse width | 100 µs, 100 µs | Midya et al. 2019 |

Midya et al. give no I–V numbers of their own, so the voltage values come from Wang et al.'s devices of the same family. Current is shown as a fraction of the compliance, not in amps.

## Output
Three panels: the pinched loop (linear), the same on a log scale (five decades), and the loop at three sweep speeds. The script also reads the device right after a pulse and after waiting: the quick read gives about 19× more current.
