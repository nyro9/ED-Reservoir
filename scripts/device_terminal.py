"""The device model working, in the terminal.

    python scripts/device_terminal.py
"""


import _paths  # noqa: F401

from reservoir_rc.device import AgSiOxParams, pulse, relax, state_after_pattern

TAU, A = 100.0, 0.3
P = AgSiOxParams(tau=TAU, a=A)


def bar(v, width=40):
    n = int(round(max(0.0, min(1.0, v)) * width))
    return "█" * n + "·" * (width - n)


print()
print("Ag:SiOx volatile memristor - device model")
print("  state w: 0 = off, 1 = fully on")
print("  pulse :  w <- w + a(1 - w)       filament grows, saturates at 1")
print("  decay :  w <- w * exp(-dt / tau)  filament dissolves, short-term memory")
print(f"  settings: a = {A}, tau = {TAU:g} us")

print("\n1) Pulses: level rises but never passes 1")
print("   pulse   level")
w = 0.0
for n in range(1, 11):
    w = pulse(w, A)
    print(f"   {n:>5}   {w:.3f}  {bar(w)}")

print("\n2) Decay: level fades when pulses stop")
print("   time after last pulse   level")
for dt in (0, 50, 100, 200, 300, 500):
    v = relax(w, dt, TAU, 1.0)
    print(f"   {dt:>8g} us            {v:.3f}  {bar(v)}")
print(f"   after one tau ({TAU:g} us): {relax(w, TAU, TAU, 1.0) / w * 100:.1f}% left (theory: 36.8%)")

print("\n3) Same pulses, different timing: closer pulses leave a higher level")
print("   gap between 2 pulses   level 100 us later")
for gap in (10, 50, 100, 200, 500):
    v = relax(pulse(relax(pulse(0.0, A), gap, TAU, 1.0), A), TAU, TAU, 1.0)
    print(f"   {gap:>8g} us            {v:.3f}  {bar(v / 0.2)}")

print("\n4) Pattern test (as in Midya et al. 2019): 1 = pulse, 0 = no pulse, 100 us per slot")
vals = {format(i, "04b"): state_after_pattern(format(i, "04b"), slot=TAU, params=P, read_delay=TAU)
        for i in range(16)}
top = max(vals.values())
for b in sorted(vals, key=vals.get):
    print(f"   {b}   {vals[b]:.4f}  {bar(vals[b] / top)}")
print(f"   16 patterns -> {len(set(round(v, 6) for v in vals.values()))} different levels")
print()
