# 2. The model

This section derives the device model. It starts from one state variable and one differential equation, obtains the two update rules used in the code, and then works out their main consequences. The rules are implemented in [`reservoir_rc/device.py`](../reservoir_rc/device.py) and the voltage-driven version in [`scripts/iv_curve.py`](../scripts/iv_curve.py).

---

## 2.1 State variable

Each device is described by a single **state** $w$, the degree to which the silver filament is formed:

- $w = 0$: no filament; the device barely conducts
- $w = 1$: the filament is complete; the device conducts as much as it can

The conductance is taken to vary linearly between these two limits:

$$G(w) = G_{\text{off}} + w\,(G_{\text{on}} - G_{\text{off}}), \qquad \frac{G_{\text{on}}}{G_{\text{off}}} \approx 10^5$$

Since $G$ is linear in $w$, the current measured at a small fixed read voltage gives $w$ directly. The rest of the project therefore works with $w$.

## 2.2 Governing equation

Two processes change $w$:

$$\frac{dw}{dt} \;=\; \underbrace{r(V)\,(1 - w)}_{\text{growth}} \;-\; \underbrace{\frac{w}{\tau}}_{\text{dissolving}}$$

- **Growth** is proportional to the part of the filament that is still missing, $1 - w$. A nearly complete filament can grow very little further, which produces **saturation**. The rate $r(V)$ depends on the applied voltage (Section 2.7).
- **Dissolution** is proportional to the part that exists, $w$, with time constant $\tau$. This produces **fading memory**.

Both terms are first-order kinetics. This is the simplest assumption consistent with the measured behaviour: the device grows when driven, saturates, and relaxes on its own.

## 2.3 Rule 1: relaxation between events

With no applied voltage, the growth rate is negligible ($r \approx 0$) and only dissolution remains:

$$\frac{dw}{dt} = -\frac{w}{\tau} \quad\Longrightarrow\quad w(t + \Delta t) = w(t)\,e^{-\Delta t/\tau}$$

This solution is exact, so no numerical time-stepping is needed. After $\Delta t = \tau$ the state is multiplied by $e^{-1} \approx 0.368$. In the code this is the function `relax()`.

Filament relaxation is sometimes described better by a stretched exponential, $w \exp[-(\Delta t/\tau)^\beta]$. The code supports this through the parameter $\beta$, but all results reported here use $\beta = 1$.

## 2.4 Rule 2: a single pulse

A pulse of voltage $V$ and width $\Delta p$ is short compared with $\tau$, so dissolution during the pulse can be neglected. Then

$$\frac{dw}{dt} \approx r(V)\,(1 - w) \quad\Longrightarrow\quad 1 - w_{\text{after}} = (1 - w_{\text{before}})\,e^{-r(V)\,\Delta p}$$

Rearranging gives the pulse rule:

$$\boxed{\;w_{\text{after}} = w_{\text{before}} + a\,(1 - w_{\text{before}}), \qquad a = 1 - e^{-r(V)\,\Delta p}\;}$$

Each pulse closes a fixed fraction $a$ of the remaining gap to 1. In the code this is the function `pulse()`. The **pulse strength** $a$ is therefore not an arbitrary parameter: it is determined by the voltage and width of the pulse.

## 2.5 Event-driven simulation

Combining the two rules gives the model used by the reservoir. For each event:

1. relax the device over the time since its previous event;
2. apply one pulse.

To read the device, it is relaxed up to the reading time. Because both rules are exact, there is **no time-step error**, and each event costs one exponential and one multiply-add.

## 2.6 Consequences of the rules

The following closed-form results explain why the device is useful as a memory. The automated checks compare the code with each of them.

**Contribution of each event.** Starting from $w = 0$, with events at times $t_1 < t_2 < \dots < t_n$ and a reading at time $T$:

$$w(T) \;=\; a \sum_{i=1}^{n} (1 - a)^{\,m_i}\; e^{-(T - t_i)/\tau}$$

where $m_i$ is the number of events after event $i$. Each event contributes $a$, reduced by its age through $e^{-(T - t_i)/\tau}$ and by a factor $(1 - a)$ for every later event. This second factor is the effect of saturation, and it is the reason the order of events matters.

**Two events.** For events at $t_1 < t_2$:

$$w(T) = a\,e^{-(T-t_2)/\tau} + a(1-a)\,e^{-(T-t_1)/\tau}$$

The later event contributes fully and the earlier one contributes less. A counter, which records only the number of events, cannot distinguish the two orderings.

**A rapid burst of $n$ pulses** (no time for relaxation):

$$w = 1 - (1 - a)^n \qquad \text{versus} \qquad n\,a \text{ for a counter}$$

For example, with $a = 0.3$, five pulses give 0.83 rather than 1.5.

**A regular pulse train** with spacing $\Delta$: the state just after each pulse approaches

$$w^{*} = \frac{a}{1 - (1 - a)\,e^{-\Delta/\tau}} \quad < 1 \qquad\text{while a fading counter settles to}\qquad \frac{1}{1 - e^{-\Delta/\tau}}$$

The fading counter grows without limit as the spacing decreases, whereas the device state stays below 1. A very active pixel region therefore cannot dominate the others.

**Limiting cases.** Two simpler systems appear as special cases of the model:

| Limit | The device becomes | Formula |
|---|---|---|
| small pulses, $a \to 0$ | a fading counter (leaky integrator) | $w \approx a \sum_i e^{-(T - t_i)/\tau}$ |
| no relaxation, $\tau \to \infty$ | a saturating counter | $w = 1 - (1 - a)^n$ |

The memristor combines both behaviours: it decays and it saturates. The experiments test whether this combination is useful.

**Sixteen pulse patterns.** Midya et al. tested their device with every 4-slot pattern of pulses (`1`) and gaps (`0`), from `0000` to `1111`, reading the state afterwards. By the contribution formula, each pattern gives a different sum, so all 16 end at different values of $w$, including pairs with the same number of pulses such as `1100` and `0011`. The model reproduces this without any fitting (panel d below, produced by [`scripts/01_device_demo.py`](../scripts/01_device_demo.py)).

![What one device does](../results/01_device_behaviour.png)

*Figure 2.1. (a) A single pulse followed by relaxation. (b) A pulse train: the device (blue) levels off while a linear leaky integrator (orange) keeps rising. (c) Five pulses at three spacings give three different final states. (d) The 16 four-bit patterns.*

## 2.7 Voltage dependence and the I–V curve

To compute a current–voltage curve, the growth rate $r(V)$ must be specified. Both papers report **threshold switching** with a very steep turn-on, so an exponential form is used:

$$r(V) = \frac{1}{\tau}\,e^{(|V| - V_{\text{th}})/V_0}, \qquad V_0 = \frac{10\ \text{mV}}{\ln 10} \approx 4.3\ \text{mV}$$

- At $V = V_{\text{th}}$ the growth and dissolution rates are equal, and the steady state is $w = 1/2$. This defines the threshold in the model.
- Each 10 mV above the threshold increases the growth rate by a factor of 10, matching the slope of about 10 mV per decade reported by Wang et al.
- The current is $I = G(w)\,V$, limited by the compliance current.

The full equation is integrated through triangular voltage sweeps with a 20 ns time step, applying the dissolution and growth terms exactly in turn within each step.

| Parameter | Value | Source |
|---|---|---|
| sweep amplitude | 1.25 V | Midya 2019, write pulse |
| read voltage | 0.10 V | Midya 2019 |
| threshold `V_th` | 0.75 V | Wang 2017 |
| switch-on steepness | 10 mV / decade | Wang 2017 |
| on/off ratio | 10⁵ | Wang 2017 |
| `τ`, pulse width | 100 µs, 100 µs | Midya 2019 (τ inferred) |

![Simulated I–V curve](../results/iv_curve.png)

*Figure 2.2. Left: the pinched hysteresis loop. The current stays small until about 0.75 V, then rises sharply, and remains high for part of the return sweep because the filament takes time to dissolve. Centre: the same curve on a logarithmic scale, spanning five decades. Right: the loop changes with sweep rate, because the filament partly dissolves during slower sweeps.*

### Physical meaning of the pulse strength

Substituting this $r(V)$ into $a = 1 - e^{-r(V)\Delta p}$ with 100 µs pulses gives, within the model:

| pulse strength `a` | 100 µs pulse at |
|---|---|
| 0.01 | ≈ 730 mV |
| 0.05 | ≈ 737 mV |
| 0.2 | ≈ 744 mV |
| 0.3 | ≈ 746 mV |
| ≈ 1 | 1.25 V (Midya's write pulse) |

The small values of $a$ used in the experiments therefore correspond to **driving the device slightly below its threshold**, where each event adds a little to the filament rather than completing it. A full 1.25 V write pulse would form the whole filament in a single event. This is a prediction of the model, not a measurement, but it indicates that the operating voltage is an important design choice.

## 2.8 Device non-idealities

Real devices are not perfectly repeatable, so the model includes three optional sources of variation (all switched off by default):

| Source | Model |
|---|---|
| pulse-to-pulse randomness | each pulse uses `a·(1 + σ_c2c·ξ)`, a new random `ξ` every time |
| device-to-device spread | each device gets its own `τⱼ = τ·e^{σ_d2d·ζⱼ}`, fixed for the whole chip |
| read noise | every reading gets `+ σ_read·ξ` |

Here $\xi$ and $\zeta$ are standard normal random numbers.

## 2.9 Limitations

- The model is the simplest one that reproduces the measured behaviours: the jump on a pulse, saturation, relaxation, the separation of the 16 patterns, and a pinched I–V loop with the reported threshold and slope.
- It is **not fitted** to a measured relaxation curve: $\tau$ is estimated and $a$ is varied.
- **Pulses are treated as instantaneous.** Real pulses last 50–100 µs, while events in one grid block can be microseconds apart. Saturation partly accounts for this.
- The state **relaxes to 0** rather than to a small resting conductance. This only offsets $G$ and does not affect a linear classifier.

Next: [3. The reservoir](3-the-reservoir.md)
