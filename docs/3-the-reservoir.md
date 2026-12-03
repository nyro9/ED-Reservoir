# 3. The reservoir

This section describes how many devices are combined into a reservoir and how the result is classified. Each camera event is sent to one of 512 devices; each device applies the two rules to its own events; all 512 states are read at a few moments; and only a linear classifier on top is trained.

```
camera events → encoder → 512 devices → read K times → classifier → class
 (x, y, t, p)   (which      (rules 1, 2    (512·K values)   (softmax
                 device?)    per device)                     regression)
```

---

## 3.1 Reservoir computing

A reservoir is a fixed dynamical system with short-term memory. An input signal drives the reservoir, whose state then depends on the recent history of the input. A simple trained layer reads this state. The reservoir itself is not trained.

In *physical* reservoir computing, the dynamics of a physical device play the role of the reservoir. Du et al. (2017) and Midya et al. (2019) used memristors for this purpose. A reservoir element needs two properties, and the device provides both:

| Requirement | Provided by |
|---|---|
| **fading memory**: recent inputs matter more than old ones | relaxation, $e^{-\Delta t/\tau}$ |
| **nonlinearity**: the response is not a simple sum of inputs | saturation, $(1 - w)$ |

## 3.2 The encoder

The camera has 128 × 128 pixels and reports two polarities (brightness increase, ON, and decrease, OFF). The pixels are grouped into a 16 × 16 grid of 8 × 8 blocks, and each block is given one device per polarity. With $p = 0$ for OFF and $p = 1$ for ON:

$$d(x, y, p) = \left\lfloor \frac{y}{8} \right\rfloor \cdot 16 + \left\lfloor \frac{x}{8} \right\rfloor + 256\,p$$

This gives 16 × 16 × 2 = **512 devices**: OFF events go to devices 0–255 and ON events to devices 256–511. For example, an ON event at pixel (50, 25) goes to device 3 · 16 + 6 + 256 = 310.

Each event becomes **one identical pulse** applied to its device. The time axis of each clip is rescaled to the interval [0, 1]:

$$t' = \frac{t - t_{\text{first}}}{t_{\text{last}} - t_{\text{first}}}$$

so that τ is expressed as a fraction of the clip duration (τ = 0.1 means the device forgets over about one tenth of the clip). Code: [`reservoir_rc/encoder.py`](../reservoir_rc/encoder.py).

**Choice of 512 devices.** One device per pixel would require 32,768 devices, far more than existing memristor arrays, and most of them would receive few events. A 16 × 16 grid preserves the outline of the object. ON and OFF events are kept separate because, if they were merged, a bright edge moving in one direction would look the same as a dark edge moving in the opposite direction.

**Physical time scale.** A real device has τ ≈ 100 µs, while a clip lasts about 1.3 s. Implementing this in hardware would require replaying the events faster, so that $\tau_{\text{normalised}} \times \text{clip duration} \approx 100$ µs.

## 3.3 The device array

Each device applies rules 1 and 2 to **its own events only**. The devices are not connected to each other; all combination of information takes place in the classifier. This is the same structure as in Du et al. and Midya et al.

The simulation is event-driven and compiled with numba. When an event arrives, only the target device is updated: it is relaxed over the time since its own previous event and then pulsed. This gives exactly the same result as updating all 512 devices at every event, at much lower cost. Code: [`reservoir_rc/reservoir.py`](../reservoir_rc/reservoir.py).

![Device states during one clip](../results/05_reservoir.png)

*Figure 3.1. (a) Three devices during one airplane clip: the most active block (orange) stays near saturation, a typical block (green) rises with each burst of motion and decays between bursts, and a quiet block (yellow) barely changes. (b) The final state of the grid for each method. (c) The memristor grid at five moments during the clip.*

## 3.4 Reading the reservoir

Reading does not change the device state, so the 512 states can be read several times. We use **K = 4** reads, at one quarter, one half and three quarters of the clip, and at the end:

$$\mathbf{x} = \big[\,\mathbf{w}(0.25),\ \mathbf{w}(0.5),\ \mathbf{w}(0.75),\ \mathbf{w}(1)\,\big] \in \mathbb{R}^{2048}$$

The earlier reads retain information about motion that has decayed by the end of the clip.

We also test a **mixed-memory** configuration: five sets of 512 devices with τ = 0.01, 0.03, 0.1, 0.3 and 1, used together. In hardware this could be achieved by varying the silver content. It also removes the need to choose a single value of τ.

## 3.5 Choosing the pulse strength

If $a$ is too small, most devices stay near zero. If it is too large, most devices saturate near 1 and become indistinguishable. The table below shows the distribution of final states on real airplane clips with τ = 0.1:

| $a$ | mean state | devices with $w > 0.9$ | devices with $w < 0.05$ |
|---|---|---|---|
| 0.005 | 0.14 | 0 % | 39 % |
| 0.05 | 0.42 | 2 % | 17 % |
| 0.2 | 0.59 | 17 % | 9 % |

With $a = 0.05$, most devices remain in the useful middle range, so this is the default. Full table: [`results/05_saturation.csv`](../results/05_saturation.csv).

## 3.6 The classifier

The classifier is the only trained component.

1. **Standardisation.** Each of the 2,048 values is shifted and scaled using the training clips, so that no value dominates because of its scale:
$$z_j = \frac{x_j - \mu_j}{\sigma_j}$$

2. **Class scores.** Each of the 10 classes receives a weighted sum:
$$s_k = b_k + \sum_{j=1}^{2048} W_{k,j}\, z_j$$

3. **Probabilities.** The softmax function converts the scores into probabilities:
$$P(k \mid \mathbf{x}) = \frac{e^{s_k}}{\sum_{m=1}^{10} e^{s_m}}$$

4. **Training.** The weights are chosen to make the correct class probable on the training clips, with a penalty on large weights (multinomial logistic regression with L2 regularisation):
$$\min_{W,\,b}\;\; \frac{1}{2}\lVert W \rVert^2 + C \sum_{\text{clips}} -\log P(y \mid \mathbf{x})$$

The regularisation strength $C$ is chosen using only the training clips, by a further cross-validation inside each training set (nested cross-validation), so the test clips are never used for any choice. In hardware, step 2 is a vector–matrix multiplication, which a second, non-volatile memristor array could perform. Code: [`reservoir_rc/readout.py`](../reservoir_rc/readout.py).

A linear classifier is used deliberately. It can only separate classes with flat boundaries, so its accuracy reflects the quality of the features produced by the reservoir.

## 3.7 Comparison methods

To determine whether the device itself contributes, it is replaced by software features computed from the **same** encoder, with the **same** four reads and the **same** classifier. Each method adds one property to the previous one. For a block that received $n$ events at times $t_i$, read at time $T$:

| Method | Value stored per block | Decays? | Saturates? |
|---|---|---|---|
| Event count | $n$ | no | no |
| Log count | $\log(1 + n)$ | no | compressive |
| Time since last event | $e^{-(T - t_{\text{last}})/\tau}$ | last event only | no |
| Fading counter (leaky integrator) | $\sum_i e^{-(T - t_i)/\tau}$ | yes | no |
| **Memristor** | $a \sum_i (1-a)^{m_i}\, e^{-(T - t_i)/\tau}$ | yes | **yes** |

Interpretation:
- If the **memristor outperforms the fading counter**, saturation (the device physics) adds information.
- If the **memristor performs like the log count**, timing information does not help on this dataset.
- The comparison with the **time since last event** (the *time surface* of Lagorce et al., 2017) shows how the device compares with a standard event-camera feature.

Code: [`reservoir_rc/baselines.py`](../reservoir_rc/baselines.py).

Next: [4. Experiments and results](4-experiments.md)
