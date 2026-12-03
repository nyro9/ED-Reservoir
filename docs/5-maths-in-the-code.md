# 5 · The mathematics in each file

This page lists, file by file, every calculation the code performs, written as equations. It is meant as a reference: each section can be read next to the source file it describes.

**Notation used throughout**

| Symbol | Meaning |
|---|---|
| $w_d$ | state of device $d$, between 0 and 1 |
| $\tau$ | relaxation time constant |
| $a$ | pulse strength (share of the remaining gap closed by one pulse) |
| $t_i, d_i$ | time and target device of event $i$ |
| $T$ | the time at which the devices are read |
| $N$ | number of devices (512) |
| $K$ | number of reads per clip (4) |
| $G$ | grid size (16) |

---

## `reservoir_rc/device.py`: one device

**Relaxation** (function `relax`). With no pulse for a time $\Delta t$:

$$w \leftarrow w \cdot \exp \left[-\left(\frac{\Delta t}{\tau}\right)^{\beta}\right]$$

With $\beta = 1$ (used for all results) this is the exact solution of $dw/dt = -w/\tau$. For $\beta \neq 1$ (a stretched exponential), applying it interval by interval is an approximation, which the code notes.

**Pulse** (function `pulse`):

$$w \leftarrow w + a (1 - w)$$

**Continuous trace** (function `simulate_trace`). Used only for plotting. For pulse times $p_1 < p_2 < \dots$, the trace at time $t$ is obtained by applying the two rules in time order up to the last pulse $p_k \le t$, then relaxing by $t - p_k$. Pulses are instantaneous, so the trace jumps at each $p_k$.

**Pulse patterns** (function `state_after_pattern`). A bit string $b_1 b_2 \dots b_L$ places a pulse at time $(j-1) s$ for every $b_j = 1$, where $s$ is the slot length. The device is read at $T = L s$, one slot after the last slot (or after a chosen delay):

$$w(T) = a \sum_{j: b_j = 1} (1-a)^{ m_j} e^{-(T - (j-1)s)/\tau}$$

where $m_j$ is the number of pulses after slot $j$. This closed form follows from the two rules (derived in [2 · The model](2-the-model.md)).

**Parameters** (`AgSiOxParams`): $\tau$, $a$, $\beta$, initial state $w_0$, and three noise levels $\sigma_{\text{c2c}}$, $\sigma_{\text{d2d}}$, $\sigma_{\text{read}}$ (used by `reservoir.py`).

## `reservoir_rc/encoder.py`: events to devices

1. **Sort** the events by time (stable sort, so simultaneous events keep their order).
2. **Cell size**: $c = 128 / G = 8$ pixels.
3. **Device index**. For an event at pixel $(x, y)$ with polarity $p$ ($p = 0$ for OFF, $p = 1$ for ON):

$$d = \left\lfloor \frac{y}{c} \right\rfloor G + \left\lfloor \frac{x}{c} \right\rfloor + p G^2$$

So OFF events use devices 0–255 and ON events use 256–511, for $N = 2G^2 = 512$ in total. Example: an ON event at $(50, 25)$ goes to $3 \cdot 16 + 6 + 256 = 310$.

4. **Time normalisation**:

$$t'_i = \frac{t_i - t_{\text{first}}}{t_{\text{last}} - t_{\text{first}}}, \qquad T = 1$$

The original duration $t_{\text{last}} - t_{\text{first}}$ (in µs) is kept for reference.

## `reservoir_rc/reservoir.py`: 512 devices

**Read times.** For $K$ reads, the devices are read at

$$s_k = \frac{k}{K} T, \qquad k = 1, \dots, K \qquad (K = 4: s = 0.25, 0.5, 0.75, 1)$$

**Event loop** (`_run_reservoir`). Each device keeps its state $w_d$ and the time $t^{\text{last}}_d$ of its last event. For each event $i$, in time order:

1. Take every pending read with $s_k < t_i$. For all devices, $ x_{k,d} = w_d e^{-(s_k - t^{\text{last}}_d)/\tau_d}$. Reading does not change $w_d$.
2. Relax the target device: $ w_{d_i} \leftarrow w_{d_i} e^{-(t_i - t^{\text{last}}_{d_i})/\tau_{d_i}}$.
3. Pulse it: $ w_{d_i} \leftarrow w_{d_i} + a_i (1 - w_{d_i})$.
4. Set $t^{\text{last}}_{d_i} = t_i$.

Any reads left after the last event are taken the same way. The output is the vector $\mathbf{x} = (x_{1,1}, \dots, x_{K,N})$ of length $KN = 2048$.

This gives exactly the same result as updating all $N$ devices at every event, because relaxation over two intervals equals relaxation over their sum: $e^{-\Delta_1/\tau} e^{-\Delta_2/\tau} = e^{-(\Delta_1 + \Delta_2)/\tau}$.

**Noise** (all zero unless switched on), with $\xi, \zeta$ standard normal random numbers:

| Type | Formula | When it is drawn |
|---|---|---|
| pulse-to-pulse | $a_i = \mathrm{clip}\big(a (1 + \sigma_{\text{c2c}} \xi_i), 0, 1\big)$ | new for every pulse |
| device-to-device | $\tau_d = \tau e^{\sigma_{\text{d2d}} \zeta_d}$ (log-normal) | once per chip, same for every clip |
| read | $x_{k,d} \leftarrow x_{k,d} + \sigma_{\text{read}} \xi$ | for every reading |

For reproducibility, clip number $j$ uses the random seed $(\text{seed} \cdot 1 000 003 + j) \bmod (2^{31} - 1)$.

## `reservoir_rc/baselines.py`: the comparison features

For device $d$ with events at times $t_i$ (only events up to the reading time $T$ count):

| Function | Formula |
|---|---|
| `counts` | $n_d = \sum_i \mathbf{1}[d_i = d]$ |
| `log_counts` | $\log(1 + n_d)$ |
| `time_surface` | $e^{-(T - t^{\text{last}}_d)/\tau}$, or 0 if the device received no event |
| `leaky_integrator` | $L_d = \sum_{i: d_i = d} e^{-(T - t_i)/\tau}$ |

The leaky integrator is computed with the same event loop as the device, but with $v \leftarrow v e^{-\Delta t/\tau} + 1$ in place of the pulse rule. It is the small-$a$ limit of the device: $w_d \approx a L_d$ when $a \to 0$.

## `reservoir_rc/pipeline.py`: building the feature sets

**The ladder.** For each $\tau$ in the sweep: time surface, leaky integrator, and one memristor reservoir per value of $a$. Counts and log counts do not depend on $\tau$.

**Same reads for every method.** A baseline read at $s_k$ uses only the events with $t_i \le s_k$, found by binary search on the sorted times. Each baseline therefore also gives $K \times 512$ numbers.

**Mixed memory.** For the five values of $\tau$, the vectors are joined end to end:

$$\mathbf{x}_{\text{mix}} = \big[\mathbf{x}^{(\tau = 0.01)}, \mathbf{x}^{(0.03)}, \mathbf{x}^{(0.1)}, \mathbf{x}^{(0.3)}, \mathbf{x}^{(1)}\big] \in \mathbb{R}^{5 \cdot 2048 = 10 240}$$

No extra simulation is needed; the per-$\tau$ vectors are reused.

## `reservoir_rc/readout.py`: the trained classifier

**Standardisation** (fitted on the training clips only, then applied to the test clips):

$$z_j = \frac{x_j - \mu_j}{\sigma_j}$$

**Model** (multinomial logistic regression). For class $k$:

$$s_k = b_k + \mathbf{W}_k \cdot \mathbf{z}, \qquad P(k \mid \mathbf{z}) = \frac{e^{s_k}}{\sum_{j} e^{s_j}}, \qquad \hat{y} = \arg\max_k P(k \mid \mathbf{z})$$

**Training objective** (L2-regularised; the intercepts $b_k$ are not penalised):

$$\min_{\mathbf{W}, \mathbf{b}} \frac{1}{2}\lVert \mathbf{W} \rVert_F^2 + C \sum_{n} -\log P(y_n \mid \mathbf{z}_n)$$

**Choosing $C$** (`C="auto"`). The value is picked from $\lbrace 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1 \rbrace$ by stratified cross-validation *inside the training clips* (3 folds, or fewer if a class is small). The candidate with the highest mean inner accuracy is chosen. The test clips are never used.

**Scoring** (`evaluate`). Stratified 5-fold cross-validation with shuffling (seed 0). With fold accuracies $A_1, \dots, A_5$, the code reports

$$\bar{A} = \frac{1}{5}\sum_f A_f, \qquad \sigma_A = \sqrt{\frac{1}{5}\sum_f (A_f - \bar{A})^2}$$

as well as the mean training accuracy and the median chosen $C$.

## `reservoir_rc/aedat_loader.py`: reading the dataset

**AEDAT 4.0** (the CIFAR10-DVS zips). Event packets are LZ4- or Zstandard-compressed. Each event is a 16-byte record: `int64 t` (µs), `int16 x`, `int16 y`, `uint8 on`, then 3 padding bytes. The sensor image is stored rotated, and the loader turns it upright with

$$x' = y, \qquad y' = 127 - x$$

**AEDAT 2.0** (the original release). After the `#` header lines, the file is a sequence of big-endian 32-bit pairs [address, timestamp]. The address encodes

$$x = \frac{\text{addr} \mathbin{\text{AND}} \texttt{0x00FE}}{2}, \qquad y = \frac{\text{addr} \mathbin{\text{AND}} \texttt{0x7F00}}{256}, \qquad p = \text{addr} \mathbin{\text{AND}} 1$$

(`&` is a bitwise AND). This is followed by the remap $x' = 127 - y$, $y' = 127 - x$, $p' = 1 - p$.

**Sampling** (`find_dataset`). When `max_per_class` is set, that many clips per class are drawn uniformly without replacement, with a fixed random seed, so a run can be repeated exactly.

## `reservoir_rc/synthetic.py`: the timing-only task

Each clip lasts $T = 1$ s on a 128 × 128 sensor, split into a left half A ($x < 64$) and a right half B ($x \ge 64$).

| Quantity | Distribution |
|---|---|
| events per half | $n \sim \text{Poisson}(4000)$ |
| pixel in a half | $x$ uniform in that half, $y$ uniform in $0 \dots 127$ |
| *early* times | $t \sim U(0, T/2)$ |
| *late* times | $t \sim U(T/2, T)$ |
| *uniform* times | $t \sim U(0, T)$ |
| *bursty* times | 4 centres $c_j \sim U(0.01T, 0.99T)$; each event picks a centre at random; $t = c_j + \mathcal{N}(0, (0.01T)^2)$, clipped to $[0, T]$ |
| background | $\text{Poisson}(500)$ events, uniform in space and time |
| polarity | 0 or 1 with equal probability |

The classes set (A, B) to (early, late), (late, early), (uniform, uniform) and (bursty, bursty). The event counts have the same distribution in every class, so counting cannot separate them.

## `reservoir_rc/reporting.py`: figures and tables

For each method and $\tau$, the τ-sweep figure plots $\bar{A}$ with a band of $\pm\sigma_A$. The "best τ" bar is $\arg\max_\tau \bar{A}$. Because that choice uses the test folds, it is optimistic by the same amount for every method; it is suitable for comparing methods, not as a final accuracy.

---

## `scripts/01_device_demo.py`

Uses `simulate_trace` and `state_after_pattern` for the four panels: one pulse; a pulse train compared with a linear leaky integrator (each pulse adds $a$ and fades, with no upper limit); five pulses at three spacings; all 16 four-bit patterns.

## `scripts/02_synthetic_test.py`

Runs the full pipeline on the synthetic task, with 4 classes and chance level $1/4$. Two automatic checks:

$$\text{accuracy(counts)} < \tfrac{1}{4} + 0.1 \qquad\text{and}\qquad \max \text{accuracy(timing methods)} > \tfrac{1}{4} + 0.3$$

The first would fail if class information leaked into the counts; the second would fail if timing did not reach the readout.

## `scripts/synthetic_classes_figure.py`

Generates one clip per synthetic class with `make_sample` and plots, for each half of the sensor, a histogram of event times in 10 ms bins, and the total number of events per half.

## `scripts/03_inspect_data.py`

Per clip: number of events, duration, fraction of ON events, and events per device $n_d$ (mean and maximum over the 512 devices). To guide the choice of $a$, it estimates the device's typical state from the median number of events per device inside one $\tau$, written $k = n \cdot \tau$:

$$w^{*} \approx \frac{a k}{1 + a k}$$

The aim is a $w^{*}$ of roughly 0.2–0.8. Near 0 there is no saturation; near 1 every device is full. It also converts $\tau$ to physical time: $\tau_{\text{real}} = \tau \times$ median duration.

## `scripts/04_run_experiment.py`

For every clip, all feature sets are computed in one pass, then `evaluate` is run on each set. Features are cached in a file named after a SHA-1 hash of everything that affects them (file list, encoder settings, $\tau$ and $a$ values, number of reads, noise levels, seed), so a cache is reused only when it is valid.

## `scripts/05_reservoir_on_real_data.py`

For real clips, over all final states $w$ at each $(\tau, a)$: mean, median, fraction above 0.9 (nearly full) and fraction below 0.05 (nearly silent). It also reports the Pearson correlation between the final states and $\log(1 + n_d)$:

$$r = \frac{\sum_d (w_d - \bar{w})(\ell_d - \bar{\ell})}{\sqrt{\sum_d (w_d - \bar{w})^2 \sum_d (\ell_d - \bar{\ell})^2}}, \qquad \ell_d = \log(1 + n_d)$$

On the example clip $r = 0.83$: much of the final state follows the event count.

## `scripts/model_check.py`

Compares the code with independent answers: closed forms ($e^{-1}$ after one $\tau$, $1 - (1-a)^n$, the two-pulse formula, $a e^{-(T-t)/\tau}$ for a single event), the limits ($a \to 0$, $\tau \to \infty$), and `reference_reservoir`, a slow re-implementation written directly from the two rules in plain Python. The fast and slow versions agree to about $10^{-8}$, which is single-precision rounding.

## `scripts/device_terminal.py`

Prints the two rules in action: a pulse sequence, the decay check ($w(\tau)/w(0) = e^{-1} \approx 0.368$), timing, and the 16 patterns.

## `scripts/iv_curve.py`

Integrates

$$\frac{dw}{dt} = r(V) (1 - w) - \frac{w}{\tau}, \qquad r(V) = \frac{1}{\tau} e^{(|V| - V_{\text{th}})/V_0}, \qquad V_0 = \frac{0.010}{\ln 10} \text{V}$$

with time step $\Delta t = 20$ ns, using two exact sub-steps per step (operator splitting):

$$w \leftarrow w e^{-\Delta t/\tau}, \qquad w \leftarrow 1 - (1 - w) e^{-r(V) \Delta t}$$

The exponent of $r(V)$ is capped at 40 to avoid numerical overflow. The voltage is a triangular sweep $0 \to +1.25 \to 0 \to -1.25 \to 0$ V, and the second cycle is kept. The current, normalised to the compliance limit, is

$$\frac{I}{I_{\text{cc}}} = \mathrm{clip}\big(G(w) V, -1, 1\big), \qquad G_{\text{on}} = \frac{1}{V_{\text{th}}}, \qquad G_{\text{off}} = \frac{G_{\text{on}}}{10^5}$$

so a fully formed filament reaches the compliance limit at the threshold voltage. The script also compares a read 5 µs after a pulse with one 300 µs after it; their ratio (about 19) shows the state fading.

---

## `app/`: the formulas behind Afterglow's views

| View | Calculation |
|---|---|
| Live guess (`tabs/overview.py`) | trains `fit_readout` with $C$ chosen automatically on $n$ clips per class with $K = 4$ reads; the bars are the softmax probabilities $P(k \mid \mathbf{z})$ for a clip that was not used in training |
| Camera picture (`common.py`) | per-pixel $\log(1 + \text{events})$, divided by its 99th percentile |
| Memristor picture | for each grid cell, $\max(w_{\text{OFF}}, w_{\text{ON}})$ |
| One device (`tabs/device.py`) | the solid line is `simulate_trace`; the dotted line is $L(t) = \sum_{p_i \le t} a e^{-(t - p_i)/\tau}$, the same pulses with no saturation. The three numbers are $\max_t w$, $w$ one $\tau$ after the last pulse, and the ratio $w / L$ at the last pulse |
| Difference maps (`tabs/compare.py`) | class mean picture minus the mean over all classes, on a colour scale symmetric about 0 |
| Dot map | standardise the features, take the singular value decomposition $Z = U \Sigma V^\top$, and plot $Z V_{:,1:2}$ (principal component analysis onto the two directions of largest variance) |
| Training clips | spread evenly through each class: indices $\big\lfloor \mathrm{linspace}(0, m - 1, n) \big\rfloor$ |
