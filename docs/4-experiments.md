# 4. Experiments and results

Two experiments were carried out. In a synthetic task where only the timing of events distinguishes the classes, the saturation of the device clearly improves classification. On real CIFAR10-DVS clips, all methods that use timing information perform similarly (28–29 %), and the differences between them are within the experimental variation.

---

## 4.1 Verification of the code

Before interpreting any accuracy, the implementation of the model was checked.

**[`scripts/model_check.py`](../scripts/model_check.py)** runs 21 checks, all of which pass. Each compares the code with an independently known result:

| Group | Checks |
|---|---|
| Device rules | one τ leaves exactly 36.8 %; $n$ rapid pulses give exactly $1 - (1 - a)^n$; the state never exceeds 1; two pulses agree with the closed-form contribution formula |
| Timing | a longer gap always gives a lower final state; all 16 four-bit patterns give different states; the same events in a different order give a different state |
| Encoder | test events are assigned to device $\lfloor y/8 \rfloor \cdot 16 + \lfloor x/8 \rfloor + 256p$ (with $p = 1$ for ON); times are sorted and rescaled to [0, 1] |
| Reservoir | the compiled reservoir agrees with a separate, straightforward implementation on 20,000 random events, to about $10^{-8}$ (single-precision rounding) |
| Limits | for $a \to 0$ the model reduces to the fading counter; for $\tau \to \infty$ it reduces to a saturating counter; repeated runs give identical results |

**[`tests/test_pipeline.py`](../tests/test_pipeline.py)** contains 10 tests, all passing, including one that confirms the classifier's tuning never uses the test clips.

## 4.2 Experiment 1: a timing-only task

Synthetic event streams were generated in which every class has the **same expected number of events** in each half of the sensor. The classes differ only in timing:

| Class | Left half | Right half |
|---|---|---|
| A then B | first half of the clip | second half |
| B then A | second half | first half |
| steady | uniform throughout | uniform throughout |
| bursty | four short bursts | four short bursts |

Counting events cannot separate these classes, so the chance level is 25 %. The dataset has 200 clips per class, evaluated with 5-fold cross-validation and one read at the end of each clip. The generating distributions are given in [5. The mathematics in the code](5-maths-in-the-code.md#reservoir_rcsyntheticpy-the-timing-only-task).

| Method | Best accuracy | Steady (per class) | Bursty (per class) |
|---|---|---|---|
| Event count | 24.5 % | n/a | n/a |
| Log count | 24.9 % | n/a | n/a |
| Fading counter (τ = 0.03) | 82.6 % | 72 % | 59 % |
| **Memristor, a = 0.3 (τ = 0.03)** | **91.1 %** | **99 %** | **66 %** |
| Time since last event (τ = 0.03) | 93.5 % | 100 % | 74 % |

![Synthetic task: accuracy against τ](../results/02_synthetic_tau_sweep.png)

*Figure 4.1. Accuracy against τ for each method on the synthetic task (top), and each method at its best τ (bottom).*

**Observations**
- **Counting stays at chance**, as intended. A higher value would indicate that class information was leaking into the counts.
- **All methods with memory separate the two order classes almost perfectly.**
- **Saturation contributes.** The memristor and the fading counter differ only in saturation, and the memristor is 8.5 points better. The gain comes mainly from separating steady from bursty clips: during a burst the device saturates, so additional events add little, which leaves a final state different from that of a steady stream. The fading counter simply sums all events.
- **With small pulses (a = 0.05) the memristor approaches the fading counter** (85 %), as the limit $a \to 0$ predicts.
- **The time-since-last-event feature performs best.** In a bursty clip a block is silent between bursts, which this feature measures directly. This was not expected beforehand, and it shows that this feature is a strong baseline.

## 4.3 Experiment 2: CIFAR10-DVS

**Setup.** 1,000 clips (100 per class, all 10 classes); 16 × 16 grid; 4 reads per clip; 5-fold cross-validation; τ ∈ {0.01, 0.03, 0.1, 0.3, 1}; a ∈ {0.01, 0.05, 0.2}; regularisation chosen within each training set; ideal devices (no noise). All results: [`results/04_results.csv`](../results/04_results.csv).

| Method | Best setting | Accuracy (mean ± s.d.) | All five τ together |
|---|---|---|---|
| Fading counter | τ = 0.03 | 29.4 ± 2.8 % | 25.5 % |
| **Memristor** | τ = 0.1, a = 0.05 | **29.1 ± 1.9 %** | **28.8 %** |
| Time since last event | τ = 0.03 | 28.1 ± 4.3 % | 26.2 % |
| Log count | n/a | 27.4 ± 3.1 % | n/a |
| Event count | n/a | 25.4 ± 2.6 % | n/a |
| *Chance* | | *10 %* | |

![CIFAR10-DVS: accuracy against τ](../results/04_results_tau_sweep.png)

*Figure 4.2. Accuracy against τ for each method on CIFAR10-DVS (top), and each method at its best τ (bottom).*

**Observations**
- **All methods perform about three times above chance**, so the reservoir features contain real information about the object.
- **The comparison is inconclusive.** The memristor and the fading counter differ by 0.3 points, while the variation between folds is 2–3 points. Neither can be said to be better.
- **Timing information helps slightly.** Methods with memory outperform plain counting by 3–4 points, which is about one standard deviation.
- **The memristor is less sensitive to τ.** As τ increases, the fading counter and the time-since-last-event feature fall towards the counting baselines, while the memristor declines less. When all τ values are used together, so that no τ is selected, the memristor keeps 28.8 % and the fading counter drops to 25.5 %. A plausible explanation is that saturation prevents long memories from accumulating. The difference is close to the noise level and should be treated as an indication only.
- **Why the real task is harder.** CIFAR10-DVS was recorded by moving still images along the same path for every image. The timing of events is therefore similar across classes, and most of the class information is in *where* motion occurs rather than *when*.
- **Overfitting.** Training accuracy ranges from 56 % to 100 % (close to 100 % with all five τ together), compared with about 29 % on test clips. With 2,048 features and 800 training clips per fold, more data is the most direct improvement.
- **Selection of τ.** The best τ for each method is chosen using the test folds. This favours every method equally, so it is acceptable for comparing methods but not as an estimate of final accuracy. The "all five τ together" column involves no selection.

## 4.4 Further work

| Question | Approach |
|---|---|
| Does saturation help when timing carries class information? | a dataset with genuine motion, such as gesture recordings |
| How robust is the reservoir to device variation? | run the built-in non-ideality options (pulse-to-pulse, device-to-device, read noise) at scale |
| Would more data separate the methods? | use all 10,000 clips |
| Is the lower sensitivity to τ reproducible? | repeat with several random splits and seeds |

A record of the problems encountered during the project: [journey](journey.md).
