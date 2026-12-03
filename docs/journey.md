# Problems encountered and how they were addressed

This page records the main difficulties met during the project, in roughly chronological order, and how each was resolved.

---

### 1. Choosing a device with intrinsic forgetting

The project needed a device that retains recent events and loses older ones without external control. Most memristors are designed for long-term retention. The Ag:SiOx diffusive memristor relaxes spontaneously in about 100 µs, which is the required behaviour. It had also been used as a reservoir by Midya et al. (2019), and its switching had been characterised in detail by Wang et al. (2017), so measured values were available. See [1. The device](1-the-device.md).

### 2. No governing equation in the literature

Midya et al. describe the device's behaviour (a jump on each pulse, larger response for closely spaced pulses, spontaneous relaxation) but do not give a model, and the relaxation time is not stated.

**Approach.** We started from first-order kinetics, growth into the missing part of the filament and dissolution of the existing part, giving $dw/dt = r(V)(1 - w) - w/\tau$. The two exact update rules were derived from this equation. The relaxation time was estimated as τ ≈ 100 µs from the pulse spacing and read timing in Midya et al., and it is labelled as an estimate wherever it is used. The derivation also showed that the pulse strength $a$ is determined by the pulse voltage and width. See [2. The model](2-the-model.md).

### 3. Producing an I–V curve from published values only

The I–V characteristic was requested during a review meeting, with the condition that every parameter come from the literature. Midya et al. do not report I–V data.

**Approach.** The voltage-dependent behaviour (0.75 V threshold, 10 mV per decade switching slope, 10⁵ on/off ratio) was taken from Wang et al., whose devices belong to the same family, and the pulse and timing values from Midya et al. The resulting curve appeared much steeper than a hand-drawn sketch of the expected shape. Plotting the current on a logarithmic scale resolved the discrepancy: with a tenfold increase in current per 10 mV, the turn-on appears almost vertical on a linear scale. Both representations are correct.

### 4. Verifying the model independently

Classification results are only meaningful if the device code is correct.

**Approach.** [`model_check.py`](../scripts/model_check.py) compares the code against closed-form results (36.8 % remaining after one τ; $1 - (1 - a)^n$ after $n$ rapid pulses), against limiting cases (small $a$ must reproduce the fading counter), and against a separate, straightforward implementation, which agrees to about $10^{-8}$. All 21 checks pass.

### 5. Reading the dataset

CIFAR10-DVS is distributed as ten zip files of about 1 GB each, containing `.aedat4` files of compressed binary event packets. The sensor image is stored rotated by 90°.

**Approach.** A dedicated reader was written that decodes events directly from the zip files, without extracting 11 GB to disk, and applies the rotation. It was checked event by event against a reference decoder on 11 files.

### 6. Computation time

A clip contains about 150,000 events. Updating all 512 devices at every event, for every combination of τ and $a$, would have taken several days in plain Python.

**Approach.** Only the device receiving an event is updated, with relaxation since its previous event applied in a single exact step. Because relaxation over consecutive intervals multiplies, this gives the same result with far less computation. The device code is compiled with numba, all parameter combinations are computed in one pass per clip, and the features are cached.

### 7. Biases in the first comparison

Two sources of bias were found and removed:
- **Use of test data in tuning.** The classifier's regularisation strength was initially chosen using test scores. It is now chosen by cross-validation within each training set, and a test confirms that the test clips are never used.
- **Unequal reads.** Reading the reservoir four times per clip improved the memristor, but additional reads can improve any method. All methods now use the same four reads, so that any remaining difference is due to the features themselves.

### 8. An unexpected result on the synthetic task

On a task where only timing separates the classes, the memristor was expected to perform best. Saturation did help (91 % against 83 % for the fading counter), but the time-since-last-event feature reached 93.5 %. In bursty clips a block is silent between bursts, which this feature measures directly. It was therefore retained as a strong baseline. See [4. Experiments](4-experiments.md).

### 9. An inconclusive result on real data

On 1,000 real clips the memristor scored 29.1 % and the fading counter 29.4 %, a difference smaller than the variation between folds. CIFAR10-DVS is recorded by moving still images along the same path for every image, so event timing carries little class information. The result is reported as it is, without further tuning in favour of the device. One indication remains: the memristor is less sensitive to the choice of τ (28.8 % with all τ values combined, against 25.5 % for the fading counter).

### 10. Visualisation and portability

To make the model's behaviour visible, an interactive program, Afterglow, was written on top of the same code. To run it from a USB drive on any computer without installation, launchers based on the `uv` tool were added. Some practical issues had to be handled: recent numba versions are not available for Intel-based Macs, so older pinned versions are used there; USB drives formatted as exFAT cannot hold Python environments, so each computer keeps its own; and macOS blocks unsigned launchers until their download attributes are cleared. See [Afterglow](afterglow.md).

---

**Open questions:** whether saturation helps on data with informative timing, how much accuracy is lost with realistic device variation, and whether the full dataset of 10,000 clips separates the methods.
