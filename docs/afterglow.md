# Afterglow: a visualisation of the model

Afterglow is an interactive program that runs the project's device and reservoir code (`reservoir_rc/`) on real clips. It shows the 512 device states changing over time, which is easier to follow than tables of numbers. It does not add new results; the underlying science is described in [1. The device](1-the-device.md), [2. The model](2-the-model.md) and [3. The reservoir](3-the-reservoir.md).

This page describes each control. The red numbers on each screenshot correspond to the list below it.

> **Note:** Afterglow is not hosted online. To use it, set it up on your own computer: install Python and the packages in `requirements.txt`, download the CIFAR10-DVS dataset (about 11 GB, see [data/README.md](../data/README.md)), then run `streamlit run app/afterglow.py` from the project folder. It opens in your web browser and runs only on your computer. The launchers in [`launch/`](../launch) can set up Python automatically if the free [uv](https://docs.astral.sh/uv/) tool is installed.
>
> Without the setup, the screenshots on this page show every view and control.

---

## The top bar

![Top bar](images/01_top.png)

1. **Title.**
2. **Light / Dark.** Switches between a light and a dark colour scheme. The page reloads briefly and the choice is remembered.
3. **Dataset.** Shows where the clips are loaded from (see below).
4. **The five tabs.** Overview, The device, Side by side, Results and Lab.
5. **Summary.** A one-sentence description of the system.

![Dataset box](images/04_dataset.png)

1. **Dataset folder.** The program searches for the class zips automatically: first next to the project folder, then on any attached drive. A path only needs to be entered if the search fails.
2. **Contents found.** The number of classes and clips found. If nothing is found, the drive is usually not connected.

---

## Overview: live classification

The classifier is trained on a few labelled clips per class, and then classifies a clip that was **not used in training**.

![Overview demo](images/02_demo.png)

1. **Settings.** Shows the three parameters below. Changing any of them retrains the classifier, which takes a short time.
2. **Training clips per class.** More clips usually improve accuracy but increase the training time. 30 is a reasonable default.
3. **Memory length (τ).** The relaxation time as a fraction of the clip: 1 % forgets almost immediately, 100 % retains most of the clip. 10 % is a reasonable middle value.
4. **Pulse strength (a).** The share of the remaining gap closed by one event. If it is too small, the states stay near zero; if it is too large, most devices saturate and look alike. 0.05 works well.
5. **Class.** *Any* selects a random clip; otherwise only clips of the chosen class are used.
6. **Show another clip.** Selects a new test clip and classifies it.
7. **Camera events.** All events in the clip; together they outline the object.
8. **Device states.** The 16 × 16 grid of states $w$, one cell per pixel block (the larger of the ON and OFF states). Cells rise when events arrive and decay when they stop; this is the reservoir's memory.
9. **Play.** Animates both panels over the duration of the clip.
10. **Timeline.** Selects a moment in the clip; the value shown is the time in milliseconds.

![The guess card](images/03_guess.png)

1. **Predicted class.**
2. **Correctness**, and the true class.
3. **Class probabilities.** The softmax output for each class; here bird has 29 % and airplane is second.
4. **Running score.** The number of correct predictions in the current session. Chance level is about 1 in 10.

---

## The device: one memristor

![One memristor](images/05_device.png)

1. **Memory length τ (µs).** The relaxation time. 100 µs is close to the estimated value for the real device.
2. **Pulse strength a.** The size of each jump; at 1.0 a single pulse sets $w = 1$.
3. **Pulses.** The number of pulses.
4. **Gap between pulses (µs).** Closely spaced pulses accumulate; widely spaced pulses decay in between.
5. **State over time.** The solid line is $w(t)$ from the two rules. The dotted line is the same pulse train without saturation (a linear leaky integrator). The difference between them shows the effect of saturation.
6. **Summary values.** The maximum state, the state one τ after the last pulse (about 37 % of its value at that pulse), and the ratio of the saturating to the non-saturating response at the last pulse.

![Sixteen patterns](images/06_patterns.png)

1. **Slot length (µs).** The duration of each of the four time slots.
2. **Final states for 16 patterns.** `1010` means pulse, gap, pulse, gap. Each bar shows the state at the end. All sixteen values differ, including `1100` and `0011`, which have the same number of pulses. This reproduces the test in Midya et al. (2019).

---

## Side by side: all ten classes

![One clip each](images/07_side_top.png)

1. **Clips per class**, 2. **Memory length**, 3. **Pulse strength.** As on the Overview tab.
4. **Example clips.** Top row: the accumulated events of one clip per class. Bottom row: the device states at the end of that clip.

![What sets each class apart](images/08_side_apart.png)

1. **Difference maps.** For each class, the mean device-state map minus the mean over all classes. Strongly coloured cells are more active than average for that class; blue cells are less active. These differences are what the classifier uses.

![Every clip as a dot](images/09_side_dots.png)

1. **Method.** Selects the memristor or one of the comparison methods.
2. **Projection.** Each point is one clip, projected from 512 dimensions onto the two directions of largest variance (principal component analysis). Well-separated clusters would indicate easily separable classes. The strong overlap here reflects both the difficulty of the task and the information lost in a two-dimensional projection.

---

## Results

![Results summary](images/10_results_top.png)

1. **Experiment.** The most recent run is listed first.
2. **Accuracies.** Test accuracy for each method, with the chance level.
3. **Comparisons.** Does saturation help (memristor against fading counter)? Does timing help (against counting)? How does it compare with the time-since-last-event feature? Each answer is Yes, No or **Too close to call**, the last meaning that the difference is smaller than the variation between folds.

![Every method at its best](images/11_results_bars.png)

1. **Best result per method**, with ± one standard deviation across folds. The dotted line marks chance. Rows marked *mixed memory* use all memory lengths together and involve no selection of τ.
2. **Accuracy against memory length.**
3. **Full table.** A training accuracy much higher than the test accuracy indicates overfitting.

---

## Lab: running experiments

The default settings reproduce the main experiment: select *Classification test* and press **Run**.

![The Lab](images/12_lab.png)

1. **Experiment type.** *Classification test* is the main experiment (`scripts/04_run_experiment.py`); *Memristors on real clips* runs `scripts/05_reservoir_on_real_data.py`; *Self-check* runs the synthetic task (`scripts/02_synthetic_test.py`).
2. **Clips per class.** 0 uses all clips.
3. **Repeats.** The number of cross-validation folds (5 by default).
4. **CPU cores.** The number of parallel workers.
5. **Memory lengths** and 6. **Pulse strengths.** The values of τ and $a$ to evaluate.
7. **Reads per clip (K).** Applied equally to every method.
8. **Mixed-memory chip.** Also evaluates all τ values together.
9. **Tune the classifier fairly.** Chooses the regularisation strength within each training set (nested cross-validation).
10. **Name.** An optional label for the run.
11. **Imperfect devices.** Pulse-to-pulse variation, device-to-device variation and read noise (Section 2.8), and the grid size.
12. **Terminal command.** The equivalent command-line call.
13. **Run.** Starts the experiment in the background.
14. **Stop.** Cancels the running experiment.
