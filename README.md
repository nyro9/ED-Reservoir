# Physical reservoir computing with a simulated Ag:SiOx diffusive memristor

*Electronic Devices seminar project, BITS Pilani Dubai.*

This project asks whether a memory device that **forgets on its own** can serve as a useful short-term memory for an event camera.

The device is a diffusive memristor made of silicon oxide doped with silver (Ag:SiOx). A voltage pulse makes it conduct, and with no further pulses it returns to its insulating state within about 100 µs. We built a mathematical model of this device from published measurements, simulated an array of 512 such devices, and used the array as a *physical reservoir*: a fixed system whose response to incoming events is read by a simple trained classifier. We then compared it with software alternatives on an object-recognition dataset recorded with an event camera.

![Behaviour of one modelled device](results/01_device_behaviour.png)

*Figure 1. Behaviour of one modelled device. (a) A single pulse, followed by relaxation. (b) A pulse train: the device state levels off below 1, whereas a linear integrator keeps rising. (c) Five pulses at three different spacings give three different final states. (d) All sixteen 4-bit pulse patterns give different final states (the test used by Midya et al., 2019).*

---

## 1. The device

The device is a thin oxide film containing silver, placed between two metal electrodes. A voltage pulse drives the silver into a narrow conducting filament between the electrodes, so the conductance rises. Further pulses thicken the filament, but each adds less than the one before, because the filament is already partly formed; the conductance **saturates**. When the pulses stop, the silver atoms gather back into rounded clusters, which lowers their surface energy, and the filament breaks. The conductance therefore **decays on its own**. This self-decay gives the device a *fading memory* of recent pulses.

Details, and the reasons for choosing this device: [docs/1-the-device.md](docs/1-the-device.md)

## 2. The model

Each device is described by one number, $w \in [0, 1]$, which measures how complete the filament is. The conductance is $G = G_{\text{off}} + w\,(G_{\text{on}} - G_{\text{off}})$. The filament grows into the part that is still missing, and dissolves in proportion to the part that exists:

$$\frac{dw}{dt} = r(V)\,(1 - w) - \frac{w}{\tau}$$

Solving this equation exactly gives the two rules used throughout the code:

$$\text{between events:}\quad w \leftarrow w\,e^{-\Delta t/\tau} \qquad\qquad \text{at an event:}\quad w \leftarrow w + a\,(1 - w)$$

Here $\tau$ is the relaxation time and $a = 1 - e^{-r(V)\Delta p}$ is set by the pulse voltage $V$ and width $\Delta p$. As a consequence, each event contributes $a\,e^{-(T - t_i)/\tau}$ to the state read at time $T$, reduced by a factor $(1 - a)$ for every later event. The state therefore depends on *when* events occurred, not only on how many there were.

Derivations, closed-form results, limiting cases and the I–V model: [docs/2-the-model.md](docs/2-the-model.md)

![Simulated I–V curve](results/iv_curve.png)

*Figure 2. Current–voltage curve of the model, using parameters taken from the literature (threshold 0.75 V, switching slope 10 mV per decade, on/off ratio 10⁵). The model reproduces the pinched hysteresis loop characteristic of memristors.*

## 3. The reservoir

Each event from the camera is sent to one of **512 devices** (a 16 × 16 grid of pixel blocks, with separate devices for brightness increases and decreases). Each device applies the two rules to its own events. All 512 states are read at four moments during each clip, giving 2,048 numbers, and only a linear classifier (softmax regression) is trained on these numbers. The devices themselves are not trained.

```
camera events → encoder → 512 Ag:SiOx devices → read 4 times → linear classifier → class
```

To find out whether the device itself contributes anything, we replaced it with simpler software features while keeping everything else the same: event counts, log counts, the time since the last event, and a *fading counter* that decays like the device but never saturates.

Details: [docs/3-the-reservoir.md](docs/3-the-reservoir.md)

## 4. Results

| Method | Synthetic task (timing only) | CIFAR10-DVS (1,000 clips) |
|---|---|---|
| Event count | 24.5 % | 25.4 % |
| Fading counter (decays, no saturation) | 82.6 % | 29.4 % |
| **Memristor (decays and saturates)** | **91.1 %** | **29.1 %** |
| Time since last event | 93.5 % | 28.1 % |
| *Chance level* | *25 %* | *10 %* |

- **Synthetic task.** The classes differ only in the timing of events. Here, saturation helps clearly: the memristor reaches 91 %, compared with 83 % for the fading counter.
- **Real data.** On CIFAR10-DVS, all methods that keep timing information score between 28 % and 29 %, about three times chance. The differences between them are smaller than the variation between test folds (±2–4 %), so no method can be called better.
- **Choice of τ.** The memristor is the least sensitive to the choice of relaxation time. Using all five values of τ together, it scores 28.8 %, against 25.5 % for the fading counter. This difference is suggestive but within the noise.

Full results and discussion: [docs/4-experiments.md](docs/4-experiments.md). Problems met during the work and how they were handled: [docs/journey.md](docs/journey.md)

## 5. The mathematics in the code

Every calculation in every Python file, written out as equations and listed by file: [docs/5-maths-in-the-code.md](docs/5-maths-in-the-code.md)

## 6. Verifying the model

```bash
python scripts/model_check.py      # 21 checks against closed-form results and an independent implementation
python tests/test_pipeline.py      # 10 tests of the full pipeline
python scripts/iv_curve.py         # regenerates Figure 2
python scripts/01_device_demo.py   # regenerates Figure 1
```

## 7. Running the experiments

```bash
git clone https://github.com/nyro9/ED-Reservoir.git && cd ED-Reservoir
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/02_synthetic_test.py                                        # synthetic task, about 3 minutes
python scripts/04_run_experiment.py --data /path/to/CIFAR10-DVS --max-per-class 100
```

The dataset (about 11 GB) is not included. It can be downloaded from figshare; see [data/README.md](data/README.md).

## 8. Visualisation: Afterglow

The repository also contains **Afterglow**, an interactive program that runs the same device and reservoir code on real clips. It shows the 512 device states rising and decaying as an object moves, lets the user vary the parameters of a single device, and displays the results. It is a visual aid to the model and adds no new results. A guide to every control, with screenshots: [docs/afterglow.md](docs/afterglow.md)

> **Note:** Afterglow is not available online. It runs on your own computer and needs a local setup: Python with the packages in `requirements.txt`, and the CIFAR10-DVS dataset (about 11 GB, see [data/README.md](data/README.md)). If you only want to see what it does, the screenshots in [docs/afterglow.md](docs/afterglow.md) show every view.

To run it after the setup in Section 7:

```bash
streamlit run app/afterglow.py
```

It opens in your web browser at `http://localhost:8501`. Alternatively, the launchers in [`launch/`](launch) set up Python automatically on first use; they require the free [uv](https://docs.astral.sh/uv/) tool to be installed.

![Afterglow](docs/images/hero.png)

## Repository layout

```
reservoir_rc/   device model, encoder, reservoir, comparison features, classifier
scripts/        experiments (01–05), model checks, I–V curve
tests/          automated tests
results/        figures and tables used in the documentation
docs/           the documentation (sections 1–5, journey, Afterglow guide)
app/            Afterglow, the visualisation
launch/         launchers for Afterglow (require uv)
data/           location for the dataset (not included)
```

Per-file documentation: [docs/library](docs/library) and [docs/scripts](docs/scripts). Printable versions: [How it works (PDF)](docs/manuals/Afterglow_How_It_Works.pdf), [Afterglow manual (PDF)](docs/manuals/Afterglow_User_Manual.pdf).

## References

1. R. Midya et al., "Reservoir computing using diffusive memristors," *Advanced Intelligent Systems*, vol. 1, 1900084, 2019.
2. Z. Wang et al., "Memristors with diffusive dynamics as synaptic emulators for neuromorphic computing," *Nature Materials*, vol. 16, pp. 101–108, 2017.
3. C. Du et al., "Reservoir computing using dynamic memristors for temporal information processing," *Nature Communications*, vol. 8, 2204, 2017.
4. X. Lagorce et al., "HOTS: A hierarchy of event-based time-surfaces for pattern recognition," *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 2017.
5. H. Li et al., "CIFAR10-DVS: An event-stream dataset for object classification," *Frontiers in Neuroscience*, vol. 11, 309, 2017.
