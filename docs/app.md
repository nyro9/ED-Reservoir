# Afterglow: the interactive model

## Start it
```bash
cd ED-Reservoir
source .venv/bin/activate
pip install -r requirements.txt        # first time only
streamlit run app/afterglow.py
```
It opens at **http://localhost:8501** and runs only on this computer. Stop it with `Ctrl + C`.
On a laptop without Python, use the double-click launchers in `launch/` instead (see `launch/READ ME FIRST.txt`).

**Dataset** (top right) finds the clips by itself: next to the project on the same drive first, then any attached drive, then `data/`. Every tab uses it.


## Design: darkroom glass (dark) and lightbox (light)
Switch with **Light / Dark** at the top right; until it's used, the app follows the computer's appearance. The switch saves Streamlit's own theme choice in the browser and reloads, so every widget follows. Dark mode is the darkroom below; light mode is a lightbox, where the memristors fill dark on a light page, like film negatives. The background specks are still (no motion), and nothing glows.

- **Page:** deep charcoal, like a darkroom. Behind everything, a faint still field of specks: real events from one of the clips, drawn once with Pillow (`specks_png`).
- **Panels:** smoked, frosted glass (translucent, blurred, thin silver edge) for charts, the guess card, the questions and the settings.
- **Memristors:** drawn as small glass tiles (2 px gaps) that glow from dark to white as they fill.
- **One colour:** a warm red darkroom safelight `#F2553B`, used only for the guess. Everything else is silver.
- **Side by side:** the "one clip each" view sits on a black film strip with sprocket holes, like a contact sheet.
- **Type:** Hanken Grotesk, sentence case.

| Colour | Means |
|---|---|
| silver / white | memristor (brighter = stronger pulse strength) |
| blue `#5F8BD6` | fading counter |
| amber `#B9821E` | time since last flicker |
| greys | flicker counts |
| red `#F2553B` | the guess (nothing else) |

The class colours on the dot map (blue, teal, amber, rose, lavender) pass the colour-blindness and contrast checks on the charcoal background. To rename the product, change `PRODUCT` in `app/common.py`.

## Terms on the page and names in the code
| On the page | In the code |
|---|---|
| flickers | DVS events |
| memristor | Ag:SiOx volatile memristor (reservoir node) |
| memory length | τ (relaxation time, % of the clip) |
| pulse strength | `a` (per-pulse increment) |
| level (0 empty, 1 full) | state `w` |
| fading counter | leaky integrator baseline |
| time since last flicker | exponential time-surface baseline (HOTS) |
| flicker count (squashed) | `log_counts` |
| mixed memory | `*_mix` feature sets: all τ together |
| reads per clip | `--n-snapshots` |
| tune the classifier fairly | `--C auto` (nested CV) |
| correct on clips it never saw | cross-validated test accuracy |
| ± spread | std over CV folds |

## The five tabs

### Overview
The headline, the four steps (flickers → grid → memristors → guess), and the main demo, **Watch it think**:
- It trains the readout once on N clips per class (default 30, set under Settings) with the fair auto-tuning, reading the memristors 4 times per clip.
- **Show another clip** picks a clip that was **not** in that training set. The left panel shows the camera's flickers frame by frame; the right panel shows the 16×16 memristor levels glowing and fading. **Play** animates both in sync. The view opens on the busiest moment.
- On the right: its guess, how sure it is for every class, whether it was right, how long the read took, and a running "right out of N this session" against random guessing.
- At the bottom: three facts. Once a real test exists, the third shows the best memristor score from the newest result.

### The device
One memristor, four sliders, one curve, next to a dotted "if it could never fill up" curve. The gap between them is the nonlinearity. Below it is the 16-pattern test from Midya et al. 2019.

### Side by side
One clip per class with its memristor picture, a "what sets each class apart" map (orange busier, blue quieter than the other classes), and the dot map with a switch between methods.

### Results
Pick a test, newest first. You get the headline numbers, three plain questions with answers ("Too close to call" when the gap is inside the spread), every method at its best, score against memory length, and all numbers. Mixed-memory rows appear when the test included them; they are the fairest numbers because no memory length is chosen using the test clips.

### Lab
Run the classification test, script 05 or the self-check in the background. New options: **Reads per clip**, **Mixed-memory chip**, **Tune the classifier fairly** (all on by default), plus imperfect devices. The terminal command is under "Same command for the terminal".

## How it's built
| File | What it holds |
|---|---|
| `app/afterglow.py` | the entry point: page setup, top bar, dataset picker, tabs |
| `app/theme.py` | colour tokens for both looks and the page CSS, rebuilt on every run so the Light / Dark switch works |
| `app/common.py` | labels, dataset access, image helpers, chart styling, and the `Context` every tab receives |
| `app/paths.py` | project paths; makes `reservoir_rc` importable |
| `app/tabs/*.py` | one module per tab (`overview`, `device`, `compare`, `results`, `lab`), each with `render(ctx)` |

- **Streamlit** builds the page from Python; **Plotly** draws the charts, including the frame animation (client-side, so Play is smooth).
- **Custom CSS** lives in `theme.py`. `.streamlit/config.toml` sets the base theme.
- **Caching.** Finding clips, loading a clip and class comparisons use `st.cache_data`. The trained demo reader uses `st.cache_resource`, so it trains once per setting.
- **No duplicated physics.** The app imports the same `reservoir_rc` modules as the scripts.
- **Background runs** use `subprocess.Popen` with a log file; a fragment re-reads it every second.

## Limitations
- The demo trains on few clips (30 per class by default), so its guesses are weaker than a full run. More clips per class under Settings means better guesses and a slower first load.
- "Read in N ms" is the simulation on a laptop. It is not a measurement of a real chip.
- The dot map is a 2-D shadow of 512+ numbers. The real comparison is in Results.
