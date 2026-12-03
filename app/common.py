"""Shared constants and helpers: labels, dataset access, image helpers and chart styling."""
import base64
import io
import os
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import streamlit as st
from paths import ROOT
from PIL import Image, ImageDraw

from reservoir_rc.aedat_loader import CLASS_NAMES, find_dataset, load_aedat
from reservoir_rc.encoder import EncoderConfig, encode

PRODUCT = "Afterglow"
CFG = EncoderConfig()
N_CELL = CFG.grid * CFG.grid
NAME = {"memristor": "Memristor", "leaky": "Fading counter", "time_surface": "Time since last flicker",
        "log_counts": "Flicker count (squashed)", "counts": "Flicker count"}
for _k in ("memristor", "leaky", "time_surface"):
    NAME[_k + "_mix"] = NAME[_k] + ", mixed memory"
MEMORY_OPTS = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
STRENGTH_OPTS = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
DEMO_READS = 4
FRAMES = 24


def pct(x, d=0):
    return f"{100 * x:.{d}f}%"


def mem_label(v):
    return f"{100 * v:g}% of the clip"


def family(kind):
    return kind.replace("_mix", "")


@dataclass
class Context:
    """What every tab needs: the theme and the dataset the viewer picked."""
    theme: SimpleNamespace
    data_path: str
    refs: list
    labels: list
    names: list
    data_ok: bool

    @property
    def multi(self):
        return self.data_ok and len(self.names) >= 2


def html(s):
    st.markdown(s, unsafe_allow_html=True)


def show(fig):
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False, "displayModeBar": False})


def style_fig(th, fig, height=340, legend=False):
    fig.update_layout(template="none", font=th.FONT, height=height, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=20, r=20, t=44, b=22),
                      hoverlabel=dict(font_size=12, bgcolor=th.CTRL, bordercolor=th.CTRL_EDGE, font_color=th.INK),
                      showlegend=legend,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                                  font=dict(size=12, color=th.INK2)))
    fig.update_xaxes(showgrid=True, gridcolor=th.GRID, zeroline=False, linecolor=th.AXIS, tickcolor=th.AXIS,
                     title_font=dict(size=12, color=th.INK3))
    fig.update_yaxes(showgrid=True, gridcolor=th.GRID, zeroline=False, linecolor=th.AXIS, tickcolor=th.AXIS,
                     title_font=dict(size=12, color=th.INK3))
    fig.update_annotations(font=dict(size=13, color=th.INK2))
    return fig


def square(fig, row, col, n):
    fig.update_yaxes(autorange="reversed", scaleanchor=f"x{n}" if n > 1 else "x", visible=False, row=row, col=col)
    fig.update_xaxes(visible=False, row=row, col=col)


def facts(items, cols=None):
    cells = "".join(f'<div class="fact"><div class="v">{v}</div><div class="l">{l}</div></div>' for v, l in items)
    html(f'<div class="facts" style="--cols:{cols or len(items)}">{cells}</div>')


def _has_classes(p):
    try:
        return p.is_dir() and any((p / c).is_dir() or (p / f"{c}.zip").is_file() for c in CLASS_NAMES)
    except OSError:
        return False


def _drives():
    out = []
    for base in (Path("/Volumes"), Path("/media"), Path("/run/media")):
        try:
            for d in sorted(base.iterdir()):
                out.append(d)
                if base.name != "Volumes" and d.is_dir():
                    out += sorted(d.iterdir())
        except OSError:
            pass
    if os.name == "nt":
        out += [Path(f"{c}:/") for c in "DEFGHIJKLMNOPQRSTUVWXYZ"]
    return out


def default_data_path():
    """Same drive as the app first, then any attached drive, then the bundled sample."""
    near = [ROOT.parent, ROOT.parent / "CIFAR10-DVS", ROOT / "data" / "CIFAR10-DVS", ROOT / "data" / "sample-10class"]
    for p in near + _drives():
        for q in (p, p / "CIFAR10-DVS"):
            if _has_classes(q):
                return str(q)
    return str(ROOT / "data" / "CIFAR10-DVS")


@st.cache_data(show_spinner=False)
def dataset_index(path):
    refs, labels, names = find_dataset(path)
    return refs, [int(v) for v in labels], names


@st.cache_data(max_entries=24, show_spinner=False)
def load_sample(ref):
    ev = load_aedat(ref)
    o = np.argsort(ev["t"], kind="stable")
    x, y, t, p = (np.asarray(ev[k])[o] for k in ("x", "y", "t", "p"))
    s = encode(x, y, t, p, CFG)
    return {"x": x, "y": y, "dev": s.dev, "t": s.t, "dur_ms": s.duration_us / 1e3, "n": s.n_events}


def grid_img(vec, polarity):
    return np.asarray(vec[polarity * N_CELL:(polarity + 1) * N_CELL]).reshape(CFG.grid, CFG.grid)


def both_img(vec):
    return np.maximum(grid_img(vec, 0), grid_img(vec, 1))


def event_picture(x, y, size=128):
    img = np.zeros((size, size))
    f = 128 // size
    np.add.at(img, (np.asarray(y) // f, np.asarray(x) // f), 1)
    img = np.log1p(img)
    return img / (np.percentile(img[img > 0], 99) if (img > 0).any() else 1)


def pick_spread(n_items, k):
    return np.unique(np.linspace(0, n_items - 1, min(k, n_items)).astype(int))


def squeeze_to_2d(X):
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-9)
    _, _, vt = np.linalg.svd(Xs, full_matrices=False)
    return Xs @ vt[:2].T



@st.cache_data(show_spinner=False)
def specks_png(path, rgb):
    """A 900x600 tile of silver specks drawn from a real clip's events (random if no data)."""
    rng = np.random.default_rng(7)
    try:
        refs, _, _ = dataset_index(path)
        ev = load_aedat(refs[len(refs) // 3])
        k = rng.choice(len(ev["x"]), size=min(5000, len(ev["x"])), replace=False)
        xs, ys = np.asarray(ev["x"])[k] / 127.0, np.asarray(ev["y"])[k] / 127.0
    except Exception:  # noqa: BLE001
        xs, ys = rng.random(4000), rng.random(4000)
    W, H = 900, 600
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    for x, y in zip(xs, ys):
        px, py = (x * 0.62 + 0.19 + rng.normal(0, 0.18)) % 1 * W, (y * 0.62 + 0.19 + rng.normal(0, 0.18)) % 1 * H
        a, r = int(rng.uniform(25, 120)), rng.choice([0.6, 0.9, 1.3])
        d.ellipse([px - r, py - r, px + r, py + r], fill=(*rgb, a))
    buf = io.BytesIO()
    img.save(buf, "PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()
