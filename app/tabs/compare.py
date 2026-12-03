"""Side by side: every class through the memristors."""


import numpy as np
import plotly.graph_objects as go
import streamlit as st
from common import (
    CFG,
    MEMORY_OPTS,
    NAME,
    STRENGTH_OPTS,
    both_img,
    dataset_index,
    event_picture,
    html,
    mem_label,
    pick_spread,
    show,
    square,
    squeeze_to_2d,
    style_fig,
)
from plotly.subplots import make_subplots

from reservoir_rc import baselines
from reservoir_rc.aedat_loader import load_aedat, ref_name
from reservoir_rc.device import AgSiOxParams
from reservoir_rc.encoder import encode
from reservoir_rc.reservoir import AgSiOxReservoir


@st.cache_data(max_entries=6, show_spinner=False)
def class_features(path, n_per_class, mem, strength):
    refs, labels, names = dataset_index(path)
    res = AgSiOxReservoir(CFG.n_channels, AgSiOxParams(tau=mem, a=strength))
    feats = {k: [] for k in ("memristor", "leaky", "time_surface", "log_counts")}
    lab, files, examples = [], [], {}
    for ci, cname in enumerate(names):
        crefs = [r for r, l in zip(refs, labels) if l == ci]
        for j in pick_spread(len(crefs), n_per_class):
            ev = load_aedat(crefs[j])
            s = encode(ev["x"], ev["y"], ev["t"], ev["p"], CFG)
            m = res.transform(s.dev, s.t, s.t_end)
            feats["memristor"].append(m)
            feats["leaky"].append(baselines.leaky_integrator(s.dev, s.t, CFG.n_channels, mem, s.t_end))
            feats["time_surface"].append(baselines.time_surface(s.dev, s.t, CFG.n_channels, mem, s.t_end))
            feats["log_counts"].append(baselines.log_counts(s.dev, CFG.n_channels))
            lab.append(ci)
            files.append(ref_name(crefs[j]))
            if cname not in examples:
                examples[cname] = (event_picture(ev["x"], ev["y"]), m)
    return {k: np.array(v) for k, v in feats.items()}, np.array(lab), files, names, examples


def render(ctx):
    th = ctx.theme
    st.markdown("## Every class, side by side")
    html('<div class="body">One clip from every class, what the memristors make of it, and what makes each '
         'class different from the rest.</div>')
    if not ctx.multi:
        html('<div class="note" style="margin-top:18px">Needs at least two classes. Open <b>Dataset</b> at the '
             'top right.</div>')
    else:
        with st.expander("Settings"):
            c = st.columns(3)
            n_per = c[0].slider("Clips per class", 5, 100, 20, step=5)
            mem3 = c[1].select_slider("Memory length", MEMORY_OPTS, value=0.1, format_func=mem_label, key="c_mem")
            str3 = c[2].select_slider("Pulse strength", STRENGTH_OPTS, value=0.05, key="c_str")
        with st.spinner("Running the memristors on every class…"):
            feats, lab, files, names3, examples = class_features(ctx.data_path, n_per, mem3, str3)
        ncls = len(names3)
        h = int(min(820, max(360, 2 * 1050 / ncls + 60)))

        st.markdown("### One clip each")
        fig = make_subplots(rows=2, cols=ncls, subplot_titles=[n.capitalize() for n in names3],
                            vertical_spacing=0.03, horizontal_spacing=0.02)
        for j, n in enumerate(names3, start=1):
            pic, mvec = examples[n]
            fig.add_trace(go.Heatmap(z=pic, colorscale=th.INK_SCALE, zmin=0, zmax=1, showscale=False,
                                     hoverinfo="skip"), 1, j)
            fig.add_trace(go.Heatmap(z=both_img(mvec), colorscale=th.CLAY_SCALE, xgap=2, ygap=2, zmin=0, zmax=1, showscale=False,
                                     hovertemplate="level %{z:.2f}<extra></extra>"), 2, j)
            square(fig, 1, j, j)
            square(fig, 2, j, ncls + j)
        with st.container(key="contact"):
            show(style_fig(th, fig, height=h))
        html('<div class="note">Top: every flicker in the clip. Bottom: the memristor levels at the end.</div>')

        M = feats["memristor"]
        avg = {n: both_img(M[lab == i].mean(0)) for i, n in enumerate(names3)}
        overall = np.mean([avg[n] for n in names3], axis=0)
        lim = max(np.abs(avg[n] - overall).max() for n in names3) or 1
        st.markdown("### What sets each class apart")
        fig = make_subplots(rows=1, cols=ncls, subplot_titles=[n.capitalize() for n in names3],
                            horizontal_spacing=0.02)
        for j, n in enumerate(names3, start=1):
            fig.add_trace(go.Heatmap(z=avg[n] - overall, colorscale=th.DIVERGING, xgap=2, ygap=2, zmin=-lim, zmax=lim,
                                     showscale=False,
                                     hovertemplate="%{z:+.2f} vs the other classes<extra></extra>"), 1, j)
            square(fig, 1, j, j)
        show(style_fig(th, fig, height=int(h / 2) + 20))
        html(f'<div class="note">Average over {n_per} clips per class. Strong: busier than the other classes. '
             f'Blue: quieter. Faint: no difference.</div>')

        st.markdown("### Can the classes be told apart?")
        html('<div class="body">Every dot is one clip, squeezed from 512 numbers down to two. Tight groups of '
             'one colour are easy to recognise. Switch the method to compare.</div>')
        method = st.segmented_control("Method", ["memristor", "leaky", "time_surface", "log_counts"],
                                      default="memristor", format_func=lambda k: NAME[k],
                                      label_visibility="collapsed") or "memristor"
        xy = squeeze_to_2d(feats[method])
        symbols = ["circle", "square", "diamond", "triangle-up", "x"]
        fig = go.Figure()
        for i, n in enumerate(names3):
            sel = lab == i
            fig.add_scatter(x=xy[sel, 0], y=xy[sel, 1], mode="markers", name=n.capitalize(),
                            marker=dict(color=th.CLASS_COLORS[i % 5], size=9, symbol=symbols[(i // 5) % 5],
                                        line=dict(color=th.BG, width=1.5)),
                            text=[files[q] for q in np.flatnonzero(sel)],
                            hovertemplate="%{text}<extra>" + n + "</extra>")
        fig.update_xaxes(showticklabels=False, title=None)
        fig.update_yaxes(showticklabels=False, title=None)
        show(style_fig(th, fig, height=460, legend=True))
        html('<div class="note">A flat picture of something with 512 dimensions, so read it as a hint. '
             'The real comparison is in Results.</div>')
