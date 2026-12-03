"""Overview: the live demo that guesses unseen clips."""

import time

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from common import (
    CFG,
    DEMO_READS,
    FRAMES,
    MEMORY_OPTS,
    STRENGTH_OPTS,
    both_img,
    dataset_index,
    event_picture,
    html,
    load_sample,
    mem_label,
    pct,
    pick_spread,
    show,
    square,
    style_fig,
)
from plotly.subplots import make_subplots

from reservoir_rc.aedat_loader import load_aedat, ref_name
from reservoir_rc.device import AgSiOxParams
from reservoir_rc.encoder import encode
from reservoir_rc.readout import fit_readout
from reservoir_rc.reservoir import AgSiOxReservoir


@st.cache_resource(show_spinner=False)
def trained_reader(path, n_train, mem, strength):
    refs, labels, names = dataset_index(path)
    res = AgSiOxReservoir(CFG.n_channels, AgSiOxParams(tau=mem, a=strength), n_snapshots=DEMO_READS)
    X, y, used = [], [], set()
    for ci in range(len(names)):
        idx = [i for i, l in enumerate(labels) if l == ci]
        for j in pick_spread(len(idx), n_train):
            S = load_aedat(refs[idx[j]])
            s = encode(S["x"], S["y"], S["t"], S["p"], CFG)
            X.append(res.transform(s.dev, s.t, s.t_end))
            y.append(ci)
            used.add(idx[j])
    clf, C = fit_readout(np.array(X), np.array(y), C="auto")
    return clf, used, C


def render(ctx):
    th = ctx.theme
    html('<p class="lede">An event camera sends flickers into 512 simulated silver-glass memristors. '
         'They hold recent movement and slowly let it go. One trained layer reads them and names the object.</p>')

    html('<div class="gap"></div>')
    st.markdown("## Watch it think")

    if not ctx.multi:
        html('<div class="body">Open <b>Dataset</b> at the top right and point it to a folder with two or more '
             'class zips, for example <code>/Volumes/MyDrive</code> on a Mac or <code>E:\\</code> on Windows. Then pick a clip and see what it guesses.</div>')
    else:
        with st.expander("Settings"):
            s1, s2, s3 = st.columns(3)
            n_train = s1.slider("Clips per class it learns from", 10, 150, 30, step=10)
            mem_d = s2.select_slider("Memory length", MEMORY_OPTS, value=0.1, format_func=mem_label, key="d_mem")
            str_d = s3.select_slider("Pulse strength", STRENGTH_OPTS, value=0.05, key="d_str")
        key = (ctx.data_path, n_train, mem_d, str_d)
        if st.session_state.get("reader_key") != key:
            with st.spinner(f"Learning from {n_train * len(ctx.names)} clips. This takes a moment the first time."):
                trained_reader(*key)
            st.session_state["reader_key"] = key
            st.session_state["tally"] = {}
        clf, used, C_used = trained_reader(*key)
        unseen = [i for i in range(len(ctx.refs)) if i not in used]

        c_pick, c_btn, _ = st.columns([1.3, 1, 3])
        want = c_pick.selectbox("Class", ["Any"] + ctx.names, label_visibility="collapsed")
        pool = [i for i in unseen if want == "Any" or ctx.names[ctx.labels[i]] == want] or unseen
        if c_btn.button("Show another clip", type="primary") or st.session_state.get("demo_idx") not in pool:
            st.session_state["demo_idx"] = int(np.random.default_rng().choice(pool))
        idx = st.session_state["demo_idx"]
        S = load_sample(ctx.refs[idx])
        Pd = AgSiOxParams(tau=float(mem_d), a=float(str_d))

        t0 = time.perf_counter()
        feat = AgSiOxReservoir(CFG.n_channels, Pd, n_snapshots=DEMO_READS).transform(S["dev"], S["t"], 1.0)
        proba = clf.predict_proba(feat[None, :])[0]
        ms = (time.perf_counter() - t0) * 1e3
        guess, truth = int(np.argmax(proba)), ctx.labels[idx]
        tally = st.session_state.setdefault("tally", {})
        tally[idx] = guess == truth

        # playback frames
        W = AgSiOxReservoir(CFG.n_channels, Pd, n_snapshots=FRAMES).transform(S["dev"], S["t"], 1.0)
        W = W.reshape(FRAMES, CFG.n_channels)
        slot = np.minimum((S["t"] * FRAMES).astype(int), FRAMES - 1)
        cam = [event_picture(S["x"][slot == k], S["y"][slot == k], 64) for k in range(FRAMES)]
        mem = [both_img(W[k]) for k in range(FRAMES)]
        times = [(k + 1) / FRAMES * S["dur_ms"] for k in range(FRAMES)]
        start = int(np.argmax(np.bincount(slot, minlength=FRAMES)))   # open on the busiest moment

        c_vis, c_out = st.columns([1.75, 1], gap="large")
        with c_vis:
            fig = make_subplots(1, 2, subplot_titles=("What the camera reports", "What the memristors hold"),
                                horizontal_spacing=0.05)
            fig.add_trace(go.Heatmap(z=cam[start], colorscale=th.INK_SCALE, zmin=0, zmax=1, showscale=False,
                                     hoverinfo="skip"), 1, 1)
            fig.add_trace(go.Heatmap(z=mem[start], colorscale=th.CLAY_SCALE, xgap=2, ygap=2, zmin=0, zmax=1, showscale=False,
                                     hovertemplate="level %{z:.2f}<extra></extra>"), 1, 2)
            fig.frames = [go.Frame(data=[go.Heatmap(z=cam[k]), go.Heatmap(z=mem[k])], traces=[0, 1], name=str(k))
                          for k in range(FRAMES)]
            square(fig, 1, 1, 1)
            square(fig, 1, 2, 2)
            play = dict(frame=dict(duration=120, redraw=True), transition=dict(duration=0), mode="immediate")
            fig.update_layout(
                updatemenus=[dict(type="buttons", showactive=False, x=0, y=-0.04, xanchor="left", yanchor="top",
                                  direction="right", pad=dict(t=0, r=8), bgcolor=th.CTRL, bordercolor=th.CTRL_EDGE,
                                  font=dict(size=12, color=th.INK),
                                  buttons=[dict(label="  Play  ", method="animate",
                                                args=[[str(k) for k in range(FRAMES)], play])])],
                sliders=[dict(active=start, x=0.11, len=0.85, y=-0.01, yanchor="top", pad=dict(t=0, b=0),
                              bgcolor=th.CTRL_EDGE, bordercolor=th.CTRL_EDGE, activebgcolor=th.INK, tickcolor=th.CTRL_EDGE, ticklen=0,
                              font=dict(size=1, color="rgba(0,0,0,0)"),
                              currentvalue=dict(visible=True, prefix="", xanchor="right",
                                                font=dict(size=12, color=th.INK3)),
                              steps=[dict(method="animate", label=f"{times[k]:,.0f} ms",
                                          args=[[str(k)], dict(frame=dict(duration=0, redraw=True),
                                                               mode="immediate")]) for k in range(FRAMES)])])
            style_fig(th, fig, height=430)
            fig.update_layout(margin=dict(l=18, r=18, t=40, b=60))
            show(fig)
            html(f'<div class="note">Press Play. On the left, each frame is the flickers in that moment. On the '
                 f'right, squares glow when flickers arrive and fade when they stop: that fading is the memory. '
                 f'Clip <code>{ref_name(ctx.refs[idx])}</code>, {S["n"]:,} flickers over {S["dur_ms"] / 1000:.2f} s.</div>')

        with c_out:
            right = guess == truth
            rows = "".join(
                f'<div class="prob{" top" if i == guess else ""}"><div class="name">{ctx.names[i]}</div>'
                f'<div class="track"><div class="fill" style="width:{100 * proba[i]:.1f}%"></div></div>'
                f'<div class="p">{100 * proba[i]:.0f}%</div></div>'
                for i in np.argsort(-proba))
            n_seen, n_right = len(tally), sum(tally.values())
            html(f"""
            <div class="glass" style="margin-top:28px">
              <div class="guess-label">Its guess</div>
              <div class="guess">{ctx.names[guess]}</div>
              <div class="verdict">{"<b>Correct.</b>" if right else "<b>Not this time.</b>"}
                It was {"an" if ctx.names[truth][0] in "aeiou" else "a"} {ctx.names[truth]}.</div>
              {rows}
              <div class="note" style="margin-top:26px">Read in {ms:.0f} ms. The memristors were never trained.
              Only the last layer was, on {n_train} clips per class, and this clip was not one of them.</div>
              <div class="note" style="margin-top:10px">This session: {n_right} right out of {n_seen}.
              Random guessing would get about {pct(1 / len(ctx.names))}.</div>
            </div>""")

