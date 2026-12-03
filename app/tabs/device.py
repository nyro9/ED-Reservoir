"""The device: one memristor, and the 16-pattern test."""


import numpy as np
import plotly.graph_objects as go
import streamlit as st
from common import facts, html, show, style_fig

from reservoir_rc.device import AgSiOxParams, simulate_trace, state_after_pattern


def render(ctx):
    th = ctx.theme
    st.markdown("## One memristor")
    html('<div class="body">A thin layer of glass with a little silver in it. A pulse pulls the silver into a '
         'bridge and the device conducts. When the pulses stop, the silver drifts apart and the device '
         'switches itself off. The bridge is the memory; the drifting apart is the forgetting. And it can only '
         'fill up so far, so a burst of pulses counts for less than you would expect.</div>')
    st.write("")
    c = st.columns(4)
    mem_us = c[0].slider("Memory length (µs)", 10, 1000, 100, step=10)
    strength = c[1].slider("Pulse strength", 0.01, 1.0, 0.30, step=0.01)
    n_pulses = c[2].slider("Pulses", 1, 60, 10)
    gap_us = c[3].slider("Gap between pulses (µs)", 1, 300, 20)
    P = AgSiOxParams(tau=float(mem_us), a=float(strength))
    pulses = 50.0 + gap_us * np.arange(n_pulses)
    t_end = float(pulses[-1] + 4 * mem_us)
    t, w = simulate_trace(pulses, t_end, P, n_points=2500)
    d_t = t[:, None] - pulses[None, :]
    lin = (strength * np.exp(-np.clip(d_t, 0, None) / mem_us) * (d_t >= 0)).sum(1)
    i_last = np.searchsorted(t, pulses[-1], side="right") - 1

    fig = go.Figure()
    fig.add_scatter(x=t, y=lin, name="If it could never fill up", line=dict(color=th.INK3, width=1.4, dash="dot"),
                    hovertemplate="%{y:.2f}")
    fig.add_scatter(x=t, y=w, name="Memristor", line=dict(color=th.CLAY, width=2.4), hovertemplate="%{y:.2f}")
    fig.add_hline(y=1.0, line=dict(color=th.LINE, width=1))
    fig.update_layout(hovermode="x unified", xaxis_title="time (µs)", yaxis_title="level (0 empty, 1 full)")
    show(style_fig(th, fig, height=360, legend=True))
    facts([(f"{w.max():.2f}", "highest level reached"),
           (f"{w[np.searchsorted(t, min(pulses[-1] + mem_us, t_end))]:.2f}", "left one memory length later"),
           (f"{w[i_last] / lin[i_last]:.2f}" if lin[i_last] > 0 else "–",
            "how much of the input it kept (1.00 means it never filled up)")])
    html('<div class="note" style="margin-top:14px">A memory length of about 100 µs is roughly what the real '
         'silver device does (Midya et al. 2019). Treat it as a ballpark, not a measurement.</div>')

    st.markdown("### Can it tell patterns apart?")
    html('<div class="body">Sixteen patterns of four time slots. 1 is a pulse, 0 is silence. Each bar is the '
         'level read just after the last slot. Different heights mean the device tells the patterns apart, '
         'with no training at all.</div>')
    slot = st.slider("Slot length (µs)", 10, 300, 100, step=10)
    pats = [format(i, "04b") for i in range(16)]
    vals = [state_after_pattern(b, slot=float(slot), params=P, read_delay=slot * 1.05) for b in pats]
    gaps = np.diff(sorted(vals))
    fig = go.Figure(go.Bar(x=pats, y=vals, marker=dict(color=th.CLAY, cornerradius=4),
                           hovertemplate="%{x}: level %{y:.3f}<extra></extra>"))
    fig.update_layout(xaxis_title="pattern (first slot on the left)", yaxis_title="level when read", bargap=0.35,
                      xaxis_type="category")
    fig.update_xaxes(showgrid=False)
    show(style_fig(th, fig, height=300))
    html(f'<div class="note">The two closest patterns differ by {gaps.min():.3f}. A real chip has to read '
         f'more precisely than that.</div>')
