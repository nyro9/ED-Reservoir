"""Results: the newest test, in plain answers and charts."""

import datetime as dt
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from common import NAME, facts, family, html, pct, show, style_fig
from paths import RESULTS
from plotly.subplots import make_subplots


def _series(df, th):
    out = []
    for kind in ("time_surface", "leaky"):
        d = df[df.kind == kind].sort_values("tau")
        if len(d):
            out.append((NAME[kind], th.FAMILY_COLOR[kind], d))
    a_vals = sorted(df.loc[df.kind == "memristor", "a"].dropna().unique())
    ramp = th.MEM_RAMP
    pick = [ramp[i] for i in np.linspace(0, 4, max(1, len(a_vals))).round().astype(int)] if len(a_vals) > 1 else [th.CLAY]
    for a, col in zip(a_vals, pick):
        out.append((f"Memristor, strength {a:g}", col, df[(df.kind == "memristor") & (df.a == a)].sort_values("tau")))
    return out


def _file_label(p):
    cfg_file = p.with_name(p.stem + "_config.json")
    when = dt.datetime.fromtimestamp(p.stat().st_mtime).strftime("%d %b, %H:%M")
    if p.name.startswith("02_"):
        return f"Self-check on made-up data · {when}"
    if cfg_file.exists():
        c = json.loads(cfg_file.read_text())
        return f"{', '.join(c.get('classes', []))} · {c.get('n_files', '?'):,} clips · {when}"
    return f"{p.name} · {when}"


def _answer(a_name, ra, b_name, rb):
    d = ra.test_acc_mean - rb.test_acc_mean
    s = max(ra.test_acc_std, rb.test_acc_std)
    nums = f"{a_name} {pct(ra.test_acc_mean, 1)}, {b_name.lower()} {pct(rb.test_acc_mean, 1)}."
    if abs(d) < s:
        return f"<b>Too close to call.</b> {nums} The gap is smaller than the ±{pct(s, 1)} spread between repeats."
    return f"<b>{'Yes' if d > 0 else 'No'}.</b> {nums} A gap of {pct(abs(d), 1)} points."


def render(ctx):
    th = ctx.theme
    st.markdown("## Results")
    files_ = sorted(list(RESULTS.glob("04_results*.csv")) + list(RESULTS.glob("02_synthetic_results.csv")),
                    key=lambda p: p.stat().st_mtime, reverse=True)
    if not files_:
        html('<div class="body">No tests yet. Run one in <b>Lab</b>.</div>')
    else:
        newest_key = f"pick_{files_[0].name}_{int(files_[0].stat().st_mtime)}"
        pick = st.selectbox("Test", files_, format_func=_file_label, key=newest_key, label_visibility="collapsed")
        df = pd.read_csv(pick)
        for col in ("tau", "a", "test_acc_mean", "test_acc_std", "train_acc_mean"):
            if col in df:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        cfg_file = pick.with_name(pick.stem + "_config.json")
        cfg = json.loads(cfg_file.read_text()) if cfg_file.exists() else {}
        n_cls = len(cfg.get("classes", [])) or (sum(c.startswith("acc_") for c in df.columns) or None)
        chance = 1 / n_cls if n_cls else None
        df["family"] = df.kind.map(family)

        def best(fam):
            d = df[df.family == fam]
            return d.loc[d.test_acc_mean.idxmax()] if len(d) else None

        bm, bl, bt, rl, rc = (best(k) for k in ("memristor", "leaky", "time_surface", "log_counts", "counts"))
        reps = int(df.folds.iloc[0]) if "folds" in df else "?"
        nsamp = int(df.n_samples.iloc[0]) if "n_samples" in df else 0
        items = []
        if bm is not None:
            items.append((pct(bm.test_acc_mean, 1), "memristor, best setting"))
        for row, kind in ((bt, "time_surface"), (bl, "leaky"), (rl, "log_counts")):
            if row is not None:
                items.append((pct(row.test_acc_mean, 1), NAME[kind].lower()))
        if chance:
            items.append((pct(chance), "random guessing"))
        facts(items[:5], cols=len(items[:5]))
        html(f'<div class="note" style="margin-top:12px">{nsamp:,} clips. Each score is the share of clips '
             f'guessed correctly among clips the classifier never saw, averaged over {reps} repeats.</div>')

        if bm is not None:
            qa = []
            if bl is not None:
                qa.append(("Does filling up help?", _answer("Memristor", bm, "Fading counter", bl)))
            if rl is not None:
                qa.append(("Does timing matter at all?", _answer("Memristor", bm, "Flicker count", rl)))
            if bt is not None:
                qa.append(("Does it beat the standard trick?", _answer("Memristor", bm, "Time since last flicker", bt)))
            html('<div class="glass" style="margin-top:30px">' + "".join(
                f'<div class="qa"><div class="q">{q}</div><div class="a">{a}</div></div>' for q, a in qa) + "</div>")

        series = _series(df, th)
        bars = []
        for lab_, col, d in series:
            b = d.loc[d.test_acc_mean.idxmax()]
            bars.append((f"{lab_} · memory {100 * b.tau:g}%", b.test_acc_mean, b.test_acc_std, col))
        for _, r in df[df.kind.str.endswith("_mix")].iterrows():
            extra = f", strength {r.a:g}" if pd.notna(r.a) else ""
            bars.append((NAME[r.kind] + extra, r.test_acc_mean, r.test_acc_std, th.FAMILY_COLOR[family(r.kind)]))
        for row, kind in ((rl, "log_counts"), (rc, "counts")):
            if row is not None:
                bars.append((NAME[kind], row.test_acc_mean, row.test_acc_std, th.FAMILY_COLOR[kind]))
        bars.sort(key=lambda b: b[1])
        st.markdown("### Every method at its best")
        fig = go.Figure(go.Bar(y=[b[0] for b in bars], x=[100 * b[1] for b in bars], orientation="h",
                               marker=dict(color=[b[3] for b in bars], cornerradius=4),
                               hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
        xr = max(100 * b[1] for b in bars)
        fig.add_scatter(x=[100 * b[1] + 0.012 * xr for b in bars], y=[b[0] for b in bars], mode="text",
                        text=[f"{pct(b[1], 1)}  ± {pct(b[2], 1)}" for b in bars], textposition="middle right",
                        textfont=dict(size=12, color=th.INK2), hoverinfo="skip")
        if chance:
            fig.add_vline(x=100 * chance, line=dict(color=th.INK3, width=1, dash="dot"),
                          annotation_text="random guessing", annotation_position="top",
                          annotation_font=dict(size=11, color=th.INK3))
        fig.update_layout(xaxis_ticksuffix="%", xaxis_range=[0, min(112, xr * 1.25)], bargap=0.45)
        fig.update_yaxes(showgrid=False)
        show(style_fig(th, fig, height=max(240, 38 * len(bars) + 70)))
        html('<div class="note">The neutral bars are the memristor, blue the fading counter, amber time since last flicker, '
             'grey plain counts. "Mixed memory" uses devices with all the memory lengths at once, so nothing is '
             'picked using the test clips. Those are the fairest numbers here. For the others, the best memory '
             'length was chosen with the same clips it was tested on: fine for comparing, but slightly '
             'optimistic.</div>')

        with st.expander("Score against memory length"):
            taus = sorted(df.tau.dropna().unique())
            n = max(1, len(series))
            fig = make_subplots(rows=1, cols=n, shared_yaxes=True, subplot_titles=[s[0] for s in series],
                                horizontal_spacing=0.02)
            for j, (label, col, d) in enumerate(series, start=1):
                for lab2, _, other in series:
                    if lab2 != label:
                        fig.add_scatter(x=other.tau, y=100 * other.test_acc_mean, mode="lines",
                                        line=dict(color="#E3E1D9", width=1), hoverinfo="skip", row=1, col=j)
                up, lo = 100 * (d.test_acc_mean + d.test_acc_std), 100 * (d.test_acc_mean - d.test_acc_std)
                fig.add_scatter(x=list(d.tau) + list(d.tau)[::-1], y=list(up) + list(lo)[::-1], fill="toself",
                                fillcolor=col, opacity=0.15, line=dict(width=0), hoverinfo="skip", row=1, col=j)
                fig.add_scatter(x=d.tau, y=100 * d.test_acc_mean, mode="lines+markers", line=dict(color=col, width=2),
                                marker=dict(size=8, line=dict(color=th.BG, width=2)),
                                customdata=np.c_[100 * d.tau],
                                hovertemplate="memory %{customdata[0]:g}%: %{y:.1f}%<extra></extra>", row=1, col=j)
                if rl is not None:
                    fig.add_hline(y=100 * rl.test_acc_mean, line=dict(color=th.GREY1, width=1, dash="dot"), row=1, col=j)
                fig.update_xaxes(type="log", tickvals=taus, ticktext=[f"{100 * t:g}" for t in taus], row=1, col=j)
            fig.update_yaxes(ticksuffix="%", row=1, col=1)
            show(style_fig(th, fig, height=340))
            html('<div class="note">Memory length as % of the clip, along the bottom. Dotted line: flicker count '
                 '(squashed). Faint lines: the other methods, for reference.</div>')

        with st.expander("All numbers"):
            tbl = pd.DataFrame({
                "method": [NAME.get(k, k) for k in df.kind],
                "memory length": [f"{100 * v:g}%" if pd.notna(v) else ("all" if k.endswith("_mix") else "")
                                  for v, k in zip(df.tau, df.kind)],
                "pulse strength": [f"{v:g}" if pd.notna(v) else "" for v in df.a],
                "correct": [pct(v, 1) for v in df.test_acc_mean],
                "± spread": [pct(v, 1) for v in df.test_acc_std],
                "correct on its own training clips": [pct(v, 1) for v in df.train_acc_mean],
                "_sort": df.test_acc_mean})
            st.dataframe(tbl.sort_values("_sort", ascending=False).drop(columns="_sort"), width="stretch",
                         hide_index=True)
        if cfg:
            with st.expander("Exact settings"):
                st.json(cfg)
