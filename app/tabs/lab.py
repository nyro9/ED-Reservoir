"""Lab: run the scripts from the page."""

import os
import shlex
import subprocess
import sys

import streamlit as st
from common import MEMORY_OPTS, STRENGTH_OPTS, html
from paths import RESULTS, ROOT, RUN_LOG


def render(ctx):
    st.markdown("## Lab")
    html('<div class="body">Run the scripts from here. They keep running in the background while you look '
         'at other tabs.</div>')
    st.write("")
    what = st.segmented_control("What to run", ["Classification test", "Memristors on real clips", "Self-check"],
                                default="Classification test", label_visibility="collapsed") or "Classification test"
    cmd = [sys.executable, "-u"]
    ok = True
    if what == "Classification test":
        c = st.columns(3)
        mpc = c[0].number_input("Clips per class (0 = all)", 0, 1000, 100, step=50)
        folds = c[1].selectbox("Repeats", [5, 3, 1], index=0, help="Each repeat trains on some clips and tests on others.")
        workers = c[2].number_input("CPU cores", 1, os.cpu_count() or 8, max(1, (os.cpu_count() or 2) - 1))
        c = st.columns(3)
        taus = c[0].multiselect("Memory lengths", MEMORY_OPTS, default=[0.01, 0.03, 0.1, 0.3, 1.0],
                                format_func=lambda v: f"{100 * v:g}%")
        avals = c[1].multiselect("Pulse strengths", STRENGTH_OPTS, default=[0.01, 0.05, 0.2])
        reads = c[2].selectbox("Reads per clip", [1, 4, 8], index=1,
                               help="Read every method at several moments of the clip, not only at the end. "
                                    "More accurate, roughly 4 times slower.")
        c = st.columns(3)
        mix = c[0].checkbox("Mixed-memory chip", value=True,
                            help="Also test devices with all the memory lengths together.")
        auto_c = c[1].checkbox("Tune the classifier fairly", value=True,
                               help="Picks how cautious the classifier is using training clips only.")
        tag = c[2].text_input("Name (optional)", "")
        with st.expander("Imperfect devices"):
            n1, n2, n3 = st.columns(3)
            c2c = n1.slider("Pulse-to-pulse randomness", 0.0, 0.5, 0.0, 0.05)
            d2d = n2.slider("Device-to-device difference", 0.0, 1.0, 0.0, 0.05)
            rd = n3.slider("Reading noise", 0.0, 0.1, 0.0, 0.005)
            grid = st.selectbox("Grid size", [16, 8, 32], index=0, format_func=lambda g: f"{g} × {g}")
        cmd += ["scripts/04_run_experiment.py", "--data", ctx.data_path, "--folds", str(folds), "--workers", str(int(workers)),
                "--grid", str(grid), "--taus", ",".join(f"{v:g}" for v in sorted(taus)),
                "--a-values", ",".join(f"{v:g}" for v in sorted(avals)), "--n-snapshots", str(reads),
                "--C", "auto" if auto_c else "1"]
        if not mix:
            cmd += ["--no-mix"]
        if mpc:
            cmd += ["--max-per-class", str(int(mpc))]
        for flag, v in (("--sigma-c2c", c2c), ("--sigma-d2d", d2d), ("--sigma-read", rd)):
            if v:
                cmd += [flag, f"{v:g}"]
        if tag:
            cmd += ["--tag", tag.strip().replace(" ", "_")]
        ok = bool(taus) and bool(avals) and ctx.multi
        if ctx.data_ok and not ctx.multi:
            html('<div class="note">Only one class in the dataset folder, so there is nothing to tell apart.</div>')
    elif what == "Memristors on real clips":
        ns = st.number_input("Clips per class to check", 10, 1000, 200, step=50)
        cmd += ["scripts/05_reservoir_on_real_data.py", "--data", ctx.data_path, "--n-stats", str(int(ns))]
        ok = ctx.data_ok
    else:
        cmd += ["scripts/02_synthetic_test.py"]

    with st.expander("Same command for the terminal"):
        st.code(" ".join(shlex.quote(x) for x in ["python"] + cmd[2:]), language="bash", wrap_lines=True)
    proc = st.session_state.get("proc")
    busy = proc is not None and proc.poll() is None
    b1, b2, _ = st.columns([1, 1, 5])
    if b1.button("Run", type="primary", disabled=busy or not ok, width="stretch"):
        RESULTS.mkdir(exist_ok=True)
        logf = open(RUN_LOG, "w")
        st.session_state["proc"] = subprocess.Popen(cmd, cwd=ROOT, stdout=logf, stderr=subprocess.STDOUT,
                                                    env={**os.environ, "PYTHONUNBUFFERED": "1", "MPLBACKEND": "Agg"})
        st.rerun()
    if b2.button("Stop", disabled=not busy, width="stretch"):
        proc.terminate()
        st.rerun()

    @st.fragment(run_every=1.0)
    def live_log():
        p = st.session_state.get("proc")
        if p is None:
            return
        rc_ = p.poll()
        msg = ("Running." if rc_ is None else "Done. The new numbers are in Results." if rc_ == 0
               else "Stopped with an error. The last lines are below.")
        html(f'<div class="note" style="margin:18px 0 8px">{msg}</div>')
        txt = RUN_LOG.read_text(errors="replace") if RUN_LOG.exists() else ""
        st.code("\n".join(txt.splitlines()[-30:]) or "starting…", language="text")

    live_log()
