"""Afterglow, the interactive model of the Ag:SiOx memristor reservoir.

    streamlit run app/afterglow.py

Opens at http://localhost:8501 and runs only on this machine. Plain words on the page map to the code:
memory length = tau, pulse strength = a, level = w, fading counter = leaky baseline,
time since last flicker = time_surface, mixed memory = *_mix feature sets, reads per clip = n_snapshots.
"""
import paths  # noqa: F401
import streamlit as st
import streamlit.components.v1 as components
import theme
from common import PRODUCT, Context, dataset_index, default_data_path, specks_png
from tabs import compare, device, lab, overview, results

st.set_page_config(page_title=PRODUCT, layout="wide", initial_sidebar_state="collapsed")
th = theme.current()
theme.inject_css(th)

bar_l, bar_t, bar_r = st.columns([5, 1.25, 1], vertical_alignment="bottom")
with bar_t:
    pick = st.segmented_control("Appearance", ["Light", "Dark"], default="Dark" if th.DARK else "Light",
                                key="appearance", label_visibility="collapsed")
    if pick and pick != ("Dark" if th.DARK else "Light"):
        # Streamlit keeps the viewer's theme in the browser; set it and reload so every widget follows
        components.html(f"""<script>
          const w = window.parent;
          w.localStorage.setItem("stActiveTheme-" + w.location.pathname + "-v2", JSON.stringify("{pick}"));
          w.location.reload();
        </script>""", height=0)
bar_l.markdown(f'<div class="mark">{PRODUCT}</div>', unsafe_allow_html=True)
with bar_r.popover("Dataset", width="stretch"):
    data_path = st.text_input("Folder with one zip per class", value=default_data_path(), key="data_path")
    try:
        REFS, LABELS, NAMES = dataset_index(data_path)
        DATA_OK = True
        st.caption(f"{len(NAMES)} classes · {len(REFS):,} clips: " + ", ".join(NAMES))
    except Exception as e:  # noqa: BLE001
        DATA_OK, REFS, LABELS, NAMES = False, [], [], []
        st.caption(f"Nothing found there ({e}).")
st.markdown(f"<style>:root {{ --specks: url(data:image/png;base64,{specks_png(data_path, th.SPECK_RGB)}); }}</style>",
            unsafe_allow_html=True)

ctx = Context(th, data_path, REFS, LABELS, NAMES, DATA_OK)
for page, view in zip(st.tabs(["Overview", "The device", "Side by side", "Results", "Lab"]),
                      (overview, device, compare, results, lab)):
    with page:
        view.render(ctx)
