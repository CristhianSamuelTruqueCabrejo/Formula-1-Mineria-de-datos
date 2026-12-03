"""Presentación de la sustentación: el HTML de la pista con las cifras exportadas por el notebook."""
import json
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

AQUI = Path(__file__).parent
ALTO = 900   # alto del lienzo en píxeles; con F11 (pantalla completa) llena un proyector 1080p

# Sin márgenes de Streamlit: la pista ocupa toda la página
st.markdown("""<style>
  .block-container {padding: 0.4rem 0.6rem 0 0.6rem !important; max-width: 100% !important;}
  footer {display: none;}
</style>""", unsafe_allow_html=True)

datos = AQUI / "datos" / "presentacion.json"
if not datos.exists():
    st.error("Falta datos/presentacion.json: corra entrega_final.ipynb completo (la celda de exportación de la sección 6 lo genera).")
    st.stop()

html = (AQUI / "presentacion.html").read_text(encoding="utf-8")
html = html.replace("/*__DATOS__*/null", datos.read_text(encoding="utf-8"))
html = html.replace("/*__THREE__*/", (AQUI / "vendor" / "three.min.js").read_text(encoding="utf-8"))
components.html(html, height=ALTO, scrolling=False)
