"""Página web del proyecto (F1 · Minería de Datos 2026-3).

Dos páginas: la presentación de la sustentación (un carro recorre la pista y cada parada es una sección)
y el simulador, donde se le meten datos a los dos modelos escogidos en entrega_final.ipynb.

Correr localmente:   streamlit run app.py
"""
import streamlit as st

st.set_page_config(page_title="F1 · riesgo y ritmo antes de la carrera", page_icon="🏁", layout="wide")

pagina = st.navigation(
    [st.Page("presentacion.py", title="Presentación", icon="🏁", default=True),
     st.Page("simulador.py", title="Simulador", icon="🔧", url_path="simulador")],
    position="top",
)
pagina.run()
