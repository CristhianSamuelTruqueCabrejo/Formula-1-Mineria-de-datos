"""Simulador de modelos (sección 7 de entrega_final.ipynb).

Los tres mejores modelos de cada objetivo, guardados con joblib por el notebook, predicen al tiempo.
Partes: a · los datos, b · los tres modelos, c · simular un auto, d · qué variables mueven la predicción,
e · cinco casos de la prueba en que no coinciden, f · el caso simulado sobre PCA.
Todas las cifras fijas salen de datos/simulador.json, que escribe la celda 7.7 del notebook.
"""
import json
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

import f1_transformadores  # noqa: F401  (los Pipeline guardados usan el Winsorizador de este módulo)

AQUI = Path(__file__).parent
ROJO, GRIS, AZUL, NARANJA = "#e10600", "#8a8a8a", "#338ced", "#e76624"
COLOR_MODELO = [ROJO, AZUL, NARANJA]          # el modelo 1 (escogido), 2 y 3 de cada objetivo, siempre en ese orden


@st.cache_resource
def cargar():
    sim = json.loads((AQUI / "datos" / "simulador.json").read_text(encoding="utf-8"))
    m_c = [joblib.load(AQUI / "modelos" / s["archivo"]) for s in sim["modelos_dnf"]]
    m_r = [joblib.load(AQUI / "modelos" / s["archivo"]) for s in sim["modelos_ritmo"]]
    pca = joblib.load(AQUI / "modelos" / "pca_caso5.joblib")
    return sim, m_c, m_r, pca


@st.cache_data
def cargar_datos():
    return pd.read_csv(AQUI / "datos" / "participaciones.csv")


SIM, M_C, M_R, PCA5 = cargar()
D = cargar_datos()
PRED, CAMPOS, BASE, CUPO = SIM["predictoras"], SIM["campos"], SIM["base"], SIM["cupo"]
Q = [np.asarray(q) for q in SIM["cuantiles_dnf"]]
N_C = [s["modelo"] for s in SIM["modelos_dnf"]]
N_R = [s["modelo"] for s in SIM["modelos_ritmo"]]
TIPO_DE = D.drop_duplicates("circuito").set_index("circuito")["tipo_circuito"].to_dict()

ETQ = {
    "grid": "Posición de salida", "pos_qualy": "Posición en clasificación",
    "gap_qualy": "% más lento que la pole", "gap_vs_companero": "Gap con el compañero (puntos %)",
    "edad": "Edad (años)", "experiencia": "Carreras disputadas",
    "tasa_dnf_piloto": "Abandonos del piloto, últimas 20 (0–1)", "tasa_acc_piloto": "Accidentes del piloto, últimas 20 (0–1)",
    "ritmo_piloto_prev5": "Ritmo del piloto, últimas 5 carreras (%)", "puntos_piloto": "Puntos del piloto",
    "puntos_escuderia": "Puntos de la escudería", "tasa_mec_escuderia": "Fallas mecánicas de la escudería (0–1)",
    "dnf_esc_temp": "Abandonos de la escudería en la temporada (0–1)", "ritmo_esc_prev3": "Ritmo de la escudería, últimas 3 (%)",
    "gap_esc_prev3": "Gap a la pole de la escudería, últimas 3 (%)", "dnf_circuito_hist": "Abandonos históricos del circuito (0–1)",
    "salida_pitlane": "Sale desde el pit lane", "sin_tiempo_qualy": "Sin tiempo en clasificación", "debutante": "Debutante (sin historial)",
    "escuderia": "Escudería (linaje)", "circuito": "Circuito", "tipo_circuito": "Tipo de circuito",
}
GRUPOS = {
    "Clasificación del sábado": ["pos_qualy", "grid", "gap_qualy", "gap_vs_companero", "sin_tiempo_qualy", "salida_pitlane"],
    "Piloto": ["edad", "experiencia", "debutante", "tasa_dnf_piloto", "tasa_acc_piloto", "ritmo_piloto_prev5", "puntos_piloto"],
    "Escudería": ["escuderia", "puntos_escuderia", "tasa_mec_escuderia", "dnf_esc_temp", "ritmo_esc_prev3", "gap_esc_prev3"],
    "Circuito": ["circuito", "tipo_circuito", "dnf_circuito_hist"],
}


def puntaje(m, X):
    """Probabilidad si el modelo la da; si no (SVM), la función de decisión. Igual que puntaje() del notebook."""
    return m.predict_proba(X)[:, 1] if hasattr(m.named_steps["modelo"], "predict_proba") else m.decision_function(X)


def percentil(k, s):
    """Percentil de riesgo: dónde cae el puntaje entre los puntajes del entrenamiento de ese modelo (hace comparables a los tres)."""
    return np.interp(s, Q[k], np.linspace(0, 100, 201))


def predecir(X):
    """Los seis modelos sobre las filas de X: percentiles de riesgo (3 columnas) y ritmo esperado (3 columnas)."""
    perc = np.column_stack([percentil(k, puntaje(m, X)) for k, m in enumerate(M_C)])
    ritmo = np.column_stack([m.predict(X) for m in M_R])
    return perc, ritmo


def marca_modelo(lista, k):
    s = lista[k]
    if s.get("es_el_mejor"):
        return "mejor media"
    return "escogido" if k == 0 else ""


def fmt(v, col):
    if CAMPOS[col]["tipo"] != "numero":
        return str(v)
    return f"{v:.0f}" if CAMPOS[col].get("entero") else f"{v:.2f}"


# ================================================================== encabezado
st.title("🔧 Simulador de modelos")
st.caption(
    "Minería de Datos · UD Francisco José de Caldas · 2026-3. Los **tres mejores modelos de cada objetivo** "
    f"de la tabla final, guardados con `joblib` por el notebook (sección 7). {SIM['nota']} "
    "Se usa con lo que se sabe el sábado, al terminar la clasificación."
)

# ================================================================== punto de partida (barra lateral)
carreras_todas = D.sort_values(["year", "round"]).drop_duplicates("raceId")
if "anio" not in st.session_state:          # el mismo ejemplo de la sección 7.3 del notebook
    st.session_state.update(modo="Una carrera real", anio=2021, gp="Bahrain Grand Prix", piloto="Lewis Hamilton")


def cargar_caso(c):
    st.session_state.update(modo="Una carrera real", anio=int(c["year"]), gp=c["gran_premio"], piloto=c["piloto"])


with st.sidebar:
    st.header("Punto de partida")
    modo = st.radio("Partir de", ["Una carrera real", "El auto típico"], key="modo",
                    help="El auto típico es la base de la sección 7.4: la mediana de cada número, sin marcas, y la categoría más común.")
    fila = None
    if modo == "Una carrera real":
        anios = sorted(D["year"].unique(), reverse=True)
        if st.session_state.get("anio") not in anios:
            st.session_state["anio"] = anios[0]
        anio = st.selectbox("Temporada", anios, key="anio")
        gps = carreras_todas.loc[carreras_todas["year"] == anio, "gran_premio"].tolist()
        if st.session_state.get("gp") not in gps:
            st.session_state["gp"] = gps[0]
        gp = st.selectbox("Gran premio", gps, key="gp", format_func=lambda g: g.replace(" Grand Prix", ""))
        race_id = int(carreras_todas.loc[(carreras_todas["year"] == anio) & (carreras_todas["gran_premio"] == gp), "raceId"].iloc[0])
        parrilla = D[D["raceId"] == race_id].sort_values("pos_qualy")
        pilotos = parrilla["piloto"].tolist()
        if st.session_state.get("piloto") not in pilotos:
            st.session_state["piloto"] = pilotos[0]
        piloto = st.selectbox("Piloto", pilotos, key="piloto")
        fila = parrilla[parrilla["piloto"] == piloto].iloc[0]
        clave = f"{race_id}-{piloto}"
        st.caption("Temporadas 2003–2020: entrenamiento (respuesta optimista). 2021–2024: prueba (el modelo no las vio).")
    else:
        clave = "base"
    st.divider()
    st.markdown("Cambie los datos en **c · Simular** y vea cómo responden los seis modelos. "
                "Las pestañas **d** y **f** usan el mismo auto.")

# ================================================================== pestañas
ta, tb, tc, td, te, tf, tg = st.tabs(["a · Los datos", "b · Los tres modelos", "c · Simular", "d · Qué mueve la predicción",
                                      "e · Cuando no coinciden", "f · PCA", "Parrilla"])

# ------------------------------------------------------------------ a · los datos
with ta:
    E = SIM["eda"]
    c = st.columns(5)
    for col, etiqueta, valor, detalle in (
            (c[0], "Participaciones", f"{E['registros']:,}", "piloto–carrera"),
            (c[1], "Carreras", f"{E['carreras']}", f"{E['temporadas'][0]}–{E['temporadas'][1]}"),
            (c[2], "Abandonan · 2003–2020", f"{E['dnf_tr']:.1%}", f"entrenamiento · {E['n_tr_c']:,} autos"),
            (c[3], "Abandonan · 2021–2024", f"{E['dnf_te']:.1%}", f"prueba · {E['n_te_c']:,} autos"),
            (c[4], "Ritmo mediano", f"{E['ritmo_mediana']:.2f} %", f"entrenamiento · 90 % bajo {E['ritmo_p90']:.1f} %")):
        col.metric(etiqueta, valor)
        col.caption(detalle)

    g1, g2 = st.columns(2)
    with g1:
        st.markdown("**Riesgo de abandono (`dnf`)**: ¿termina o no?")
        dd = pd.DataFrame({"periodo": ["2003–2020", "2021–2024"], "abandonan (%)": [100 * E["dnf_tr"], 100 * E["dnf_te"]]})
        barras = alt.Chart(dd).encode(x=alt.X("abandonan (%):Q", scale=alt.Scale(domain=[0, 30]), title="abandonan (%)"),
                                      y=alt.Y("periodo:N", title=None), tooltip=["periodo", alt.Tooltip("abandonan (%):Q", format=".1f")])
        st.altair_chart((barras.mark_bar(cornerRadiusEnd=4, size=34, color=ROJO)
                         + barras.mark_text(align="left", dx=6, fontWeight="bold").encode(text=alt.Text("abandonan (%):Q", format=".1f")))
                        .properties(height=130), width="stretch")
        st.caption("Clases desbalanceadas: 1 de cada 5 autos abandona, y cada vez menos (por eso se mide con AP, no con exactitud).")
    with g2:
        st.markdown("**Ritmo de carrera (`ritmo_carrera`)**: % más lento que el auto más rápido")
        h = E["ritmo_hist"]
        hd = pd.DataFrame({"desde": np.linspace(0, 10, len(h) + 1)[:-1], "autos": h})
        hd["hasta"] = hd["desde"] + 10 / len(h)
        st.altair_chart(alt.Chart(hd).mark_bar(color=AZUL, stroke="white", strokeWidth=1).encode(
            x=alt.X("desde:Q", bin="binned", title="ritmo (%) · los de más de 10 % se recortan en 10"), x2="hasta:Q",
            y=alt.Y("autos:Q", title="autos"), tooltip=[alt.Tooltip("desde:Q", format=".2f"), "autos"]).properties(height=170),
            width="stretch")

    st.markdown("#### Las tres variables que más pesan en cada objetivo")
    st.caption("Importancia por permutación del modelo escogido (sección 4 del notebook): cuánto empeora el modelo si se desordena esa variable.")
    v1, v2 = st.columns(2)
    for col, clave_top, titulo, unidad in ((v1, "top_c", "Abandono", "de AP"), (v2, "top_r", "Ritmo", "puntos de MAE")):
        with col:
            st.markdown(f"**{titulo}**")
            for r in E[clave_top]:
                st.markdown(f"- **`{r['variable']}`** ({r['importancia media']:.3f} ± {r['desv. entre folds']:.3f} {unidad}): {r['frase']}")

# ------------------------------------------------------------------ b · los tres modelos
with tb:
    st.markdown("Los tres que se usan en el simulador, con las **mismas cifras de la tabla final** "
                "(validación cruzada k = 5 con 2003–2020, media ± desviación).")
    for titulo, lista, metrica, mayor in (("Riesgo de abandono (`dnf`)", SIM["modelos_dnf"], "AP", True),
                                          ("Ritmo esperado (`ritmo_carrera`)", SIM["modelos_ritmo"], "MAE", False)):
        st.markdown(f"#### {titulo} · {metrica} ({'más alto' if mayor else 'más bajo'} es mejor)")
        tabla = pd.DataFrame([{"": marca_modelo(lista, k), "modelo": s["modelo"], "caso": s["caso_nombre"],
                               "hiperparámetros": s["hiper"], f"{metrica} (CV)": f"{s['media']:.3f} ± {s['desv']:.3f}",
                               "por qué está": s["por_que"],
                               "¿se distingue del mejor?": "es el mejor" if s["es_el_mejor"] else
                               ("sí" if s["distingue_del_mejor"] else "no: bandas traslapadas")} for k, s in enumerate(lista)])
        st.dataframe(tabla, hide_index=True, width="stretch")
        bandas = pd.DataFrame([{"modelo": s["modelo"], "media": s["media"], "lo": s["media"] - s["desv"], "hi": s["media"] + s["desv"]}
                               for s in lista])
        base_ch = alt.Chart(bandas).encode(y=alt.Y("modelo:N", sort=None, title=None),
                                           color=alt.Color("modelo:N", scale=alt.Scale(range=COLOR_MODELO), legend=None))
        st.altair_chart((base_ch.mark_rule(strokeWidth=3).encode(x=alt.X("lo:Q", title=f"{metrica} · media ± 1 desviación",
                                                                           scale=alt.Scale(zero=False)), x2="hi:Q")
                         + base_ch.mark_point(filled=True, size=90).encode(x="media:Q", tooltip=["modelo", alt.Tooltip("media:Q", format=".3f")]))
                        .properties(height=120), width="stretch")
        ning = not any(s["distingue_del_mejor"] for s in lista if not s["es_el_mejor"])
        mejor = next(s for s in lista if s["es_el_mejor"])
        st.info(f"**El mejor por media es {mejor['modelo']} ({mejor['caso_nombre']}).** "
                + ("Pero las tres bandas se traslapan: **la diferencia no es medible**, y el escogido es el más fácil de explicar."
                   if ning else "Al menos uno se distingue de él con diferencia medible."))

# ------------------------------------------------------------------ c · simular
with tc:
    def inicial(col):
        """Valor de partida: el de la carrera escogida (los faltantes, con la base). Dice si cae fuera del rango válido."""
        v = BASE[col] if fila is None or pd.isna(fila[col]) else fila[col]
        info = CAMPOS[col]
        if info["tipo"] == "numero":
            v = float(v)
            return v, not (info["min"] <= v <= info["max"])
        return v, False

    x, fuera = {}, []
    if fila is not None:
        st.subheader(f"{fila['piloto']} · {fila['escuderia']} · {fila['gran_premio']} {fila['year']}")
    else:
        st.subheader("El auto típico (la base de la sección 7.4)")
    cols = st.columns(4)
    for (grupo, variables), col in zip(GRUPOS.items(), cols):
        with col:
            st.markdown(f"**{grupo}**")
            for v in variables:
                info = CAMPOS[v]
                ini, es_raro = inicial(v)
                if es_raro:
                    fuera.append(f"`{v}` = {fmt(ini, v)} (rango válido {fmt(info['min'], v)} a {fmt(info['max'], v)})")
                k = f"{clave}-{v}"
                if info["tipo"] == "numero":
                    lo, hi = min(info["min"], ini), max(info["max"], ini)   # el valor real siempre cabe, aunque sea raro
                    ayuda = f"Rango válido (percentiles 1–99 del entrenamiento): {fmt(lo, v)} a {fmt(hi, v)}."
                    if info.get("entero"):
                        x[v] = st.number_input(ETQ[v], int(round(lo)), int(round(hi)), int(round(ini)), 1, key=k, help=ayuda)
                    else:
                        paso = float(f"{(hi - lo) / 100:.1g}") or 0.01
                        x[v] = st.number_input(ETQ[v], float(lo), float(hi), float(ini), paso, key=k, help=ayuda, format="%.3f")
                elif info["tipo"] == "binaria":
                    x[v] = int(st.checkbox(ETQ[v], bool(ini), key=k))
                else:
                    ops = list(info["opciones"])
                    if v == "tipo_circuito" and fila is None:
                        ini = TIPO_DE.get(x.get("circuito"), ini)
                    if ini not in ops:          # circuito nuevo (no estaba en el entrenamiento)
                        ops = [ini] + ops
                    x[v] = st.selectbox(ETQ[v], ops, ops.index(ini), key=k,
                                        format_func=lambda o, ops0=info["opciones"]: o if o in ops0 else f"{o} (nuevo: «poco frecuente»)")

    X1 = pd.DataFrame([x])[PRED]
    perc1, ritmo1 = predecir(X1)
    perc1, ritmo1 = perc1[0], ritmo1[0]

    # Lugar en la lista de su carrera, para cada modelo: los demás autos con sus datos reales y este con los editados
    en_lista = [None] * 3
    if fila is not None:
        otros = parrilla[parrilla["piloto"] != fila["piloto"]][PRED]
        todos = pd.concat([X1, otros], ignore_index=True)
        for k, m in enumerate(M_C):
            s = puntaje(m, todos)
            en_lista[k] = int((s > s[0]).sum() + 1)

    st.divider()
    st.markdown("#### Riesgo de abandono: los tres modelos")
    st.caption("**Percentil de riesgo**: de cada 100 autos del entrenamiento, cuántos tenían un riesgo menor según ese modelo. "
               "Hace comparables a los tres (cada uno da su puntaje en otra escala).")
    rc = st.columns(3)
    for k in range(3):
        s = SIM["modelos_dnf"][k]
        with rc[k]:
            etiqueta = marca_modelo(SIM["modelos_dnf"], k)
            st.markdown(f"**{s['modelo']}** · caso {s['caso']}" + (f" · _{etiqueta}_" if etiqueta else ""))
            st.metric("percentil de riesgo", f"{perc1[k]:.0f}")
            if en_lista[k] is not None:
                n = len(parrilla)
                if en_lista[k] <= CUPO:
                    st.error(f"Lugar {en_lista[k]} de {n}: **entra en la lista de revisión** (cupo de {CUPO}).")
                else:
                    st.success(f"Lugar {en_lista[k]} de {n}: no entra en la lista (cupo de {CUPO}).")
    st.markdown("#### Ritmo esperado: los tres modelos")
    rr = st.columns(3)
    for k in range(3):
        s = SIM["modelos_ritmo"][k]
        with rr[k]:
            etiqueta = marca_modelo(SIM["modelos_ritmo"], k)
            st.markdown(f"**{s['modelo']}** · caso {s['caso']}" + (f" · _{etiqueta}_" if etiqueta else ""))
            st.metric("% más lento que el más rápido", f"{ritmo1[k]:.2f} %")
            st.caption(f"≈ {ritmo1[k] * 0.9:.2f} s por vuelta en una vuelta de 90 s")
    spread = ritmo1.max() - ritmo1.min()
    st.caption(f"Entre los tres modelos de ritmo hay {spread:.2f} puntos de diferencia; entre los de abandono, "
               f"{perc1.max() - perc1.min():.0f} puntos de percentil. Si la diferencia es grande, mire la pestaña **e**.")

    if fila is not None:
        real_dnf = "abandonó" if fila["dnf"] == 1 else "terminó"
        real_ritmo = "sin ritmo registrado" if pd.isna(fila["ritmo_carrera"]) else f"ritmo real {fila['ritmo_carrera']:.2f} %"
        st.info(f"**Lo que pasó de verdad:** {real_dnf} ({fila['status']}), {real_ritmo}. Si editó los datos, la comparación ya no aplica.")

    avisos = []
    if fuera:
        avisos.append("Valores **fuera del rango válido** (percentiles 1–99 del entrenamiento): " + "; ".join(fuera)
                      + ". Ahí los modelos extrapolan y pueden no coincidir (ver Alonso en la pestaña e).")
    if x["debutante"] or x["experiencia"] < 5:
        avisos.append("Piloto con menos de 5 carreras: sus tasas valen 0 o 1 con muy poca historia, y el ritmo yerra un 25 % más.")
    if x["circuito"] not in CAMPOS["circuito"]["opciones"]:
        avisos.append("Circuito que no estaba en el entrenamiento: los modelos lo tratan como «poco frecuente».")
    if x["escuderia"] in ("Haas", "Pequeño extinto", "Toyota"):
        avisos.append("Escudería con pocos datos: en la lista de abandono, Haas queda casi al azar (sección 8).")
    if fila is not None and fila["year"] <= 2020:
        avisos.append("Carrera del periodo de entrenamiento: la respuesta es optimista.")
    if avisos:
        st.warning("**En qué no creerle aquí:**\n\n- " + "\n- ".join(avisos))

# ------------------------------------------------------------------ d · qué mueve la predicción
with td:
    st.markdown("Se mueve **una variable a la vez**, desde el auto de la pestaña **c**, y se ve cómo cambian los seis modelos.")
    var = st.selectbox("Variable", PRED, PRED.index("gap_qualy"), format_func=lambda v: f"{ETQ[v]}  ·  {v}")
    info = CAMPOS[var]
    if info["tipo"] == "numero":
        valores = np.linspace(info["min"], info["max"], 25)
        if info.get("entero"):
            valores = np.unique(np.round(valores))
    elif info["tipo"] == "binaria":
        valores = np.array([0, 1])
    else:
        valores = np.array(info["opciones"][:12] if var == "circuito" else info["opciones"])
    Xv = pd.concat([X1.assign(**{var: v}) for v in valores], ignore_index=True)
    pv, rv = predecir(Xv)
    larga = []
    for k in range(3):
        larga += [{"valor": v, "modelo": N_C[k], "objetivo": "riesgo (percentil)", "pred": pv[i, k]} for i, v in enumerate(valores)]
        larga += [{"valor": v, "modelo": N_R[k], "objetivo": "ritmo (%)", "pred": rv[i, k]} for i, v in enumerate(valores)]
    L = pd.DataFrame(larga)
    g1, g2 = st.columns(2)
    for col, obj, nombres in ((g1, "riesgo (percentil)", N_C), (g2, "ritmo (%)", N_R)):
        with col:
            datos = L[L["objetivo"] == obj]
            colores = alt.Color("modelo:N", scale=alt.Scale(domain=nombres, range=COLOR_MODELO), legend=alt.Legend(orient="bottom", title=None))
            if info["tipo"] == "numero":
                ch = alt.Chart(datos).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=20)).encode(
                    x=alt.X("valor:Q", title=ETQ[var]), y=alt.Y("pred:Q", title=obj, scale=alt.Scale(zero=False)), color=colores,
                    tooltip=["modelo", alt.Tooltip("valor:Q", format=".2f"), alt.Tooltip("pred:Q", format=".2f")])
                regla = alt.Chart(pd.DataFrame({"x": [float(X1[var].iloc[0])]})).mark_rule(strokeDash=[4, 3], color=GRIS).encode(x="x:Q")
                st.altair_chart((ch + regla).properties(height=280, title=obj), width="stretch")
            else:
                datos = datos.assign(valor=datos["valor"].astype(str))
                ch = alt.Chart(datos).mark_bar(cornerRadiusEnd=3).encode(
                    y=alt.Y("valor:N", title=ETQ[var], sort=None), x=alt.X("pred:Q", title=obj), color=colores,
                    yOffset="modelo:N", tooltip=["modelo", "valor", alt.Tooltip("pred:Q", format=".2f")])
                st.altair_chart(ch.properties(height=max(180, 26 * len(valores)), title=obj), width="stretch")
    dc = pv.max(0) - pv.min(0)
    dr = rv.max(0) - rv.min(0)
    st.info(f"**{ETQ[var]}** mueve el percentil de riesgo entre {dc.min():.0f} y {dc.max():.0f} puntos según el modelo, "
            f"y el ritmo esperado entre {dr.min():.2f} y {dr.max():.2f} puntos, en todo su rango válido. "
            + ("Los tres modelos de riesgo coinciden en la dirección." if len(valores) > 1 and info["tipo"] != "categoria"
               and len({np.sign(pv[-1, k] - pv[0, k]) for k in range(3)}) == 1 else ""))

    st.markdown("#### La tabla del notebook (sección 7.4): desde el auto típico, cada variable de su percentil 10 al 90")
    st.caption("Abandono: cambio en puntos de percentil de riesgo. Ritmo: cambio en puntos de ritmo. "
               "Categóricas: diferencia entre la categoría que da más y la que da menos.")
    S = pd.DataFrame(SIM["sensibilidad"]).set_index("variable")
    S[["desde", "hasta"]] = S[["desde", "hasta"]].map(lambda v: f"{v:.3g}" if isinstance(v, (int, float)) else str(v))
    num_cols = [c for c in S.columns if c not in ("desde", "hasta")]
    S["más grande (abs.)"] = S[[c for c in num_cols if c.startswith("dnf")]].abs().max(axis=1)
    S = S.sort_values("más grande (abs.)", ascending=False).drop(columns="más grande (abs.)")
    st.dataframe(S.style.format({c: "{:+.2f}" for c in num_cols}), width="stretch")
    st.markdown(
        "**Para el negocio:** el riesgo de abandono lo mueve sobre todo la **fiabilidad**: los puntos de la escudería, "
        "el historial de abandonos del circuito, los abandonos de la escudería en la temporada y largar atrás. "
        "Los tres modelos coinciden en eso. El ritmo lo mueve sobre todo **qué tan cerca de la pole clasificó el auto** (`gap_qualy`): "
        "cerca de un cuarto de punto de ritmo por cada punto de gap. Debutante, accidentes recientes y «sin tiempo» casi no mueven nada."
    )

# ------------------------------------------------------------------ e · cuando no coinciden
with te:
    st.markdown("Cinco autos de la **prueba 2021–2024** por objetivo, escogidos porque los tres modelos **no coinciden** "
                "(un solo caso por piloto). ✓ = acertó.")
    st.caption("Abandono: «marcado» = entra en los 3 de mayor riesgo de su carrera según ese modelo. "
               "Ritmo: ✓ = el más cercano al real. «Qué lo mueve» = las variables que, llevadas a su valor típico, más cambian a ese modelo.")
    for titulo, casos, obj in (("Riesgo de abandono", SIM["casos_dnf"], "c"), ("Ritmo esperado", SIM["casos_ritmo"], "r")):
        st.markdown(f"### {titulo}")
        for i, c in enumerate(casos):
            real = c["real"] if obj == "c" else f"{c['real']:.2f} %"
            with st.container(border=True):
                h1, h2 = st.columns([5, 1])
                h1.markdown(f"**{c['piloto']}** · {c['gran_premio']} {c['year']} · {c['escuderia']} · largó {c['grid']} · "
                            f"real: **{real}** ({c['status']})")
                h2.button("Simularlo", key=f"cargar-{obj}-{i}", on_click=cargar_caso, args=(c,),
                          help="Lo carga en la pestaña c como punto de partida.")
                filas = []
                for m in c["modelos"]:
                    dijo = (f"{'marcado' if m['marcado'] else 'no marcado'} (percentil {m['percentil']:.0f})" if obj == "c"
                            else f"{m['prediccion']:.2f} % (error {m['error']:.2f})")
                    filas.append({"modelo": m["modelo"], "dijo": dijo, "acertó": "✓" if m["acerto"] else "",
                                  "qué lo mueve": ", ".join(f"{x['variable']} {x['efecto']:+.2f}" for x in m.get("motivos", []))})
                st.dataframe(pd.DataFrame(filas), hide_index=True, width="stretch")
                st.markdown(f"**Lo raro del registro:** {c['lo_raro']}")
                if c.get("por_que"):
                    st.markdown(f"**Por qué creemos que difieren:** {c['por_que']}")
    st.info("Son casos escogidos **porque** los modelos no coinciden, no una muestra representativa: en la validación cruzada los tres empatan (pestaña b).")

# ------------------------------------------------------------------ f · PCA
with tf:
    P = SIM["pca"]
    n1, n2 = P["nombres"]["CP1"], P["nombres"]["CP2"]
    st.markdown(f"Cada punto es una participación del entrenamiento (2003–2020) sobre los dos primeros componentes de PCA del **caso 5** "
                f"(el mismo PCA de la sección 2, guardado con `joblib`). El rombo amarillo es el auto de la pestaña **c**.")
    color_por = st.radio("Color", ["abandono", "ritmo"], horizontal=True)
    pts = pd.DataFrame(P["puntos"])
    pts["resultado"] = np.where(pts["dnf"] == 1, "abandonó", "terminó")
    yo = PCA5.transform(X1)[0, :2]
    ejes = dict(x=alt.X("cp1:Q", title=f"CP1 · {n1['nombre']} ({P['var'][0]:.0%} de la varianza)"),
                y=alt.Y("cp2:Q", title=f"CP2 · {n2['nombre']} ({P['var'][1]:.0%})"))
    if color_por == "abandono":
        color = alt.Color("resultado:N", scale=alt.Scale(domain=["terminó", "abandonó"], range=[GRIS, ROJO]), legend=alt.Legend(orient="bottom", title=None))
    else:
        color = alt.Color("ritmo:Q", scale=alt.Scale(scheme="blues", domain=[0, 6], clamp=True), legend=alt.Legend(orient="bottom", title="ritmo (%)"))
    nube = alt.Chart(pts).mark_circle(size=14, opacity=0.45).encode(**ejes, color=color,
                                                                      tooltip=["resultado", alt.Tooltip("ritmo:Q", format=".2f")])
    estrella = alt.Chart(pd.DataFrame({"cp1": [yo[0]], "cp2": [yo[1]], "quién": ["el auto simulado"]})).mark_point(
        shape="diamond", size=320, filled=True, color="#ffd400", stroke="black", strokeWidth=1.5).encode(**ejes, tooltip=["quién"])
    st.altair_chart((nube + estrella).properties(height=460), width="stretch")
    m1, m2 = st.columns(2)
    m1.metric(f"CP1 · {n1['nombre']}", f"{yo[0]:+.2f}")
    m1.caption(f"Percentil {100 * (pts['cp1'] < yo[0]).mean():.0f} del entrenamiento. {n1['explicacion']}")
    m2.metric(f"CP2 · {n2['nombre']}", f"{yo[1]:+.2f}")
    m2.caption(f"Percentil {100 * (pts['cp2'] < yo[1]).mean():.0f} del entrenamiento. {n2['explicacion']}")
    st.caption("Hacia la derecha (CP1 alto) los autos van más lejos de la punta: corren más lento y abandonan más. "
               "PCA describe dónde está el auto; los modelos escogidos no usan PCA porque no mejoró ninguno.")

# ------------------------------------------------------------------ parrilla
with tg:
    if fila is None:
        st.info("Escoja una carrera real en la barra lateral para ver toda la parrilla.")
    else:
        st.subheader(f"Parrilla de {fila['gran_premio']} {fila['year']}, con los datos reales de cada auto")
        G = parrilla.copy()
        pg, rg = predecir(G[PRED])
        for k in range(3):
            G[f"riesgo · {N_C[k]}"] = pg[:, k]
            marca = pd.Series(pg[:, k]).rank(ascending=False, method="first").values <= CUPO
            G[f"riesgo · {N_C[k]}"] = [f"{p:.0f}" + (" 🔧" if mk else "") for p, mk in zip(pg[:, k], marca)]
        for k in range(3):
            G[f"ritmo · {N_R[k]}"] = rg[:, k]
        G["real"] = np.where(G["dnf"] == 1, "abandonó · " + G["status"], "terminó")
        cols = (["piloto", "escuderia", "pos_qualy"] + [f"riesgo · {n}" for n in N_C] + [f"ritmo · {n}" for n in N_R]
                + ["ritmo_carrera", "real"])
        st.dataframe(G[cols].rename(columns={"escuderia": "escudería", "pos_qualy": "clasificó", "ritmo_carrera": "ritmo real"}),
                     hide_index=True, width="stretch",
                     column_config={**{f"ritmo · {n}": st.column_config.NumberColumn(format="%.2f") for n in N_R},
                                    "ritmo real": st.column_config.NumberColumn(format="%.2f")})
        st.caption(f"Riesgo = percentil de riesgo; 🔧 = entra en los {CUPO} de mayor riesgo de la carrera para ese modelo.")

st.caption(f"scikit-learn {SIM['sklearn']} · modelos y cifras exportados por la sección 7 de entrega_final.ipynb")
