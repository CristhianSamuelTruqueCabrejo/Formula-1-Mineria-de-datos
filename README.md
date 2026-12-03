# F1 · riesgo de abandono y ritmo esperado (página web)

Página en Streamlit con la presentación de la sustentación y el **simulador de modelos** (sección 7 de `entrega_final.ipynb`):

- **Riesgo de abandono (`dnf`)**: probabilidad de no terminar y lugar en la lista de revisión de esa carrera.
- **Ritmo esperado (`ritmo_carrera`)**: % más lento que el auto más rápido, si no pasa nada en carrera.

El simulador usa los **tres mejores modelos de cada objetivo** de la tabla final (guardados con `joblib`) y tiene las seis partes que pide el enunciado: a · los datos, b · los tres modelos, c · simular un auto (un campo por variable, con rango válido, los tres modelos al tiempo), d · qué variables mueven la predicción, e · cinco casos de la prueba en que no coinciden y f · el auto simulado sobre PCA. Se parte de una carrera real (2003–2024) o del auto típico.

## Archivos

| Archivo | De dónde sale |
|---|---|
| `app.py` | Arranque: las dos páginas (Presentación y Simulador) |
| `presentacion.py`, `presentacion.html` | La presentación de la sustentación: un carro recorre la pista y cada parada es una sección |
| `simulador.py` | El simulador de modelos (partes a–f) |
| `f1_transformadores.py` | El `Winsorizador` (lo usan el notebook y la página) |
| `modelos/modelo_*.joblib`, `modelos/metadatos.json` | Los modelos escogidos: los exporta la última celda de la sección 6 |
| `modelos/sim_*.joblib`, `modelos/pca_caso5.joblib`, `datos/simulador.json` | Los tres mejores de cada objetivo, el PCA del caso 5 y las cifras del simulador: los exporta la sección 7.7 |
| `datos/participaciones.csv`, `datos/presentacion.json` | Los exporta la misma celda (todas las cifras de la presentación salen de aquí) |

**Los modelos se regeneran cada vez que se corre el notebook completo.**

## Correr en el computador

```bash
cd app
pip install -r requirements.txt
streamlit run app.py
```

## Publicarla (Streamlit Community Cloud, gratis)

1. Subir la carpeta `app/` a un repositorio de GitHub (puede ser la raíz del repositorio o una subcarpeta).
2. Entrar a <https://share.streamlit.io> con la cuenta de GitHub → **Create app** → escoger el repositorio, la rama y el archivo `app.py` (o `app/app.py`).
3. En **Advanced settings** escoger **Python 3.12** (o la más nueva disponible).
4. **Deploy**. La página queda en una dirección `https://<nombre>.streamlit.app`.

`scikit-learn` está fijado en `requirements.txt` en la misma versión con la que se guardaron los modelos: si cambia la versión del kernel, hay que actualizar ese número.
