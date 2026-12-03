"""Transformadores propios del proyecto.

Viven en un módulo aparte (y no dentro del notebook) para que los Pipeline guardados con joblib
se puedan cargar en la página web: al cargar un modelo, Python necesita importar esta clase.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class Winsorizador(BaseEstimator, TransformerMixin):
    """Recorta cada columna en su percentil q, aprendido solo con los datos que recibe en fit (el fold de entrenamiento)."""

    def __init__(self, q=0.99):
        self.q = q

    def fit(self, X, y=None):
        self.limite_ = np.nanquantile(np.asarray(X, dtype=float), self.q, axis=0)
        return self

    def transform(self, X):
        return np.minimum(np.asarray(X, dtype=float), self.limite_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)
