# src/features.py
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.preprocessing import FunctionTransformer


def _clip(X):
    """
    Limite les valeurs entre -3 et +3 (après standardisation).
    Évite les outliers extrêmes.
    """
    return X.clip(-3, 3)


def build_numeric_preprocess():
    """
    Construit un pipeline de prétraitement pour features numériques.

    Étapes (améliorées) :
    1. Imputation : remplace les NaN par la médiane
    2. Standardisation : (x - mean) / std
    3. Clipping : limite les valeurs entre -3 et +3

    Returns:
        Pipeline scikit-learn
    """
    return Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clip", FunctionTransformer(_clip)),  # ← NOUVEAU
    ])