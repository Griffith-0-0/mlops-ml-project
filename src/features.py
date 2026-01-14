# src/features.py
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer


def build_numeric_preprocess():
    """
    Construit un pipeline de prétraitement pour features numériques.

    Étapes (baseline) :
    1. Imputation : remplace les NaN par la médiane
    2. Standardisation : (x - mean) / std

    Returns:
        Pipeline scikit-learn
    """
    return Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])