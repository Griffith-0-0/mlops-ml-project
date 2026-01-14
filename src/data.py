# src/data.py
import pandas as pd
from sklearn.datasets import load_iris


def load_dataset(cfg: dict):
    """
    Charge le dataset selon la configuration.

    Baseline: Iris (toujours disponible).
    Extension future: CSV si cfg["data"]["kind"] == "csv".

    Args:
        cfg: Dictionnaire de configuration (depuis train.yaml)

    Returns:
        X: Features (DataFrame pandas)
        y: Target (Series pandas)
    """
    # 1. Lire le paramètre "kind" depuis la config
    kind = cfg["data"].get("kind", "iris")

    # 2. Si kind == "iris" (notre cas pour la baseline)
    if kind == "iris":
        # Charge Iris depuis scikit-learn
        X, y = load_iris(return_X_y=True, as_frame=True)
        return X, y

    # 3. Extension future: charger depuis CSV
    # (ce code ne sera pas exécuté pour la baseline)
    path = cfg["data"]["path"]
    target = cfg["data"]["target"]
    df = pd.read_csv(path)
    y = df[target]
    X = df.drop(columns=[target])
    return X, y