# src/model.py
from sklearn.linear_model import LogisticRegression


def build_model(cfg: dict):
    """
    Construit le modèle ML selon la configuration.

    Baseline : LogisticRegression uniquement.
    Extension future : ajouter d'autres modèles (RandomForest, etc.)

    Args:
        cfg: Dictionnaire de configuration (depuis train.yaml)

    Returns:
        Modèle scikit-learn non entraîné

    Raises:
        ValueError: Si le modèle demandé n'est pas supporté
    """
    # 1. Lire le nom du modèle depuis la config
    name = cfg["model"].get("name", "logistic_regression")

    # 2. Vérifier qu'on supporte ce modèle (baseline)
    if name != "logistic_regression":
        raise ValueError(f"Model not supported in baseline: {name}")

    # 3. Lire les hyperparamètres depuis la config
    max_iter = int(cfg["model"].get("max_iter", 2000))

    # 4. Construire et retourner le modèle
    return LogisticRegression(max_iter=max_iter)