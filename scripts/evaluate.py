# scripts/evaluate.py
import json
from pathlib import Path
import joblib
import yaml
from sklearn.metrics import classification_report

from src.data import load_dataset


def load_cfg(path="config/train.yaml"):
    """
    Charge la configuration YAML.

    Args:
        path: Chemin vers le fichier YAML

    Returns:
        dict: Configuration
    """
    return yaml.safe_load(open(path, "r", encoding="utf-8"))


def main():
    """
    Évaluation détaillée du modèle sur toutes les données.
    """

    # ========== ÉTAPE 1 : Configuration ==========
    print("📋 Chargement de la configuration...")
    cfg = load_cfg()
    art_dir = Path(cfg.get("artifacts_dir", "artifacts"))

    # ========== ÉTAPE 2 : Chargement du modèle ==========
    print("\n🔄 Chargement du modèle pré-entraîné...")
    model_path = art_dir / "model.joblib"

    if not model_path.exists():
        raise FileNotFoundError(
            f"❌ Modèle introuvable : {model_path}\n"
            f"   Lancez d'abord : python -m scripts.train"
        )

    model = joblib.load(model_path)
    print(f"✅ Modèle chargé depuis : {model_path}")

    # ========== ÉTAPE 3 : Chargement des données ==========
    print("\n📊 Chargement des données...")
    X, y = load_dataset(cfg)
    print(f"✅ Données chargées : {X.shape[0]} samples")

    # ========== ÉTAPE 4 : Prédictions ==========
    print("\n🔮 Prédictions sur toutes les données...")
    pred = model.predict(X)
    print(f"✅ {len(pred)} prédictions générées")

    # ========== ÉTAPE 5 : Rapport détaillé ==========
    print("\n📈 Génération du rapport de classification...")
    report = classification_report(y, pred, output_dict=True)

    # Sauvegarde
    report_path = art_dir / "report.json"
    json.dump(report, open(report_path, "w"), indent=2)
    print(f"✅ Rapport sauvegardé : {report_path}")

    # Affiche un résumé
    print("\n📊 Résumé par classe :")
    for label, metrics in report.items():
        if label not in ["accuracy", "macro avg", "weighted avg"]:
            print(f"   Classe {label}: precision={metrics['precision']:.3f}, "
                  f"recall={metrics['recall']:.3f}, f1={metrics['f1-score']:.3f}")

    print("\n🎉 Évaluation terminée avec succès !")


if __name__ == "__main__":
    main()