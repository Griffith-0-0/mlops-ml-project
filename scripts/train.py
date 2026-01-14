# scripts/train.py
import json
from pathlib import Path
import yaml
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.pipeline import Pipeline

# Imports depuis nos modules
from src.data import load_dataset
from src.features import build_numeric_preprocess
from src.model import build_model

def load_cfg(path="config/train.yaml"):
    """
    Charge la configuration YAML.

    Args:
        path: Chemin vers le fichier YAML

    Returns:
        dict: Configuration
    """
    return yaml.safe_load(open(path, "r", encoding="utf-8"))
#----------------------------------------------------------------------

def save_confusion_matrix(y_true, y_pred, out_path: Path):
    """
    Génère et sauvegarde une visualisation de la matrice de confusion.

    Args:
        y_true: Vraies étiquettes
        y_pred: Prédictions du modèle
        out_path: Chemin de sortie (ex: artifacts/confusion_matrix.png)
    """
    # Calcule la matrice de confusion
    cm = confusion_matrix(y_true, y_pred)

    # Crée la figure
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, cmap='Blues')
    plt.title("Confusion Matrix")
    plt.xlabel("Pred")
    plt.ylabel("True")

    # Ajoute les valeurs dans chaque case
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]),
                     ha="center", va="center")

    # Sauvegarde
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
# ----------------------------------------------------------------------


def main():
    """
    Pipeline complet d'entraînement ML.
    """

    # ========== ÉTAPE 1 : Configuration ==========
    print("📋 Chargement de la configuration...")
    cfg = load_cfg()

    # Crée le dossier artifacts/ s'il n'existe pas
    art_dir = Path(cfg.get("artifacts_dir", "artifacts"))
    art_dir.mkdir(exist_ok=True)
    print(f"✅ Dossier artifacts: {art_dir}")

    # ========== ÉTAPE 2 : Chargement des données ==========
    print("\n📊 Chargement des données...")
    X, y = load_dataset(cfg)
    print(f"✅ Données chargées: X shape = {X.shape}, y shape = {y.shape}")

    # ========== ÉTAPE 3 : Split train/test ==========
    print("\n✂️  Split train/test...")
    Xtr, Xte, ytr, yte = train_test_split(
        X, y,
        test_size=float(cfg["split"]["test_size"]),
        random_state=int(cfg["split"]["random_state"]),
        stratify=y  # Important : garde les proportions de classes
    )
    print(f"✅ Train: {Xtr.shape[0]} samples, Test: {Xte.shape[0]} samples")

    # ========== ÉTAPE 4 : Construction du pipeline ==========
    print("\n🔧 Construction du pipeline ML...")
    preprocess = build_numeric_preprocess()
    model = build_model(cfg)

    # Pipeline complet : preprocessing + modèle
    pipe = Pipeline(steps=[
        ("preprocess", preprocess),
        ("model", model),
    ])
    print("✅ Pipeline construit")

    # ========== ÉTAPE 5 : Entraînement ==========
    print("\n🚀 Entraînement du modèle...")
    pipe.fit(Xtr, ytr)
    print("✅ Entraînement terminé")

    # ========== ÉTAPE 6 : Prédictions sur test ==========
    print("\n🔮 Prédictions sur le jeu de test...")
    pred = pipe.predict(Xte)
    print(f"✅ {len(pred)} prédictions générées")

    # ========== ÉTAPE 7 : Calcul des métriques ==========
    print("\n📈 Calcul des métriques...")
    acc = float(accuracy_score(yte, pred))
    f1 = float(f1_score(yte, pred, average="macro"))

    print(f"✅ Accuracy: {acc:.4f}")
    print(f"✅ F1-score (macro): {f1:.4f}")

    # ========== ÉTAPE 8 : Sauvegarde des artefacts ==========
    print("\n💾 Sauvegarde des artefacts...")

    # 1. Sauvegarder le modèle
    joblib.dump(pipe, art_dir / "model.joblib")
    print(f"✅ Modèle sauvegardé: {art_dir / 'model.joblib'}")

    # 2. Sauvegarder les métriques
    metrics = {"accuracy": acc, "f1_macro": f1}
    json.dump(metrics, open(art_dir / "metrics.json", "w"), indent=2)
    print(f"✅ Métriques sauvegardées: {art_dir / 'metrics.json'}")

    # 3. Sauvegarder la matrice de confusion
    save_confusion_matrix(yte, pred, art_dir / "confusion_matrix.png")
    print(f"✅ Matrice de confusion: {art_dir / 'confusion_matrix.png'}")

    print("\n🎉 Entraînement terminé avec succès !")

# ========== Point d'entrée ==========
if __name__ == "__main__":
    main()

