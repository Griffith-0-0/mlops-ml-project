# mlops-ml-project (baseline)

Projet ML baseline reproductible avec versioning Git.

## 📋 Description

Pipeline d'entraînement et d'évaluation d'un modèle de classification sur le dataset Iris :
- **Modèle** : Régression Logistique
- **Preprocessing** : Imputation (médiane) + Standardisation
- **Métriques** : Accuracy ~95%, F1-score ~95%

## 🛠️ Installation

### Prérequis
- Python 3.8+
- pip

### Étapes
```bash
# 1. Cloner le projet (après push GitHub)
git clone <URL_DU_DEPOT>
cd mlops-ml-project

# 2. Créer l'environnement virtuel
python3 -m venv .venv
source .venv/bin/activate  # macOS/Linux
# .venv\Scripts\activate   # Windows

# 3. Installer les dépendances
pip install -r requirements.txt
```

## 🚀 Utilisation

### Entraînement
```bash
python -m scripts.train
```

**Sortie** :
- `artifacts/model.joblib` : Modèle entraîné
- `artifacts/metrics.json` : Accuracy et F1-score (test set)
- `artifacts/confusion_matrix.png` : Visualisation des erreurs

### Évaluation
```bash
python -m scripts.evaluate
```

**Sortie** :
- `artifacts/report.json` : Rapport détaillé par classe (precision, recall, F1)

## 📊 Artefacts générés
```
artifacts/
├── model.joblib              # Pipeline complet (preprocessing + modèle)
├── metrics.json              # Métriques sur test set
├── confusion_matrix.png      # Matrice de confusion
└── report.json               # Classification report détaillé
```

## 📁 Structure du projet
```
mlops-ml-project/
├── README.md                 # Documentation
├── requirements.txt          # Dépendances Python
├── .gitignore               # Fichiers à ignorer (data, artifacts, venv)
├── config/
│   └── train.yaml           # Configuration (hyperparamètres, split)
├── src/                     # Code réutilisable
│   ├── __init__.py
│   ├── data.py              # Chargement des données
│   ├── features.py          # Preprocessing
│   └── model.py             # Construction du modèle
├── scripts/                 # Scripts d'orchestration
│   ├── train.py             # Entraînement + artefacts
│   └── evaluate.py          # Évaluation détaillée
├── tests/                   # Tests unitaires
│   └── test_config.py
├── notebooks/               # Notebooks Jupyter (exploration)
├── data/                    # Données (ignoré par Git)
└── artifacts/               # Sorties (ignoré par Git)
```

## 🔧 Configuration

Modifier `config/train.yaml` pour changer :
- **Test size** : `split.test_size`
- **Random seed** : `split.random_state`
- **Max iterations** : `model.max_iter`

## 📈 Résultats (baseline)

| Métrique | Valeur |
|----------|--------|
| Accuracy | ~95.3% |
| F1-score (macro) | ~95.3% |

**Performance par classe** :
- Classe 0 (Setosa) : 100% F1
- Classe 1 (Versicolor) : ~93% F1
- Classe 2 (Virginica) : ~93% F1

## 🧪 Tests
```bash
pytest tests/
```

## 📌 Version

**Baseline** : `v0.1.0`

## 👤 Auteur

[Ton Nom] - [Filière/Groupe]

## 📝 Licence

Projet académique - DevOps & MLOps 2025/2026