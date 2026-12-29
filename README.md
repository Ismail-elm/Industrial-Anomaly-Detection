# 🔍 Détection d'anomalies industrielles

Trouver un défaut sur une pièce **sans jamais en avoir montré un au modèle** : l'entraînement n'utilise que des pièces saines.

![Photo, autoencodeur et PatchCore](results/figures/exemples.png)

## Démo

| Défaut détecté | Pièce conforme |
|---|---|
| ![Défaut détecté](results/figures/demo_defaut.png) | ![Pièce conforme](results/figures/demo_conforme.png) |

```mermaid
flowchart LR
    A[📷 Photo] --> B[app.py<br/>Streamlit]
    B -->|POST /predict| C[api.py<br/>FastAPI]
    C --> D[Modèle PyTorch]
    D -->|verdict, score, heatmap| C
    C --> B
```

## Méthode

Mon autoencodeur, codé **from scratch** en PyTorch, apprend à redessiner des pièces saines. Il redessine mal un défaut : la différence le révèle.

![Les 4 étapes](results/figures/methode.png)

Deux idées l'ont amélioré : **redresser les pièces**, puis l'entraîner à **effacer de faux défauts**.

![Progression de l'autoencodeur](results/figures/progression.png)

## Résultats

Comparaison avec deux modèles de référence (`anomalib`), sur les images de test :

![Comparaison des modèles](results/figures/comparaison.png)

![Temps et mémoire](results/figures/performance.png)

<sub>Mesures sur une RTX 2060, une image à la fois, moyenne des 3 catégories, sans le redressement (11 à 15 ms de plus). Seuil choisi avec un coût fictif : un défaut manqué coûte 5 fois plus qu'une fausse alerte.</sub>

| Pièce | Meilleur choix |
|---|---|
| `bottle` | **PatchCore** : aucune erreur sur le test |
| `screw` | **Autoencodeur** : 10 défauts manqués sur 119 (14 pour PatchCore), et 2 fois plus rapide, redressement compris |
| `metal_nut` | **PatchCore** : aucun défaut manqué, mais 9 pièces saines sur 22 rejetées |

Tous les chiffres : [resultats_finaux.csv](results/metrics/resultats_finaux.csv)

## Suivi des expériences

Chaque version est enregistrée dans **MLflow** avec ses réglages, ses scores et ses fichiers :

![Les 14 runs dans MLflow](results/figures/mlflow.png)

<sub>Ici, seuil standard : 95 % des images saines de validation passent. Les scores au seuil selon le coût sont aussi enregistrés (colonnes `cout_`).</sub>

## Où ça échoue

Sur `metal_nut`, l'autoencodeur confond les reflets avec des défauts et rate des rayures (contour vert = vrai défaut).

![Erreurs de l'autoencodeur sur metal_nut](results/heatmaps/erreurs_autoencodeur_metal_nut.png)

**Limites**
- Le rapport de coût 5 pour 1 a été retenu après avoir vu les résultats du test : c'est un exemple de compromis, pas un réglage optimal.
- Les vis saines du test sont un peu plus sombres que les défectueuses, ce qui aide l'autoencodeur : à luminosité égale, son AUROC passe de 0,97 à 0,96.
- Le test contient surtout des défauts. En usine ils sont rares, donc les fausses alertes pèseraient plus lourd.

**Pistes** : éclairage constant pour limiter les reflets, plus de pièces saines.

## Lancer le projet

Python 3.10. Pour utiliser un GPU, installer d'abord PyTorch depuis [pytorch.org](https://pytorch.org/get-started/locally/).

```bash
pip install -r requirements.txt
python scripts/download_data.py
```

Exécuter ensuite les notebooks 02, 03 puis 04 pour créer les modèles, et lancer la démo dans deux terminaux :

```bash
uvicorn api:app
```

```bash
streamlit run app.py
```

Pour voir les expériences dans MLflow :

```bash
python scripts/log_mlflow.py
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Contenu

| Fichier | Rôle |
|---|---|
| [01_exploration](notebooks/01_exploration.ipynb) | Découverte des images et des défauts |
| [02_preprocessing](notebooks/02_preprocessing.ipynb) | Redressement des pièces |
| [03_modeling](notebooks/03_modeling.ipynb) | Autoencodeur et entraînement |
| [04_evaluation](notebooks/04_evaluation.ipynb) | Scores, seuil, comparaison, erreurs |
| [api.py](api.py) | API FastAPI |
| [app.py](app.py) | Démo Streamlit |
| [log_mlflow.py](scripts/log_mlflow.py) | Enregistrement des résultats dans MLflow |
| [make_readme_figures.py](scripts/make_readme_figures.py) | Figures de ce README |

---

<sub>Images : [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad), licence CC BY-NC-SA 4.0, usage non commercial.</sub>
