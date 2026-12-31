<div align="center">

# Détection d'anomalies industrielles

[![Essayer la démo en ligne](https://img.shields.io/badge/Essayer_la_démo_en_ligne-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://industrial-anomaly-detection-egqcjazuqfecymou6syech.streamlit.app/)

**3 modèles, images d'exemple incluses, rien à installer**

</div>

Trouver un défaut sur une pièce **sans jamais en avoir montré un au modèle** : l'entraînement n'utilise que des pièces saines.

![Photo, autoencodeur et PatchCore](results/figures/exemples.png)

## Démo

| Défaut détecté | Pièce conforme |
|---|---|
| ![Défaut détecté](results/figures/demo_defaut.png) | ![Pièce conforme](results/figures/demo_conforme.png) |

```mermaid
flowchart LR
    A[Photo] --> B[app.py<br/>Streamlit]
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

## Lancer la démo

Avec [Docker](https://www.docker.com/products/docker-desktop/) installé, depuis le dossier du projet :

```bash
docker compose up --build
```

Puis ouvrir http://localhost:8501 et choisir un exemple, ou déposer une photo de [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) (`bottle`, `screw` ou `metal_nut`).

| Modèle | Fichiers |
|---|---|
| **Autoencodeur** | ✅ inclus, prêt à l'emploi |
| **PaDiM, PatchCore** | trop lourds pour GitHub : à créer avec les notebooks, ci-dessous |

## Tout refaire

Python 3.10. Pour utiliser un GPU, installer d'abord PyTorch depuis [pytorch.org](https://pytorch.org/get-started/locally/).

```bash
pip install -r requirements.txt
python scripts/download_data.py
```

Exécuter ensuite les notebooks **02, 03 puis 04** : les modèles arrivent dans `models/final/`, où la démo les trouve.

Pour lancer la démo sans Docker, dans deux terminaux :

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

Pour lancer les tests (ceux qui demandent les modèles sont ignorés s'ils sont absents) :

```bash
pytest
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
| [examples/](examples) | Images d'exemple de la démo, une avec défaut et une sans par pièce |
| [Dockerfile](Dockerfile), [docker-compose.yml](docker-compose.yml) | API et démo dans Docker |
| [streamlit_cloud/](streamlit_cloud) | Lancement de la démo en ligne, sur Streamlit Cloud |
| [tests/](tests) | Tests automatisés de l'API et de la démo |
| [log_mlflow.py](scripts/log_mlflow.py) | Enregistrement des résultats dans MLflow |
| [make_readme_figures.py](scripts/make_readme_figures.py) | Figures de ce README |

---

<sub>Images et données d'entraînement : [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad), licence CC BY-NC-SA 4.0, usage non commercial.</sub>
