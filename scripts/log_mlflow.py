"""Enregistre dans MLflow les résultats déjà obtenus : un run par modèle et par catégorie, sans réentraîner.

Lancer depuis la racine du projet : python scripts/log_mlflow.py
Voir les résultats : mlflow ui --backend-store-uri sqlite:///mlflow.db
"""
import shutil
from pathlib import Path

import mlflow
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_ROOT = PROJECT_ROOT / "models"
RESULTS = PROJECT_ROOT / "results"
EXPERIMENT = "detection-anomalies"

# Réglages des notebooks 03 et 04
AUTOENCODER = {"epochs_max": 300, "patience": 15, "batch_size": 32, "learning_rate": 1e-3,
               "loss": "0.5 MSE + 0.5 (1 - SSIM)", "seed": 42, "image_size": 256}
PRETRAINED = {"seed": 42, "image_size": 256}

# version : (nom dans les CSV, réglages, fichier du modèle, nom des heatmaps d'erreurs)
VERSIONS = {
    "1-autoencodeur": ("Autoencodeur", {**AUTOENCODER, "alignement": False, "reparation": False},
                       "autoencoder_{}.pt", None),
    "2-alignement": ("+ alignement", {**AUTOENCODER, "alignement": True, "reparation": False},
                     "autoencoder_{}_aligned.pt", None),
    "3-reparation": ("+ réparation", {**AUTOENCODER, "alignement": True, "reparation": True},
                     "autoencoder_{}_repair.pt", "autoencodeur"),
    "padim": ("PaDiM", {**PRETRAINED, "backbone": "resnet18", "layers": "1, 2, 3"}, "final/padim_{}.pt", None),
    "patchcore": ("PatchCore", {**PRETRAINED, "backbone": "wide_resnet50_2", "layers": "2, 3", "coreset_ratio": 0.1},
                  "final/patchcore_{}.pt", "patchcore"),
}
FINAL_NAMES = {"3-reparation": "Autoencodeur", "padim": "PaDiM", "patchcore": "PatchCore"}  # versions retenues


def reset_experiment():
    """Ouvre l'expérience et retire les anciens runs, pour ne pas les avoir en double."""
    mlflow.set_tracking_uri(f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}")
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(PROJECT_ROOT / "mlartifacts").as_uri())
    experiment = mlflow.set_experiment(EXPERIMENT)
    for run in mlflow.search_runs([experiment.experiment_id], output_format="list"):
        mlflow.delete_run(run.info.run_id)
        shutil.rmtree(PROJECT_ROOT / "mlartifacts" / run.info.run_id, ignore_errors=True)  # copies de ses fichiers


def get_metrics(version, category, versions_table, final_table):
    """Scores au seuil standard, puis au seuil selon le coût pour les versions retenues."""
    row = versions_table.loc[(category, VERSIONS[version][0])]
    metrics = {"auroc_image": row["AUROC image"], "auroc_pixel": row["AUROC pixel"],
               "precision": row["Precision"], "recall": row["Recall"], "f1": row["F1"]}
    if version in FINAL_NAMES:
        row = final_table.loc[(category, FINAL_NAMES[version])]
        metrics |= {"cout_precision": row["Precision"], "cout_recall": row["Recall"], "cout_f1": row["F1"],
                    "cout_defauts_manques": row["manqués"], "cout_fausses_alertes": row["fausses alertes"],
                    "ms_par_image": row["ms par image"], "modele_mo": row["modèle (Mo)"], "gpu_mo": row["pic GPU (Mo)"]}
    return metrics


def log_run(version, category, versions_table, final_table):
    _, params, model_file, heatmap = VERSIONS[version]
    model_path = MODELS_ROOT / model_file.format(category)
    with mlflow.start_run(run_name=f"{category}-{version}"):
        mlflow.set_tags({"categorie": category, "version": version})
        if version == "3-reparation" and category == "bottle":
            params = {**params, "alignement": False}  # bottle : déjà toujours dans le même sens
        mlflow.log_params({**params, "fichier_modele": model_path.relative_to(PROJECT_ROOT).as_posix()})
        mlflow.log_metrics(get_metrics(version, category, versions_table, final_table))
        if "autoencoder" in model_file:  # 4 Mo : copié. PaDiM et PatchCore (200 Mo) : chemin seulement
            mlflow.log_artifact(model_path, "modele")
        image = RESULTS / "heatmaps" / f"erreurs_{heatmap}_{category}.png"
        if heatmap and image.exists():
            mlflow.log_artifact(image, "heatmaps")


if __name__ == "__main__":
    index = ["catégorie", "modèle"]
    versions_csv = pd.read_csv(RESULTS / "metrics" / "comparaison_versions.csv").set_index(index)
    final_csv = pd.read_csv(RESULTS / "metrics" / "resultats_finaux.csv").set_index(index)
    reset_experiment()
    for name in VERSIONS:
        for piece in ["bottle", "screw", "metal_nut"]:
            if (name, piece) != ("2-alignement", "bottle"):  # bottle n'est pas alignée
                log_run(name, piece, versions_csv, final_csv)
    print(len(mlflow.search_runs(experiment_names=[EXPERIMENT])), "runs enregistrés dans MLflow")
