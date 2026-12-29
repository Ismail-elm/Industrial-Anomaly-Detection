"""Crée les figures du README à partir de results/metrics et des modèles enregistrés.

Lancer depuis la racine du projet : python scripts/make_readme_figures.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
import api  # (mêmes modèles et mêmes heatmaps que la démo)

DATA_ROOT = PROJECT_ROOT / "data" / "mvtec_ad"
METRICS = PROJECT_ROOT / "results" / "metrics"
FIGURES = PROJECT_ROOT / "results" / "figures"
CATEGORIES = ["bottle", "screw", "metal_nut"]
MODELS = ["Autoencodeur", "PaDiM", "PatchCore"]
MODEL_COLORS = ["#0072B2", "#E69F00", "#009E73"]    # lisibles par les daltoniens
VERSION_COLORS = ["#B9D6EA", "#5FA3CF", "#0072B2"]  # du plus ancien au plus récent
EXAMPLES = {"bottle": "broken_large/000.png", "screw": "scratch_neck/006.png", "metal_nut": "bent/003.png"}

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "savefig.dpi": 150, "savefig.bbox": "tight"})


def analyse(category, model_name):
    """Pièce analysée (redressée si besoin), modèle, carte d'anomalie et heatmap d'un exemple."""
    model, content = api.load_model(model_name, category)
    image = Image.open(DATA_ROOT / category / "test" / EXAMPLES[category]).convert("RGB")
    if content["aligned"]:
        image = api.align(image, category)
    amap = api.anomaly_map(model_name, model, content, image)
    image = image.resize((api.IMG_SIZE, api.IMG_SIZE), Image.BILINEAR)
    return image, model, amap, api.draw_heatmap(image, amap, content["threshold"])


def save_images(images, titles, name, arrows=False):
    """Une grille d'images, une ligne par liste."""
    rows, columns = len(images), len(images[0])
    fig, axes = plt.subplots(rows, columns, figsize=(3 * columns, 3.1 * rows), squeeze=False)
    for i in range(rows):
        for j in range(columns):
            axes[i, j].imshow(images[i][j])
            axes[i, j].axis("off")
            if i == 0:
                axes[i, j].set_title(titles[j])
            if arrows and j:
                axes[i, j].annotate("", (0.0, 0.5), (-0.13, 0.5), xycoords="axes fraction",
                                    arrowprops={"arrowstyle": "-|>", "lw": 2.5, "color": "#444444"})
    plt.subplots_adjust(wspace=0.14 if arrows else 0.04, hspace=0.04)
    fig.savefig(FIGURES / name)
    plt.close(fig)


def make_examples():
    rows = []
    for category in CATEGORIES:
        photo = Image.open(DATA_ROOT / category / "test" / EXAMPLES[category]).convert("RGB")
        rows.append([photo.resize((512, 512)), analyse(category, "Autoencodeur")[3], analyse(category, "PatchCore")[3]])
    save_images(rows, ["Photo", "Mon autoencodeur", "PatchCore"], "exemples.png")


def make_method():
    photo = Image.open(DATA_ROOT / "screw" / "test" / EXAMPLES["screw"]).convert("RGB").resize((512, 512))
    image, model, _, heatmap = analyse("screw", "Autoencodeur")
    with torch.no_grad():
        output = model(api.to_tensor(image).unsqueeze(0).to(api.DEVICE))[0].cpu().permute(1, 2, 0).numpy()
    save_images([[photo, image, output, heatmap]],
                ["1. Photo", "2. Redressée", "3. Redessinée", "4. Différence"],
                "methode.png", arrows=True)


def grouped_bars(ax, table, colors, title, fmt="{:.2f}"):
    """Une barre par colonne de table, groupées par ligne, avec la valeur au-dessus."""
    width = 0.8 / len(table.columns)
    for k, (name, color) in enumerate(zip(table.columns, colors)):
        x = np.arange(len(table)) + (k - (len(table.columns) - 1) / 2) * width
        bars = ax.bar(x, table[name], width * 0.94, color=color, label=name)
        ax.bar_label(bars, [fmt.format(v) for v in table[name]], fontsize=9, padding=2)
    ax.set_xticks(range(len(table)), table.index)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_ylim(0, table.to_numpy().max() * 1.12)
    ax.set_title(title, pad=12)


def make_progress():
    data = pd.read_csv(METRICS / "comparaison_versions.csv")
    table = data.pivot(index="catégorie", columns="modèle", values="AUROC image")
    table = table.loc[CATEGORIES, ["Autoencodeur", "+ alignement", "+ réparation"]]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    grouped_bars(ax, table.rename(columns={"Autoencodeur": "Départ"}), VERSION_COLORS,
                 "Progression de mon autoencodeur (AUROC image)")
    ax.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False)
    fig.savefig(FIGURES / "progression.png")
    plt.close(fig)


def make_comparison(final):
    counts = {c: [len(list((DATA_ROOT / c / "test").glob(p))) for p in ("*/*.png", "good/*.png")] for c in CATEGORIES}
    total = final["catégorie"].map(lambda c: counts[c][0])
    healthy = final["catégorie"].map(lambda c: counts[c][1])
    final = final.assign(detected=100 * (1 - final["manqués"] / (total - healthy)),
                         rejected=100 * final["fausses alertes"] / healthy)
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
    for ax, column, title in zip(axes, ["detected", "rejected"],
                                 ["Défauts détectés (plus haut = mieux)", "Pièces saines rejetées (plus bas = mieux)"]):
        table = final.pivot(index="catégorie", columns="modèle", values=column).loc[CATEGORIES, MODELS]
        grouped_bars(ax, table, MODEL_COLORS, title, "{:.0f}%")
        ax.set_ylim(0, 112)
    fig.legend(*axes[0].get_legend_handles_labels(), ncols=3, loc="lower center", bbox_to_anchor=(0.5, -0.07), frameon=False)
    fig.savefig(FIGURES / "comparaison.png")
    plt.close(fig)


def make_performance(final):
    table = final.groupby("modèle")[["ms par image", "modèle (Mo)", "pic GPU (Mo)"]].mean().loc[MODELS[::-1]]
    fig, axes = plt.subplots(1, 3, figsize=(13, 2.3), sharey=True)
    for ax, column, title in zip(axes, table, ["Temps par image (ms)", "Taille du modèle (Mo)", "Mémoire GPU max (Mo)"]):
        bars = ax.barh(table.index, table[column], 0.65, color=MODEL_COLORS[::-1])
        ax.bar_label(bars, fmt="%.0f", padding=4)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.set_title(title)
        ax.margins(x=0.15)
    plt.tight_layout()
    fig.savefig(FIGURES / "performance.png")
    plt.close(fig)


if __name__ == "__main__":
    FIGURES.mkdir(parents=True, exist_ok=True)
    final_table = pd.read_csv(METRICS / "resultats_finaux.csv")
    make_examples()
    make_method()
    make_progress()
    make_comparison(final_table)
    make_performance(final_table)
    print("Figures créées dans", FIGURES.relative_to(PROJECT_ROOT))
