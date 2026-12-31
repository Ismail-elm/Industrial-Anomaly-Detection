"""Tests de l'API : verdicts sur de vraies images, fichiers refusés et fonctions de base.

Lancer depuis la racine du projet : pytest
"""
import base64
from io import BytesIO

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

import api

DATA_ROOT = api.PROJECT_ROOT / "data" / "mvtec_ad"
client = TestClient(api.app)

# Ces tests demandent les modèles du notebook 04 et le dataset, absents de GitHub
needs_models = pytest.mark.skipif(
    not (api.MODELS_ROOT / "patchcore_screw.pt").exists() or not DATA_ROOT.exists(),
    reason="modèles ou dataset absents : voir « Tout refaire » dans le README",
)


def send(content, category="screw", model="PatchCore"):
    """Envoie un fichier à l'API."""
    return client.post("/predict", data={"category": category, "model": model}, files={"file": ("photo.png", content)})


def blank_image():
    """Photo vide, sans aucune pièce."""
    buffer = BytesIO()
    Image.new("RGB", (300, 300), "white").save(buffer, format="PNG")
    return buffer.getvalue()


def draw_screw(angle):
    """Vis simplifiée (tige et tête large) tournée de angle degrés."""
    image = Image.new("RGB", (512, 512), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle([120, 240, 380, 272], fill="black")
    draw.rectangle([360, 200, 400, 312], fill="black")
    return image.rotate(angle, fillcolor="white")


# --- Verdicts sur de vraies images ----------------------------------------------

@needs_models
@pytest.mark.parametrize("category, model, image, verdict", [
    ("bottle", "PatchCore", "broken_large/000.png", "défaut"),
    ("bottle", "PatchCore", "good/005.png", "conforme"),
    ("bottle", "Autoencodeur", "broken_large/000.png", "défaut"),
    ("bottle", "Autoencodeur", "good/005.png", "conforme"),
    ("screw", "PatchCore", "scratch_neck/006.png", "défaut"),
    ("screw", "PatchCore", "good/000.png", "conforme"),
    ("screw", "Autoencodeur", "scratch_neck/006.png", "défaut"),
    ("screw", "Autoencodeur", "good/000.png", "conforme"),
    ("metal_nut", "PatchCore", "bent/003.png", "défaut"),
    ("metal_nut", "PaDiM", "bent/003.png", "défaut"),
    ("metal_nut", "Autoencodeur", "bent/003.png", "défaut"),
])
def test_verdict(category, model, image, verdict):
    response = send((DATA_ROOT / category / "test" / image).read_bytes(), category, model)
    assert response.status_code == 200
    result = response.json()
    assert result["verdict"] == verdict
    assert (result["score"] > result["threshold"]) == (verdict == "défaut")


@needs_models
def test_images_renvoyees():
    result = send((DATA_ROOT / "screw/test/scratch_neck/006.png").read_bytes()).json()
    for name in ["image", "heatmap"]:
        assert Image.open(BytesIO(base64.b64decode(result[name]))).size == (256, 256)
    assert result["heatmap"] != result["image"]  # le défaut est coloré


# --- Demandes refusées ----------------------------------------------------------

def test_fichier_qui_n_est_pas_une_image():
    assert send(b"pas une image").status_code == 400


def test_piece_ou_modele_inconnu():
    assert send(blank_image(), category="voiture").status_code == 422
    assert send(blank_image(), model="inconnu").status_code == 422


@needs_models
@pytest.mark.parametrize("category", ["screw", "metal_nut"])
def test_photo_sans_piece(category):
    assert send(blank_image(), category, "Autoencodeur").status_code == 422


def test_modele_absent(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "loaded", {})
    monkeypatch.setattr(api, "MODELS_ROOT", tmp_path)
    assert send(blank_image()).status_code == 503


# --- Fonctions de base (sans modèle ni dataset) ---------------------------------

def test_api_en_marche():
    assert client.get("/health").json()["status"] == "ok"


@pytest.mark.parametrize("angle", [0, 45, 90, 160, 250])
def test_vis_redressee(angle):
    piece = api.find_piece(api.align(draw_screw(angle), "screw"))
    rows, columns = np.nonzero(piece)
    assert np.ptp(columns) > 2 * np.ptp(rows)  # à l'horizontale
    assert np.ptp(rows[columns > 170]) > 1.5 * np.ptp(rows[columns < 128])  # tête à droite


def test_heatmap_vide_sous_le_seuil():
    image = Image.new("RGB", (256, 256), "gray")
    calm, defect = np.full((256, 256), 5.0), np.full((256, 256), 5.0)
    defect[100:120, 100:120] = 20
    assert np.array_equal(api.draw_heatmap(image, calm, 10), image)
    assert not np.array_equal(api.draw_heatmap(image, defect, 10), image)


def test_autoencodeur_garde_la_taille():
    output = api.Autoencoder()(torch.rand(2, 3, 256, 256))
    assert output.shape == (2, 3, 256, 256)
    assert output.min() >= 0 and output.max() <= 1
