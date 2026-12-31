"""Tests de la démo en ligne : pas de serveur API, un seul modèle en mémoire."""
from pathlib import Path
from shutil import copy

import pytest
from streamlit.testing.v1 import AppTest
from test_api import DATA_ROOT, blank_image, needs_models, send

import api

LAUNCHER = Path(__file__).resolve().parents[1] / "streamlit_cloud" / "streamlit_app.py"
SCREW = "screw/test/scratch_neck/006.png"


@pytest.fixture
def online(monkeypatch):
    """Mode en ligne, avec un dépôt Hugging Face fictif."""
    monkeypatch.setenv("MODELS_REPO", "test/modeles")
    monkeypatch.setattr(api, "MODELS_REPO", "test/modeles")
    monkeypatch.setattr(api, "loaded", {})


@needs_models
def test_analyse_sans_serveur_api(online):
    app = AppTest.from_file(str(LAUNCHER), default_timeout=60).run()
    app.sidebar.radio[0].set_value("screw")
    app.file_uploader[0].upload("006.png", (DATA_ROOT / SCREW).read_bytes(), "image/png")
    app.run()
    assert not app.exception
    assert "Défaut détecté" in app.error[0].value


@needs_models
def test_modele_telecharge_et_un_seul_en_memoire(online, monkeypatch, tmp_path):
    source, asked = api.MODELS_ROOT, []

    def fake_download(repo, filename):
        asked.append((repo, filename))
        return copy(source / filename, tmp_path)

    monkeypatch.setattr(api, "hf_hub_download", fake_download)
    monkeypatch.setattr(api, "MODELS_ROOT", tmp_path / "vide")
    photo = (DATA_ROOT / SCREW).read_bytes()
    for model in ["PaDiM", "Autoencodeur"]:
        assert send(photo, "screw", model).json()["verdict"] == "défaut"
        assert list(api.loaded) == [(model, "screw")]
    assert asked == [("test/modeles", "padim_screw.pt"), ("test/modeles", "autoencodeur_screw.pt")]


def test_telechargement_impossible(online, monkeypatch, tmp_path):
    def no_network(repo, filename):
        raise FileNotFoundError

    monkeypatch.setattr(api, "hf_hub_download", no_network)
    monkeypatch.setattr(api, "MODELS_ROOT", tmp_path)
    response = send(blank_image())
    assert response.status_code == 503
    assert "réessayer" in response.json()["detail"]
