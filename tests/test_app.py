"""Tests de la démo Streamlit : la page s'affiche avec les bons choix, et les exemples donnent le bon verdict."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest
from test_api import blank_image, needs_models

import api

APP = Path(__file__).resolve().parents[1] / "app.py"


def test_page_affichee():
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception
    pieces, models = app.radio
    assert pieces.options == ["Bouteille", "Vis", "Écrou"]
    assert models.options == ["Autoencodeur", "PatchCore", "PaDiM"]
    assert [button.label for button in app.button] == ["Avec défaut", "Sans défaut"]
    assert "bouteille, vis et écrou" in app.info[0].value
    assert not app.metric  # rien n'est analysé avant le choix d'une image


@needs_models
@pytest.mark.parametrize("model", ["Autoencodeur", "PatchCore", "PaDiM"])
@pytest.mark.parametrize("category", ["bottle", "screw", "metal_nut"])
def test_exemples(monkeypatch, category, model):
    monkeypatch.setenv("MODELS_REPO", "test/modeles")  # analyse sans serveur API
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    app.radio[0].set_value(category)
    app.radio[1].set_value(model)
    app.button(key="defaut").click().run()
    assert "Défaut détecté" in app.error[0].value
    app.button(key="conforme").click().run()
    assert "Pièce conforme" in app.success[0].value and not app.error


def test_photo_deposee_remplace_exemple(monkeypatch):
    monkeypatch.setenv("MODELS_REPO", "test/modeles")
    seen = []

    def fake_analyze(file, category, model):
        seen.append(file.name)
        raise api.HTTPException(400, "stop")

    monkeypatch.setattr(api, "analyze", fake_analyze)
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    app.button(key="defaut").click().run()
    app.file_uploader[0].upload("photo.png", blank_image(), "image/png")
    app.run()
    app.button(key="conforme").click().run()
    assert seen == ["bottle_defaut.png", "photo.png", "bottle_conforme.png"]
