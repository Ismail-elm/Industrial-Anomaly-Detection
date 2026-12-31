"""Test de la démo Streamlit : la page s'affiche avec les bons choix, sans erreur."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


def test_page_affichee():
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception
    pieces, models = app.sidebar.radio
    assert pieces.options == ["Bouteille", "Vis", "Écrou"]
    assert models.options == ["Autoencodeur", "PatchCore", "PaDiM"]
