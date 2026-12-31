"""Lance app.py sur Streamlit Cloud, sans serveur API.

Ce dossier existe pour son requirements.txt, plus léger que celui du projet.
"""
import os
import runpy
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MODELS_REPO", "Ismail008e/industrial-anomaly-detection-models")  # dépôt Hugging Face

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))  # pour trouver api.py
runpy.run_path(str(PROJECT_ROOT / "app.py"), run_name="__main__")
