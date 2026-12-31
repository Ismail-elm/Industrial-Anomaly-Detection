"""Démo Streamlit : on dépose une photo, l'API donne le verdict, le score et la heatmap.

Lancer l'API d'abord (uvicorn api:app), puis : streamlit run app.py
En ligne (MODELS_REPO défini), pas de serveur API : la démo appelle directement ses fonctions.
"""
import base64
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
CATEGORIES = {"bottle": "Bouteille", "screw": "Vis", "metal_nut": "Écrou"}
MODELS = ["Autoencodeur", "PatchCore", "PaDiM"]


def ask_api(file, category, model):
    """Envoie la photo à l'API et renvoie sa réponse, ou affiche l'erreur."""
    try:
        response = requests.post(
            f"{API_URL}/predict",
            data={"category": category, "model": model},
            files={"file": (file.name, file.getvalue())},
            timeout=120,  # le premier appel charge le modèle
        )
    except requests.RequestException:
        st.error("L'API ne répond pas. Lance-la avec : uvicorn api:app")
        st.stop()
    if not response.ok:
        st.error(response.json()["detail"] if response.status_code in (400, 422, 503) else "Erreur de l'API.")
        st.stop()
    return response.json()


def analyze_here(file, category, model):
    """En ligne : fait l'analyse sans passer par le serveur API."""
    import api  # ici seulement : long à importer, et inutile quand le serveur API tourne

    try:
        return api.analyze(file, category, model)
    except api.HTTPException as error:
        st.error(error.detail)
        st.stop()


def show_result(result):
    """Verdict, score par rapport au seuil, puis photo et heatmap côte à côte."""
    if result["verdict"] == "défaut":
        st.error("### ❌ Défaut détecté")
    else:
        st.success("### ✅ Pièce conforme")

    score, threshold = result["score"], result["threshold"]
    left, middle, right = st.columns(3)
    left.metric("Score d'anomalie", f"{score:.1f}")
    middle.metric("Seuil", f"{threshold:.1f}")
    right.metric("Temps d'analyse", f"{result['time_ms']:.0f} ms")

    left, right = st.columns(2)
    left.image(base64.b64decode(result["image"]), caption="Pièce analysée", width="stretch")
    right.image(base64.b64decode(result["heatmap"]), caption="Zones anormales", width="stretch")


analyze = analyze_here if os.getenv("MODELS_REPO") else ask_api

st.set_page_config(page_title="Détection d'anomalies")
st.title("Détection d'anomalies industrielles")

with st.sidebar:
    category = st.radio("Pièce", list(CATEGORIES), format_func=CATEGORIES.get)
    model = st.radio("Modèle", MODELS)

file = st.file_uploader("Photo de la pièce", type=["png", "jpg", "jpeg"])
if file:
    with st.spinner("Analyse en cours..."):
        result = analyze(file, category, model)
    show_result(result)
