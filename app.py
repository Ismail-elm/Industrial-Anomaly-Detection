"""Démo Streamlit : on choisit un exemple ou on dépose une photo, l'API donne le verdict, le score et la heatmap.

Lancer l'API d'abord (uvicorn api:app), puis : streamlit run app.py
En ligne (MODELS_REPO défini), pas de serveur API : la démo appelle directement ses fonctions.
"""
import base64
import os
from io import BytesIO
from pathlib import Path

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
CATEGORIES = {"bottle": "Bouteille", "screw": "Vis", "metal_nut": "Écrou"}
MODELS = {
    "Autoencodeur": "Codé from scratch pour ce projet : il redessine la pièce, et ce qu'il redessine mal est anormal.",
    "PatchCore": "Modèle de référence : il compare chaque zone à des zones de pièces saines gardées en mémoire.",
    "PaDiM": "Modèle de référence : il compare chaque zone à ce qui est habituel à cet endroit de la pièce.",
}
EXAMPLES = {"defaut": "Avec défaut", "conforme": "Sans défaut"}  # une image de chaque par pièce
EXAMPLES_ROOT = Path(__file__).resolve().parent / "examples"
GITHUB_URL = "https://github.com/Ismail-elm/Industrial-Anomaly-Detection"
DATASET_URL = "https://www.mvtec.com/company/research/datasets/mvtec-ad"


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
    left.metric("Score d'anomalie", f"{score:.1f}", help="Au-dessus du seuil, la pièce est jugée défectueuse.")
    middle.metric("Seuil", f"{threshold:.1f}")
    right.metric("Temps d'analyse", f"{result['time_ms']:.0f} ms")

    left, right = st.columns(2)
    left.image(base64.b64decode(result["image"]), caption="Pièce analysée", width="stretch")
    right.image(base64.b64decode(result["heatmap"]), width="stretch",
                caption="Zones anormales : plus c'est clair, plus c'est anormal")


def choose_example(kind):
    """Garde l'exemple choisi et retire la photo déposée avant."""
    st.session_state.example = kind
    st.session_state.upload_id = st.session_state.get("upload_id", 0) + 1  # nouvelle clé : dépôt vidé


def forget_example():
    """Une photo déposée remplace l'exemple."""
    st.session_state.example = None


def choose_photo(category):
    """Photo à analyser : un exemple ou un fichier déposé, None si rien n'est choisi."""
    columns = st.columns([1, 1, 2])
    for column, (kind, label) in zip(columns, EXAMPLES.items()):
        column.image(EXAMPLES_ROOT / f"{category}_{kind}.png", width="stretch")
        column.button(label, key=kind, on_click=choose_example, args=(kind,), width="stretch")
    file = columns[2].file_uploader(
        "Ou déposer une photo MVTec AD", type=["png", "jpg", "jpeg"], max_upload_size=10,  # en Mo
        key=f"upload_{st.session_state.get('upload_id', 0)}", on_change=forget_example,
    )
    if file:
        return file
    kind = st.session_state.get("example")
    if kind is None:
        return None
    path = EXAMPLES_ROOT / f"{category}_{kind}.png"
    photo = BytesIO(path.read_bytes())
    photo.name = path.name
    return photo


analyze = analyze_here if os.getenv("MODELS_REPO") else ask_api

st.set_page_config(page_title="Détection d'anomalies")
st.title("Détection d'anomalies industrielles")
st.write("Cette démo repère les défauts d'une pièce et montre où ils sont. "
         "Les modèles n'ont appris qu'avec des pièces **sans défaut**.")
st.info("**Pièces prises en charge : bouteille, vis et écrou**, avec les images du jeu de données "
        f"[MVTec AD]({DATASET_URL}). Sur une autre photo, le résultat n'a pas de sens.")

st.subheader("1. Choisir la pièce et le modèle")
category = st.radio("Pièce", list(CATEGORIES), format_func=CATEGORIES.get, horizontal=True)
model = st.radio("Modèle", list(MODELS), horizontal=True)
st.caption(MODELS[model])

st.subheader("2. Choisir une image")
photo = choose_photo(category)

if photo:
    st.subheader("3. Résultat")
    with st.spinner("Analyse en cours... La première avec un modèle est plus longue : il faut le charger."):
        result = analyze(photo, category, model)
    show_result(result)

st.divider()
st.caption(f"[Code sur GitHub]({GITHUB_URL}) · Images : [MVTec AD]({DATASET_URL}), CC BY-NC-SA 4.0, "
           "usage non commercial.")
