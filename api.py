"""API FastAPI : reçoit la photo d'une pièce, renvoie le verdict, le score et la heatmap.

Lancer : uvicorn api:app
Tester : http://127.0.0.1:8000/docs
"""
import base64
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Literal

import cv2
import numpy as np
import torch
import torch.nn as nn
from anomalib.models.image.padim.torch_model import PadimModel
from anomalib.models.image.patchcore.torch_model import PatchcoreModel
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image
from torchvision import transforms
from torchvision.transforms.functional import gaussian_blur

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_ROOT = PROJECT_ROOT / "models" / "final"  # créé par le notebook 04
NUT_REFERENCE = PROJECT_ROOT / "data" / "mvtec_ad" / "metal_nut" / "train" / "good" / "000.png"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE = 256

Category = Literal["bottle", "screw", "metal_nut"]
ModelName = Literal["Autoencodeur", "PaDiM", "PatchCore"]

to_tensor = transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.ToTensor()])
normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


# --- Alignement de la pièce (identique au notebook 02) -------------------------

def find_piece(image):
    """Pixels de la pièce, séparée du fond par un seuil automatique (Otsu)."""
    gray = cv2.GaussianBlur(np.array(image.convert("L").resize((IMG_SIZE, IMG_SIZE))), (5, 5), 0)
    corners = np.concatenate([gray[:12, :12], gray[:12, -12:], gray[-12:, :12], gray[-12:, -12:]])
    light_background = np.median(corners) > 127
    mode = cv2.THRESH_BINARY_INV if light_background else cv2.THRESH_BINARY
    _, piece = cv2.threshold(gray, 0, 255, mode + cv2.THRESH_OTSU)
    piece = cv2.morphologyEx(piece, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(piece)
    return labels == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()  # le plus grand objet


def screw_pose(piece):
    """Centre et angle d'une vis : axe le plus long, tête toujours du même côté."""
    points = np.argwhere(piece)[:, ::-1].astype(float)  # (x, y)
    center = points.mean(axis=0)
    axis = np.linalg.eigh(np.cov((points - center).T))[1][:, -1]
    along = (points - center) @ axis
    across = np.abs((points - center) @ np.array([-axis[1], axis[0]]))
    start, end = np.percentile(along, [15, 85])
    if across[along < start].mean() > across[along > end].mean():  # la tête est l'extrémité la plus large
        axis, along = -axis, -along
    center = center + axis * (along.max() + along.min()) / 2
    return center, np.degrees(np.arctan2(axis[1], axis[0]))


def nut_profile(piece):
    """Centre d'un écrou et distance du bord au centre pour chaque degré."""
    points = np.argwhere(piece)[:, ::-1].astype(np.float32)
    center, _ = cv2.minEnclosingCircle(points)
    polar = cv2.warpPolar(piece.astype(np.uint8), (IMG_SIZE, 360), center, IMG_SIZE,
                          cv2.WARP_POLAR_LINEAR + cv2.WARP_FILL_OUTLIERS)
    return np.array(center), (IMG_SIZE - polar[:, ::-1].argmax(axis=1)) * polar.any(axis=1)


def nut_pose(piece, reference):
    """Centre et angle d'un écrou : rotation qui superpose le mieux ses dents à la référence."""
    center, profile = nut_profile(piece)
    # 4 dents identiques : il suffit de chercher entre 0 et 90 degrés
    scores = [np.corrcoef(np.roll(profile, -angle), reference)[0, 1] for angle in range(90)]
    return center, int(np.argmax(scores))


def rotate(image, center, angle):
    """Centre la pièce, la tourne de -angle, puis réduit l'image à IMG_SIZE."""
    size = image.width
    center = np.array(center) * size / IMG_SIZE
    matrix = cv2.getRotationMatrix2D(tuple(map(float, center)), float(angle), 1.0)
    matrix[:, 2] += size / 2 - center
    rotated = cv2.warpAffine(np.array(image), matrix, (size, size),
                             flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)  # prolonge le fond
    return Image.fromarray(rotated).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)


@lru_cache(maxsize=1)
def nut_reference():
    """Profil de l'écrou de référence, le même que dans le notebook 02."""
    return nut_profile(find_piece(Image.open(NUT_REFERENCE).convert("RGB")))[1]


def align(image, category):
    """Redresse la pièce comme pendant l'entraînement."""
    piece = find_piece(image)
    center, angle = nut_pose(piece, nut_reference()) if category == "metal_nut" else screw_pose(piece)
    return rotate(image, center, angle)


# --- Modèles (identiques aux notebooks 03 et 04) --------------------------------

class Autoencoder(nn.Module):

    def __init__(self):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),

            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),

            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),

            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),

            nn.Conv2d(256, 32, kernel_size=1),
            nn.ReLU()
        )

        self.decoder = nn.Sequential(
            nn.Conv2d(32, 256, kernel_size=1),
            nn.ReLU(),

            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),

            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),

            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),

            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),

            nn.Sigmoid()
        )

    def forward(self, x):
        encoded = self.encoder(x)
        reconstructed = self.decoder(encoded)

        return reconstructed


@lru_cache(maxsize=None)
def load_model(name, category):
    """Charge un modèle une seule fois, avec son seuil."""
    content = torch.load(MODELS_ROOT / f"{name.lower()}_{category}.pt", map_location=DEVICE)
    if name == "Autoencodeur":
        model = Autoencoder()
    elif name == "PaDiM":
        model = PadimModel(backbone="resnet18", layers=["layer1", "layer2", "layer3"], pre_trained=False)
    else:
        model = PatchcoreModel(backbone="wide_resnet50_2", layers=["layer2", "layer3"], pre_trained=False)
    model.load_state_dict(content.pop("weights"))
    return model.to(DEVICE).eval(), content


def anomaly_map(name, model, content, image):
    """Carte d'anomalie d'une image : plus un pixel est élevé, plus il est anormal."""
    batch = to_tensor(image).unsqueeze(0)
    with torch.no_grad():
        if name != "Autoencodeur":
            return model(normalize(batch).to(DEVICE)).anomaly_map[0, 0].cpu().numpy()
        batch = batch.to(DEVICE)
        error = (batch - model(batch)).abs().mean(dim=1, keepdim=True)
        error = gaussian_blur(error, kernel_size=11, sigma=2.0)[0, 0]
        # Écart à l'erreur habituelle de chaque pixel
        std_map = content["std_map"]
        return ((error - content["mean_map"]) / (std_map + std_map.mean())).cpu().numpy()


def draw_heatmap(image, amap, threshold):
    """Colore la pièce là où le modèle voit une anomalie (rien sous 75 % du seuil)."""
    strength = np.clip((amap / threshold - 0.75) / 0.75, 0, 1)
    colors = cv2.applyColorMap((255 * strength).astype(np.uint8), cv2.COLORMAP_INFERNO)[..., ::-1]
    alpha = np.sqrt(strength)[..., None] * 0.9
    return Image.fromarray((np.array(image) * (1 - alpha) + colors * alpha).astype(np.uint8))


def to_base64(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


# --- API ------------------------------------------------------------------------

app = FastAPI(title="Détection d'anomalies industrielles")
gpu_lock = Lock()  # une seule prédiction à la fois


@app.get("/health")
def health():
    return {"status": "ok", "device": str(DEVICE)}


@app.post("/predict")
def predict(category: Category = Form(), model: ModelName = Form("PatchCore"), file: UploadFile = File()):
    """Analyse la photo d'une pièce."""
    try:
        image = Image.open(file.file).convert("RGB")
    except (OSError, Image.DecompressionBombError):
        raise HTTPException(400, "Ce fichier n'est pas une image lisible.")

    with gpu_lock:
        try:
            network, content = load_model(model, category)
        except FileNotFoundError:
            raise HTTPException(503, "Modèle introuvable : lancer d'abord le notebook 04.")
        start = perf_counter()
        if content["aligned"]:
            try:
                image = align(image, category)
            except (ValueError, cv2.error):
                raise HTTPException(422, "Aucune pièce trouvée sur la photo.")
        amap = anomaly_map(model, network, content, image)
        elapsed = perf_counter() - start

    image = image.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    score, threshold = float(amap.max()), content["threshold"]
    return {
        "verdict": "défaut" if score > threshold else "conforme",
        "score": round(score, 3),
        "threshold": round(threshold, 3),
        "time_ms": round(1000 * elapsed, 1),
        "image": to_base64(image),  # PNG en base64, pièce redressée si besoin
        "heatmap": to_base64(draw_heatmap(image, amap, threshold)),
    }
