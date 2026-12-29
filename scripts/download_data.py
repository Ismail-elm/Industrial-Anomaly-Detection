"""Télécharge et extrait des catégories du dataset MVTec AD.

Source officielle : https://www.mvtec.com/company/research/datasets/mvtec-ad/downloads
Licence : CC BY-NC-SA 4.0 (usage non commercial uniquement).

Exemples :
    python scripts/download_data.py                         # bottle, screw, metal_nut
    python scripts/download_data.py --categories cable pill
    python scripts/download_data.py --root data/mvtec_ad --keep-archives

Structure obtenue (compatible avec anomalib.data.MVTecAD) :
    data/mvtec_ad/<categorie>/train/good/*.png
    data/mvtec_ad/<categorie>/test/<good|type_defaut>/*.png
    data/mvtec_ad/<categorie>/ground_truth/<type_defaut>/*_mask.png
"""

from __future__ import annotations

import argparse
import tarfile
import urllib.request
from pathlib import Path

from tqdm import tqdm

BASE_URL = "https://mvtec-datasets.com/datasets/mvtec_anomaly_detection"
DEFAULT_CATEGORIES = ("bottle", "screw", "metal_nut")
ALL_CATEGORIES = (
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut",
    "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper",
)


def parse_args() -> argparse.Namespace:
    """Lit les arguments de la ligne de commande."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--categories", nargs="+", default=list(DEFAULT_CATEGORIES), choices=ALL_CATEGORIES,
        help="Catégories à télécharger (défaut : bottle screw metal_nut).",
    )
    parser.add_argument("--root", type=Path, default=Path("data/mvtec_ad"),
                        help="Dossier de destination.")
    parser.add_argument("--keep-archives", action="store_true",
                        help="Conserver les .tar.xz après extraction.")
    return parser.parse_args()


def download(url: str, dest: Path) -> None:
    """Télécharge `url` vers `dest` avec une barre de progression."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    # Le serveur refuse (403) le User-Agent par défaut de urllib.
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request) as response, open(tmp, "wb") as f:
        total = int(response.headers.get("Content-Length", 0)) or None
        with tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
            while chunk := response.read(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    tmp.replace(dest)


def safe_extract(archive: Path, root: Path) -> None:
    """Extrait l'archive en refusant tout chemin qui sortirait de `root`."""
    root = root.resolve()
    with tarfile.open(archive, "r:xz") as tar:
        members = tar.getmembers()
        for m in members:
            target = (root / m.name).resolve()
            if root not in target.parents and target != root:
                raise RuntimeError(f"Chemin suspect dans l'archive : {m.name}")
            if not (m.isfile() or m.isdir()):
                raise RuntimeError(f"Type d'entrée non autorisé : {m.name}")
        tar.extractall(root, members=members)


def is_ready(category_dir: Path) -> bool:
    """Vérifie qu'une catégorie est déjà extraite."""
    return (category_dir / "train" / "good").is_dir() and (category_dir / "test").is_dir()


def fetch_category(category: str, root: Path, keep_archive: bool) -> None:
    """Télécharge puis extrait une catégorie, sauf si elle est déjà présente."""
    if is_ready(root / category):
        print(f"[ok] {category} déjà présent, ignoré.")
        return
    archive = root / f"{category}.tar.xz"
    if not archive.exists():
        download(f"{BASE_URL}/{category}.tar.xz", archive)
    print(f"[..] Extraction de {archive.name}")
    safe_extract(archive, root)
    if not keep_archive:
        archive.unlink()
    print(f"[ok] {category} prêt dans {root / category}")


def main() -> None:
    args = parse_args()
    for category in args.categories:
        fetch_category(category, args.root, args.keep_archives)


if __name__ == "__main__":
    main()
