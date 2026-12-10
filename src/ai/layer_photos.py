"""
Photos des VRAIS signalements (hors [SIM]) de signalements_cityfix, pour évaluer le modèle IA (R4).

LECTURE SEULE : requête des signalements, liste et téléchargement des pièces jointes
(fetch_reports, reports_with_photos, download_photo). Jamais d'écriture dans ArcGIS.

- chaque photo est enregistrée sous <dossier>/<objectid>.jpg (JPEG copié tel quel, avec son
  orientation EXIF ; autres formats convertis en JPEG) ;
- <dossier>/labels.csv est écrit automatiquement : true_categorie = catégorie choisie par le
  citoyen (champ categorie, non vérifiée), my_gravite vide (la gravite de la couche vient de l'IA
  ou de la valeur de secours : la comparer à l'IA n'aurait pas de sens).
"""

import logging
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps

from src.ai.evaluation import CSV_ENCODING, LABEL_COLUMNS, LABELS_NAME
from src.config import COLUMNS, CONFIG, FIELDS, display_path
from src.data.preprocessing import is_missing, sim_mask
from src.gis.arcgis_client import download_photo, fetch_reports, reports_with_photos, sim_where

logger = logging.getLogger(__name__)


def save_as_jpeg(source, target):
    """Copie une image en JPEG : un JPEG est copié tel quel (EXIF gardé), sinon conversion en RGB."""
    with Image.open(source) as image:
        is_jpeg = image.format == "JPEG"
        if not is_jpeg:
            # Orientation EXIF appliquée avant conversion (elle ne serait pas recopiée)
            ImageOps.exif_transpose(image).convert("RGB").save(target, "JPEG", quality=95)
    if is_jpeg:
        shutil.copyfile(source, target)


def _backup_labels(path):
    """Un labels.csv existant (peut-être rempli à la main) est renommé, jamais écrasé."""
    if not path.exists():
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup = path.with_name(f"{path.stem}_{stamp}.csv.bak")
    path.rename(backup)
    logger.warning("ATTENTION : %s existant renommé en %s", path.name, backup.name)
    return backup


def download_layer_photos(layer, dest_dir):
    """
    Télécharge la première image jointe de chaque vrai signalement (hors [SIM]) dans
    dest_dir/<objectid>.jpg et écrit dest_dir/labels.csv. LECTURE SEULE pour ArcGIS.

    Retourne un dict : layer (nom), real_reports (nombre de vrais signalements), with_photo
    (nombre avec image jointe), downloaded (liste des objectid enregistrés), failed
    ([{objectid, erreur}]), labels (chemin), backup (ancien labels.csv renommé, ou None).
    """
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    oid, categorie = COLUMNS["objectid"], FIELDS["categorie"]

    # Vrais signalements : filtre SQL côté ArcGIS, puis le même filtre en pandas (sécurité)
    where = sim_where(only_real=True)
    reports = fetch_reports(layer, where)
    reports = reports[sim_mask(reports, only_real=True)]
    with_photo = sorted(reports_with_photos(layer, where) & set(reports[oid]))
    logger.info("Couche %s : %d vrai(s) signalement(s), %d avec photo.",
                layer.properties.get("name", "?"), len(reports), len(with_photo))

    downloaded, failed = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for objectid in with_photo:
            try:
                photo = download_photo(layer, objectid, tmp)
                if photo is None:
                    raise FileNotFoundError("aucune image jointe")
                save_as_jpeg(photo, dest_dir / f"{objectid}.jpg")
                downloaded.append(objectid)
            except Exception as error:
                logger.warning("ATTENTION : photo du signalement %s non téléchargée (%s)", objectid, error)
                failed.append({"objectid": objectid, "erreur": str(error)})

    # Étiquettes : la catégorie du citoyen sert de référence
    by_oid = reports.set_index(oid)[categorie] if categorie in reports.columns else pd.Series(dtype=object)
    labels = pd.DataFrame({
        "filename": [f"{objectid}.jpg" for objectid in downloaded],
        "true_categorie": ["" if is_missing(by_oid.get(objectid)) else str(by_oid.get(objectid))
                           for objectid in downloaded],
        "my_gravite": "",
    }, columns=LABEL_COLUMNS)
    labels_path = dest_dir / LABELS_NAME
    backup = _backup_labels(labels_path)
    labels.to_csv(labels_path, index=False, encoding=CSV_ENCODING)
    logger.info("%d photo(s) enregistrée(s) dans %s ; étiquettes (catégorie du citoyen) : %s",
                len(downloaded), display_path(dest_dir), display_path(labels_path))

    return {"layer": layer.properties.get("name", CONFIG["arcgis"]["layer_title"]),
            "real_reports": len(reports), "with_photo": len(with_photo),
            "downloaded": downloaded, "failed": failed, "labels": labels_path, "backup": backup}
