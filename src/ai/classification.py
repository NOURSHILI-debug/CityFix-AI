"""
Accès au modèle IA de R3 (classify.py à la racine, jamais modifié), partagé par
le pipeline et l'évaluation sur photos réelles.

- load_classify()        : import paresseux de classify() (l'import charge le modèle) ;
- pick_best_detection()  : détection valide de plus forte confiance ;
- annotated_image_path() : image annotée écrite par classify() pour une photo.
"""

import logging
import sys
from pathlib import Path

from src.config import CONFIG, ROOT_DIR

logger = logging.getLogger(__name__)

MODEL_PATH = ROOT_DIR / "results" / "R3" / "weights" / "best_v2.pt"
# Dossier où classify() écrit <nom de la photo>_prediction.jpg
PREDICTIONS_DIR = ROOT_DIR / "results" / "R3" / "predictions"


def load_classify():
    """Import paresseux de classify() de R3. None (avec un avertissement) si impossible."""
    if not MODEL_PATH.exists():
        logger.warning("IA ignorée : poids du modèle introuvables (%s). Demander best_v2.pt à R3.", MODEL_PATH)
        return None
    if str(ROOT_DIR) not in sys.path:
        sys.path.insert(0, str(ROOT_DIR))
    try:
        from classify import classify  # import lent : charge le modèle YOLO
    except Exception as error:
        logger.warning("IA ignorée : import de classify impossible (%s)", error)
        return None
    return classify


def pick_best_detection(detections):
    """Détection valide (catégorie du domaine) de plus forte confiance, ou None si aucune."""
    valid = []
    for detection in detections or []:
        if detection.get("categorie_ia") in CONFIG["categories"]:
            valid.append(detection)
        else:
            logger.warning("IA : catégorie hors domaine ignorée : %r", detection.get("categorie_ia"))
    if not valid:
        return None
    return max(valid, key=lambda d: d.get("confiance_ia") or 0)


def annotated_image_path(photo):
    """Chemin de l'image annotée que classify() écrit pour cette photo (même règle que classify.py)."""
    return PREDICTIONS_DIR / f"{Path(photo).stem}_prediction.jpg"
