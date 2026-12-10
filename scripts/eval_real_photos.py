"""
Évalue le modèle IA de R3 sur des photos réelles (R4). classify.py n'est jamais modifié.

Exemples (depuis la racine du dépôt) :
    python scripts/eval_real_photos.py --from-layer
    python scripts/eval_real_photos.py --photos data/real_photos/
    python scripts/eval_real_photos.py --photos data/real_photos/ --labels data/real_photos/labels.csv

--from-layer (LECTURE SEULE, rien n'est jamais écrit dans ArcGIS) : télécharge les photos des
vrais signalements (hors [SIM]) de signalements_cityfix dans data/real_photos/<objectid>.jpg,
écrit labels.csv avec true_categorie = catégorie du citoyen (un labels.csv existant est renommé
en .bak), puis lance l'évaluation.

Sans --from-layer, 1er lancement sans fichier d'étiquettes : un modèle à remplir est créé
(filename, true_categorie, my_gravite), puis le script s'arrête.
Résultats : data/processed/eval_real_photos.csv et data/processed/eval_real_photos.md (rapport pour R3).
"""

import argparse
import logging
import sys
from pathlib import Path

# Rendre les paquets src et classify importables depuis scripts/
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.ai.evaluation import LABELS_NAME, OUT_DIR, run_evaluation  # noqa: E402

# Code de sortie selon le résultat de run_evaluation
EXIT_CODES = {"done": 0, "template": 0, "no_photos": 1, "no_model": 1}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Évaluation du modèle IA de R3 sur des photos réelles.")
    parser.add_argument("--photos", type=Path, default=ROOT_DIR / "data" / "real_photos",
                        help="dossier des photos (défaut : data/real_photos/)")
    parser.add_argument("--labels", type=Path, default=None,
                        help=f"CSV filename, true_categorie, my_gravite (défaut : <photos>/{LABELS_NAME})")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR,
                        help="dossier des résultats (défaut : data/processed/)")
    parser.add_argument("--from-layer", action="store_true",
                        help="LECTURE SEULE : télécharger les photos des vrais signalements de la couche "
                             "dans --photos (<objectid>.jpg) et étiqueter avec la catégorie du citoyen")
    parser.add_argument("--item-id", metavar="ID",
                        help="avec --from-layer : item de la couche (sinon ARCGIS_ITEM_ID du .env, sinon fields.yaml)")
    args = parser.parse_args(argv)
    if args.from_layer and args.labels:
        parser.error("--labels est incompatible avec --from-layer (labels.csv est écrit automatiquement)")
    return args


def fetch_layer_photos(photos_dir, item_id=None):
    """--from-layer : connexion et téléchargement, en LECTURE SEULE. Retourne le résultat de download_layer_photos."""
    # Import seulement ici : l'API ArcGIS est lente à charger et inutile sans --from-layer
    from src.ai.layer_photos import download_layer_photos
    from src.gis.arcgis_client import connect, get_layer

    layer = get_layer(connect(), item_id)
    return download_layer_photos(layer, photos_dir)


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logger = logging.getLogger(__name__)
    source = None
    if args.from_layer:
        try:
            source = fetch_layer_photos(args.photos, args.item_id)
        except (ConnectionError, LookupError) as error:
            logger.error("Erreur : %s", error)
            return 1
    try:
        output = run_evaluation(args.photos, args.labels, args.out_dir, source=source)
    except ValueError as error:  # fichier d'étiquettes mal formé
        logger.error("Erreur : %s", error)
        return 1
    return EXIT_CODES[output["status"]]


if __name__ == "__main__":
    sys.exit(main())
