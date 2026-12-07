"""
Évalue le modèle IA de R3 sur des photos réelles (R4). classify.py n'est jamais modifié.

Exemples (depuis la racine du dépôt) :
    python scripts/eval_real_photos.py --photos data/real_photos/
    python scripts/eval_real_photos.py --photos data/real_photos/ --labels data/real_photos/labels.csv

1er lancement sans fichier d'étiquettes : un modèle à remplir est créé
(filename, true_categorie, my_gravite), puis le script s'arrête.
Ensuite : data/processed/eval_real_photos.csv et data/processed/eval_real_photos.md (rapport pour R3).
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
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        output = run_evaluation(args.photos, args.labels, args.out_dir)
    except ValueError as error:  # fichier d'étiquettes mal formé
        logging.getLogger(__name__).error("Erreur : %s", error)
        return 1
    return EXIT_CODES[output["status"]]


if __name__ == "__main__":
    sys.exit(main())
