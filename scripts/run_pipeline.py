"""
Lance le pipeline CityFix-AI (R4) : IA, remplissage spatial, hotspots, score, mise à jour ArcGIS.

À lancer APRÈS scripts/R1/jointure_2_2.py --vides (quartier et distances des nouveaux signalements).

Exemples (depuis la racine du dépôt) :
    python scripts/run_pipeline.py --offline data/sample/fake_reports.csv --dry-run
    python scripts/run_pipeline.py --dry-run          # vraie couche, rien n'est écrit
    python scripts/run_pipeline.py                    # vraie couche, écriture après sauvegarde
    python scripts/run_pipeline.py --item-id <ID>     # autre item (sinon ARCGIS_ITEM_ID, puis fields.yaml)

Journal : console + logs/pipeline.log ; gravités remplies : data/processed/gravite_remplie_log.csv
"""

import argparse
import logging
import sys
from pathlib import Path

# Rendre les paquets src et classify importables depuis scripts/
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.pipeline.pipeline import GRAVITY_LOGGER_NAME, run  # noqa: E402

LOG_PATH = ROOT_DIR / "logs" / "pipeline.log"


def setup_logging():
    """
    Journal dans la console et dans logs/pipeline.log (jamais de mot de passe).
    Les lignes de traçabilité des gravités remplies (une par signalement) ne vont que
    dans le fichier : la console affiche seulement leur nombre dans le résumé.
    """
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    console = logging.StreamHandler()
    console.addFilter(lambda record: not record.name.startswith(GRAVITY_LOGGER_NAME))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s : %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[console, logging.FileHandler(LOG_PATH, encoding="utf-8")],
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Pipeline CityFix-AI (R4)")
    parser.add_argument("--dry-run", action="store_true",
                        help="tout calculer sans rien écrire ; aperçu dans data/processed/pipeline_preview.csv")
    parser.add_argument("--offline", metavar="PATH",
                        help="lire un export CSV/GeoJSON local au lieu d'ArcGIS (références fictives de data/sample)")
    parser.add_argument("--limit", type=int, metavar="N",
                        help="nombre maximum de photos analysées par l'IA")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--only-sim", action="store_true", help="seulement les signalements simulés [SIM]")
    group.add_argument("--only-real", action="store_true", help="seulement les vrais signalements")
    parser.add_argument("--item-id", metavar="ID",
                        help="item de la couche signalements_cityfix (sinon ARCGIS_ITEM_ID du .env, "
                             "sinon config/fields.yaml)")
    # Quartier / distances : normalement remplis AVANT par scripts/R1/jointure_2_2.py
    spatial = parser.add_mutually_exclusive_group()
    spatial.add_argument("--spatial-fill", dest="spatial_fill", action="store_true", default=None,
                         help="secours : compléter soi-même les quartiers / distances vides "
                              "(sinon : spatial_fill de config/fields.yaml, false par défaut)")
    spatial.add_argument("--no-spatial-fill", dest="spatial_fill", action="store_false", default=None,
                         help="ne jamais compléter les quartiers / distances vides")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit doit être un entier positif")
    return args


def main(argv=None):
    args = parse_args(argv)
    setup_logging()
    logger = logging.getLogger("run_pipeline")

    try:
        output = run(
            offline_path=args.offline,
            dry_run=args.dry_run,
            limit=args.limit,
            only_sim=args.only_sim,
            only_real=args.only_real,
            spatial_fill=args.spatial_fill,
            item_id=args.item_id,
        )
    except (ConnectionError, LookupError, PermissionError, FileNotFoundError, ValueError) as error:
        logger.error("Pipeline arrêté : %s", error)
        return 1

    # Code de sortie 1 si l'écriture a été refusée ou si des mises à jour ont échoué
    return 1 if output["permission_denied"] or output["result"]["failure"] else 0


if __name__ == "__main__":
    sys.exit(main())
