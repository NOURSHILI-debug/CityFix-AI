"""
Configuration CityFix-AI : lit config/fields.yaml et le fichier .env.

Utilisation :
    from src.config import CONFIG, FIELDS, COLUMNS, get_arcgis_credentials
    FIELDS["statut"]  # -> nom réel du champ dans la couche
"""

import logging
import os
from getpass import getpass
from pathlib import Path

import yaml
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# Racine du dépôt (src/config.py -> dossier parent de src/)
ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT_DIR / "config" / "fields.yaml"
ENV_PATH = ROOT_DIR / ".env"

def load_config(path=CONFIG_PATH):
    """Charge le fichier YAML et vérifie les valeurs essentielles."""
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Chaque nom logique utilisé ailleurs doit exister dans "fields"
    logical_names = (list(config["optional_fields"]) + list(config["protected_fields"])
                     + list(config["fill_only_fields"]))
    for names in config["field_types"].values():
        logical_names += names
    unknown = [name for name in logical_names if name not in config["fields"]]
    if unknown:
        raise ValueError(f"Champs logiques inconnus dans fields.yaml : {unknown}")

    # Un champ « rempli si vide » est écrit par le pipeline : il ne peut pas être protégé
    both = set(config["fill_only_fields"]) & set(config["protected_fields"])
    if both:
        raise ValueError(f"Champs à la fois protégés et « remplis si vides » : {sorted(both)}")

    # Gravité par défaut quand l'IA ne donne rien : 1, 2 ou 3
    if config["gravite_fallback"] not in (1, 2, 3) or isinstance(config["gravite_fallback"], bool):
        raise ValueError(f"gravite_fallback doit valoir 1, 2 ou 3 : {config['gravite_fallback']!r}")

    # Remplissage spatial de secours par le pipeline : true ou false
    if not isinstance(config["spatial_fill"], bool):
        raise ValueError(f"spatial_fill doit valoir true ou false : {config['spatial_fill']!r}")

    # Fenêtre des hotspots : nombre de jours positif, ou null (aucune fenêtre)
    window = config["hotspot"]["window_days"]
    if window is not None and (isinstance(window, bool) or not isinstance(window, int) or window < 1):
        raise ValueError(f"hotspot.window_days doit être un entier positif ou null : {window!r}")

    # tour_statuts : uniquement des valeurs de statut connues
    known_status = set(config["status"].values())
    bad_status = [s for s in config["tour_statuts"] if s not in known_status]
    if bad_status or not config["tour_statuts"]:
        raise ValueError(f"tour_statuts invalide : {config['tour_statuts']} (valeurs : {sorted(known_status)})")
    if not isinstance(config["tour_size"], int) or config["tour_size"] < 1:
        raise ValueError(f"tour_size doit être un entier positif : {config['tour_size']!r}")

    # Couches de référence : un titre (secours) et un champ de nom (texte ou liste non vide)
    for key, ref in config["reference_layers"].items():
        if not isinstance(ref, dict) or not ref.get("title"):
            raise ValueError(f"reference_layers.{key} : « title » manquant")
        name_field = ref.get("name_field")
        if not name_field or not isinstance(name_field, (str, list)):
            raise ValueError(f"reference_layers.{key}.name_field doit être un texte ou une liste non vide")

    return config


def reference_name_candidates(key):
    """Noms possibles du champ de nom de la couche de référence `key` (liste, dans l'ordre)."""
    name_field = CONFIG["reference_layers"][key]["name_field"]
    return [name_field] if isinstance(name_field, str) else list(name_field)


# Chargement unique, au premier import
CONFIG = load_config()
FIELDS = CONFIG["fields"]      # nom logique -> nom réel dans la couche
COLUMNS = CONFIG["columns"]    # colonnes techniques : objectid, lat, lon
# Date de création ArcGIS (editor tracking, lecture seule) : secours de date_signalement pour l'âge
CREATION_DATE = CONFIG["editor_tracking"]["creation_date"]

# Variables d'environnement depuis .env (les variables déjà définies sont gardées)
load_dotenv(ENV_PATH)


def get_item_id(override=None):
    """
    ID de l'item de la couche signalements_cityfix, par ordre de priorité :
    option --item-id (override), puis ARCGIS_ITEM_ID dans .env, puis config/fields.yaml.
    """
    for value in (override, os.getenv("ARCGIS_ITEM_ID")):
        if value and value.strip():
            return value.strip()
    return CONFIG["arcgis"]["item_id"]


def display_path(path):
    """Chemin lisible : relatif à la racine du dépôt si possible, avec des « / »."""
    path = Path(path)
    try:
        return path.resolve().relative_to(ROOT_DIR).as_posix()
    except ValueError:
        return str(path)


def get_arcgis_credentials(ask_password=False):
    """
    Retourne (url, username, password) pour ArcGIS Online.

    URL : ARCGIS_URL du .env, sinon arcgis.url de fields.yaml (organisation supcom).
    Le mot de passe est demandé avec getpass s'il n'est pas dans .env, ou toujours si
    ask_password est vrai (scripts de R1 : jamais de mot de passe lu dans un fichier).
    Ne jamais afficher ni journaliser le mot de passe.
    """
    url = (os.getenv("ARCGIS_URL") or "").strip() or CONFIG["arcgis"]["url"]
    if url.rstrip("/").lower() != CONFIG["arcgis"]["url"].rstrip("/").lower():
        logger.warning("ARCGIS_URL du .env (%s) différent de l'organisation de l'équipe (%s) : "
                       "corriger la ligne ARCGIS_URL du fichier .env.", url, CONFIG["arcgis"]["url"])

    username = (os.getenv("ARCGIS_USERNAME") or "").strip()
    if not username:
        username = input("Nom d'utilisateur ArcGIS : ").strip()

    password = None if ask_password else os.getenv("ARCGIS_PASSWORD")
    if not password:
        password = getpass(f"Mot de passe ArcGIS pour {username} : ")

    return url, username, password
