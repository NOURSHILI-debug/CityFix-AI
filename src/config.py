"""
Configuration CityFix-AI : lit config/fields.yaml et le fichier .env.

Utilisation :
    from src.config import CONFIG, FIELDS, COLUMNS, get_arcgis_credentials
    FIELDS["statut"]  # -> nom réel du champ dans la couche
"""

import os
from getpass import getpass
from pathlib import Path

import yaml
from dotenv import load_dotenv

# Racine du dépôt (src/config.py -> dossier parent de src/)
ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT_DIR / "config" / "fields.yaml"
ENV_PATH = ROOT_DIR / ".env"

# Valeurs autorisées pour gravity_source
GRAVITY_SOURCES = ("citizen", "ai", "max")


def load_config(path=CONFIG_PATH):
    """Charge le fichier YAML et vérifie les valeurs essentielles."""
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if config["gravity_source"] not in GRAVITY_SOURCES:
        raise ValueError(
            f"gravity_source invalide : {config['gravity_source']!r} "
            f"(valeurs autorisées : {', '.join(GRAVITY_SOURCES)})"
        )

    # Chaque nom logique utilisé ailleurs doit exister dans "fields"
    logical_names = list(config["optional_fields"]) + list(config["protected_fields"])
    for names in config["field_types"].values():
        logical_names += names
    unknown = [name for name in logical_names if name not in config["fields"]]
    if unknown:
        raise ValueError(f"Champs logiques inconnus dans fields.yaml : {unknown}")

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

# Variables d'environnement depuis .env (les variables déjà définies sont gardées)
load_dotenv(ENV_PATH)


def get_arcgis_credentials():
    """
    Retourne (url, username, password) pour ArcGIS Online.

    Le mot de passe est demandé avec getpass s'il n'est pas dans .env.
    Ne jamais afficher ni journaliser le mot de passe.
    """
    url = os.getenv("ARCGIS_URL") or "https://www.arcgis.com"

    username = (os.getenv("ARCGIS_USERNAME") or "").strip()
    if not username:
        username = input("Nom d'utilisateur ArcGIS : ").strip()

    password = os.getenv("ARCGIS_PASSWORD")
    if not password:
        password = getpass(f"Mot de passe ArcGIS pour {username} : ")

    return url, username, password
