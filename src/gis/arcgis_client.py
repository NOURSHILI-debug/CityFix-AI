"""
Client ArcGIS Online pour CityFix-AI (R4), avec l'API ArcGIS pour Python.

Règles (voir CLAUDE.md) :
- jamais d'écriture dans la vue publique signalements_public ;
- jamais de modification de statut, date_resolution ni des champs citoyens ;
- sauvegarde CSV avant toute écriture ;
- le mot de passe n'est jamais affiché ni journalisé.
"""

import logging
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from arcgis.gis import GIS
from shapely.geometry import Polygon

from src.config import (
    COLUMNS,
    CONFIG,
    FIELDS,
    ROOT_DIR,
    get_arcgis_credentials,
    reference_name_candidates,
)
from src.data.preprocessing import convert_types, is_missing, to_utc_series, to_utc_timestamp

logger = logging.getLogger(__name__)

BATCH_SIZE = 100                          # nombre de mises à jour par appel edit_features
BACKUP_DIR = ROOT_DIR / "data" / "backups"

# Champs que R4 ne doit jamais modifier (noms réels)
PROTECTED_FIELDS = {FIELDS[name] for name in CONFIG["protected_fields"]}
# Champs demandés à R1 mais peut-être pas encore créés (noms réels)
OPTIONAL_FIELDS = {FIELDS[name] for name in CONFIG["optional_fields"]}


# -----------------------------------------------------
# Connexion et accès aux couches
# -----------------------------------------------------

def connect():
    """Connexion à ArcGIS Online avec .env (mot de passe demandé par getpass s'il manque)."""
    url, username, password = get_arcgis_credentials()
    try:
        gis = GIS(url, username, password)
    except Exception as error:
        # Le mot de passe ne doit jamais apparaître dans un message
        message = str(error).replace(password, "***") if password else str(error)
        if "invalid username or password" in message.lower():
            hint = "nom d'utilisateur ou mot de passe incorrect"
        else:
            hint = "vérifier ARCGIS_URL, les identifiants et la connexion Internet"
        raise ConnectionError(
            f"Connexion à {url} impossible pour « {username} » : {hint}.\nDétail : {message}"
        ) from None

    if gis.users.me is None:
        raise ConnectionError("Connexion anonyme : ARCGIS_USERNAME est vide ?")
    logger.info("Connecté à %s en tant que %s", url, gis.users.me.username)
    return gis


def first_layer(item):
    """
    Première FeatureLayer d'un item, avec une erreur claire s'il n'y en a pas.

    item.layers attrape TOUTE erreur de chargement et renvoie une liste vide
    (ex. module « six » manquant affiché comme « aucune couche »). Dans ce cas on
    relance item._populate_layers() pour récupérer et remonter l'exception réelle.
    """
    layers = getattr(item, "layers", None) or []
    if layers:
        return layers[0]

    label = f"« {item.title} » ({item.id}, type {item.type})"
    populate = getattr(item, "_populate_layers", None)
    if callable(populate):
        try:
            populate()
        except Exception as error:
            hint = ""
            if isinstance(error, ImportError):
                hint = " Module Python manquant : lancer « pip install -r requirements.txt »."
            raise LookupError(
                f"Chargement des couches de l'item {label} impossible : "
                f"{type(error).__name__}: {error}.{hint}"
            ) from error
        # Le second essai a pu réussir (erreur passagère)
        layers = getattr(item, "layers", None) or []
        if layers:
            return layers[0]

    raise LookupError(f"L'item {label} ne contient aucune couche d'entités.")


def _get_item(gis, item_id):
    """Item ArcGIS par ID, avec une erreur claire s'il est introuvable ou inaccessible."""
    try:
        item = gis.content.get(item_id)
    except Exception as error:
        raise LookupError(f"Item {item_id} illisible : {type(error).__name__}: {error}") from error
    if item is None:
        raise LookupError(
            f"Item introuvable ou inaccessible : {item_id}. "
            "Vérifier l'ID dans config/fields.yaml et le partage de l'item."
        )
    return item


def get_layer(gis, item_id=None):
    """Première FeatureLayer de l'item (par défaut : signalements_cityfix, ID de fields.yaml)."""
    return first_layer(_get_item(gis, item_id or CONFIG["arcgis"]["item_id"]))


def find_item_by_title(gis, title):
    """
    Item de couche d'entités dont le titre est exactement `title` (sans tenir compte de la casse).
    Recherche limitée aux items de l'utilisateur connecté et de ses groupes.
    Erreur claire si 0 ou plus d'un item correspond.
    """
    me = gis.users.me
    scopes = [f"owner:{me.username}"] + [f"group:{group.id}" for group in (me.groups or [])]

    found = {}
    for scope in scopes:
        results = gis.content.search(
            query=f'title:"{title}" AND {scope}', item_type="Feature Layer", max_items=100
        )
        for item in results:
            # La recherche ArcGIS est approximative : on garde le titre exact
            if item.title.strip().lower() == title.strip().lower():
                found[item.id] = item

    if not found:
        raise LookupError(
            f"Aucune couche intitulée « {title} » parmi les items de {me.username} et de ses groupes."
        )
    if len(found) > 1:
        details = ", ".join(f"{item.id} (propriétaire {item.owner})" for item in found.values())
        raise LookupError(
            f"{len(found)} couches intitulées « {title} » : {details}. "
            "Supprimer ou renommer les doublons, ou utiliser get_layer(gis, item_id)."
        )
    return next(iter(found.values()))


def find_layer_by_title(gis, title):
    """Première FeatureLayer de l'item intitulé `title` (voir find_item_by_title)."""
    return first_layer(find_item_by_title(gis, title))


def get_reference_item(gis, key):
    """
    Item de la couche de référence `key` (clé de reference_layers dans fields.yaml) :
    par item_id d'abord ; par titre exact si l'ID est absent, introuvable ou inaccessible.
    """
    ref = CONFIG["reference_layers"][key]
    item_id = ref.get("item_id")
    if item_id:
        try:
            return _get_item(gis, item_id)
        except LookupError as error:
            logger.warning("Couche de référence %s : %s -> recherche par titre « %s ».",
                           key, error, ref["title"])
    return find_item_by_title(gis, ref["title"])


def get_reference_layer(gis, key):
    """Première FeatureLayer de la couche de référence `key` (voir get_reference_item)."""
    return first_layer(get_reference_item(gis, key))


def layer_field_names(layer):
    """Noms réels des champs de la couche."""
    return [field["name"] for field in layer.properties.fields]


def count_features(layer, where="1=1"):
    """Nombre d'entités qui respectent la clause SQL `where` (lecture seule)."""
    return layer.query(where=where, return_count_only=True)


# -----------------------------------------------------
# Lecture des données
# -----------------------------------------------------

def _features_to_rows(feature_set):
    """Attributs bruts de chaque entité + lon/lat d'un point (None sinon)."""
    rows = []
    for feature in feature_set.features:
        row = dict(feature.attributes)
        geometry = feature.geometry or {}
        row[COLUMNS["lon"]] = geometry.get("x")
        row[COLUMNS["lat"]] = geometry.get("y")
        rows.append(row)
    return rows


def fetch_reports(layer, where="1=1"):
    """
    Signalements de la couche dans un DataFrame :
    noms réels des champs + objectid, lat, lon (WGS84) ; dates en datetime UTC.
    """
    feature_set = layer.query(where=where, out_fields="*", out_sr=4326, return_geometry=True)
    columns = layer_field_names(layer) + [COLUMNS["lon"], COLUMNS["lat"]]
    df = pd.DataFrame(_features_to_rows(feature_set), columns=columns)

    # Champ identifiant de la couche (OBJECTID, objectid, FID...) -> objectid
    df = df.rename(columns={layer.properties.objectIdField: COLUMNS["objectid"]})

    # Toutes les dates ArcGIS (ms epoch UTC) -> datetime UTC
    for field in layer.properties.fields:
        if field["type"] == "esriFieldTypeDate" and field["name"] in df.columns:
            df[field["name"]] = to_utc_series(df[field["name"]])

    # Entiers et réels de fields.yaml
    return convert_types(df)


def _find_field(layer, name):
    """Nom réel d'un champ de la couche, sans tenir compte de la casse (None si absent)."""
    for real_name in layer_field_names(layer):
        if real_name.lower() == name.lower():
            return real_name
    return None


def find_name_field(layer, candidates):
    """
    Premier candidat qui existe dans la couche : casse exacte d'abord (dans l'ordre),
    puis sans tenir compte de la casse. Retourne le nom réel du champ, ou None.
    """
    names = layer_field_names(layer)
    for candidate in candidates:
        if candidate in names:
            return candidate
    for candidate in candidates:
        real_name = _find_field(layer, candidate)
        if real_name:
            return real_name
    return None


def _esri_polygon_to_shapely(geometry):
    """Polygone JSON Esri (rings) -> polygone shapely (trous et multi-parties gérés)."""
    polygon = Polygon()
    for ring in (geometry or {}).get("rings", []):
        if len(ring) >= 4:
            # Règle pair-impair : un anneau à l'intérieur d'un autre devient un trou
            polygon = polygon.symmetric_difference(Polygon(ring))
    return polygon


def fetch_reference(gis, key):
    """
    Couche de référence `key` (clé de reference_layers : quartiers, ecoles...) dans un
    DataFrame (WGS84), le nom étant toujours dans la colonne reference_name_column :
    - points (ecoles, hopitaux) : objectid, nom, lat, lon ;
    - polygones (quartiers) : objectid, nom, geometry (polygone shapely).
    Le DataFrame des quartiers peut être passé tel quel à fill_spatial.
    """
    layer = get_reference_layer(gis, key)
    name_col = CONFIG["reference_name_column"]
    candidates = reference_name_candidates(key)
    name_field = find_name_field(layer, candidates)
    geometry_type = layer.properties.geometryType

    if name_field is None:
        message = (f"Aucun champ de nom ({' / '.join(candidates)}) dans la couche {key} "
                   f"(champs : {', '.join(layer_field_names(layer))}). "
                   f"Corriger reference_layers.{key}.name_field dans config/fields.yaml.")
        if geometry_type == "esriGeometryPolygon":
            raise LookupError(message)  # le nom est indispensable pour les quartiers
        logger.warning(message)
    else:
        logger.info("Couche de référence %s : champ de nom « %s »", key, name_field)

    feature_set = layer.query(where="1=1", out_fields="*", out_sr=4326, return_geometry=True)
    oid_field = layer.properties.objectIdField

    rows = []
    for feature in feature_set.features:
        attributes = feature.attributes
        row = {
            COLUMNS["objectid"]: attributes.get(oid_field),
            name_col: attributes.get(name_field) if name_field else None,
        }
        geometry = feature.geometry or {}
        if geometry_type == "esriGeometryPolygon":
            row["geometry"] = _esri_polygon_to_shapely(geometry)
        else:
            row[COLUMNS["lat"]] = geometry.get("y")
            row[COLUMNS["lon"]] = geometry.get("x")
        rows.append(row)

    return pd.DataFrame(rows)


# -----------------------------------------------------
# Photos (pièces jointes)
# -----------------------------------------------------

def _is_image(attachment, key="contentType"):
    return str(attachment.get(key) or "").lower().startswith("image/")


def download_photo(layer, objectid, dest_dir):
    """Télécharge la première image jointe au signalement ; retourne son chemin, ou None."""
    images = [att for att in layer.attachments.get_list(oid=objectid) if _is_image(att)]
    if not images:
        return None

    # Un sous-dossier par signalement : deux photos de même nom ne s'écrasent pas
    folder = Path(dest_dir) / str(objectid)
    folder.mkdir(parents=True, exist_ok=True)
    paths = layer.attachments.download(oid=objectid, attachment_id=images[0]["id"], save_path=str(folder))
    return Path(paths[0]) if paths else None


def reports_with_photos(layer, where="1=1"):
    """objectid des signalements ayant au moins une image jointe (lecture seule)."""
    if not layer.properties.get("hasAttachments", False):
        return set()
    rows = layer.attachments.search(where=where, as_df=False)
    return {row["PARENTOBJECTID"] for row in rows if _is_image(row, "CONTENTTYPE")}


def count_reports_with_photos(layer, where="1=1"):
    """Nombre de signalements ayant au moins une image jointe (lecture seule)."""
    return len(reports_with_photos(layer, where))


# -----------------------------------------------------
# Écriture (toujours précédée d'une sauvegarde)
# -----------------------------------------------------

def backup_layer(layer, dest_dir=BACKUP_DIR):
    """
    Sauvegarde tous les attributs de la couche dans un CSV horodaté (UTC), avant écriture.
    Valeurs brutes ArcGIS (dates en ms epoch) + lat/lon. Retourne le chemin du fichier.
    """
    feature_set = layer.query(where="1=1", out_fields="*", out_sr=4326, return_geometry=True)
    df = pd.DataFrame(_features_to_rows(feature_set))

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    name = re.sub(r"[^\w-]", "_", str(layer.properties.get("name", "couche")))
    path = Path(dest_dir) / f"{name}_{stamp}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")

    logger.info("Sauvegarde : %s (%d entités)", path, len(df))
    return path


def _check_writable(layer):
    """Refuse d'écrire dans une vue, en particulier la vue publique."""
    public = CONFIG["arcgis"]["public_view_title"].lower()
    if layer.properties.get("isView", False) or public in str(layer.url).lower():
        raise PermissionError(f"Écriture refusée : {layer.url} est une vue (lecture seule).")


def _to_arcgis_value(value):
    """Valeur Python/pandas -> valeur JSON pour ArcGIS (dates en ms epoch UTC, vide -> None)."""
    if is_missing(value):
        return None
    if isinstance(value, (datetime, np.datetime64)):
        return round(to_utc_timestamp(value).timestamp() * 1000)
    if isinstance(value, np.generic):
        return value.item()  # numpy -> type Python natif (sérialisable en JSON)
    return value


def update_reports(layer, updates, backup_dir=BACKUP_DIR):
    """
    Met à jour des signalements existants.

    updates : liste de dicts {objectid: ..., champ: valeur, ...}.
    - refuse les champs protégés (statut, date_resolution, champs citoyens) ;
    - ignore, avec un avertissement, les champs absents de la couche ;
    - convertit les dates en ms epoch UTC ;
    - sauvegarde la couche, puis envoie par lots de 100 (edit_features).

    Retourne {"success": n, "failure": n, "skipped": n, "errors": [{objectid, error}]}.
    """
    _check_writable(layer)
    oid_key = COLUMNS["objectid"]
    oid_field = layer.properties.objectIdField
    existing = set(layer_field_names(layer))

    # 1. Préparer et vérifier TOUTES les mises à jour avant d'écrire quoi que ce soit
    features, dropped = [], set()
    for update in updates:
        if is_missing(update.get(oid_key)):
            raise ValueError(f"Mise à jour sans {oid_key} : {update}")
        attributes = {oid_field: int(update[oid_key])}
        for field, value in update.items():
            if field == oid_key:
                continue
            if field in PROTECTED_FIELDS:
                raise PermissionError(f"Champ protégé, jamais modifié par R4 : {field}")
            if field not in existing:
                dropped.add(field)
                continue
            attributes[field] = _to_arcgis_value(value)
        if len(attributes) > 1:
            features.append({"attributes": attributes})

    for field in sorted(dropped):
        if field in OPTIONAL_FIELDS:
            logger.warning("Champ optionnel pas encore créé dans la couche, ignoré : %s", field)
        else:
            logger.warning("Champ inconnu dans la couche, ignoré : %s", field)

    result = {"success": 0, "failure": 0, "skipped": len(updates) - len(features), "errors": []}
    if not features:
        logger.info("Aucune mise à jour à envoyer.")
        return result

    # 2. Sauvegarde obligatoire avant toute écriture
    backup_layer(layer, backup_dir)

    # 3. Envoi par lots ; rollback désactivé pour connaître le résultat de chaque entité
    for start in range(0, len(features), BATCH_SIZE):
        batch = features[start:start + BATCH_SIZE]
        try:
            response = layer.edit_features(updates=batch, rollback_on_failure=False)
        except Exception as error:
            result["failure"] += len(batch)
            result["errors"] += [{"objectid": f["attributes"][oid_field], "error": str(error)} for f in batch]
            continue

        for item in response.get("updateResults", []):
            if item.get("success"):
                result["success"] += 1
            else:
                error = item.get("error") or {}
                result["failure"] += 1
                result["errors"].append({
                    "objectid": item.get("objectId"),
                    "error": error.get("description") or str(error),
                })

    logger.info("Mises à jour : %d réussies, %d échouées, %d ignorées",
                result["success"], result["failure"], result["skipped"])
    return result
