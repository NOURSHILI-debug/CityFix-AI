"""
Prétraitement des données CityFix-AI.

Mode hors ligne : charger un export CSV ou GeoJSON de la couche
signalements_cityfix, sans connexion à ArcGIS.
"""

import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

from src.config import CONFIG, CREATION_DATE, FIELDS, COLUMNS

logger = logging.getLogger(__name__)

# Noms possibles des colonnes techniques dans les exports (comparés en minuscules)
OBJECTID_NAMES = ("objectid", "fid", "oid")
LAT_NAMES = ("lat", "latitude", "y")
LON_NAMES = ("lon", "long", "longitude", "x")

# Colonne temporaire pour l'identifiant des entités GeoJSON
_FEATURE_ID = "_feature_id"


def load_reports_local(path):
    """
    Lit un export CSV ou GeoJSON de la couche dans un DataFrame.

    Résultat :
    - les champs de la couche avec leurs noms réels (fields.yaml) ;
    - les colonnes objectid, lat, lon (WGS84) ;
    - les dates en datetime UTC, les nombres convertis.
    """
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".csv":
        # utf-8-sig : enlève le BOM éventuel des exports ArcGIS
        df = pd.read_csv(path, encoding="utf-8-sig")
    elif suffix in (".geojson", ".json"):
        df = _read_geojson(path)
    else:
        raise ValueError(f"Format non pris en charge : {path.name} (CSV ou GeoJSON)")

    df = _rename_columns(df)
    df = _fix_web_mercator(df)
    df = convert_types(df)

    # Avertir si des champs obligatoires manquent (les champs optionnels peuvent manquer)
    required = [FIELDS[name] for name in FIELDS if name not in CONFIG["optional_fields"]]
    missing = [col for col in required if col not in df.columns]
    if missing:
        logger.warning("Champs absents de l'export : %s", ", ".join(missing))

    return df


def _read_geojson(path):
    """Lit un GeoJSON de points : propriétés + coordonnées [lon, lat]."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    rows = []
    for feature in data["features"]:
        row = dict(feature.get("properties") or {})
        geometry = feature.get("geometry")
        if geometry and geometry.get("type") == "Point":
            row[COLUMNS["lon"]], row[COLUMNS["lat"]] = geometry["coordinates"][:2]
        row[_FEATURE_ID] = feature.get("id")
        rows.append(row)

    return pd.DataFrame(rows)


def _rename_columns(df):
    """Renomme les colonnes vers les noms attendus (sans tenir compte de la casse)."""
    targets = {name.lower(): name for name in FIELDS.values()}
    for name in OBJECTID_NAMES:
        targets.setdefault(name, COLUMNS["objectid"])
    for name in LAT_NAMES:
        targets.setdefault(name, COLUMNS["lat"])
    for name in LON_NAMES:
        targets.setdefault(name, COLUMNS["lon"])

    renames = {}
    for col in df.columns:
        target = targets.get(str(col).lower())
        # On garde la première colonne trouvée pour chaque nom cible
        if target and target not in df.columns and target not in renames.values():
            renames[col] = target
    df = df.rename(columns=renames)

    # GeoJSON : identifiant d'entité utilisé si aucun champ objectid
    if _FEATURE_ID in df.columns:
        if COLUMNS["objectid"] not in df.columns:
            df = df.rename(columns={_FEATURE_ID: COLUMNS["objectid"]})
        else:
            df = df.drop(columns=_FEATURE_ID)

    return df


def _fix_web_mercator(df):
    """Si les coordonnées sont en Web Mercator (mètres), les convertir en WGS84."""
    lat, lon = COLUMNS["lat"], COLUMNS["lon"]
    if lat not in df.columns or lon not in df.columns:
        logger.warning("Coordonnées absentes de l'export (colonnes %s / %s)", lat, lon)
        return df

    if df[lon].abs().max() > 180 or df[lat].abs().max() > 90:
        transformer = Transformer.from_crs(3857, 4326, always_xy=True)
        df[lon], df[lat] = transformer.transform(df[lon].to_numpy(), df[lat].to_numpy())

    return df


def to_utc_series(series):
    """Convertit une colonne de dates en datetime UTC (epoch ms ArcGIS, texte ou datetime)."""
    if pd.api.types.is_numeric_dtype(series):
        # ArcGIS renvoie les dates en millisecondes depuis 1970, en UTC
        return pd.to_datetime(series, unit="ms", utc=True)
    # Texte : les dates sans fuseau sont considérées comme UTC
    return pd.to_datetime(series, utc=True, errors="coerce", format="mixed")


def to_utc_timestamp(value):
    """
    Convertit une date isolée en pandas Timestamp UTC.

    Accepte un datetime (avec fuseau), un Timestamp ou des millisecondes epoch.
    Retourne None si la valeur est vide.
    """
    if value is None:
        return None
    # Nombre = millisecondes epoch (format ArcGIS)
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        if pd.isna(value):
            return None
        return pd.Timestamp(int(value), unit="ms", tz="UTC")
    if pd.isna(value):
        return None

    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        logger.warning("Date sans fuseau horaire, considérée comme UTC : %s", value)
        return timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC")


def sim_mask(df, only_sim=False, only_real=False):
    """Même filtre que sim_where (arcgis_client), en pandas : description commençant par « [SIM] Signalement simule »."""
    is_sim = df[FIELDS["description"]].fillna("").astype(str).str.startswith(CONFIG["sim"]["prefix"])
    if only_sim:
        return is_sim
    if only_real:
        return ~is_sim
    return pd.Series(True, index=df.index)


def report_dates(df):
    """
    Date de chaque signalement, en UTC : date_signalement, ou CreationDate (editor tracking
    ArcGIS, toujours remplie) quand elle est vide. Retourne (dates, secours) : secours est vrai
    là où CreationDate a été utilisée. Ne modifie jamais df (date_signalement n'est pas écrite).
    """
    empty = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns, UTC]")
    dates = to_utc_series(df[FIELDS["date_signalement"]]) if FIELDS["date_signalement"] in df.columns else empty
    if CREATION_DATE not in df.columns:
        return dates, pd.Series(False, index=df.index)
    fallback = dates.isna() & to_utc_series(df[CREATION_DATE]).notna()
    return dates.where(~fallback, to_utc_series(df[CREATION_DATE])), fallback


def open_mask(df):
    """
    Masque des signalements ouverts : statut <> RESOLU.
    Un statut vide est considéré comme ouvert (valeur par défaut NOUVEAU).
    """
    return df[FIELDS["statut"]] != CONFIG["status"]["resolved"]


def is_missing(value):
    """Vrai si la valeur est vide (None, NaN, NaT, pd.NA)."""
    try:
        return value is None or bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def same_value(old, new):
    """Deux valeurs sont-elles identiques ? (vides égaux, nombres à 1e-6 près, sinon texte)"""
    if is_missing(old) and is_missing(new):
        return True
    if is_missing(old) or is_missing(new):
        return False
    try:
        return abs(float(old) - float(new)) < 1e-6
    except (TypeError, ValueError):
        return str(old) == str(new)


def json_value(value):
    """Valeur pandas/numpy -> valeur JSON (vide -> None, numpy -> Python, date -> ISO)."""
    if is_missing(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, datetime):
        return value.isoformat()
    return value


def convert_types(df):
    """Convertit dates, entiers et réels selon field_types de fields.yaml."""
    types = CONFIG["field_types"]

    # Dates de fields.yaml + CreationDate (editor tracking) si elle est présente
    for col in [FIELDS[name] for name in types["dates"]] + [CREATION_DATE]:
        if col in df.columns:
            before = df[col].notna().sum()
            df[col] = to_utc_series(df[col])
            lost = before - df[col].notna().sum()
            if lost:
                logger.warning("%d date(s) illisible(s) dans %s", lost, col)

    for name in types["integers"]:
        col = FIELDS[name]
        if col in df.columns:
            # Int64 (avec majuscule) accepte les valeurs manquantes
            df[col] = pd.to_numeric(df[col], errors="coerce").round().astype("Int64")

    for name in types["doubles"]:
        col = FIELDS[name]
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df
