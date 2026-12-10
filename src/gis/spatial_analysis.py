"""
Analyses spatiales CityFix-AI (R4), sans ArcGIS :
- distance haversine ;
- détection des hotspots (DBSCAN) et leur résumé ;
- quartier et distances école/hôpital, méthode de R1 (tâche 2.2) : compute_spatial (calcul),
  fill_spatial (remplit seulement les valeurs vides), utilisés par scripts/R1/jointure_2_2.py
  et, en secours, par le pipeline.
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer
from shapely.geometry import Point, shape
from sklearn.cluster import DBSCAN

from src.config import CONFIG, FIELDS, COLUMNS
from src.data.preprocessing import json_value, open_mask, report_dates, to_utc_timestamp

logger = logging.getLogger(__name__)

HOTSPOTS_FILE = "hotspots.geojson"

# Champs de la jointure spatiale de R1 (noms logiques), écrits par scripts/R1/jointure_2_2.py
SPATIAL_FIELDS = ["quartier", "dist_ecole_m", "dist_hopital_m"]
# Colonne technique de compute_spatial : point hors de tout quartier (quartier le plus proche)
OUTSIDE_COLUMN = "hors_quartier"

# Rayon terrestre moyen, en mètres (le même pour haversine et DBSCAN)
EARTH_RADIUS_M = 6_371_000

# Valeur par défaut de detect_hotspots(window_days) : « prendre fields.yaml » (None = aucune fenêtre)
_FROM_CONFIG = object()

# WGS84 (lon, lat) -> UTM 32N (mètres), comme le script de R1
_TO_UTM = Transformer.from_crs(4326, CONFIG["crs_metric"], always_xy=True)


def haversine_m(lat1, lon1, lat2, lon2):
    """Distance à vol d'oiseau en mètres (accepte aussi des tableaux numpy)."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(a))


# -----------------------------------------------------
# Hotspots
# -----------------------------------------------------

def detect_hotspots(df, eps_m=None, min_samples=None, window_days=_FROM_CONFIG, now=None):
    """
    Détecte les hotspots avec DBSCAN (distance haversine).

    Seuls les signalements ouverts des window_days derniers jours sont utilisés (date du
    signalement : date_signalement, sinon CreationDate) ; window_days None = aucune fenêtre.
    Retourne une copie avec hotspot (0/1) et cluster_id (-1 = aucun) pour chaque ligne ;
    les lignes non utilisées valent 0 / -1.
    Paramètres non donnés -> valeurs de fields.yaml (section hotspot).
    """
    params = CONFIG["hotspot"]
    eps_m = params["eps_m"] if eps_m is None else eps_m
    min_samples = params["min_samples"] if min_samples is None else min_samples
    window_days = params["window_days"] if window_days is _FROM_CONFIG else window_days
    now = pd.Timestamp.now(tz="UTC") if now is None else to_utc_timestamp(now)

    df = df.copy()
    lat, lon, cluster_col = COLUMNS["lat"], COLUMNS["lon"], COLUMNS["cluster_id"]

    # Lignes utilisées : ouvertes, récentes (si fenêtre) et localisées
    if window_days is None:
        recent = pd.Series(True, index=df.index)
    else:
        dates, _ = report_dates(df)
        recent = dates >= now - pd.Timedelta(days=window_days)
    used = open_mask(df) & recent & df[lat].notna() & df[lon].notna()

    df[cluster_col] = -1
    if used.any():
        # Haversine de scikit-learn : coordonnées [lat, lon] en radians, eps en radians
        coords = np.radians(df.loc[used, [lat, lon]].to_numpy(dtype=float))
        model = DBSCAN(
            eps=eps_m / EARTH_RADIUS_M,
            min_samples=min_samples,
            metric="haversine",
            algorithm="ball_tree",
        )
        df.loc[used, cluster_col] = model.fit_predict(coords)

    df[FIELDS["hotspot"]] = (df[cluster_col] >= 0).astype(int)
    return df


def _mode(series):
    """Valeur la plus fréquente (égalité : ordre alphabétique) ; None si vide."""
    counts = series.dropna().value_counts()
    if counts.empty:
        return None
    return sorted(counts[counts == counts.max()].index)[0]


def hotspot_summary(df):
    """
    Une ligne par hotspot : centroïde, nombre de signalements,
    catégorie dominante, score moyen et quartier le plus fréquent.
    """
    lat, lon, cluster_col = COLUMNS["lat"], COLUMNS["lon"], COLUMNS["cluster_id"]
    score_col = FIELDS["score_priorite"]
    columns = [cluster_col, lat, lon, "nb_signalements",
               "categorie_dominante", "score_moyen", "quartier_principal"]

    rows = []
    for cluster, group in df[df[cluster_col] >= 0].groupby(cluster_col):
        if score_col in group.columns:
            score = pd.to_numeric(group[score_col], errors="coerce").mean()
        else:
            score = np.nan
        rows.append({
            cluster_col: int(cluster),
            lat: round(group[lat].mean(), 6),
            lon: round(group[lon].mean(), 6),
            "nb_signalements": len(group),
            "categorie_dominante": _mode(group[FIELDS["categorie"]]),
            "score_moyen": round(score, 1) if pd.notna(score) else np.nan,
            "quartier_principal": _mode(group[FIELDS["quartier"]]),
        })

    summary = pd.DataFrame(rows, columns=columns)
    return summary.sort_values(["nb_signalements", cluster_col], ascending=[False, True]).reset_index(drop=True)


def write_geojson(collection, path):
    """Écrit une FeatureCollection GeoJSON (UTF-8, fins de ligne \\n). Retourne le chemin."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(collection, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return path


def hotspots_geojson(summary):
    """Un point par hotspot (centroïde) avec les colonnes du résumé en attributs."""
    lat, lon = COLUMNS["lat"], COLUMNS["lon"]
    features = []
    for _, row in summary.iterrows():
        properties = {col: json_value(row[col]) for col in summary.columns if col not in (lat, lon)}
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [round(float(row[lon]), 6), round(float(row[lat]), 6)]},
            "properties": properties,
        })
    return {"type": "FeatureCollection", "features": features}


def export_hotspots(df, export_dir):
    """
    Écrit hotspots.geojson à partir de hotspot_summary(df), même s'il n'y a aucun
    hotspot (FeatureCollection vide). Retourne (chemin, nombre de hotspots).
    """
    summary = hotspot_summary(df)
    path = write_geojson(hotspots_geojson(summary), Path(export_dir) / HOTSPOTS_FILE)
    return path, len(summary)


# -----------------------------------------------------
# Quartier et distances (méthode de R1)
# -----------------------------------------------------

def _load_quartiers(quartiers):
    """
    Liste (nom, polygone en UTM 32N) à partir :
    - d'un chemin vers un GeoJSON, ou d'un GeoJSON déjà chargé (dict) ;
    - d'un GeoDataFrame (geopandas), ramené en WGS84.
    """
    name_field = CONFIG["reference_name_column"]

    if isinstance(quartiers, (str, Path)):
        with open(quartiers, encoding="utf-8") as f:
            quartiers = json.load(f)

    if isinstance(quartiers, dict):
        items = [(feature["properties"][name_field], shape(feature["geometry"]))
                 for feature in quartiers["features"]]
    else:
        if getattr(quartiers, "crs", None) is not None:
            quartiers = quartiers.to_crs(4326)
        items = list(zip(quartiers[name_field], quartiers.geometry))

    # interleaved=False : pyproj reçoit les tableaux x et y séparément
    return [(name, shapely.transform(geometry, _TO_UTM.transform, interleaved=False))
            for name, geometry in items]


def _locate_quartier(point, polygons):
    """(nom, hors) : quartier contenant le point ; sinon le plus proche, avec hors = True."""
    for name, polygon in polygons:
        if polygon.covers(point):
            return name, False
    return min(polygons, key=lambda item: item[1].distance(point))[0], True


def _nearest_distance_m(x, y, ref_df):
    """Distance (m, arrondie à 0,1) de chaque point (x, y en UTM) au plus proche point de ref_df."""
    if ref_df is None or len(ref_df) == 0:
        logger.warning("Aucun point de référence : distances non calculées")
        return np.full(len(x), np.nan)

    ref_x, ref_y = _TO_UTM.transform(
        ref_df[COLUMNS["lon"]].to_numpy(dtype=float),
        ref_df[COLUMNS["lat"]].to_numpy(dtype=float),
    )
    # Matrice points x références, puis minimum par point
    distances = np.hypot(x[:, None] - ref_x[None, :], y[:, None] - ref_y[None, :])
    return np.round(distances.min(axis=1), 1)


def is_blank(series):
    """Vrai si la valeur est vide ou ne contient que des espaces."""
    return series.map(lambda value: bool(pd.isna(value)) or str(value).strip() == "").astype(bool)


def located_mask(df):
    """Signalements qui ont des coordonnées (lat et lon)."""
    return df[COLUMNS["lat"]].notna() & df[COLUMNS["lon"]].notna()


def spatial_empty_mask(df):
    """Signalements dont au moins un des 3 champs quartier / dist_ecole_m / dist_hopital_m est vide."""
    empty = pd.Series(False, index=df.index)
    for name in SPATIAL_FIELDS:
        col = FIELDS[name]
        empty |= is_blank(df[col]) if col in df.columns else True
    return empty


def compute_spatial(df, quartiers, ecoles_df, hopitaux_df):
    """
    Méthode de R1 (tâche 2.2), pour CHAQUE signalement localisé de df, sans modifier df :
    - quartier : polygone qui contient le point (shapely) ; hors de tout quartier, le quartier
      le plus proche (le champ est donc toujours rempli) ;
    - dist_ecole_m, dist_hopital_m : distance à vol d'oiseau au point le plus proche, calculée en
      UTM 32N (EPSG:32632) avec pyproj, jamais en degrés, arrondie à 0,1 m.

    quartiers : chemin GeoJSON, dict GeoJSON ou (Geo)DataFrame avec une colonne geometry.
    ecoles_df, hopitaux_df : DataFrames avec colonnes lat / lon.
    Retourne un DataFrame (même index que df) : quartier, dist_ecole_m, dist_hopital_m et
    hors_quartier (True : hors de tout quartier, quartier le plus proche utilisé).
    Signalement sans coordonnées : valeurs vides, hors_quartier False.
    """
    q_col, de_col, dh_col = (FIELDS[name] for name in SPATIAL_FIELDS)
    result = pd.DataFrame({q_col: pd.Series(None, index=df.index, dtype=object),
                           de_col: np.nan, dh_col: np.nan, OUTSIDE_COLUMN: False}, index=df.index)

    located = located_mask(df).to_numpy()
    if not located.any():
        return result

    # Projection des signalements localisés en UTM 32N
    x, y = _TO_UTM.transform(
        df.loc[located, COLUMNS["lon"]].to_numpy(dtype=float),
        df.loc[located, COLUMNS["lat"]].to_numpy(dtype=float),
    )
    x, y = np.asarray(x), np.asarray(y)

    polygons = _load_quartiers(quartiers)
    found = [_locate_quartier(Point(px, py), polygons) for px, py in zip(x, y)]
    result.loc[located, q_col] = [name for name, _ in found]
    result.loc[located, OUTSIDE_COLUMN] = [outside for _, outside in found]
    result.loc[located, de_col] = _nearest_distance_m(x, y, ecoles_df)
    result.loc[located, dh_col] = _nearest_distance_m(x, y, hopitaux_df)
    return result


def fill_spatial(df, quartiers, ecoles_df, hopitaux_df):
    """
    Remplit quartier, dist_ecole_m et dist_hopital_m UNIQUEMENT là où ils sont vides
    (les valeurs existantes de R1 ne sont jamais écrasées). Calcul : compute_spatial.

    quartiers : chemin GeoJSON, dict GeoJSON ou GeoDataFrame.
    ecoles_df, hopitaux_df : DataFrames avec colonnes lat / lon.
    """
    df = df.copy()
    q_col, de_col, dh_col = (FIELDS[name] for name in SPATIAL_FIELDS)

    for col in (q_col, de_col, dh_col):
        if col not in df.columns:
            df[col] = np.nan
    # Colonne quartier en texte (une colonne entièrement vide est lue comme float)
    if not pd.api.types.is_string_dtype(df[q_col]):
        df[q_col] = df[q_col].astype(object)
    for col in (de_col, dh_col):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    empty = {q_col: is_blank(df[q_col]), de_col: df[de_col].isna(), dh_col: df[dh_col].isna()}
    todo = (empty[q_col] | empty[de_col] | empty[dh_col]) & located_mask(df)
    if not todo.any():
        return df

    computed = compute_spatial(df[todo], quartiers, ecoles_df, hopitaux_df)
    for col, is_empty in empty.items():
        rows = df.index[is_empty & todo]
        df.loc[rows, col] = computed.loc[rows, col]
    return df
