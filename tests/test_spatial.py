"""Tests des analyses spatiales (src/gis/spatial_analysis.py)."""

import json
import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from src.config import CONFIG, COLUMNS, CREATION_DATE, FIELDS
from src.gis.spatial_analysis import (
    HOTSPOTS_FILE,
    OUTSIDE_COLUMN,
    compute_spatial,
    detect_hotspots,
    export_hotspots,
    fill_spatial,
    haversine_m,
    hotspot_summary,
)

NOW = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
STATUS = CONFIG["status"]
NAME = CONFIG["reference_name_column"]
LAT, LON, CLUSTER = COLUMNS["lat"], COLUMNS["lon"], COLUMNS["cluster_id"]

CENTER = (36.8625, 10.1956)
HOTSPOT_PARAMS = {"eps_m": 250, "min_samples": 8, "window_days": 30, "now": NOW}


def offset(lat, lon, north_m, east_m):
    """Déplace un point de north_m mètres vers le nord et east_m vers l'est."""
    return (lat + north_m / 111_320,
            lon + east_m / (111_320 * math.cos(math.radians(lat))))


def close_points(n):
    """n points sur une grille de 20 m autour du centre (tous à moins de 100 m)."""
    return [offset(*CENTER, 20 * (i % 4), 20 * (i // 4)) for i in range(n)]


FAR_POINTS = [offset(*CENTER, 3000, 0), offset(*CENTER, -2000, 4000)]


def make_reports(positions, statuts, days=1):
    return pd.DataFrame({
        FIELDS["statut"]: statuts,
        FIELDS["categorie"]: ["POTHOLE"] * len(positions),
        FIELDS["quartier"]: ["Ariana Centre"] * len(positions),
        FIELDS["date_signalement"]: [NOW - timedelta(days=days)] * len(positions),
        LAT: [p[0] for p in positions],
        LON: [p[1] for p in positions],
    })


# ---------- Haversine ----------

def test_haversine_one_degree_of_latitude():
    assert haversine_m(36.0, 10.0, 37.0, 10.0) == pytest.approx(111_195, rel=1e-4)


def test_haversine_short_distance():
    lat2, lon2 = offset(*CENTER, 200, 0)
    assert haversine_m(*CENTER, lat2, lon2) == pytest.approx(200, abs=1)


# ---------- Hotspots ----------

def test_ten_close_points_form_a_hotspot_two_far_do_not():
    df = make_reports(close_points(10) + FAR_POINTS, [STATUS["new"]] * 12)
    out = detect_hotspots(df, **HOTSPOT_PARAMS)

    assert out[FIELDS["hotspot"]].tolist() == [1] * 10 + [0, 0]
    assert out[CLUSTER].iloc[:10].nunique() == 1
    assert out[CLUSTER].iloc[0] >= 0
    assert out[CLUSTER].iloc[10:].tolist() == [-1, -1]


def test_resolved_points_are_ignored():
    # 6 ouverts + 4 résolus au même endroit : seulement 6 utilisés < 8 -> pas de hotspot
    statuts = [STATUS["new"]] * 6 + [STATUS["resolved"]] * 4
    out = detect_hotspots(make_reports(close_points(10), statuts), **HOTSPOT_PARAMS)
    assert out[FIELDS["hotspot"]].sum() == 0
    assert (out[CLUSTER] == -1).all()


def test_resolved_points_inside_a_hotspot_get_0():
    statuts = [STATUS["in_progress"]] * 10 + [STATUS["resolved"]] * 3
    out = detect_hotspots(make_reports(close_points(13), statuts), **HOTSPOT_PARAMS)
    assert out[FIELDS["hotspot"]].tolist() == [1] * 10 + [0] * 3
    assert out[CLUSTER].iloc[10:].tolist() == [-1] * 3


def test_old_points_outside_window_are_ignored():
    out = detect_hotspots(make_reports(close_points(10), [STATUS["new"]] * 10, days=45), **HOTSPOT_PARAMS)
    assert out[FIELDS["hotspot"]].sum() == 0


def test_window_none_means_no_time_window():
    df = make_reports(close_points(10), [STATUS["new"]] * 10, days=400)
    params = {**HOTSPOT_PARAMS, "window_days": None}
    assert detect_hotspots(df, **params)[FIELDS["hotspot"]].sum() == 10


def test_window_uses_creation_date_when_date_signalement_is_empty():
    # Dates vides (Survey123) : la fenêtre utilise CreationDate
    df = make_reports(close_points(10), [STATUS["new"]] * 10)
    df[FIELDS["date_signalement"]] = pd.NaT
    df[CREATION_DATE] = [NOW - timedelta(days=2)] * 10
    assert detect_hotspots(df, **HOTSPOT_PARAMS)[FIELDS["hotspot"]].sum() == 10
    df[CREATION_DATE] = [NOW - timedelta(days=45)] * 10        # hors de la fenêtre de 30 jours
    assert detect_hotspots(df, **HOTSPOT_PARAMS)[FIELDS["hotspot"]].sum() == 0


def test_config_hotspot_params():
    # Réglage retenu sur la couche réelle (4 hotspots du rapport de R1), sans fenêtre de temps :
    # les dates [SIM] sont fixes, une fenêtre viderait les hotspots avant la démo
    assert CONFIG["hotspot"] == {"eps_m": 300, "min_samples": 8, "window_days": None}


def test_config_window_null_or_positive_days(tmp_path):
    import re
    from src.config import CONFIG_PATH, load_config
    text = CONFIG_PATH.read_text(encoding="utf-8")
    for value, expected in (("null", None), ("90", 90), ("-5", ValueError), ("0", ValueError)):
        path = tmp_path / "fields.yaml"
        path.write_text(re.sub(r"window_days: \S+", f"window_days: {value}", text), encoding="utf-8")
        if expected is ValueError:
            with pytest.raises(ValueError, match="window_days"):
                load_config(path)
        else:
            assert load_config(path)["hotspot"]["window_days"] == expected


def test_hotspot_summary():
    df = make_reports(close_points(10) + FAR_POINTS, [STATUS["new"]] * 12)
    df[FIELDS["score_priorite"]] = [50.0] * 10 + [10.0, 10.0]
    summary = hotspot_summary(detect_hotspots(df, **HOTSPOT_PARAMS))

    assert len(summary) == 1
    row = summary.iloc[0]
    assert row["nb_signalements"] == 10
    assert row["categorie_dominante"] == "POTHOLE"
    assert row["quartier_principal"] == "Ariana Centre"
    assert row["score_moyen"] == 50.0
    assert haversine_m(row[LAT], row[LON], *CENTER) < 100


def test_export_hotspots_geojson(tmp_path):
    df = make_reports(close_points(10) + FAR_POINTS, [STATUS["new"]] * 12)
    df[FIELDS["score_priorite"]] = [50.0] * 10 + [10.0, 10.0]
    path, count = export_hotspots(detect_hotspots(df, **HOTSPOT_PARAMS), tmp_path)

    assert path == tmp_path / HOTSPOTS_FILE and count == 1
    collection = json.loads(path.read_text(encoding="utf-8"))
    assert collection["type"] == "FeatureCollection"
    feature = collection["features"][0]
    assert feature["geometry"]["type"] == "Point"
    lon, lat = feature["geometry"]["coordinates"]
    assert haversine_m(lat, lon, *CENTER) < 100
    assert feature["properties"] == {
        CLUSTER: 0,
        "nb_signalements": 10,
        "categorie_dominante": "POTHOLE",
        "score_moyen": 50.0,
        "quartier_principal": "Ariana Centre",
    }


def test_export_hotspots_empty_when_no_hotspot(tmp_path):
    # Points dispersés : aucun hotspot, mais le fichier est quand même écrit
    df = make_reports(FAR_POINTS, [STATUS["new"]] * 2)
    path, count = export_hotspots(detect_hotspots(df, **HOTSPOT_PARAMS), tmp_path)
    assert count == 0
    assert json.loads(path.read_text(encoding="utf-8")) == {"type": "FeatureCollection", "features": []}


# ---------- Quartier et distances ----------

def rectangle(name, lat_min, lat_max, lon_min, lon_max):
    ring = [[lon_min, lat_min], [lon_max, lat_min], [lon_max, lat_max], [lon_min, lat_max], [lon_min, lat_min]]
    return {"type": "Feature", "properties": {NAME: name},
            "geometry": {"type": "Polygon", "coordinates": [ring]}}


QUARTIERS = {"type": "FeatureCollection", "features": [
    rectangle("Nord", 36.88, 36.92, 10.15, 10.24),
    rectangle("Sud", 36.84, 36.88, 10.15, 10.24),
]}
ECOLES = pd.DataFrame({LAT: [36.87, 36.90], LON: [10.19, 10.20]})
HOPITAUX = pd.DataFrame({LAT: [36.86], LON: [10.19]})


def make_spatial_reports():
    return pd.DataFrame({
        FIELDS["quartier"]: ["Existant", None, None, "  "],
        FIELDS["dist_ecole_m"]: [12.3, np.nan, np.nan, 7.7],
        FIELDS["dist_hopital_m"]: [45.6, np.nan, np.nan, 8.8],
        # 0 : complet ; 1 : vide, dans "Sud" ; 2 : vide, hors zone à l'ouest ; 3 : quartier blanc
        LAT: [36.90, 36.85, 36.86, 36.91],
        LON: [10.20, 10.19, 10.10, 10.20],
    })


def test_fill_spatial_fills_only_empty_values():
    df = make_spatial_reports()
    out = fill_spatial(df, QUARTIERS, ECOLES, HOPITAUX)
    q, de, dh = FIELDS["quartier"], FIELDS["dist_ecole_m"], FIELDS["dist_hopital_m"]

    # Ligne complète : rien ne change (même si les valeurs sont fausses)
    assert out.loc[0, [q, de, dh]].tolist() == ["Existant", 12.3, 45.6]
    # Ligne vide dans un polygone
    assert out.loc[1, q] == "Sud"
    # Quartier blanc rempli, distances existantes gardées
    assert out.loc[3, q] == "Nord"
    assert out.loc[3, [de, dh]].tolist() == [7.7, 8.8]
    # Le DataFrame d'origine n'est pas modifié
    assert pd.isna(df.loc[1, q])


def test_fill_spatial_distances_in_utm_rounded():
    out = fill_spatial(make_spatial_reports(), QUARTIERS, ECOLES, HOPITAUX)
    dist_ecole = out.loc[1, FIELDS["dist_ecole_m"]]
    dist_hopital = out.loc[1, FIELDS["dist_hopital_m"]]

    # UTM 32N et haversine diffèrent de moins de 0,5 % ici
    assert dist_ecole == pytest.approx(haversine_m(36.85, 10.19, 36.87, 10.19), rel=0.005)
    assert dist_hopital == pytest.approx(haversine_m(36.85, 10.19, 36.86, 10.19), rel=0.005)
    assert dist_ecole == round(dist_ecole, 1)


def test_compute_spatial_recomputes_all_and_flags_outside_points():
    df = make_spatial_reports()
    df.loc[4] = [None, np.nan, np.nan, np.nan, np.nan]            # sans coordonnées
    out = compute_spatial(df, QUARTIERS, ECOLES, HOPITAUX)
    q, de = FIELDS["quartier"], FIELDS["dist_ecole_m"]

    # Valeurs existantes ignorées : tout est recalculé (ligne 0 : "Existant" -> "Nord")
    assert out[q].tolist()[:4] == ["Nord", "Sud", "Sud", "Nord"]
    assert out[OUTSIDE_COLUMN].tolist() == [False, False, True, False, False]   # 2 : hors zone
    assert out.loc[0, de] != 12.3 and out.loc[0, de] == round(out.loc[0, de], 1)
    # Sans coordonnées : rien de calculé
    assert pd.isna(out.loc[4, q]) and pd.isna(out.loc[4, de])
    # df n'est pas modifié
    assert df.loc[0, q] == "Existant"


def test_fill_spatial_outside_point_gets_nearest_quartier(tmp_path):
    # Quartiers passés par un chemin de fichier GeoJSON
    path = tmp_path / "quartiers.geojson"
    path.write_text(json.dumps(QUARTIERS), encoding="utf-8")
    out = fill_spatial(make_spatial_reports(), path, ECOLES, HOPITAUX)

    # (36.86, 10.10) est hors des deux polygones, plus proche de "Sud"
    assert out.loc[2, FIELDS["quartier"]] == "Sud"
    assert out.loc[2, FIELDS["dist_ecole_m"]] > 0
