"""Tests de la tournée (src/gis/tour.py) et de son intégration au pipeline, hors ligne uniquement."""

import json
import math
from itertools import permutations

import numpy as np
import pandas as pd
import pytest

from src.config import COLUMNS, CONFIG, FIELDS
from src.gis import tour
from src.gis.spatial_analysis import haversine_m
from src.pipeline import pipeline

STATUS = CONFIG["status"]
OID, LAT, LON = COLUMNS["objectid"], COLUMNS["lat"], COLUMNS["lon"]
ORDRE, SCORE, STATUT = FIELDS["ordre_tournee"], FIELDS["score_priorite"], FIELDS["statut"]
DEPOT = CONFIG["depot"]
SAMPLE = pipeline.SAMPLE_DIR / "fake_reports.csv"


def offset(north_m, east_m):
    """Point à north_m / east_m mètres du dépôt."""
    lat = DEPOT["lat"] + north_m / 111_320
    lon = DEPOT["lon"] + east_m / (111_320 * math.cos(math.radians(DEPOT["lat"])))
    return lat, lon


def make_reports(rows):
    """rows : (objectid, statut, score, north_m, east_m)."""
    records = []
    for objectid, statut, score, north, east in rows:
        lat, lon = offset(north, east) if north is not None else (np.nan, np.nan)
        records.append({OID: objectid, STATUT: statut, SCORE: score, FIELDS["categorie"]: "POTHOLE",
                        FIELDS["quartier"]: "Ariana Centre", LAT: lat, LON: lon})
    return pd.DataFrame(records)


# ---------- Configuration ----------

def test_config_tour_options():
    assert CONFIG["tour_statuts"] == [STATUS["new"]]
    assert CONFIG["tour_size"] == 10


# ---------- Sélection ----------

def mixed_reports():
    rows = [(i, STATUS["new"], float(10 * i), 100 * i, 50 * i) for i in range(1, 13)]   # 12 NOUVEAU, scores 10..120
    rows += [
        (20, STATUS["in_progress"], 999.0, 300, 300),   # EN_COURS : déjà attribué
        (21, STATUS["resolved"], 998.0, 300, 300),
        (22, STATUS["new"], np.nan, 300, 300),          # pas de score
        (23, STATUS["new"], 997.0, None, None),         # pas de coordonnées
    ]
    return make_reports(rows)


def test_select_only_tour_statuts_sorted_and_limited():
    selected = tour.select_tour(mixed_reports())
    assert len(selected) == 10
    assert (selected[STATUT] == STATUS["new"]).all()
    assert selected[SCORE].tolist() == [float(10 * i) for i in range(12, 2, -1)]
    assert not {20, 21, 22, 23} & set(selected[OID])


def test_select_with_custom_statuts():
    selected = tour.select_tour(mixed_reports(), statuts=[STATUS["new"], STATUS["in_progress"]])
    assert selected[OID].iloc[0] == 20


def test_select_breaks_score_ties_by_gravity_then_oldest():
    # 12 signalements à 80 pour 10 places : la gravité puis l'ancienneté départagent
    now = pd.Timestamp("2026-12-10", tz="UTC")
    rows = [(i, STATUS["new"], 80.0, 100 * i, 0) for i in range(1, 13)]
    df = make_reports(rows)
    df[FIELDS["gravite"]] = pd.array([1, 1, 3, 2, 2, 1, 3, 2, 1, 2, None, 1], dtype="Int64")
    df[FIELDS["date_signalement"]] = [now - pd.Timedelta(days=d) for d in (1, 9, 2, 5, 8, 3, 4, 7, 6, 1, 3, 2)]

    selected = tour.select_tour(df)[OID].tolist()
    # Gravité 3 : 7 (4 j) avant 3 (2 j) ; gravité 2 (vide = 2, comme dans le score) : 5 (8 j), 8 (7 j),
    # 4 (5 j), 11 (3 j), 10 (1 j) ; gravité 1 : 2 (9 j), 9 (6 j), 6 (3 j) ; 12 et 1 restent dehors
    assert selected == [7, 3, 5, 8, 4, 11, 10, 2, 9, 6]


# ---------- Ordre de passage ----------

def test_order_stops_on_a_line_nearest_first():
    lats, lons = zip(offset(0, 3000), offset(0, 1000), offset(0, 2000))
    assert tour.order_stops(lats, lons, DEPOT["lat"], DEPOT["lon"]) == [1, 2, 0]


def loop_m(order, lats, lons):
    points = [(DEPOT["lat"], DEPOT["lon"])] + [(lats[i], lons[i]) for i in order] + [(DEPOT["lat"], DEPOT["lon"])]
    return sum(float(haversine_m(a[0], a[1], b[0], b[1])) for a, b in zip(points, points[1:]))


def test_order_stops_permutation_close_to_optimum():
    rng = np.random.default_rng(0)
    points = [offset(n, e) for n, e in rng.uniform(-3000, 3000, size=(7, 2))]
    lats, lons = [p[0] for p in points], [p[1] for p in points]

    order = tour.order_stops(lats, lons, DEPOT["lat"], DEPOT["lon"])
    assert sorted(order) == list(range(7))

    best = min(loop_m(list(p), lats, lons) for p in permutations(range(7)))
    assert loop_m(order, lats, lons) <= best * 1.05


def test_order_stops_empty():
    assert tour.order_stops([], [], DEPOT["lat"], DEPOT["lon"]) == []


# ---------- Numérotation ----------

def test_build_tour_numbers_stops_and_clears_others():
    df = make_reports([
        (1, STATUS["new"], 90.0, 0, 3000),
        (2, STATUS["new"], 80.0, 0, 1000),
        (3, STATUS["new"], 70.0, 0, 2000),
        (4, STATUS["new"], 10.0, 0, 500),          # hors du top 3
        (5, STATUS["in_progress"], 95.0, 0, 800),  # ancien arrêt, maintenant attribué
    ])
    df[ORDRE] = pd.array([pd.NA, pd.NA, pd.NA, 2, 4], dtype="Int64")

    out, stops = tour.build_tour(df, size=3)

    assert stops[OID].tolist() == [2, 3, 1]                 # le plus proche du dépôt d'abord
    assert stops[ORDRE].tolist() == [1, 2, 3]
    assert out.set_index(OID)[ORDRE].tolist()[:3] == [3, 1, 2]
    assert out[ORDRE].iloc[3:].isna().all()                 # anciens numéros effacés
    assert df[ORDRE].iloc[4] == 4                           # l'entrée n'est pas modifiée


# ---------- Exports GeoJSON ----------

def test_export_tour_geojson(tmp_path):
    df = make_reports([(1, STATUS["new"], 90.0, 0, 3000), (2, STATUS["new"], 80.0, 0, 1000),
                       (3, STATUS["new"], 70.0, 0, 2000)])
    _, stops = tour.build_tour(df)
    stops_path, route_path, length_km = tour.export_tour(stops, tmp_path)

    arrets = json.loads(stops_path.read_text(encoding="utf-8"))
    assert [f["properties"][ORDRE] for f in arrets["features"]] == [1, 2, 3]
    assert [f["properties"][OID] for f in arrets["features"]] == [2, 3, 1]
    assert arrets["features"][0]["properties"][SCORE] == 80.0
    assert arrets["features"][0]["geometry"]["type"] == "Point"

    route = json.loads(route_path.read_text(encoding="utf-8"))
    line = route["features"][0]
    coords = line["geometry"]["coordinates"]
    assert line["geometry"]["type"] == "LineString"
    assert len(coords) == 5
    assert coords[0] == coords[-1] == [round(DEPOT["lon"], 6), round(DEPOT["lat"], 6)]
    # Aller jusqu'à 3 km vers l'est puis retour : environ 6 km
    assert length_km == pytest.approx(6.0, abs=0.05)
    assert line["properties"]["longueur_km"] == length_km


def test_export_empty_tour_still_writes_files(tmp_path):
    df = make_reports([(1, STATUS["in_progress"], 90.0, 0, 1000)])
    _, stops = tour.build_tour(df)
    stops_path, route_path, length_km = tour.export_tour(stops, tmp_path)
    assert json.loads(stops_path.read_text(encoding="utf-8"))["features"] == []
    assert json.loads(route_path.read_text(encoding="utf-8"))["features"] == []
    assert length_km == 0


# ---------- Pipeline hors ligne ----------

def run_offline(tmp_path, path=SAMPLE):
    return pipeline.run(offline_path=path, dry_run=True, preview_path=tmp_path / "preview.csv",
                        photo_dir=tmp_path / "photos", export_dir=tmp_path / "exports")


def test_pipeline_tour_nouveau_only_and_exports_without_field(tmp_path):
    output = run_offline(tmp_path)
    df, stops = output["reports"], output["tour"]

    # Top 10 des NOUVEAU par score
    nouveau = df[df[STATUT] == STATUS["new"]]
    assert len(stops) == 10
    assert (stops[STATUT] == STATUS["new"]).all()
    assert set(stops[OID]) == set(nouveau.nlargest(10, SCORE)[OID])
    # Un EN_COURS mieux noté que le dernier arrêt n'est pas dans la tournée
    en_cours = df[df[STATUT] == STATUS["in_progress"]]
    assert (en_cours[SCORE] > stops[SCORE].min()).any()

    # Exports produits même sans le champ ordre_tournee, qui n'est pas écrit
    for path in output["exports"]:
        assert path.exists()
    assert len(json.loads(output["exports"][0].read_text(encoding="utf-8"))["features"]) == 10
    assert all(ORDRE not in update for update in output["updates"])


def test_pipeline_writes_ordre_tournee_when_field_exists(tmp_path):
    reports = pd.read_csv(SAMPLE)
    reports[ORDRE] = None
    resolved_id = int(reports.loc[reports[STATUT] == STATUS["resolved"], OID].iloc[0])
    reports.loc[reports[OID] == resolved_id, ORDRE] = 7      # ancien numéro à effacer
    path = tmp_path / "reports.csv"
    reports.to_csv(path, index=False)

    output = run_offline(tmp_path, path)
    updates = {u[OID]: u for u in output["updates"]}

    numbers = sorted(updates[o][ORDRE] for o in output["tour"][OID])
    assert numbers == list(range(1, 11))
    assert updates[resolved_id][ORDRE] is None
