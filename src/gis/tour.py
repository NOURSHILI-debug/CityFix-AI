"""
Tournée d'intervention CityFix-AI (R4), sans ArcGIS.

- sélection : les tour_size meilleurs scores parmi les statuts tour_statuts
  (NOUVEAU par défaut : EN_COURS est déjà attribué à un agent) ; égalité de score :
  gravité décroissante, puis signalement le plus ancien ;
- ordre de passage : plus proche voisin depuis le dépôt, puis amélioration 2-opt,
  boucle fermée dépôt -> arrêts -> dépôt ; distances à vol d'oiseau (haversine),
  pas de réseau routier ;
- exports GeoJSON : arrêts numérotés (points) et itinéraire (ligne).
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import COLUMNS, CONFIG, FIELDS
from src.data.preprocessing import json_value
from src.gis.spatial_analysis import haversine_m, write_geojson
from src.prioritization.scoring import sort_by_priority

STOPS_FILE = "tournee_arrets.geojson"
ROUTE_FILE = "tournee_itineraire.geojson"

# Attributs copiés dans le GeoJSON des arrêts (noms logiques)
STOP_PROPERTIES = ["categorie", "categorie_ia", "statut", "quartier", "gravite", "score_priorite", "hotspot"]


def select_tour(df, statuts=None, size=None):
    """
    Signalements de la tournée : statut dans `statuts`, score connu et localisés,
    triés par priorité (score décroissant ; égalité : gravité décroissante, puis signalement
    le plus ancien, puis plus petit objectid : sort_by_priority), limités à `size`.
    """
    statuts = CONFIG["tour_statuts"] if statuts is None else statuts
    size = CONFIG["tour_size"] if size is None else size
    score = FIELDS["score_priorite"]

    mask = (df[FIELDS["statut"]].isin(statuts) & df[score].notna()
            & df[COLUMNS["lat"]].notna() & df[COLUMNS["lon"]].notna())
    # Gravité vide (en attente de l'IA) : même valeur que dans le score
    return sort_by_priority(df[mask], empty_gravity=CONFIG["gravite_fallback"]).head(size)


def _loop_length(order, dist):
    """Longueur de la boucle dépôt (0) -> order -> dépôt (0)."""
    path = [0] + list(order) + [0]
    return sum(dist[a, b] for a, b in zip(path, path[1:]))


def order_stops(lats, lons, depot_lat, depot_lon):
    """
    Ordre de visite des arrêts (indices 0..n-1), boucle fermée depuis le dépôt :
    plus proche voisin, puis 2-opt (on inverse un segment tant que la boucle raccourcit).
    """
    n = len(lats)
    if n == 0:
        return []

    # Nœud 0 = dépôt, nœuds 1..n = arrêts ; matrice des distances en mètres
    all_lat = np.array([depot_lat, *lats], dtype=float)
    all_lon = np.array([depot_lon, *lons], dtype=float)
    dist = haversine_m(all_lat[:, None], all_lon[:, None], all_lat[None, :], all_lon[None, :])

    # Plus proche voisin
    order, current, remaining = [], 0, set(range(1, n + 1))
    while remaining:
        nearest = min(remaining, key=lambda j: (dist[current, j], j))
        order.append(nearest)
        remaining.remove(nearest)
        current = nearest

    # 2-opt
    improved = True
    while improved:
        improved = False
        for i in range(len(order) - 1):
            for k in range(i + 1, len(order)):
                candidate = order[:i] + order[i:k + 1][::-1] + order[k + 1:]
                if _loop_length(candidate, dist) < _loop_length(order, dist) - 1e-6:
                    order, improved = candidate, True

    return [j - 1 for j in order]


def build_tour(df, statuts=None, size=None, depot=None):
    """
    Calcule la tournée. Retourne (copie de df avec ordre_tournee, arrêts dans l'ordre).
    ordre_tournee vaut 1..n pour les arrêts et est VIDÉ pour toutes les autres lignes
    (un signalement qui sort de la tournée perd son ancien numéro).
    """
    depot = depot or CONFIG["depot"]
    lat, lon, ordre = COLUMNS["lat"], COLUMNS["lon"], FIELDS["ordre_tournee"]

    selected = select_tour(df, statuts, size)
    order = order_stops(selected[lat].to_numpy(dtype=float), selected[lon].to_numpy(dtype=float),
                        depot["lat"], depot["lon"])
    stops = selected.iloc[order].copy()
    stops[ordre] = pd.array(range(1, len(stops) + 1), dtype="Int64")

    df = df.copy()
    df[ordre] = pd.array([pd.NA] * len(df), dtype="Int64")
    df.loc[stops.index, ordre] = stops[ordre]
    return df, stops


def tour_geojson(stops, depot=None, now=None):
    """GeoJSON (dicts) des arrêts et de l'itinéraire, et longueur de la boucle en km."""
    depot = depot or CONFIG["depot"]
    lat, lon, ordre = COLUMNS["lat"], COLUMNS["lon"], FIELDS["ordre_tournee"]
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)

    features = []
    for _, row in stops.iterrows():
        properties = {ordre: int(row[ordre]), COLUMNS["objectid"]: json_value(row[COLUMNS["objectid"]])}
        for name in STOP_PROPERTIES:
            if FIELDS[name] in stops.columns:
                properties[FIELDS[name]] = json_value(row[FIELDS[name]])
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [round(float(row[lon]), 6), round(float(row[lat]), 6)]},
            "properties": properties,
        })
    stops_geojson = {"type": "FeatureCollection", "features": features}

    # Itinéraire : dépôt -> arrêts dans l'ordre -> dépôt
    depot_xy = [round(depot["lon"], 6), round(depot["lat"], 6)]
    coords = [depot_xy] + [f["geometry"]["coordinates"] for f in features] + [depot_xy]
    length_m = sum(float(haversine_m(a[1], a[0], b[1], b[0])) for a, b in zip(coords, coords[1:]))
    route_features = []
    if features:
        route_features.append({
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": coords},
            "properties": {
                "nb_arrets": len(features),
                "longueur_km": round(length_m / 1000, 2),
                "distance": "vol d'oiseau",
                "depot": depot.get("name"),
                "statuts": ", ".join(CONFIG["tour_statuts"]),
                "calcule_le": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            },
        })
    route_geojson = {"type": "FeatureCollection", "features": route_features}
    return stops_geojson, route_geojson, round(length_m / 1000, 2)


def export_tour(stops, export_dir, depot=None, now=None):
    """
    Écrit les deux GeoJSON de la tournée (même si elle est vide).
    Retourne (chemin des arrêts, chemin de l'itinéraire, longueur en km).
    """
    stops_geojson, route_geojson, length_km = tour_geojson(stops, depot, now)
    export_dir = Path(export_dir)
    stops_path = write_geojson(stops_geojson, export_dir / STOPS_FILE)
    route_path = write_geojson(route_geojson, export_dir / ROUTE_FILE)
    return stops_path, route_path, length_km
