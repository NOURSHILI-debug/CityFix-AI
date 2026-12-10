"""
Génère des données d'exemple FICTIVES pour travailler hors ligne (R4).

Fichiers créés dans data/sample/ :
- fake_reports.csv        : 150 signalements simulés (comme un export de la couche)
- fake_ecoles.csv         : 15 écoles fictives
- fake_hopitaux.csv       : 4 hôpitaux fictifs (dont 1 hors zone, dans la marge de 3 km)
- fake_quartiers.geojson  : 4 quartiers rectangulaires (2 x 2) couvrant la zone

Remarques :
- le quartier de chaque signalement correspond bien aux polygones de fake_quartiers ;
- les distances (50-3000 m) sont tirées au hasard : elles ne correspondent PAS
  aux écoles/hôpitaux fictifs, l'étape spatiale doit les recalculer ;
- les champs optionnels (hotspot, ordre_tournee) sont absents,
  comme sur la couche actuelle ;
- gravite est remplie partout, comme pour les 400 points [SIM] de la couche.

Usage : python scripts/make_fake_export.py
"""

import json
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# Rendre le paquet src importable depuis scripts/
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.config import CONFIG, FIELDS, COLUMNS  # noqa: E402

OUTPUT_DIR = ROOT_DIR / "data" / "sample"
SEED = 42  # graine fixe : mêmes points à chaque exécution (sauf les dates)

N_REPORTS = 150
CLUSTER_SHARE = 0.70      # 70 % des points dans des clusters
CLUSTER_SIGMA_M = 120     # dispersion d'un cluster, en mètres
N_DAYS = 60               # dates sur les 60 derniers jours

# Emprise de la zone (WGS84)
LAT_MIN, LAT_MAX = 36.84, 36.92
LON_MIN, LON_MAX = 10.15, 10.24
LAT_MID, LON_MID = 36.88, 10.195

# Mètres par degré à cette latitude (approximation suffisante ici)
M_PER_DEG_LAT = 111_320
M_PER_DEG_LON = 111_320 * math.cos(math.radians(LAT_MID))

# Centres des 4 clusters (futurs hotspots)
CLUSTER_CENTERS = [
    (36.8625, 10.1956),  # près de la mairie d'Ariana
    (36.8550, 10.1650),
    (36.8950, 10.1750),
    (36.9050, 10.2150),
]

# Répartition des statuts
STATUS_SHARES = {"new": 0.37, "in_progress": 0.26, "resolved": 0.37}

# 4 quartiers fictifs : noms de quartiers réels, limites inventées
QUARTIERS = [
    ("Ennasr", LAT_MIN, LAT_MID, LON_MIN, LON_MID),         # sud-ouest
    ("Ariana Centre", LAT_MIN, LAT_MID, LON_MID, LON_MAX),  # sud-est
    ("Ghazela", LAT_MID, LAT_MAX, LON_MIN, LON_MID),        # nord-ouest
    ("Raoued", LAT_MID, LAT_MAX, LON_MID, LON_MAX),         # nord-est
]

# Hôpitaux fictifs : le dernier est hors zone mais dans la marge de 3 km
HOPITAUX = [
    ("Hopital fictif A", 36.8600, 10.1900),
    ("Hopital fictif B", 36.9000, 10.1700),
    ("Hopital fictif C", 36.8800, 10.2300),
    ("Hopital fictif D", 36.8300, 10.2500),
]
N_ECOLES = 15


def find_quartier(lat, lon):
    """Retourne le nom du quartier fictif contenant le point."""
    for name, lat_min, lat_max, lon_min, lon_max in QUARTIERS:
        if lat_min <= lat <= lat_max and lon_min <= lon <= lon_max:
            return name
    return None


def make_points(rng):
    """Tire les coordonnées : 70 % dans 4 clusters, le reste uniforme."""
    n_cluster = round(N_REPORTS * CLUSTER_SHARE)
    sizes = [len(part) for part in np.array_split(np.arange(n_cluster), len(CLUSTER_CENTERS))]

    lats, lons = [], []
    for (lat_c, lon_c), size in zip(CLUSTER_CENTERS, sizes):
        lats += list(lat_c + rng.normal(0, CLUSTER_SIGMA_M, size) / M_PER_DEG_LAT)
        lons += list(lon_c + rng.normal(0, CLUSTER_SIGMA_M, size) / M_PER_DEG_LON)

    n_random = N_REPORTS - n_cluster
    lats += list(rng.uniform(LAT_MIN, LAT_MAX, n_random))
    lons += list(rng.uniform(LON_MIN, LON_MAX, n_random))

    # Rester dans l'emprise, puis mélanger l'ordre des points
    lats = np.clip(lats, LAT_MIN, LAT_MAX)
    lons = np.clip(lons, LON_MIN, LON_MAX)
    order = rng.permutation(N_REPORTS)
    return lats[order], lons[order]


def make_status(rng):
    """Statuts avec les proportions exactes de STATUS_SHARES, mélangés."""
    n_new = round(N_REPORTS * STATUS_SHARES["new"])
    n_in_progress = round(N_REPORTS * STATUS_SHARES["in_progress"])
    n_resolved = N_REPORTS - n_new - n_in_progress
    status = CONFIG["status"]
    values = (
        [status["new"]] * n_new
        + [status["in_progress"]] * n_in_progress
        + [status["resolved"]] * n_resolved
    )
    return rng.permutation(values)


def to_iso_utc(dates):
    """Dates UTC -> texte ISO 8601 (vide si pas de date)."""
    return [d.strftime("%Y-%m-%dT%H:%M:%SZ") if d is not None else None for d in dates]


def make_reports(rng):
    """Construit le DataFrame des 150 signalements simulés."""
    now = datetime.now(timezone.utc).replace(microsecond=0)
    lats, lons = make_points(rng)
    statuts = make_status(rng)

    # Date de signalement : dans les 60 derniers jours
    dates_sig = [now - timedelta(seconds=float(s)) for s in rng.uniform(0, N_DAYS * 86400, N_REPORTS)]

    # Date de résolution : seulement pour RESOLU, 0,5 à 15 jours après, jamais dans le futur
    dates_res = []
    for date_sig, statut in zip(dates_sig, statuts):
        if statut == CONFIG["status"]["resolved"]:
            delay = timedelta(days=float(rng.uniform(0.5, 15)))
            dates_res.append(min(date_sig + delay, now))
        else:
            dates_res.append(None)

    df = pd.DataFrame({
        COLUMNS["objectid"]: range(1, N_REPORTS + 1),
        FIELDS["categorie"]: rng.choice(CONFIG["categories"], N_REPORTS),
        FIELDS["description"]: [f"{CONFIG['sim']['prefix']} #{i:03d}" for i in range(1, N_REPORTS + 1)],
        FIELDS["date_signalement"]: to_iso_utc(dates_sig),
        FIELDS["date_resolution"]: to_iso_utc(dates_res),
        FIELDS["gravite"]: rng.integers(1, 4, N_REPORTS),
        FIELDS["statut"]: statuts,
        FIELDS["quartier"]: [find_quartier(la, lo) for la, lo in zip(lats, lons)],
        FIELDS["dist_ecole_m"]: rng.uniform(50, 3000, N_REPORTS).round(1),
        FIELDS["dist_hopital_m"]: rng.uniform(50, 3000, N_REPORTS).round(1),
        # Champs remplis plus tard par l'IA et le score : vides
        FIELDS["categorie_ia"]: None,
        FIELDS["confiance_ia"]: None,
        FIELDS["score_priorite"]: None,
        # Champs citoyens conditionnels : laissés vides (domaines à confirmer avec R2)
        FIELDS["taille_nid_de_poule"]: None,
        FIELDS["danger_usagers"]: None,
        FIELDS["type_dechets"]: None,
        COLUMNS["lat"]: lats.round(6),
        COLUMNS["lon"]: lons.round(6),
    })
    return df


def make_ecoles(rng):
    """15 écoles fictives réparties dans la zone."""
    return pd.DataFrame({
        COLUMNS["objectid"]: range(1, N_ECOLES + 1),
        CONFIG["reference_name_column"]: [f"Ecole fictive {i:02d}" for i in range(1, N_ECOLES + 1)],
        COLUMNS["lat"]: rng.uniform(LAT_MIN, LAT_MAX, N_ECOLES).round(6),
        COLUMNS["lon"]: rng.uniform(LON_MIN, LON_MAX, N_ECOLES).round(6),
    })


def make_hopitaux():
    """4 hôpitaux fictifs (positions fixes)."""
    return pd.DataFrame({
        COLUMNS["objectid"]: range(1, len(HOPITAUX) + 1),
        CONFIG["reference_name_column"]: [h[0] for h in HOPITAUX],
        COLUMNS["lat"]: [h[1] for h in HOPITAUX],
        COLUMNS["lon"]: [h[2] for h in HOPITAUX],
    })


def make_quartiers_geojson():
    """GeoJSON des 4 quartiers rectangulaires (anneau fermé, sens antihoraire)."""
    features = []
    for i, (name, lat_min, lat_max, lon_min, lon_max) in enumerate(QUARTIERS, start=1):
        ring = [
            [lon_min, lat_min], [lon_max, lat_min],
            [lon_max, lat_max], [lon_min, lat_max],
            [lon_min, lat_min],
        ]
        features.append({
            "type": "Feature",
            "id": i,
            "properties": {COLUMNS["objectid"]: i, CONFIG["reference_name_column"]: name},
            "geometry": {"type": "Polygon", "coordinates": [ring]},
        })
    return {"type": "FeatureCollection", "features": features}


def main():
    rng = np.random.default_rng(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # lineterminator="\n" : mêmes fichiers sous Windows et Linux
    reports = make_reports(rng)
    reports.to_csv(OUTPUT_DIR / "fake_reports.csv", index=False, lineterminator="\n")
    make_ecoles(rng).to_csv(OUTPUT_DIR / "fake_ecoles.csv", index=False, lineterminator="\n")
    make_hopitaux().to_csv(OUTPUT_DIR / "fake_hopitaux.csv", index=False, lineterminator="\n")

    with open(OUTPUT_DIR / "fake_quartiers.geojson", "w", encoding="utf-8", newline="\n") as f:
        json.dump(make_quartiers_geojson(), f, ensure_ascii=False, indent=2)
        f.write("\n")

    # Petit bilan
    print(f"Fichiers écrits dans {OUTPUT_DIR}")
    print(f"- fake_reports.csv : {len(reports)} signalements")
    print(f"- fake_ecoles.csv : {N_ECOLES} écoles")
    print(f"- fake_hopitaux.csv : {len(HOPITAUX)} hôpitaux")
    print(f"- fake_quartiers.geojson : {len(QUARTIERS)} quartiers")
    print("\nStatuts :")
    print(reports[FIELDS["statut"]].value_counts().to_string())
    print("\nQuartiers :")
    print(reports[FIELDS["quartier"]].value_counts().to_string())


if __name__ == "__main__":
    main()
