"""
Score de priorité et hotspots en mode hors ligne (R4).

Étapes :
1. charge data/sample/fake_reports.csv ;
2. détecte les hotspots (DBSCAN, paramètres de fields.yaml) ;
3. calcule le score de priorité des signalements ouverts ;
4. affiche la distribution des scores, le top 10 et le résumé des hotspots ;
5. enregistre data/processed/scored.csv (non versionné).

Usage : python scripts/score_local.py
"""

import sys
from pathlib import Path

import pandas as pd

# Rendre le paquet src importable depuis scripts/
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.config import CONFIG, COLUMNS, FIELDS  # noqa: E402
from src.data.preprocessing import load_reports_local, open_mask  # noqa: E402
from src.gis.spatial_analysis import detect_hotspots, hotspot_summary  # noqa: E402
from src.prioritization.scoring import score_dataframe, sort_by_priority  # noqa: E402

INPUT_PATH = ROOT_DIR / "data" / "sample" / "fake_reports.csv"
OUTPUT_PATH = ROOT_DIR / "data" / "processed" / "scored.csv"

# Tranches de score pour la distribution
SCORE_BINS = [0, 20, 40, 60, 80, 100]


def main():
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)

    now = pd.Timestamp.now(tz="UTC")
    score_col = FIELDS["score_priorite"]
    hotspot_col = FIELDS["hotspot"]

    df = load_reports_local(INPUT_PATH)
    is_open = open_mask(df)
    print(f"Signalements chargés : {len(df)} (ouverts : {is_open.sum()}) - référence {now:%Y-%m-%d %H:%M} UTC")

    # Hotspots puis score (le score utilise la colonne hotspot)
    hotspot = CONFIG["hotspot"]
    df = detect_hotspots(df, now=now)
    df = score_dataframe(df, now=now)
    window = "aucune" if hotspot["window_days"] is None else f"{hotspot['window_days']} jours"
    print(f"Hotspots : eps = {hotspot['eps_m']} m, min_samples = {hotspot['min_samples']}, fenêtre = {window}")
    print(f"Signalements en hotspot : {df[hotspot_col].sum()}")

    # Distribution des scores (signalements ouverts)
    scores = df.loc[is_open, score_col]
    print("\n=== Distribution des scores (ouverts) ===")
    print(scores.describe().round(1).to_string())
    bins = pd.cut(scores, SCORE_BINS, include_lowest=True).value_counts().sort_index()
    print("\nPar tranche :")
    print(bins.to_string())

    # Top 10 des signalements ouverts
    age_days = (now - df[FIELDS["date_signalement"]]).dt.total_seconds() / 86400
    dist_min = df[[FIELDS["dist_ecole_m"], FIELDS["dist_hopital_m"]]].min(axis=1)
    # Égalité de score : gravité décroissante, puis signalement le plus ancien
    top = sort_by_priority(
        df.assign(age_jours=age_days.round(1), dist_min_m=dist_min).loc[is_open],
        empty_gravity=CONFIG["gravite_fallback"],
    ).head(10)
    columns = [COLUMNS["objectid"], FIELDS["categorie"], FIELDS["gravite"], FIELDS["statut"],
               FIELDS["quartier"], "dist_min_m", hotspot_col, "age_jours", score_col]
    print("\n=== Top 10 des priorités ===")
    print(top[columns].to_string(index=False))

    # Résumé des hotspots
    print("\n=== Résumé des hotspots ===")
    summary = hotspot_summary(df)
    print(summary.to_string(index=False) if not summary.empty else "Aucun hotspot détecté.")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False, lineterminator="\n")
    print(f"\nRésultat enregistré : {OUTPUT_PATH.relative_to(ROOT_DIR)}")


if __name__ == "__main__":
    main()
