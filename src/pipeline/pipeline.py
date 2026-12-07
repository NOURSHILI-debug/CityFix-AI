"""
Pipeline CityFix-AI (R4), de bout en bout :

1. chargement des signalements (ArcGIS, ou fichier local en mode hors ligne) ;
2. IA : classification des photos pas encore traitées (classify() de R3) ;
3. remplissage spatial des quartiers / distances vides (ou rappel du script de R1) ;
4. hotspots puis score de priorité de tous les signalements ouverts ;
   tournée d'intervention (top N des statuts tour_statuts) ;
   exports GeoJSON à chaque exécution : hotspots.geojson, tournee_arrets.geojson, tournee_itineraire.geojson ;
5. envoi à ArcGIS des SEULS champs modifiés (sauvegarde avant écriture) ;
6. résumé.

Champs écrits (s'ils existent dans la couche) : categorie_ia, confiance_ia, gravite_ia, quartier,
dist_ecole_m, dist_hopital_m, hotspot, score_priorite, ordre_tournee.
Jamais statut, date_resolution ni les champs citoyens.
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import COLUMNS, CONFIG, FIELDS, GRAVITY_SOURCES, ROOT_DIR
from src.data.preprocessing import is_missing, load_reports_local, open_mask, to_utc_timestamp
from src.gis.arcgis_client import (
    connect,
    download_photo,
    fetch_reference,
    fetch_reports,
    get_layer,
    reports_with_photos,
    update_reports,
)
from src.gis.spatial_analysis import detect_hotspots, export_hotspots, fill_spatial, is_blank
from src.gis.tour import build_tour, export_tour
from src.prioritization.scoring import score_dataframe

logger = logging.getLogger(__name__)

MODEL_PATH = ROOT_DIR / "results" / "R3" / "weights" / "best_v2.pt"
R1_SCRIPT = ROOT_DIR / "scripts" / "R1" / "jointure_2_2.py"
SAMPLE_DIR = ROOT_DIR / "data" / "sample"
OFFLINE_PHOTO_DIR = SAMPLE_DIR / "photos"            # hors ligne : photos nommées <objectid>.jpg
PHOTO_DIR = ROOT_DIR / "data" / "processed" / "photos"
PREVIEW_PATH = ROOT_DIR / "data" / "processed" / "pipeline_preview.csv"
EXPORT_DIR = ROOT_DIR / "data" / "processed"         # GeoJSON des hotspots et de la tournée
BACKUP_DIR = ROOT_DIR / "data" / "backups"

PHOTO_EXTENSIONS = (".jpg", ".jpeg", ".png")
SCORE_BINS = [0, 20, 40, 60, 80, 100]

# Champs que le pipeline peut écrire (noms logiques) ; aucun n'est un champ citoyen
AI_FIELDS = ["categorie_ia", "confiance_ia", "gravite_ia"]
SPATIAL_FIELDS = ["quartier", "dist_ecole_m", "dist_hopital_m"]
SCORE_FIELDS = ["hotspot", "score_priorite"]
TOUR_FIELDS = ["ordre_tournee"]
UPDATABLE_FIELDS = AI_FIELDS + SPATIAL_FIELDS + SCORE_FIELDS + TOUR_FIELDS


# -----------------------------------------------------
# 1. Chargement
# -----------------------------------------------------

def _sim_where(only_sim, only_real):
    """Clause SQL ArcGIS pour --only-sim / --only-real."""
    sim = CONFIG["sim"]["sql_filter"]
    if only_sim:
        return sim
    if only_real:
        return f"NOT ({sim}) OR {FIELDS['description']} IS NULL"
    return "1=1"


def _sim_mask(df, only_sim, only_real):
    """Même filtre que _sim_where, en pandas (mode hors ligne)."""
    is_sim = df[FIELDS["description"]].fillna("").astype(str).str.startswith(CONFIG["sim"]["prefix"])
    if only_sim:
        return is_sim
    if only_real:
        return ~is_sim
    return pd.Series(True, index=df.index)


def _local_photo(photo_dir, objectid):
    """Photo locale <objectid>.jpg/.jpeg/.png (mode hors ligne), ou None."""
    for extension in PHOTO_EXTENSIONS:
        path = photo_dir / f"{objectid}{extension}"
        if path.exists():
            return path
    return None


# -----------------------------------------------------
# 2. IA
# -----------------------------------------------------

def pick_best_detection(detections):
    """Détection valide de plus forte confiance, ou None si la liste est vide."""
    valid = []
    for detection in detections or []:
        if detection.get("categorie_ia") in CONFIG["categories"]:
            valid.append(detection)
        else:
            logger.warning("IA : catégorie hors domaine ignorée : %r", detection.get("categorie_ia"))
    if not valid:
        return None
    return max(valid, key=lambda d: d.get("confiance_ia") or 0)


def _load_classify():
    """Import paresseux de classify() (R3) : charge le modèle. None si impossible."""
    if not MODEL_PATH.exists():
        logger.warning("IA ignorée : poids du modèle introuvables (%s). Demander best_v2.pt à R3.", MODEL_PATH)
        return None
    if str(ROOT_DIR) not in sys.path:
        sys.path.insert(0, str(ROOT_DIR))
    try:
        from classify import classify  # import lent : charge le modèle YOLO
    except Exception as error:
        logger.warning("IA ignorée : import de classify impossible (%s)", error)
        return None
    return classify


def run_ai_step(df, photo_ids, get_photo, limit=None, classify_fn=None):
    """
    Classe les photos des signalements dont categorie_ia ET confiance_ia sont vides
    (confiance_ia = 0 marque une photo déjà traitée sans détection).
    N'écrit que categorie_ia, confiance_ia et gravite_ia (si le champ existe).
    """
    stats = {"processed": 0, "empty": 0, "errors": 0, "by_class": {}, "confidences": [], "skipped": None}
    oid, cat, conf, grav_ia = COLUMNS["objectid"], FIELDS["categorie_ia"], FIELDS["confiance_ia"], FIELDS["gravite_ia"]
    has_gravite_ia = grav_ia in df.columns

    for col in (cat, conf):
        if col not in df.columns:
            df[col] = np.nan

    todo = df[df[oid].isin(photo_ids) & df[cat].map(is_missing) & df[conf].map(is_missing)]
    if todo.empty:
        logger.info("IA : aucune photo à traiter.")
        return df, stats
    if limit is not None:
        todo = todo.head(limit)
    logger.info("IA : %d photo(s) à traiter.", len(todo))

    # Le modèle n'est chargé que s'il y a au moins une photo
    if classify_fn is None:
        classify_fn = _load_classify()
        if classify_fn is None:
            stats["skipped"] = "modèle indisponible"
            return df, stats

    # Colonne texte (une colonne entièrement vide est lue comme float)
    if not pd.api.types.is_string_dtype(df[cat]):
        df[cat] = df[cat].astype(object)

    for index, row in todo.iterrows():
        objectid = row[oid]
        try:
            photo = get_photo(objectid)
            if photo is None:
                raise FileNotFoundError("aucune image jointe")
            detections = classify_fn(str(photo))
        except Exception as error:
            logger.error("IA : échec pour le signalement %s : %s", objectid, error)
            stats["errors"] += 1
            continue

        stats["processed"] += 1
        best = pick_best_detection(detections)
        if best is None:
            # Aucune détection : catégorie vide, confiance 0, gravité IA laissée vide
            df.at[index, cat] = None
            df.at[index, conf] = 0.0
            stats["empty"] += 1
            logger.info("IA : signalement %s -> aucune détection", objectid)
            continue

        df.at[index, cat] = best["categorie_ia"]
        df.at[index, conf] = float(best["confiance_ia"])
        if has_gravite_ia and best.get("gravite") in (1, 2, 3):
            df.at[index, grav_ia] = int(best["gravite"])
        stats["by_class"][best["categorie_ia"]] = stats["by_class"].get(best["categorie_ia"], 0) + 1
        stats["confidences"].append(float(best["confiance_ia"]))
        logger.info("IA : signalement %s -> %s (%.2f)", objectid, best["categorie_ia"], best["confiance_ia"])

    return df, stats


# -----------------------------------------------------
# 3. Spatial
# -----------------------------------------------------

def _load_references(offline, gis):
    """Quartiers, écoles, hôpitaux : fichiers fictifs hors ligne, couches ArcGIS sinon."""
    if offline:
        logger.info("Spatial : références FICTIVES de %s", SAMPLE_DIR)
        return (SAMPLE_DIR / "fake_quartiers.geojson",
                pd.read_csv(SAMPLE_DIR / "fake_ecoles.csv"),
                pd.read_csv(SAMPLE_DIR / "fake_hopitaux.csv"))
    titles = CONFIG["reference_layers"]
    return (fetch_reference(gis, titles["quartiers"]),
            fetch_reference(gis, titles["ecoles"]),
            fetch_reference(gis, titles["hopitaux"]))


def run_spatial_step(df, spatial_fill, offline, gis):
    """Remplit quartier / distances vides avec fill_spatial, sauf si le script de R1 existe."""
    q, de, dh = FIELDS["quartier"], FIELDS["dist_ecole_m"], FIELDS["dist_hopital_m"]
    empty = pd.Series(False, index=df.index)
    for col in (q, de, dh):
        empty |= is_blank(df[col]) if col in df.columns else True
    n_empty = int(empty.sum())

    if n_empty == 0:
        logger.info("Spatial : aucun quartier ni distance vide.")
        return df, 0
    if R1_SCRIPT.exists():
        logger.warning(
            "Spatial : %d signalement(s) sans quartier ou distances. Lancez vous-même "
            "« python scripts/R1/jointure_2_2.py --vides » (il demande son propre mot de passe).", n_empty)
        return df, 0
    if not spatial_fill:
        logger.info("Spatial : %d ligne(s) vide(s), remplissage désactivé (--no-spatial-fill).", n_empty)
        return df, 0

    quartiers, ecoles, hopitaux = _load_references(offline, gis)
    df = fill_spatial(df, quartiers, ecoles, hopitaux)
    logger.info("Spatial : %d signalement(s) complété(s) avec fill_spatial.", n_empty)
    return df, n_empty


# -----------------------------------------------------
# 4. Hotspots et score
# -----------------------------------------------------

def run_hotspot_step(df, now):
    """Hotspots sur les signalements ouverts ; les résolus gardent leur valeur actuelle."""
    col = FIELDS["hotspot"]
    before = df[col].copy() if col in df.columns else None
    df = detect_hotspots(df, now=now)
    if before is not None:
        merged = df[col].where(open_mask(df), before)
        df[col] = pd.to_numeric(merged, errors="coerce").round().astype("Int64")
    return df


# -----------------------------------------------------
# 5. Modifications à envoyer
# -----------------------------------------------------

def _same(old, new):
    """Deux valeurs sont-elles identiques ? (vides égaux, nombres à 1e-6 près)"""
    if is_missing(old) and is_missing(new):
        return True
    if is_missing(old) or is_missing(new):
        return False
    try:
        return abs(float(old) - float(new)) < 1e-6
    except (TypeError, ValueError):
        return str(old) == str(new)


def compute_updates(original, final, writable_columns):
    """
    Liste des mises à jour {objectid, champ: nouvelle valeur} contenant
    UNIQUEMENT les champs modifiés, parmi les champs existant dans la source.
    """
    protected = {FIELDS[name] for name in CONFIG["protected_fields"]}
    fields = [FIELDS[name] for name in UPDATABLE_FIELDS if FIELDS[name] in writable_columns]
    if protected & set(fields):
        raise RuntimeError(f"Champ protégé dans les champs écrits : {protected & set(fields)}")

    oid = COLUMNS["objectid"]
    updates = []
    for index in final.index:
        changes = {}
        for col in fields:
            new = final.at[index, col]
            if not _same(original.at[index, col], new):
                changes[col] = None if is_missing(new) else new
        if changes:
            updates.append({oid: final.at[index, oid], **changes})
    return updates


# -----------------------------------------------------
# 6. Résumé
# -----------------------------------------------------

def _summary_text(df, info, ai, updates, write):
    """Texte du résumé final (console + logs/pipeline.log)."""
    is_open = open_mask(df) if len(df) else pd.Series(dtype=bool)
    score_col, hotspot_col = FIELDS["score_priorite"], FIELDS["hotspot"]
    lines = ["", "=== Résumé du pipeline ===",
             f"Source : {info['source']}  |  filtre : {info['filter']}  |  gravité : {info['gravity_source']}",
             f"Signalements chargés : {len(df)}  |  ouverts : {int(is_open.sum())}"]

    # IA
    if ai["skipped"]:
        lines.append(f"IA : étape ignorée ({ai['skipped']})")
    lines.append(f"IA : {ai['processed']} photo(s) analysée(s), {ai['empty']} sans détection, "
                 f"{ai['errors']} erreur(s)")
    if ai["by_class"]:
        classes = ", ".join(f"{k} : {v}" for k, v in sorted(ai["by_class"].items()))
        lines.append(f"     détections : {classes}  |  confiance moyenne : {np.mean(ai['confidences']):.2f}")

    lines.append(f"Spatial : {info['spatial_filled']} signalement(s) complété(s)")

    # Hotspots (signalements ouverts)
    in_hotspot = df.loc[is_open, COLUMNS["cluster_id"]] >= 0 if len(df) else pd.Series(dtype=bool)
    n_clusters = df.loc[is_open & (df[COLUMNS["cluster_id"]] >= 0), COLUMNS["cluster_id"]].nunique() if len(df) else 0
    lines.append(f"Hotspots : {int(in_hotspot.sum())} signalement(s) dans {n_clusters} hotspot(s)")
    lines.append(f"     export : {info['hotspots_path']}")

    # Scores des signalements ouverts
    scores = df.loc[is_open, score_col].dropna() if len(df) else pd.Series(dtype=float)
    if scores.empty:
        lines.append("Scores : aucun signalement ouvert")
    else:
        lines.append(f"Scores (ouverts) : min {scores.min():.1f} | médiane {scores.median():.1f} | "
                     f"moyenne {scores.mean():.1f} | max {scores.max():.1f}")
        bins = pd.cut(scores, SCORE_BINS, include_lowest=True).value_counts().sort_index()
        lines.append("     tranches : " + " | ".join(
            f"{int(b.left) if b.left > 0 else 0}-{int(b.right)} : {n}" for b, n in bins.items()))

        top = df.loc[is_open].sort_values(score_col, ascending=False).head(10)
        columns = [COLUMNS["objectid"], FIELDS["categorie"], FIELDS["quartier"], score_col, hotspot_col]
        lines.append("Top 10 des priorités (tous les ouverts) :")
        lines.append(top[[c for c in columns if c in top.columns]].to_string(index=False))

    # Tournée d'intervention
    tour = info["tour"]
    stops = tour["stops"]
    lines.append(f"Tournée (statuts {', '.join(CONFIG['tour_statuts'])}) : {len(stops)} arrêt(s), "
                 f"{tour['length_km']} km à vol d'oiseau depuis {CONFIG['depot'].get('name')}")
    if len(stops):
        columns = [FIELDS["ordre_tournee"], COLUMNS["objectid"], FIELDS["categorie"], FIELDS["statut"],
                   FIELDS["quartier"], score_col]
        lines.append(stops[columns].to_string(index=False))
    if not tour["written"]:
        lines.append(f"     {FIELDS['ordre_tournee']} absent de la couche : non écrit (exports GeoJSON seulement)")
    lines.append(f"     exports : {tour['paths'][0]}")
    lines.append(f"               {tour['paths'][1]}")

    # Mises à jour
    per_field = {}
    for update in updates:
        for field in update:
            if field != COLUMNS["objectid"]:
                per_field[field] = per_field.get(field, 0) + 1
    detail = ", ".join(f"{k} : {v}" for k, v in per_field.items()) or "aucun champ"
    lines.append(f"Mises à jour préparées : {len(updates)} signalement(s) ({detail})")
    lines.append(write)
    return "\n".join(lines)


# -----------------------------------------------------
# Pipeline complet
# -----------------------------------------------------

def run(offline_path=None, dry_run=False, limit=None, only_sim=False, only_real=False,
        gravity_source=None, spatial_fill=True, now=None, classify_fn=None,
        photo_dir=None, preview_path=PREVIEW_PATH, export_dir=EXPORT_DIR):
    """
    Lance le pipeline et retourne un dict :
    reports (DataFrame final), original (DataFrame chargé), updates, result (envoi), ai (stats).

    offline_path : fichier CSV/GeoJSON local ; jamais d'écriture ArcGIS dans ce mode.
    dry_run      : tout calculer, ne rien écrire, enregistrer l'aperçu preview_path.
    limit        : nombre maximum de photos analysées par l'IA.
    classify_fn  : remplace classify() de R3 (tests).
    export_dir   : dossier des GeoJSON des hotspots et de la tournée (toujours produits, même en dry-run).
    """
    if only_sim and only_real:
        raise ValueError("--only-sim et --only-real sont incompatibles")
    gravity_source = gravity_source or CONFIG["gravity_source"]
    if gravity_source not in GRAVITY_SOURCES:
        raise ValueError(f"gravity_source invalide : {gravity_source!r}")
    now = pd.Timestamp.now(tz="UTC") if now is None else to_utc_timestamp(now)
    preview_path = Path(preview_path)
    offline = offline_path is not None
    if offline and not dry_run:
        logger.info("Mode hors ligne : aucune écriture ArcGIS possible, équivalent à --dry-run.")

    # 1. Chargement
    gis = layer = None
    oid = COLUMNS["objectid"]
    if offline:
        df = load_reports_local(offline_path)
        df = df[_sim_mask(df, only_sim, only_real)].reset_index(drop=True)
        photo_dir = Path(photo_dir or OFFLINE_PHOTO_DIR)
        photo_ids = {o for o in df[oid] if _local_photo(photo_dir, o)} if photo_dir.exists() else set()
        get_photo = lambda objectid: _local_photo(photo_dir, objectid)  # noqa: E731
        source = f"fichier {offline_path}"
    else:
        gis = connect()
        layer = get_layer(gis)
        where = _sim_where(only_sim, only_real)
        df = fetch_reports(layer, where).reset_index(drop=True)
        photo_ids = reports_with_photos(layer, where)
        photo_dir = Path(photo_dir or PHOTO_DIR)
        get_photo = lambda objectid: download_photo(layer, objectid, photo_dir)  # noqa: E731
        source = f"ArcGIS {CONFIG['arcgis']['layer_title']}"
    logger.info("Chargement : %d signalement(s) (%s).", len(df), source)

    original = df.copy()
    writable_columns = set(df.columns)   # seuls les champs existants peuvent être écrits
    missing_optional = [FIELDS[n] for n in CONFIG["optional_fields"] if FIELDS[n] not in writable_columns]
    if missing_optional:
        logger.info("Champs optionnels absents de la source, non écrits : %s", ", ".join(missing_optional))

    # 2. IA
    df, ai_stats = run_ai_step(df, photo_ids, get_photo, limit, classify_fn)

    # 3. Spatial
    df, spatial_filled = run_spatial_step(df, spatial_fill, offline, gis)

    # 4. Hotspots puis score (le score lit la colonne hotspot)
    df = run_hotspot_step(df, now)
    df = score_dataframe(df, now=now, gravity_source=gravity_source)

    # Export des hotspots (un point par hotspot, fichier écrit même s'il n'y en a aucun)
    hotspots_path, n_hotspots = export_hotspots(df, export_dir)
    logger.info("Hotspots : %d hotspot(s) ; export %s", n_hotspots, hotspots_path)

    # Tournée : ordre_tournee (écrit seulement si le champ existe) + exports GeoJSON (toujours)
    df, stops = build_tour(df)
    stops_path, route_path, length_km = export_tour(stops, export_dir, now=now)
    logger.info("Tournée : %d arrêt(s), %.2f km ; exports %s, %s", len(stops), length_km, stops_path, route_path)

    # 5. Modifications et écriture
    updates = compute_updates(original, df, writable_columns)
    result = {"success": 0, "failure": 0, "skipped": 0, "errors": []}
    if dry_run or offline:
        changed = {u[oid]: ", ".join(k for k in u if k != oid) for u in updates}
        preview = df.assign(champs_modifies=df[oid].map(changed).fillna(""))
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        preview.to_csv(preview_path, index=False, lineterminator="\n")
        write = f"Dry-run : rien n'a été écrit. Aperçu : {preview_path}"
    elif updates:
        # update_reports sauvegarde la couche dans data/backups/ avant d'écrire
        result = update_reports(layer, updates, backup_dir=BACKUP_DIR)
        write = f"Envoyées : {result['success']} réussie(s), {result['failure']} échouée(s)"
        for error in result["errors"][:10]:
            write += f"\n     échec objectid {error['objectid']} : {error['error']}"
    else:
        write = "Rien à envoyer : aucune valeur modifiée."

    # 6. Résumé
    info = {"source": source, "gravity_source": gravity_source, "spatial_filled": spatial_filled,
            "filter": "SIM seulement" if only_sim else "réels seulement" if only_real else "tous",
            "hotspots_path": hotspots_path,
            "tour": {"stops": stops, "length_km": length_km, "paths": (stops_path, route_path),
                     "written": FIELDS["ordre_tournee"] in writable_columns}}
    logger.info(_summary_text(df, info, ai_stats, updates, write))

    return {"reports": df, "original": original, "updates": updates, "result": result, "ai": ai_stats,
            "tour": stops, "exports": (stops_path, route_path), "hotspots_export": hotspots_path}
