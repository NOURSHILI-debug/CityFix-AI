"""
Pipeline CityFix-AI (R4), de bout en bout :

1. chargement des signalements (ArcGIS, ou fichier local en mode hors ligne) ;
2. IA : classification des photos pas encore traitées (classify() de R3) ;
   gravité : remplie SEULEMENT si elle est vide, jamais écrasée : gravité IA, ou gravite_fallback
   quand elle est définitive (aucune photo, ou photo analysée sans détection). Photo pas encore
   analysée : gravite reste vide (« en attente de l'IA »), le score utilise gravite_fallback ;
3. quartier / distances : remplis par scripts/R1/jointure_2_2.py, à lancer AVANT ; s'ils sont
   vides, rappel « Lancez d'abord ... --vides » (remplissage de secours si spatial_fill vaut true) ;
4. hotspots puis score de priorité de tous les signalements ouverts ;
   tournée d'intervention (top N des statuts tour_statuts) ;
   exports GeoJSON à chaque exécution : hotspots.geojson, tournee_arrets.geojson, tournee_itineraire.geojson ;
5. aperçu pipeline_preview.csv, puis envoi à ArcGIS des SEULS champs modifiés (sauvegarde avant écriture) ;
   traçabilité de chaque gravité remplie (logs/pipeline.log + gravite_remplie_log.csv) ;
6. résumé.

Champs écrits (s'ils existent dans la couche) : categorie_ia, confiance_ia, gravite (si vide),
hotspot, score_priorite, ordre_tournee ; quartier, dist_ecole_m, dist_hopital_m seulement si
spatial_fill vaut true (sinon protégés : réservés au script de R1).
Jamais statut, date_resolution ni les champs citoyens ; jamais une gravité déjà remplie.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.ai.classification import load_classify, pick_best_detection
from src.config import COLUMNS, CONFIG, FIELDS, ROOT_DIR, display_path, get_item_id
from src.data.preprocessing import (
    is_missing,
    load_reports_local,
    open_mask,
    report_dates,
    same_value,
    to_utc_timestamp,
)
from src.gis.arcgis_client import (
    WritePermissionError,
    connect,
    download_photo,
    empty_result,
    fetch_reference,
    fetch_reports,
    get_layer,
    permission_message,
    reports_with_photos,
    update_reports,
)
from src.gis.spatial_analysis import (
    SPATIAL_FIELDS,
    detect_hotspots,
    export_hotspots,
    fill_spatial,
    spatial_empty_mask,
)
from src.gis.tour import build_tour, export_tour
from src.prioritization.scoring import score_dataframe, sort_by_priority

logger = logging.getLogger(__name__)

# Une ligne par gravité remplie (traçabilité R5) ; run_pipeline.py n'envoie ce journal
# que dans logs/pipeline.log, pas dans la console
GRAVITY_LOGGER_NAME = "src.pipeline.gravite"
gravity_logger = logging.getLogger(GRAVITY_LOGGER_NAME)

R1_SCRIPT = ROOT_DIR / "scripts" / "R1" / "jointure_2_2.py"
R1_HINT = "Lancez d'abord python scripts/R1/jointure_2_2.py --vides"
SAMPLE_DIR = ROOT_DIR / "data" / "sample"
OFFLINE_PHOTO_DIR = SAMPLE_DIR / "photos"            # hors ligne : photos nommées <objectid>.jpg
PHOTO_DIR = ROOT_DIR / "data" / "processed" / "photos"
PREVIEW_PATH = ROOT_DIR / "data" / "processed" / "pipeline_preview.csv"
GRAVITY_LOG_PATH = ROOT_DIR / "data" / "processed" / "gravite_remplie_log.csv"
EXPORT_DIR = ROOT_DIR / "data" / "processed"         # GeoJSON des hotspots et de la tournée
BACKUP_DIR = ROOT_DIR / "data" / "backups"

PHOTO_EXTENSIONS = (".jpg", ".jpeg", ".png")
SCORE_BINS = [0, 20, 40, 60, 80, 100]

# Champs que le pipeline peut écrire (noms logiques) ; aucun n'est un champ citoyen
AI_FIELDS = ["categorie_ia", "confiance_ia"]
GRAVITY_FIELDS = ["gravite"]                          # seulement si vide (fill_only_fields)
# SPATIAL_FIELDS (quartier, distances) : écrits seulement si spatial_fill vaut true ;
# sinon protégés pour le pipeline (remplis par scripts/R1/jointure_2_2.py)
SCORE_FIELDS = ["hotspot", "score_priorite"]
TOUR_FIELDS = ["ordre_tournee"]
UPDATABLE_FIELDS = AI_FIELDS + GRAVITY_FIELDS + SPATIAL_FIELDS + SCORE_FIELDS + TOUR_FIELDS

# Colonnes du journal CSV des gravités remplies
GRAVITY_LOG_COLUMNS = ["horodatage_utc", COLUMNS["objectid"], FIELDS["gravite"], "source",
                       FIELDS["confiance_ia"], FIELDS["categorie_ia"], "resultat"]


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
# 2. IA (load_classify et pick_best_detection : src/ai/classification.py)
# -----------------------------------------------------

def _no_detection_mask(df):
    """Photo déjà analysée sans détection : categorie_ia vide ET confiance_ia = 0."""
    cat, conf = FIELDS["categorie_ia"], FIELDS["confiance_ia"]
    if cat not in df.columns or conf not in df.columns:
        return pd.Series(False, index=df.index)
    return df[cat].map(is_missing) & (pd.to_numeric(df[conf], errors="coerce") == 0)


def run_ai_step(df, photo_ids, get_photo, limit=None, classify_fn=None):
    """
    Classe les photos :
    - des signalements dont categorie_ia ET confiance_ia sont vides (jamais analysées) ;
    - des signalements dont gravite est encore vide alors que la photo a déjà été classée
      avec une détection (gravité IA perdue) : nouvelle analyse pour obtenir la gravité.
    confiance_ia = 0 (catégorie vide) marque une photo déjà analysée sans détection : jamais reprise.
    N'écrit que categorie_ia et confiance_ia. La gravité de la meilleure détection est
    gardée dans stats["gravity"] (index -> valeur) pour run_gravity_step.
    """
    stats = {"processed": 0, "empty": 0, "errors": 0, "by_class": {}, "confidences": [],
             "skipped": None, "gravity": {}}
    oid, cat, conf, grav = COLUMNS["objectid"], FIELDS["categorie_ia"], FIELDS["confiance_ia"], FIELDS["gravite"]

    for col in (cat, conf):
        if col not in df.columns:
            df[col] = np.nan

    never_analysed = df[cat].map(is_missing) & df[conf].map(is_missing)
    gravity_needed = (df[grav].isna() & ~_no_detection_mask(df)) if grav in df.columns else False
    todo = df[df[oid].isin(photo_ids) & (never_analysed | gravity_needed)]
    if todo.empty:
        logger.info("IA : aucune photo à traiter.")
        return df, stats
    if limit is not None:
        todo = todo.head(limit)
    logger.info("IA : %d photo(s) à traiter.", len(todo))

    # Le modèle n'est chargé que s'il y a au moins une photo
    if classify_fn is None:
        classify_fn = load_classify()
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
            # Aucune détection : catégorie vide, confiance 0 (photo marquée comme traitée)
            df.at[index, cat] = None
            df.at[index, conf] = 0.0
            stats["empty"] += 1
            logger.info("IA : signalement %s -> aucune détection", objectid)
            continue

        df.at[index, cat] = best["categorie_ia"]
        df.at[index, conf] = float(best["confiance_ia"])
        stats["gravity"][index] = best.get("gravite")   # gravité IA : écrite seulement si gravite est vide
        stats["by_class"][best["categorie_ia"]] = stats["by_class"].get(best["categorie_ia"], 0) + 1
        stats["confidences"].append(float(best["confiance_ia"]))
        logger.info("IA : signalement %s -> %s (%.2f)", objectid, best["categorie_ia"], best["confiance_ia"])

    return df, stats


def run_gravity_step(df, ai_gravity, photo_ids, now):
    """
    Remplit gravite UNIQUEMENT là où elle est vide ; une valeur existante n'est jamais modifiée.
    - photo analysée par l'IA dans ce passage, avec détection : gravité de la meilleure
      détection (source « ia ») ;
    - valeur de secours gravite_fallback (source « fallback ») seulement quand elle est DÉFINITIVE :
      aucune photo jointe, ou photo analysée sans détection (categorie_ia vide, confiance_ia 0),
      ou détection sans gravité exploitable (une nouvelle analyse donnerait la même chose) ;
    - photo pas encore analysée (poids absents, --limit, échec de téléchargement, toute erreur) :
      gravite reste VIDE, « en attente de l'IA » ; le score utilise gravite_fallback sans l'écrire.
    Retourne (df, filled, pending) : filled = une ligne de traçabilité par gravité remplie ;
    pending = objectid des gravités en attente de l'IA.
    """
    col = FIELDS["gravite"]
    if col not in df.columns:
        logger.warning("Gravité : champ %s absent de la source, non rempli.", col)
        return df, [], []

    oid, cat, conf = COLUMNS["objectid"], FIELDS["categorie_ia"], FIELDS["confiance_ia"]
    fallback = CONFIG["gravite_fallback"]
    stamp = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    no_detection = _no_detection_mask(df)
    filled, pending = [], []
    for index in df.index[df[col].isna()]:
        objectid = df.at[index, oid]
        if index in ai_gravity:
            value = ai_gravity[index]
            if not is_missing(value) and value in (1, 2, 3):
                value, source = int(value), "ia"
            else:
                value, source = fallback, "fallback"
        elif no_detection.at[index] or objectid not in photo_ids:
            value, source = fallback, "fallback"
        else:
            pending.append(objectid)      # photo pas encore analysée : rien n'est écrit
            continue
        df.at[index, col] = value
        filled.append({
            "horodatage_utc": stamp, oid: objectid, col: value, "source": source,
            conf: df.at[index, conf] if conf in df.columns else None,
            cat: df.at[index, cat] if cat in df.columns else None,
        })

    n_ai = sum(1 for row in filled if row["source"] == "ia")
    logger.info("Gravité : %d gravité(s) vide(s) remplie(s) (ia : %d, fallback : %d), "
                "%d en attente de l'IA (laissée(s) vide(s), score calculé avec %d).",
                len(filled), n_ai, len(filled) - n_ai, len(pending), fallback)
    return df, filled, pending


def _text(value):
    """Valeur pour une ligne de journal (vide -> chaîne vide)."""
    return "" if is_missing(value) else value


def log_filled_gravity(filled, outcome, path):
    """
    Traçabilité (R5) de chaque gravité remplie par le pipeline :
    - une ligne dans logs/pipeline.log (journal GRAVITY_LOGGER_NAME) ;
    - une ligne dans le CSV `path` (ajout à la fin, en-tête si le fichier est nouveau).
    outcome(objectid) -> resultat : dry-run, hors-ligne, ecrit ou non-ecrit.
    """
    if not filled:
        return None
    oid, grav = COLUMNS["objectid"], FIELDS["gravite"]
    conf, cat = FIELDS["confiance_ia"], FIELDS["categorie_ia"]

    rows = pd.DataFrame(filled)
    rows["resultat"] = rows[oid].map(outcome)
    for row in rows.to_dict("records"):
        gravity_logger.info(
            "Gravité remplie : objectid=%s gravite=%s source=%s confiance_ia=%s categorie_ia=%s "
            "horodatage_utc=%s resultat=%s",
            row[oid], row[grav], row["source"], _text(row[conf]), _text(row[cat]),
            row["horodatage_utc"], row["resultat"])

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists() or path.stat().st_size == 0
    rows[GRAVITY_LOG_COLUMNS].to_csv(path, mode="a", header=new_file, index=False,
                                     lineterminator="\n", encoding="utf-8")
    return path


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
    return (fetch_reference(gis, "quartiers"),
            fetch_reference(gis, "ecoles"),
            fetch_reference(gis, "hopitaux"))


def _r1_hint():
    """Consigne affichée quand des champs spatiaux sont vides (script de R1 à lancer d'abord)."""
    if R1_SCRIPT.exists():
        return R1_HINT
    return f"{R1_HINT} (script introuvable : {display_path(R1_SCRIPT)})"


def run_spatial_step(df, spatial_fill, offline, gis):
    """
    Quartier et distances vides. Par défaut (spatial_fill false), le pipeline n'y touche pas :
    ils sont remplis par scripts/R1/jointure_2_2.py, à lancer d'abord. spatial_fill true : secours,
    remplissage des seules valeurs vides avec fill_spatial (même méthode que R1).
    Retourne (df, nombre de signalements complétés, nombre de signalements encore vides).
    """
    n_empty = int(spatial_empty_mask(df).sum())
    if n_empty == 0:
        logger.info("Spatial : aucun quartier ni distance vide.")
        return df, 0, 0
    if not spatial_fill:
        logger.warning("Spatial : %d signalement(s) sans quartier ou distances. %s", n_empty, _r1_hint())
        return df, 0, n_empty

    logger.info("Spatial : remplissage de secours (spatial_fill: true) ; méthode de référence : "
                "python scripts/R1/jointure_2_2.py --vides")
    quartiers, ecoles, hopitaux = _load_references(offline, gis)
    df = fill_spatial(df, quartiers, ecoles, hopitaux)
    remaining = int(spatial_empty_mask(df).sum())     # ex. signalements sans coordonnées
    logger.info("Spatial : %d signalement(s) complété(s) avec fill_spatial.", n_empty - remaining)
    return df, n_empty - remaining, remaining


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

def compute_updates(original, final, writable_columns, extra_protected=()):
    """
    Liste des mises à jour {objectid, champ: nouvelle valeur} contenant
    UNIQUEMENT les champs modifiés, parmi les champs existant dans la source.
    extra_protected : champs (noms réels) que ce passage ne doit pas écrire (quartier et
    distances quand spatial_fill vaut false) ; jamais envoyés, erreur s'ils ont changé.
    Erreur si un champ protégé est écrit, ou si une valeur « remplie si vide » (gravite)
    déjà présente a changé.
    """
    protected = {FIELDS[name] for name in CONFIG["protected_fields"]}
    fill_only = {FIELDS[name] for name in CONFIG["fill_only_fields"]}
    extra_protected = set(extra_protected)
    candidates = [FIELDS[name] for name in UPDATABLE_FIELDS if FIELDS[name] in writable_columns]
    if protected & set(candidates):
        raise RuntimeError(f"Champ protégé dans les champs écrits : {protected & set(candidates)}")
    fields = [col for col in candidates if col not in extra_protected]

    oid = COLUMNS["objectid"]
    for col in extra_protected & set(original.columns) & set(final.columns):
        changed = [final.at[i, oid] for i in final.index
                   if not same_value(original.at[i, col], final.at[i, col])]
        if changed:
            raise RuntimeError(f"{col} modifié par le pipeline alors qu'il est protégé "
                               f"(spatial_fill: false) : objectid {changed[:5]}")

    updates = []
    for index in final.index:
        changes = {}
        for col in fields:
            old, new = original.at[index, col], final.at[index, col]
            if same_value(old, new):
                continue
            if col in fill_only and not is_missing(old):
                raise RuntimeError(f"{col} déjà rempli ({old}) pour l'objectid {final.at[index, oid]} : "
                                   "une valeur existante n'est jamais écrasée")
            changes[col] = None if is_missing(new) else new
        if changes:
            updates.append({oid: final.at[index, oid], **changes})
    return updates


def _write_preview(df, updates, path):
    """Aperçu complet (toujours écrit) avec la liste des champs modifiés par signalement."""
    oid = COLUMNS["objectid"]
    changed = {u[oid]: ", ".join(k for k in u if k != oid) for u in updates}
    preview = df.assign(champs_modifies=df[oid].map(changed).fillna(""))
    path.parent.mkdir(parents=True, exist_ok=True)
    preview.to_csv(path, index=False, lineterminator="\n")


# -----------------------------------------------------
# 6. Résumé
# -----------------------------------------------------

def _summary_text(df, info, ai, updates, write):
    """Texte du résumé final (console + logs/pipeline.log)."""
    is_open = open_mask(df) if len(df) else pd.Series(dtype=bool)
    score_col, hotspot_col = FIELDS["score_priorite"], FIELDS["hotspot"]
    lines = ["", "=== Résumé du pipeline ===",
             f"Source : {info['source']}  |  filtre : {info['filter']}",
             f"Signalements chargés : {len(df)}  |  ouverts : {int(is_open.sum())}"]

    # IA
    if ai["skipped"]:
        lines.append(f"IA : étape ignorée ({ai['skipped']})")
    lines.append(f"IA : {ai['processed']} photo(s) analysée(s), {ai['empty']} sans détection, "
                 f"{ai['errors']} erreur(s)")
    if ai["by_class"]:
        classes = ", ".join(f"{k} : {v}" for k, v in sorted(ai["by_class"].items()))
        lines.append(f"     détections : {classes}  |  confiance moyenne : {np.mean(ai['confidences']):.2f}")

    # Gravité remplie (gravite vide uniquement), par source
    gravity = info["gravity"]
    lines.append(f"Gravité remplie (gravite vide) : {gravity['total']} signalement(s)  |  "
                 f"ia : {gravity['ia']}  |  fallback : {gravity['fallback']} "
                 f"(valeur {CONFIG['gravite_fallback']}, définitive)")
    if gravity["path"]:
        lines.append(f"     journal : {display_path(gravity['path'])}")
    lines.append(f"Gravité en attente de l'IA : {gravity['pending']} signalement(s) "
                 f"(photo pas encore analysée : gravite laissée vide, score calculé avec "
                 f"{CONFIG['gravite_fallback']})")

    spatial_mode = "secours fill_spatial" if info["spatial_fill"] else "script de R1, rien écrit par le pipeline"
    lines.append(f"Spatial ({spatial_mode}) : {info['spatial_filled']} signalement(s) complété(s), "
                 f"{info['spatial_missing']} sans quartier ou distances")
    if info["spatial_missing"] and not info["spatial_fill"]:
        lines.append(f"     {_r1_hint()}")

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

        # Égalité de score : gravité décroissante, puis signalement le plus ancien
        top = sort_by_priority(df.loc[is_open], empty_gravity=CONFIG["gravite_fallback"]).head(10)
        top = top.assign(date_ref=report_dates(top)[0].dt.strftime("%Y-%m-%d"))
        columns = [COLUMNS["objectid"], FIELDS["categorie"], FIELDS["quartier"], FIELDS["gravite"],
                   "date_ref", score_col, hotspot_col]
        lines.append("Top 10 des priorités (tous les ouverts ; égalité : gravité, puis le plus ancien) :")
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
        spatial_fill=None, now=None, classify_fn=None, photo_dir=None, item_id=None,
        preview_path=None, export_dir=EXPORT_DIR, gravity_log_path=None):
    """
    Lance le pipeline et retourne un dict :
    reports (DataFrame final), original (DataFrame chargé), updates, result (envoi), ai (stats),
    gravity_filled (traçabilité), permission_denied (écriture refusée par ArcGIS).

    offline_path     : fichier CSV/GeoJSON local ; jamais d'écriture ArcGIS dans ce mode.
    dry_run          : tout calculer, ne rien écrire.
    limit            : nombre maximum de photos analysées par l'IA.
    spatial_fill     : remplissage de secours de quartier / distances (défaut : spatial_fill de
                       fields.yaml, false). False : ces 3 champs sont protégés pour le pipeline.
    classify_fn      : remplace classify() de R3 (tests).
    item_id          : item de la couche (sinon ARCGIS_ITEM_ID du .env, sinon fields.yaml).
    preview_path     : aperçu CSV, toujours écrit (défaut data/processed/pipeline_preview.csv).
    export_dir       : dossier des GeoJSON des hotspots et de la tournée (toujours produits).
    gravity_log_path : journal CSV des gravités remplies (défaut data/processed/gravite_remplie_log.csv).
    """
    if only_sim and only_real:
        raise ValueError("--only-sim et --only-real sont incompatibles")
    now = pd.Timestamp.now(tz="UTC") if now is None else to_utc_timestamp(now)
    preview_path = Path(preview_path or PREVIEW_PATH)
    gravity_log_path = Path(gravity_log_path or GRAVITY_LOG_PATH)
    spatial_fill = CONFIG["spatial_fill"] if spatial_fill is None else bool(spatial_fill)
    # Sans remplissage de secours, quartier et distances appartiennent au script de R1
    spatial_protected = set() if spatial_fill else {FIELDS[name] for name in SPATIAL_FIELDS}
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
        layer = get_layer(gis, item_id)
        where = _sim_where(only_sim, only_real)
        df = fetch_reports(layer, where).reset_index(drop=True)
        photo_ids = reports_with_photos(layer, where)
        photo_dir = Path(photo_dir or PHOTO_DIR)
        get_photo = lambda objectid: download_photo(layer, objectid, photo_dir)  # noqa: E731
        source = f"ArcGIS {CONFIG['arcgis']['layer_title']} (item {get_item_id(item_id)})"
    logger.info("Chargement : %d signalement(s) (%s).", len(df), source)

    original = df.copy()
    writable_columns = set(df.columns)   # seuls les champs existants peuvent être écrits
    missing_optional = [FIELDS[n] for n in CONFIG["optional_fields"] if FIELDS[n] not in writable_columns]
    if missing_optional:
        logger.info("Champs optionnels absents de la source, non écrits : %s", ", ".join(missing_optional))

    # 2. IA, puis gravité (seulement là où elle est vide, et seulement si elle est définitive)
    df, ai_stats = run_ai_step(df, photo_ids, get_photo, limit, classify_fn)
    df, gravity_filled, gravity_pending = run_gravity_step(df, ai_stats["gravity"], photo_ids, now)

    # 3. Spatial (par défaut : rien, le script de R1 s'en charge avant le pipeline)
    df, spatial_filled, spatial_missing = run_spatial_step(df, spatial_fill, offline, gis)

    # 4. Hotspots puis score (le score lit les colonnes hotspot et gravite ;
    #    gravité en attente de l'IA : gravite_fallback dans le calcul seulement, jamais écrite)
    df = run_hotspot_step(df, now)
    df = score_dataframe(df, now=now, empty_gravity=CONFIG["gravite_fallback"])

    # Export des hotspots (un point par hotspot, fichier écrit même s'il n'y en a aucun)
    hotspots_path, n_hotspots = export_hotspots(df, export_dir)
    logger.info("Hotspots : %d hotspot(s) ; export %s", n_hotspots, hotspots_path)

    # Tournée : ordre_tournee (écrit seulement si le champ existe) + exports GeoJSON (toujours)
    df, stops = build_tour(df)
    stops_path, route_path, length_km = export_tour(stops, export_dir, now=now)
    logger.info("Tournée : %d arrêt(s), %.2f km ; exports %s, %s", len(stops), length_km, stops_path, route_path)

    # 5. Modifications, aperçu (toujours) et écriture
    updates = compute_updates(original, df, writable_columns, extra_protected=spatial_protected)
    _write_preview(df, updates, preview_path)
    result = empty_result()
    permission_denied = False
    if dry_run or offline:
        write = f"Dry-run : rien n'a été écrit. Aperçu : {display_path(preview_path)}"
    elif updates:
        try:
            # update_reports sauvegarde la couche dans data/backups/ avant d'écrire
            result = update_reports(layer, updates, backup_dir=BACKUP_DIR, extra_protected=spatial_protected)
            write = f"Envoyées : {result['success']} réussie(s), {result['failure']} échouée(s)"
            for error in result["errors"][:10]:
                write += f"\n     échec objectid {error['objectid']} : {error['error']}"
        except WritePermissionError as error:
            # Compte en consultation seule : arrêt propre, sans nouvel essai ni trace d'appels
            permission_denied = True
            result = error.result
            logger.error(permission_message(
                error, "python scripts/run_pipeline.py",
                f"Les modifications prévues sont dans l'aperçu : {display_path(preview_path)}"))
            write = "Écriture arrêtée : droits de consultation seulement (voir le message ci-dessus)."
    else:
        write = "Rien à envoyer : aucune valeur modifiée."

    # Traçabilité des gravités remplies, avec le résultat de l'écriture
    if offline or dry_run:
        mode = "hors-ligne" if offline else "dry-run"
        outcome = lambda objectid: mode  # noqa: E731
    else:
        written = set(result["updated"]) - set(result["not_overwritten"])
        gravity_sent = FIELDS["gravite"] in writable_columns
        outcome = lambda objectid: "ecrit" if gravity_sent and objectid in written else "non-ecrit"  # noqa: E731
    gravity_path = log_filled_gravity(gravity_filled, outcome, gravity_log_path)

    # 6. Résumé
    n_ai = sum(1 for row in gravity_filled if row["source"] == "ia")
    info = {"source": source, "spatial_filled": spatial_filled, "spatial_missing": spatial_missing,
            "spatial_fill": spatial_fill,
            "filter": "SIM seulement" if only_sim else "réels seulement" if only_real else "tous",
            "hotspots_path": hotspots_path,
            "gravity": {"total": len(gravity_filled), "ia": n_ai, "fallback": len(gravity_filled) - n_ai,
                        "pending": len(gravity_pending), "path": gravity_path},
            "tour": {"stops": stops, "length_km": length_km, "paths": (stops_path, route_path),
                     "written": FIELDS["ordre_tournee"] in writable_columns}}
    logger.info(_summary_text(df, info, ai_stats, updates, write))

    return {"reports": df, "original": original, "updates": updates, "result": result, "ai": ai_stats,
            "gravity_filled": gravity_filled, "gravity_pending": gravity_pending,
            "permission_denied": permission_denied,
            "tour": stops, "exports": (stops_path, route_path), "hotspots_export": hotspots_path}
