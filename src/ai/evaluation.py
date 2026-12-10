"""
Évaluation du modèle IA de R3 sur des photos réelles (R4).

Entrées : un dossier de photos et un CSV d'étiquettes (filename, true_categorie, my_gravite),
écrits à la main ou par download_layer_photos (src/ai/layer_photos.py, option --from-layer :
photos des vrais signalements de la couche, catégorie du citoyen comme référence).
Pour chaque photo : taille en pixels (alerte si le petit côté < 640 px), classify() de R3
utilisé tel quel (classify.py n'est jamais modifié), meilleure détection et nombre de détections.
Sorties : un CSV photo par photo et un court rapport Markdown en français pour R3.
"""

import contextlib
import io
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from PIL import Image

from src.ai.classification import MODEL_PATH, annotated_image_path, load_classify, pick_best_detection
from src.config import CONFIG, ROOT_DIR

logger = logging.getLogger(__name__)

OUT_DIR = ROOT_DIR / "data" / "processed"
CSV_NAME = "eval_real_photos.csv"
REPORT_NAME = "eval_real_photos.md"
LABELS_NAME = "labels.csv"

PHOTO_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
MIN_SIDE_PX = 640              # taille d'entraînement du modèle (imgsz=640 dans classify.py)
NO_DETECTION = "AUCUNE"        # colonne « aucune détection » de la matrice de confusion
LOW_CONFIDENCE = 0.5           # meilleure détection sous ce seuil : résultat fragile
LABEL_COLUMNS = ["filename", "true_categorie", "my_gravite"]
RESULT_COLUMNS = ["filename", "width", "height", "true_categorie", "categorie_ia", "confiance_ia",
                  "gravite_predite", "my_gravite", "nb_detections", "correct", "annotated_image"]
CSV_ENCODING = "utf-8-sig"     # avec BOM : Excel affiche correctement les accents
SIZE_GROUPS = {"all": "Toutes les photos", "large": "Sans les photos < {px} px", "small": "Photos < {px} px seulement"}


# -----------------------------------------------------
# Photos et étiquettes
# -----------------------------------------------------

def list_photos(folder):
    """Photos du dossier (sans les sous-dossiers), triées par nom."""
    photos = [p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in PHOTO_EXTENSIONS]
    return sorted(photos, key=lambda p: p.name.lower())


def image_size(path):
    """(largeur, hauteur) en pixels telles qu'affichées : l'orientation EXIF des téléphones est prise en compte."""
    with Image.open(path) as image:
        width, height = image.size
        if image.getexif().get(0x0112) in (5, 6, 7, 8):   # photo tournée de 90°
            width, height = height, width
    return int(width), int(height)


def is_small(width, height, min_side=MIN_SIDE_PX):
    """Vrai si le plus petit côté de l'image est sous min_side pixels."""
    return min(width, height) < min_side


def write_label_template(photos, path):
    """Modèle d'étiquettes à remplir : un nom de photo par ligne, les autres colonnes vides."""
    template = pd.DataFrame({"filename": [p.name for p in photos]})
    template["true_categorie"] = ""
    template["my_gravite"] = ""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    template.to_csv(path, index=False, encoding=CSV_ENCODING)
    return path


def _read_csv_any(path):
    """CSV enregistré par Excel ou un éditeur : séparateur , ou ; et UTF-8 (avec ou sans BOM) ou Windows-1252."""
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")
    if not text.strip():
        raise ValueError(f"{path} est vide (colonnes attendues : {', '.join(LABEL_COLUMNS)})")
    first_line = text.splitlines()[0]
    sep = ";" if first_line.count(";") > first_line.count(",") else ","
    return pd.read_csv(io.StringIO(text), sep=sep, dtype=str, keep_default_na=False)


def _parse_gravity(value, name):
    """my_gravite : entier 1 à 3 ou vide (accepte « 2.0 » ou « 2,0 » venant d'Excel)."""
    value = value.strip().replace(",", ".")
    if not value:
        return None
    try:
        gravite = float(value)
    except ValueError:
        gravite = None
    if gravite not in (1, 2, 3):
        logger.warning("ATTENTION : %s : my_gravite %r invalide (attendu 1, 2 ou 3), ignorée", name, value)
        return None
    return int(gravite)


def read_labels(path):
    """
    Lit le CSV d'étiquettes. Retourne {nom de photo en minuscules: {"filename", "true_categorie", "my_gravite"}}.
    Valeur vide -> None ; catégorie inconnue ou gravité hors 1-3 -> avertissement et None.
    """
    table = _read_csv_any(path)
    table.columns = [str(c).strip().lower() for c in table.columns]
    missing = [c for c in LABEL_COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(f"{path} : colonne(s) manquante(s) {', '.join(missing)} "
                         f"(attendu : {', '.join(LABEL_COLUMNS)})")

    categories = CONFIG["categories"]
    labels = {}
    for _, row in table.iterrows():
        name = row["filename"].strip()
        if not name:
            continue
        # « pothole », « Road crack » ou « road-crack » sont acceptés
        categorie = row["true_categorie"].strip().upper().replace(" ", "_").replace("-", "_") or None
        if categorie is not None and categorie not in categories:
            logger.warning("ATTENTION : %s : true_categorie %r inconnue (attendu : %s), photo non étiquetée",
                           name, categorie, ", ".join(categories))
            categorie = None
        labels[name.lower()] = {"filename": name, "true_categorie": categorie,
                                "my_gravite": _parse_gravity(row["my_gravite"], name)}
    return labels


# -----------------------------------------------------
# Passage dans le modèle
# -----------------------------------------------------

def _display_path(path):
    """Chemin relatif à la racine du dépôt si possible (plus lisible), sinon absolu."""
    path = Path(path).resolve()
    try:
        return path.relative_to(ROOT_DIR).as_posix()
    except ValueError:
        return str(path)


def _display_dir(path):
    """Dossier affiché avec un / final, par ex. « data/real_photos/ »."""
    return Path(_display_path(path)).as_posix().rstrip("/") + "/"


def evaluate_photos(photos, labels, classify_fn, min_side=MIN_SIDE_PX):
    """
    Passe chaque photo dans classify_fn. Retourne (DataFrame RESULT_COLUMNS, liste des photos en erreur).
    Photo illisible ou erreur du modèle : avertissement, photo ignorée.
    """
    stems = pd.Series([p.stem.lower() for p in photos], dtype=object)
    for stem in stems[stems.duplicated()].unique():
        logger.warning("ATTENTION : plusieurs photos nommées %s.* : classify() écrit la même image annotée "
                       "(%s_prediction.jpg), seule la dernière est gardée", stem, stem)

    rows, errors = [], []
    for number, photo in enumerate(photos, start=1):
        label = labels.get(photo.name.lower(), {})
        try:
            width, height = image_size(photo)
            # classify() affiche le chemin de l'image annotée à chaque appel : on masque ce print
            with contextlib.redirect_stdout(io.StringIO()):
                detections = classify_fn(photo) or []
        except Exception as error:
            logger.warning("[%d/%d] %s : ERREUR, photo ignorée (%s)", number, len(photos), photo.name, error)
            errors.append({"filename": photo.name, "erreur": str(error)})
            continue

        best = pick_best_detection(detections)
        true_categorie = label.get("true_categorie")
        categorie_ia = best["categorie_ia"] if best else None
        annotated = annotated_image_path(photo)
        rows.append({
            "filename": photo.name,
            "width": width,
            "height": height,
            "true_categorie": true_categorie,
            "categorie_ia": categorie_ia,
            "confiance_ia": best.get("confiance_ia") if best else None,
            "gravite_predite": best.get("gravite") if best else None,
            "my_gravite": label.get("my_gravite"),
            "nb_detections": len(detections),
            "correct": None if true_categorie is None else ("yes" if categorie_ia == true_categorie else "no"),
            "annotated_image": _display_path(annotated) if annotated.exists() else None,
        })

        found = f"{categorie_ia} ({best.get('confiance_ia') or 0:.2f})" if best else "aucune détection"
        verdict = "" if true_categorie is None else f" -> vraie : {true_categorie}, {rows[-1]['correct']}"
        logger.info("[%d/%d] %s : %dx%d px, %s, %d détection(s)%s", number, len(photos), photo.name,
                    width, height, found, len(detections), verdict)
        if is_small(width, height, min_side):
            logger.warning("      ATTENTION : petit côté %d px < %d px (modèle entraîné à 640) : résultat peu fiable",
                           min(width, height), min_side)

    results = pd.DataFrame(rows, columns=RESULT_COLUMNS)
    for column in ("width", "height", "nb_detections", "gravite_predite", "my_gravite"):
        results[column] = results[column].astype("Int64")
    results["confiance_ia"] = results["confiance_ia"].astype(float)
    return results, errors


# -----------------------------------------------------
# Indicateurs
# -----------------------------------------------------

def _accuracy(subset):
    """Exactitude sur les photos étiquetées du sous-ensemble : {"n", "ok", "accuracy"}."""
    labelled = subset[subset["correct"].notna()]
    ok = int((labelled["correct"] == "yes").sum())
    return {"n": len(labelled), "ok": ok, "accuracy": ok / len(labelled) if len(labelled) else None}


def _gravity_agreement(subset):
    """Accord gravite_predite / my_gravite : {"n", "exact", "mae", "bias"} (bias > 0 : l'IA surestime)."""
    both = subset[subset["gravite_predite"].notna() & subset["my_gravite"].notna()]
    if both.empty:
        return {"n": 0, "exact": None, "mae": None, "bias": None}
    diff = both["gravite_predite"].astype(float) - both["my_gravite"].astype(float)
    return {"n": len(both), "exact": float((diff == 0).mean()), "mae": float(diff.abs().mean()),
            "bias": float(diff.mean())}


def _mean(series):
    """Moyenne des valeurs présentes, None s'il n'y en a pas."""
    series = series.dropna()
    return float(series.mean()) if len(series) else None


def small_mask(results, min_side=MIN_SIDE_PX):
    """Masque des photos dont le petit côté est sous min_side pixels."""
    return pd.Series([is_small(w, h, min_side) for w, h in zip(results["width"], results["height"])],
                     index=results.index, dtype=bool)


def compute_metrics(results, min_side=MIN_SIDE_PX):
    """Exactitude globale et par classe, confusion, sans détection, gravité, effet de la taille."""
    categories = list(CONFIG["categories"])
    small = small_mask(results, min_side)
    labelled = results[results["correct"].notna()]

    # Matrice de confusion : lignes = vraie catégorie, colonnes = meilleure détection (ou AUCUNE)
    confusion = pd.DataFrame(0, index=categories, columns=categories + [NO_DETECTION])
    for true, predicted in zip(labelled["true_categorie"], labelled["categorie_ia"]):
        confusion.loc[true, predicted if isinstance(predicted, str) else NO_DETECTION] += 1

    def subset_summary(key, subset):
        return {"label": SIZE_GROUPS[key].format(px=min_side), "photos": len(subset), **_accuracy(subset),
                "no_detection": int((subset["nb_detections"] == 0).sum()),
                "gravity": _gravity_agreement(subset)}

    return {
        "photos": len(results),
        "overall": _accuracy(results),
        "per_class": {c: _accuracy(labelled[labelled["true_categorie"] == c]) for c in categories},
        "confusion": confusion,
        "no_detection": results.loc[results["nb_detections"] == 0, "filename"].tolist(),
        "low_confidence": results.loc[results["confiance_ia"] < LOW_CONFIDENCE, "filename"].tolist(),
        "small_photos": results.loc[small, "filename"].tolist(),
        "gravity": _gravity_agreement(results),
        "by_size": {"all": subset_summary("all", results),
                    "large": subset_summary("large", results[~small]),
                    "small": subset_summary("small", results[small])},
        "confidence": {"correct": _mean(labelled.loc[labelled["correct"] == "yes", "confiance_ia"]),
                       "wrong": _mean(labelled.loc[labelled["correct"] == "no", "confiance_ia"])},
    }


# -----------------------------------------------------
# Mise en forme (console et rapport)
# -----------------------------------------------------

def _pct(value):
    """0.723 -> « 72 % » ; None -> « n/d »."""
    return "n/d" if value is None else f"{value * 100:.0f} %"


def _num(value, decimals=2, sign=False):
    """Nombre à la française (virgule) ; None -> « n/d »."""
    if value is None:
        return "n/d"
    return f"{value:{'+' if sign else ''}.{decimals}f}".replace(".", ",")


def _text(value, empty="-"):
    """Valeur affichable (vide -> empty)."""
    return empty if value is None or pd.isna(value) else str(value)


def class_table(metrics):
    return pd.DataFrame([{"classe": c, "photos": m["n"], "correctes": m["ok"], "exactitude": _pct(m["accuracy"])}
                         for c, m in metrics["per_class"].items()])


def confusion_table(metrics):
    return metrics["confusion"].rename_axis("vraie \\ IA").reset_index()


def size_table(metrics):
    return pd.DataFrame([{"photos analysées": s["label"], "nombre": s["photos"], "étiquetées": s["n"],
                          "exactitude": _pct(s["accuracy"]), "sans détection": s["no_detection"],
                          "gravité identique": _pct(s["gravity"]["exact"]), "écart gravité": _num(s["gravity"]["mae"])}
                         for s in metrics["by_size"].values()])


def photo_table(results, min_side=MIN_SIDE_PX, from_layer=False):
    """
    Une ligne par photo. from_layer : photos <objectid>.jpg de la couche, référence = catégorie
    du citoyen ; sinon photos d'un dossier, référence = étiquette de labels.csv.
    """
    rows = []
    for _, r in results.iterrows():
        small = " (petite)" if is_small(r["width"], r["height"], min_side) else ""
        row = {"objectid": Path(r["filename"]).stem} if from_layer else {"photo": f"`{r['filename']}`"}
        row.update({
            "taille (px)": f"{r['width']}×{r['height']}{small}",
            "catégorie citoyen" if from_layer else "vraie": _text(r["true_categorie"]),
            "IA": _text(r["categorie_ia"], "aucune"),
            "confiance": _num(None if pd.isna(r["confiance_ia"]) else r["confiance_ia"]),
            "détections": r["nb_detections"],
        })
        if from_layer:
            row["gravité IA"] = _text(r["gravite_predite"])
        else:
            row["gravité IA / R4"] = f"{_text(r['gravite_predite'])} / {_text(r['my_gravite'])}"
        row["correct"] = {"yes": "oui", "no": "non"}.get(_text(r["correct"]), "-")
        row["image annotée"] = f"`{r['annotated_image']}`" if _text(r["annotated_image"], "") else "-"
        rows.append(row)
    return pd.DataFrame(rows)


def _md_table(table):
    """DataFrame -> tableau Markdown (sans dépendance à tabulate)."""
    if table.empty:
        return "_Aucune photo._"

    def cell(value):
        return str(value).replace("|", "\\|")

    lines = ["| " + " | ".join(cell(c) for c in table.columns) + " |",
             "|" + "|".join("---" for _ in table.columns) + "|"]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in table.itertuples(index=False)]
    return "\n".join(lines)


def main_errors(results, min_side=MIN_SIDE_PX, limit=10):
    """Erreurs de catégorie (les plus confiantes d'abord) puis photos sans détection, en lignes Markdown."""
    lines = []
    wrong = results[(results["correct"] == "no") & results["categorie_ia"].notna()]
    for _, r in wrong.sort_values("confiance_ia", ascending=False).head(limit).iterrows():
        small = f", photo < {min_side} px" if is_small(r["width"], r["height"], min_side) else ""
        lines.append(f"- `{r['filename']}` : {r['true_categorie']} prédit **{r['categorie_ia']}** "
                     f"(confiance {_num(r['confiance_ia'])}{small})")
    if len(wrong) > limit:
        lines.append(f"- ... et {len(wrong) - limit} autre(s) erreur(s) : voir {CSV_NAME}")

    missed = results[(results["correct"] == "no") & results["categorie_ia"].isna()]
    if len(missed):
        names = ", ".join(f"`{n}` ({t})" for n, t in zip(missed["filename"], missed["true_categorie"]))
        lines.append(f"- Aucune détection sur {len(missed)} photo(s) étiquetée(s) : {names}")
    unlabelled = results[results["correct"].isna() & (results["nb_detections"] == 0)]
    if len(unlabelled):
        lines.append("- Aucune détection (photos non étiquetées) : "
                     + ", ".join(f"`{n}`" for n in unlabelled["filename"]))
    return lines or ["- Aucune erreur sur les photos étiquetées."]


def _detection_note(metrics, from_layer=False):
    """Observation sur les photos sans détection ou à faible confiance, et leurs causes probables."""
    total, none, low = metrics["photos"], len(metrics["no_detection"]), len(metrics["low_confidence"])
    if none == 0 and low == 0:
        text = (f"Le modèle détecte quelque chose sur toutes les photos, avec une confiance d'au moins "
                f"{_num(LOW_CONFIDENCE)} : les erreurs viennent de la classe choisie, pas d'une absence de détection.")
    else:
        text = (f"{none} photo(s) sur {total} sans aucune détection (seuil de confiance 0,25) et {low} dont la "
                f"meilleure détection a une confiance < {_num(LOW_CONFIDENCE)}. Causes probables : défaut petit ou "
                "lointain dans le cadre, angle, éclairage ou chaussée différents des images d'entraînement, ou "
                "sujet hors des 3 classes (POTHOLE, ROAD_CRACK, WASTE).")
    if from_layer:
        text += (" La référence est la catégorie choisie par le citoyen, non vérifiée : une partie des "
                 "« erreurs » peut venir d'une catégorie mal saisie (à revoir sur les images annotées).")
    return text


def observations(metrics, min_side=MIN_SIDE_PX, from_layer=False):
    """
    3 observations tirées des chiffres : erreurs dominantes, taille des photos, puis gravité si
    elle peut être comparée (photos d'un dossier avec my_gravite), sinon photos sans détection.
    """
    notes = []
    overall = metrics["overall"]

    # 1. Erreurs dominantes et confiance
    if overall["n"] == 0:
        notes.append("Aucune catégorie citoyenne exploitable : exactitude non mesurée." if from_layer else
                     "Aucune photo étiquetée : remplir `true_categorie` dans labels.csv pour mesurer l'exactitude.")
    else:
        confusion = metrics["confusion"]
        off_diagonal = [(int(confusion.loc[t, p]), t, p) for t in confusion.index for p in confusion.columns
                        if p != t and confusion.loc[t, p] > 0]
        if not off_diagonal:
            notes.append(f"Aucune erreur de catégorie sur les {overall['n']} photos étiquetées.")
        else:
            count, true, predicted = max(off_diagonal, key=lambda x: x[0])
            accuracy, worst = min((m["accuracy"], c) for c, m in metrics["per_class"].items() if m["n"])
            error = "sans détection" if predicted == NO_DETECTION else f"prédit {predicted}"
            text = (f"Classe la plus faible : {worst} ({_pct(accuracy)}). "
                    f"Erreur la plus fréquente : {true} {error} ({count} photo(s)).")
            confidence = metrics["confidence"]
            if confidence["correct"] is not None and confidence["wrong"] is not None:
                text += (f" Confiance moyenne {_num(confidence['correct'])} sur les bonnes réponses "
                         f"contre {_num(confidence['wrong'])} sur les erreurs")
                text += (" : un seuil de confiance plus haut écarterait une partie des erreurs."
                         if confidence["wrong"] < confidence["correct"] else ".")
            notes.append(text)

    # 2. Taille des photos
    large, small = metrics["by_size"]["large"], metrics["by_size"]["small"]
    small_origin = "photos réduites à l'envoi par Survey123" if from_layer else "vignettes web"
    if small["photos"] == 0:
        notes.append(f"Toutes les photos ont un petit côté d'au moins {min_side} px : "
                     "la taille des images n'explique pas les erreurs.")
    elif large["n"] == 0 or small["n"] == 0:
        notes.append(f"{small['photos']} photo(s) ont un petit côté < {min_side} px ({small_origin} ?), "
                     "mais il n'y a pas assez de photos étiquetées des deux tailles pour comparer : "
                     + ("vérifier la taille d'envoi des photos dans le formulaire Survey123 (R2)." if from_layer
                        else "ajouter des photos prises au téléphone."))
    else:
        text = (f"Exactitude {_pct(large['accuracy'])} sur les photos d'au moins {min_side} px ({large['n']}) "
                f"contre {_pct(small['accuracy'])} sur les plus petites ({small['n']})")
        if small["accuracy"] < large["accuracy"]:
            text += (f" : le modèle est entraîné à {min_side} px, les petites images ({small_origin}) "
                     "sont agrandies et perdent des détails.")
            if from_layer:
                text += " Vérifier la taille d'envoi des photos dans le formulaire Survey123 (R2)."
        else:
            text += " : ici la taille ne semble pas pénaliser le modèle."
        notes.append(text)

    # 3. Gravité si comparable, sinon pourquoi le modèle ne détecte rien
    gravity = metrics["gravity"]
    if gravity["n"] == 0 or from_layer:
        notes.append(_detection_note(metrics, from_layer))
    else:
        bias = gravity["bias"]
        trend = ("l'IA surestime en moyenne" if bias > 0.1 else
                 "l'IA sous-estime en moyenne" if bias < -0.1 else "pas de biais net")
        notes.append(f"Gravité : identique à celle notée par R4 dans {_pct(gravity['exact'])} des cas "
                     f"({gravity['n']} photo(s)), écart moyen {_num(gravity['mae'])} niveau ; {trend} "
                     f"(biais {_num(bias, sign=True)}). La gravité IA vient de la surface de la boîte "
                     "(heuristique non validée) : elle dépend du cadrage de la photo autant que du défaut.")
    return notes


def summary_text(metrics, errors=(), min_side=MIN_SIDE_PX):
    """Résumé affiché dans la console."""
    overall, gravity = metrics["overall"], metrics["gravity"]
    no_detection = metrics["no_detection"]
    lines = [
        "",
        "=== Évaluation du modèle IA (R3) sur photos réelles ===",
        f"Photos analysées : {metrics['photos']} (étiquetées : {overall['n']})"
        + (f" ; illisibles, ignorées : {len(errors)}" if errors else ""),
        f"Exactitude globale : {_pct(overall['accuracy'])} ({overall['ok']}/{overall['n']})",
        "",
        "Exactitude par classe :",
        class_table(metrics).to_string(index=False),
        "",
        f"Sans détection ({len(no_detection)}) : " + (", ".join(no_detection) or "aucune"),
        "",
        "Confusion (lignes = vraie catégorie, colonnes = IA) :",
        confusion_table(metrics).to_string(index=False),
        "",
        f"Gravité IA vs my_gravite : {gravity['n']} photo(s) comparée(s), identique {_pct(gravity['exact'])}, "
        f"écart absolu moyen {_num(gravity['mae'])}",
        "",
        f"Avec / sans les photos < {min_side} px :",
        size_table(metrics).to_string(index=False),
    ]
    if metrics["small_photos"]:
        lines.append(f"Photos < {min_side} px : " + ", ".join(metrics["small_photos"]))
    return "\n".join(lines)


def build_report(results, metrics, errors=(), now=None, min_side=MIN_SIDE_PX, source=None):
    """
    Court rapport Markdown en français pour R3.
    source : résultat de download_layer_photos (photos des vrais signalements de la couche), ou None.
    """
    now = now or datetime.now(timezone.utc)
    overall, gravity = metrics["overall"], metrics["gravity"]
    from_layer = source is not None
    reference = "catégorie choisie par le citoyen" if from_layer else "bonne catégorie"
    lines = [
        "# Évaluation du modèle IA (R3) sur photos réelles" + (" de la couche" if from_layer else ""),
        "",
        f"Pour : Nesrine (R3). Préparé par R4 (Nour) le {now:%d/%m/%Y} (UTC).",
        "",
        f"- Modèle : `{_display_path(MODEL_PATH)}`, `classify()` avec ses réglages par défaut "
        "(seuil de confiance 0,25, imgsz 640).",
    ]
    if from_layer:
        lines += [
            f"- Source : pièces jointes des vrais signalements (hors [SIM]) de la couche `{source['layer']}`, "
            f"lues sans rien écrire : {source['real_reports']} signalement(s), {source['with_photo']} avec photo, "
            f"{len(source['downloaded'])} photo(s) téléchargée(s) (nommées `<objectid>.jpg`).",
            "- Référence : la catégorie choisie par le citoyen dans Survey123 (champ `categorie`), "
            "non vérifiée. Gravité non comparée (la gravité de la couche vient elle-même de l'IA).",
        ]
        if source["failed"]:
            lines.append("- Photo(s) non téléchargée(s) : "
                         + ", ".join(f"{f['objectid']} ({f['erreur']})" for f in source["failed"]))
    lines += [
        f"- Photos : {metrics['photos']} analysées, {overall['n']} étiquetées, "
        f"{len(metrics['small_photos'])} avec un petit côté < {min_side} px.",
        f"- Une photo est correcte si sa détection de plus forte confiance a la {reference} "
        "(aucune détection = incorrecte).",
    ]
    if 0 < overall["n"] < 30:
        lines.append(f"- Échantillon réduit ({overall['n']} photo(s) étiquetée(s)) : chiffres indicatifs.")
    if errors:
        lines.append(f"- Photo(s) illisible(s), ignorée(s) : " + ", ".join(f"`{e['filename']}`" for e in errors))
    lines += [
        "",
        "## Résultats",
        "",
        f"**Exactitude globale : {_pct(overall['accuracy'])}** ({overall['ok']}/{overall['n']} photos étiquetées)",
        "",
        _md_table(class_table(metrics)),
        "",
        f"Matrice de confusion (lignes = {'catégorie du citoyen' if from_layer else 'vraie catégorie'}, "
        "colonnes = prédiction de l'IA) :",
        "",
        _md_table(confusion_table(metrics)),
        "",
        f"Effet de la taille des photos (petit côté < {min_side} px) :",
        "",
        _md_table(size_table(metrics)),
        "",
    ]
    no_detection = [Path(name).stem if from_layer else name for name in metrics["no_detection"]]
    lines.append(f"Sans détection ({len(no_detection)}) : "
                 + (", ".join(f"`{name}`" for name in no_detection) or "aucune"))
    lines.append("")
    if not from_layer:
        lines += [f"Gravité IA vs gravité notée par R4 (`my_gravite`) : {gravity['n']} photo(s) comparée(s), "
                  f"identique dans {_pct(gravity['exact'])} des cas, écart absolu moyen {_num(gravity['mae'])} niveau.",
                  ""]
    lines += [
        "## Détail par photo",
        "",
        _md_table(photo_table(results, min_side, from_layer)),
        "",
        "## Principales erreurs",
        "",
        *main_errors(results, min_side),
        "",
        "## Observations : pourquoi les détections échouent" if from_layer else "## Observations",
        "",
        *[f"{i}. {note}" for i, note in enumerate(observations(metrics, min_side, from_layer), start=1)],
        "",
    ]
    return "\n".join(lines)


# -----------------------------------------------------
# Évaluation complète
# -----------------------------------------------------

def run_evaluation(photos_dir, labels_path=None, out_dir=OUT_DIR, classify_fn=None, now=None,
                   min_side=MIN_SIDE_PX, source=None):
    """
    Évaluation complète. source : résultat de download_layer_photos (--from-layer), pour le rapport.
    Retourne un dict dont "status" vaut :
    - "no_photos" : dossier absent (il est créé) ou sans photo ;
    - "template"  : labels.csv absent : modèle créé, rien d'autre n'est fait ;
    - "no_model"  : classify() indisponible (poids absents) ;
    - "done"      : CSV et rapport écrits dans out_dir.
    """
    photos_dir = Path(photos_dir)
    labels_path = Path(labels_path) if labels_path else photos_dir / LABELS_NAME

    # Dossier absent (créé) ou vide : message clair, rien d'autre n'est fait
    created = not photos_dir.is_dir()
    if created:
        photos_dir.mkdir(parents=True, exist_ok=True)
    photos = list_photos(photos_dir)
    if not photos:
        logger.error("Aucune photo dans %s%s\nAjoutez-y des photos (%s) puis relancez.",
                     _display_dir(photos_dir), " (dossier créé)" if created else "", ", ".join(PHOTO_EXTENSIONS))
        return {"status": "no_photos"}

    # 1er lancement : modèle d'étiquettes à remplir, puis arrêt
    if not labels_path.exists():
        write_label_template(photos, labels_path)
        logger.info("Fichier d'étiquettes absent : modèle créé avec %d photo(s) : %s\n"
                    "Remplissez-le (Excel ou éditeur de texte) puis relancez :\n"
                    "  - true_categorie : %s (vide = photo non étiquetée)\n"
                    "  - my_gravite     : 1, 2 ou 3, votre estimation de la gravité (vide si inconnue)",
                    len(photos), _display_path(labels_path), " / ".join(CONFIG["categories"]))
        return {"status": "template", "labels": labels_path}

    labels = read_labels(labels_path)
    names = {p.name.lower() for p in photos}
    absent = [p.name for p in photos if p.name.lower() not in labels]
    if absent:
        logger.warning("ATTENTION : %d photo(s) absente(s) de %s, non étiquetée(s) : %s",
                       len(absent), labels_path.name, ", ".join(absent))
    extra = [label["filename"] for key, label in labels.items() if key not in names]
    if extra:
        logger.warning("ATTENTION : %d ligne(s) de %s sans photo correspondante, ignorée(s) : %s",
                       len(extra), labels_path.name, ", ".join(extra))
    if not any(labels.get(name, {}).get("true_categorie") for name in names):
        logger.warning("ATTENTION : aucune photo étiquetée (true_categorie vide) : l'exactitude ne sera pas calculée.")

    if classify_fn is None:
        logger.info("Chargement du modèle de R3...")
        classify_fn = load_classify()
        if classify_fn is None:
            return {"status": "no_model"}

    results, errors = evaluate_photos(photos, labels, classify_fn, min_side)
    metrics = compute_metrics(results, min_side)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / CSV_NAME
    results.to_csv(csv_path, index=False, encoding=CSV_ENCODING)
    report_path = out_dir / REPORT_NAME
    report_path.write_text(build_report(results, metrics, errors, now, min_side, source),
                           encoding="utf-8", newline="\n")

    logger.info(summary_text(metrics, errors, min_side))
    logger.info("\nRésultats photo par photo : %s\nRapport pour R3 : %s",
                _display_path(csv_path), _display_path(report_path))
    return {"status": "done", "results": results, "metrics": metrics, "errors": errors,
            "csv": csv_path, "report": report_path}
