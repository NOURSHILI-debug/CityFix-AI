"""Tests du pipeline (src/pipeline/pipeline.py), sans ArcGIS ni vrai modèle."""

import json
import logging
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from src.ai import classification
from src.config import COLUMNS, CONFIG, FIELDS, display_path
from src.pipeline import pipeline
from tests.test_arcgis_client import DeniedLayer, FakeAttachments, FakeFeature, FakeLayer

SAMPLE = pipeline.SAMPLE_DIR / "fake_reports.csv"
OID = COLUMNS["objectid"]
CITIZEN_FIELDS = [FIELDS[name] for name in CONFIG["protected_fields"]]
WRITABLE = {FIELDS[name] for name in pipeline.UPDATABLE_FIELDS}
GRAV, CAT, CONF = FIELDS["gravite"], FIELDS["categorie_ia"], FIELDS["confiance_ia"]
FALLBACK = CONFIG["gravite_fallback"]


@pytest.fixture(autouse=True)
def forget_classify(monkeypatch):
    """Chaque test démarre sans le module classify chargé (pour vérifier l'import paresseux)."""
    monkeypatch.delitem(sys.modules, "classify", raising=False)


@pytest.fixture(autouse=True)
def isolated_outputs(tmp_path, monkeypatch):
    """Aperçu et journal des gravités dans tmp_path : jamais dans data/processed/ du dépôt."""
    monkeypatch.setattr(pipeline, "PREVIEW_PATH", tmp_path / "preview.csv")
    monkeypatch.setattr(pipeline, "GRAVITY_LOG_PATH", tmp_path / "gravite_remplie_log.csv")


def run_offline(tmp_path, path=SAMPLE, **kwargs):
    kwargs.setdefault("photo_dir", tmp_path / "photos")
    kwargs.setdefault("export_dir", tmp_path / "exports")
    return pipeline.run(offline_path=path, dry_run=True, preview_path=tmp_path / "preview.csv", **kwargs)


def assert_citizen_fields_unchanged(output):
    for col in CITIZEN_FIELDS:
        if col in output["original"].columns:
            pd.testing.assert_series_equal(output["reports"][col], output["original"][col])


def make_photos(tmp_path, objectids):
    folder = tmp_path / "photos"
    folder.mkdir(exist_ok=True)
    for objectid in objectids:
        (folder / f"{objectid}.jpg").write_bytes(b"fausse image")
    return folder


# ---------- Dry-run hors ligne sur les données fictives ----------

def test_offline_dry_run_scores_and_citizen_fields(tmp_path):
    output = run_offline(tmp_path)
    df = output["reports"]
    is_open = df[FIELDS["statut"]] != CONFIG["status"]["resolved"]

    scores = df.loc[is_open, FIELDS["score_priorite"]]
    assert is_open.sum() > 0
    assert scores.notna().all()
    assert scores.between(0, 100).all()
    # Les résolus ne sont pas notés (pas de score dans les données fictives)
    assert df.loc[~is_open, FIELDS["score_priorite"]].isna().all()

    assert_citizen_fields_unchanged(output)
    # Seuls des champs autorisés sont préparés pour l'envoi
    for update in output["updates"]:
        assert set(update) - {OID} <= WRITABLE
    assert (tmp_path / "preview.csv").exists()
    # Aucune photo : le modèle n'est jamais chargé
    assert "classify" not in sys.modules


def test_only_real_on_simulated_data_gives_empty_run(tmp_path):
    output = run_offline(tmp_path, only_real=True)
    assert len(output["reports"]) == 0
    assert output["updates"] == []
    # 0 hotspot : hotspots.geojson est quand même écrit, vide
    collection = json.loads(output["hotspots_export"].read_text(encoding="utf-8"))
    assert collection == {"type": "FeatureCollection", "features": []}


def test_pipeline_writes_hotspots_geojson(tmp_path):
    output = run_offline(tmp_path)
    df = output["reports"]
    assert output["hotspots_export"] == tmp_path / "exports" / "hotspots.geojson"

    features = json.loads(output["hotspots_export"].read_text(encoding="utf-8"))["features"]
    clusters = df.loc[df[COLUMNS["cluster_id"]] >= 0, COLUMNS["cluster_id"]]
    assert len(features) == clusters.nunique()
    for feature in features:
        properties = feature["properties"]
        assert set(properties) == {COLUMNS["cluster_id"], "nb_signalements", "categorie_dominante",
                                   "score_moyen", "quartier_principal"}
        assert properties["nb_signalements"] == (clusters == properties[COLUMNS["cluster_id"]]).sum()


# ---------- Étape IA avec classify simulé ----------

def write_sample(tmp_path, confiance=None, gravite=None, statut=None, categorie_ia=None):
    """Copie des données fictives avec des valeurs imposées par objectid (gravité None = vide)."""
    df = pd.read_csv(SAMPLE)
    df[CAT] = df[CAT].astype(object)
    for column, values in ((CONF, confiance), (FIELDS["statut"], statut), (CAT, categorie_ia)):
        for objectid, value in (values or {}).items():
            df.loc[df[OID] == objectid, column] = value
    df[GRAV] = df[GRAV].astype(float)   # accepte les valeurs vides
    for objectid, value in (gravite or {}).items():
        df.loc[df[OID] == objectid, GRAV] = np.nan if value is None else value
    path = tmp_path / "reports.csv"
    df.to_csv(path, index=False)
    return path


def fake_classify_factory(calls):
    def fake_classify(photo_path):
        calls.append(photo_path)
        stem = photo_path.replace("\\", "/").rsplit("/", 1)[-1].split(".")[0]
        if stem == "1":
            return [
                {"categorie_ia": "WASTE", "confiance_ia": 0.41, "gravite": 1, "bbox": {}},
                {"categorie_ia": "POTHOLE", "confiance_ia": 0.87, "gravite": 3, "bbox": {}},
                {"categorie_ia": "ROAD_CRACK", "confiance_ia": 0.55, "gravite": 2, "bbox": {}},
            ]
        return []  # aucune détection
    return fake_classify


def row(df, objectid):
    return df[df[OID] == objectid].iloc[0]


def test_ai_best_detection_fills_empty_gravite(tmp_path):
    # 1 à 4 : gravité vide ; 3 : photo déjà traitée sans détection (confiance 0) ; 4 : sans photo
    path = write_sample(tmp_path, confiance={3: 0.0}, gravite={1: None, 2: None, 3: None, 4: None})
    make_photos(tmp_path, [1, 2, 3])
    calls = []

    output = run_offline(tmp_path, path=path, classify_fn=fake_classify_factory(calls))
    df = output["reports"]

    # Photo 3 déjà traitée (confiance 0) : pas reclassée
    assert len(calls) == 2

    # Meilleure détection choisie ; sa gravité remplit la gravité vide
    r1 = row(df, 1)
    assert (r1[CAT], r1[CONF], r1[GRAV]) == ("POTHOLE", 0.87, 3)

    # Liste vide : catégorie vide, confiance 0, gravité de secours
    r2 = row(df, 2)
    assert pd.isna(r2[CAT]) and r2[CONF] == 0.0 and r2[GRAV] == FALLBACK
    # Photo déjà traitée sans détection, et signalement sans photo : gravité de secours
    assert row(df, 3)[GRAV] == FALLBACK
    assert row(df, 4)[GRAV] == FALLBACK and pd.isna(row(df, 4)[CONF])

    sources = {r[OID]: r["source"] for r in output["gravity_filled"]}
    assert sources == {1: "ia", 2: "fallback", 3: "fallback", 4: "fallback"}

    assert_citizen_fields_unchanged(output)
    assert output["ai"]["processed"] == 2 and output["ai"]["empty"] == 1
    assert output["ai"]["by_class"] == {"POTHOLE": 1}

    updates = {u[OID]: u for u in output["updates"]}
    assert updates[1][CAT] == "POTHOLE" and updates[1][GRAV] == 3
    assert updates[2][CONF] == 0.0 and updates[2][GRAV] == FALLBACK
    assert CAT not in updates[2]


def test_existing_gravite_is_never_changed(tmp_path):
    # Données [SIM] : toutes les gravités sont remplies. L'IA propose 3 pour l'objectid 1 (gravité 1).
    path = write_sample(tmp_path, gravite={1: 1})
    make_photos(tmp_path, [1, 2])

    output = run_offline(tmp_path, path=path, classify_fn=fake_classify_factory([]))
    df, original = output["reports"], output["original"]

    assert original[GRAV].notna().all()
    assert row(df, 1)[CAT] == "POTHOLE"                 # l'IA a bien tourné...
    assert row(df, 1)[GRAV] == 1                        # ...mais la gravité existante est gardée
    pd.testing.assert_series_equal(df[GRAV], original[GRAV])
    assert all(GRAV not in update for update in output["updates"])
    assert output["gravity_filled"] == []
    assert not pipeline.GRAVITY_LOG_PATH.exists()


def test_compute_updates_refuses_to_overwrite_gravite():
    original = pd.DataFrame({OID: [1], GRAV: pd.array([1], dtype="Int64")})
    final = original.copy()
    final.loc[0, GRAV] = 3
    with pytest.raises(RuntimeError, match="jamais écrasée"):
        pipeline.compute_updates(original, final, {GRAV})

    # Vide -> rempli : autorisé
    original.loc[0, GRAV] = pd.NA
    assert pipeline.compute_updates(original, final, {GRAV}) == [{OID: 1, GRAV: 3}]


def test_gravity_traceability_log_and_csv(tmp_path, caplog):
    path = write_sample(tmp_path, gravite={1: None, 2: None})
    make_photos(tmp_path, [1])                          # 2 : sans photo -> gravité de secours
    now = datetime(2026, 12, 10, 9, 30, tzinfo=timezone.utc)

    with caplog.at_level(logging.INFO):
        for _ in range(2):                              # 2 exécutions : le CSV est complété
            run_offline(tmp_path, path=path, classify_fn=fake_classify_factory([]), now=now)

    log = pd.read_csv(pipeline.GRAVITY_LOG_PATH)
    assert log.columns.tolist() == pipeline.GRAVITY_LOG_COLUMNS   # en-tête écrit une seule fois
    assert len(log) == 4
    first = log.iloc[:2]
    assert first[OID].tolist() == [1, 2]
    assert first[GRAV].tolist() == [3, FALLBACK]
    assert first["source"].tolist() == ["ia", "fallback"]
    assert first[CONF].iloc[0] == 0.87 and pd.isna(first[CONF].iloc[1])
    assert first[CAT].iloc[0] == "POTHOLE" and pd.isna(first[CAT].iloc[1])
    assert (log["horodatage_utc"] == "2026-12-10T09:30:00Z").all()
    assert (log["resultat"] == "hors-ligne").all()

    # Une ligne par gravité remplie dans le journal (logs/pipeline.log via run_pipeline.py)
    lines = [r.getMessage() for r in caplog.records if r.name == pipeline.GRAVITY_LOGGER_NAME]
    assert len(lines) == 4
    assert ("objectid=1 gravite=3 source=ia confiance_ia=0.87 categorie_ia=POTHOLE "
            "horodatage_utc=2026-12-10T09:30:00Z resultat=hors-ligne") in lines[0]
    assert f"objectid=2 gravite={FALLBACK} source=fallback confiance_ia= categorie_ia= " in lines[1]
    # Nombre par source dans le résumé
    assert "Gravité remplie (gravite vide) : 2 signalement(s)  |  ia : 1  |  fallback : 1" in caplog.text


def test_ai_limit(tmp_path):
    make_photos(tmp_path, [1, 2, 3])
    calls = []
    run_offline(tmp_path, classify_fn=fake_classify_factory(calls), limit=1)
    assert len(calls) == 1


def test_ai_skipped_when_weights_missing(tmp_path, monkeypatch, caplog):
    path = write_sample(tmp_path, gravite={1: None})
    make_photos(tmp_path, [1])
    monkeypatch.setattr(classification, "MODEL_PATH", tmp_path / "absent.pt")

    with caplog.at_level(logging.WARNING):
        output = run_offline(tmp_path, path=path)

    assert "poids du modèle introuvables" in caplog.text
    assert output["ai"]["skipped"] and output["ai"]["processed"] == 0
    assert "classify" not in sys.modules
    assert output["reports"][CAT].isna().all()
    # Photo pas analysée : gravité laissée vide, en attente de l'IA (rien de définitif écrit)
    assert pd.isna(row(output["reports"], 1)[GRAV])
    assert output["gravity_pending"] == [1] and output["gravity_filled"] == []


# ---------- Gravité de secours : seulement quand elle est définitive ----------

STATUS_NEW = CONFIG["status"]["new"]
DIST_E, DIST_H = FIELDS["dist_ecole_m"], FIELDS["dist_hopital_m"]
SCORE, HOTSPOT, DATE = FIELDS["score_priorite"], FIELDS["hotspot"], FIELDS["date_signalement"]


def test_gravity_no_photo_fallback_written(tmp_path):
    path = write_sample(tmp_path, gravite={5: None})
    output = run_offline(tmp_path, path=path)           # aucune photo jointe

    assert row(output["reports"], 5)[GRAV] == FALLBACK
    updates = {u[OID]: u for u in output["updates"]}
    assert updates[5][GRAV] == FALLBACK                 # écrite : elle est définitive
    assert [(r[OID], r["source"]) for r in output["gravity_filled"]] == [(5, "fallback")]
    assert output["gravity_pending"] == []


def test_gravity_photo_without_detection_fallback_written(tmp_path):
    path = write_sample(tmp_path, gravite={2: None})
    make_photos(tmp_path, [2])                          # le faux classify ne détecte rien pour 2
    output = run_offline(tmp_path, path=path, classify_fn=fake_classify_factory([]))

    r2 = row(output["reports"], 2)
    assert pd.isna(r2[CAT]) and r2[CONF] == 0.0 and r2[GRAV] == FALLBACK
    updates = {u[OID]: u for u in output["updates"]}
    assert updates[2][GRAV] == FALLBACK and updates[2][CONF] == 0.0
    assert [(r[OID], r["source"]) for r in output["gravity_filled"]] == [(2, "fallback")]
    assert output["gravity_pending"] == []


def failing_classify(photo_path):
    raise OSError("téléchargement ou analyse impossible")


@pytest.mark.parametrize("case, pending", [("poids absents", [1, 2]), ("--limit", [2]), ("erreur", [1, 2])])
def test_gravity_photo_not_analysed_stays_empty(tmp_path, monkeypatch, caplog, case, pending):
    from src.prioritization.scoring import priority_score
    path = write_sample(tmp_path, gravite={1: None, 2: None}, statut={2: STATUS_NEW})
    make_photos(tmp_path, [1, 2])
    kwargs = {"now": NOW}
    if case == "poids absents":
        monkeypatch.setattr(classification, "MODEL_PATH", tmp_path / "absent.pt")
    elif case == "--limit":
        kwargs.update(classify_fn=fake_classify_factory([]), limit=1)   # 1 analysée, 2 pas encore
    else:
        kwargs.update(classify_fn=failing_classify)

    with caplog.at_level(logging.INFO):
        output = run_offline(tmp_path, path=path, **kwargs)
    df = output["reports"]

    # Photo 2 pas analysée : gravite reste vide, jamais écrite, pas dans le journal
    r2 = row(df, 2)
    assert pd.isna(r2[GRAV])
    assert output["gravity_pending"] == pending
    assert all(GRAV not in u for u in output["updates"] if u[OID] in pending)
    assert not set(pending) & {r[OID] for r in output["gravity_filled"]}

    # Score calculé avec la gravité de secours (dans le calcul seulement)
    with_fallback = priority_score(FALLBACK, r2[DIST_E], r2[DIST_H], r2[HOTSPOT], r2[DATE], NOW)
    assert r2[SCORE] == with_fallback
    assert with_fallback != priority_score(1, r2[DIST_E], r2[DIST_H], r2[HOTSPOT], r2[DATE], NOW)
    assert f"Gravité en attente de l'IA : {len(pending)} signalement(s)" in caplog.text


def test_photo_classified_earlier_without_gravite_is_reanalysed(tmp_path):
    # 1 : classée lors d'un passage précédent mais gravité vide -> nouvelle analyse pour la gravité
    # 2 : classée ET gravité remplie (cas des points [SIM]) -> pas reprise
    path = write_sample(tmp_path, gravite={1: None, 2: 2}, confiance={1: 0.5, 2: 0.6},
                        categorie_ia={1: "WASTE", 2: "WASTE"})
    make_photos(tmp_path, [1, 2])
    calls = []
    output = run_offline(tmp_path, path=path, classify_fn=fake_classify_factory(calls))

    assert [c.replace("\\", "/").rsplit("/", 1)[-1] for c in calls] == ["1.jpg"]
    r1 = row(output["reports"], 1)
    assert (r1[CAT], r1[CONF], r1[GRAV]) == ("POTHOLE", 0.87, 3)
    assert [(r[OID], r["source"]) for r in output["gravity_filled"]] == [(1, "ia")]


def test_best_detection_ignores_unknown_category():
    detections = [{"categorie_ia": "GRAFFITI", "confiance_ia": 0.99}, {"categorie_ia": "WASTE", "confiance_ia": 0.3}]
    assert pipeline.pick_best_detection(detections)["categorie_ia"] == "WASTE"
    assert pipeline.pick_best_detection([]) is None


# ---------- Étape spatiale ----------

def write_sample_with_empty_spatial(tmp_path):
    df = pd.read_csv(SAMPLE)
    df.loc[df[OID].isin([1, 2]), [FIELDS["quartier"], FIELDS["dist_ecole_m"], FIELDS["dist_hopital_m"]]] = None
    path = tmp_path / "reports.csv"
    df.to_csv(path, index=False)
    return path


SPATIAL_COLS = {FIELDS["quartier"], FIELDS["dist_ecole_m"], FIELDS["dist_hopital_m"]}


def test_spatial_fill_offline_fallback(tmp_path):
    # Secours explicite (spatial_fill true) : le pipeline remplit lui-même les valeurs vides
    output = run_offline(tmp_path, path=write_sample_with_empty_spatial(tmp_path), spatial_fill=True)
    df = output["reports"]
    for objectid in (1, 2):
        assert isinstance(row(df, objectid)[FIELDS["quartier"]], str)
        assert row(df, objectid)[FIELDS["dist_ecole_m"]] > 0
    # Les autres lignes ne changent pas
    pd.testing.assert_series_equal(df[FIELDS["quartier"]].iloc[2:], output["original"][FIELDS["quartier"]].iloc[2:])
    updates = {u[OID]: u for u in output["updates"]}
    assert SPATIAL_COLS <= set(updates[1])


def test_spatial_default_asks_to_run_r1_script_first(tmp_path, caplog):
    assert CONFIG["spatial_fill"] is False and pipeline.R1_SCRIPT.exists()

    with caplog.at_level(logging.INFO):
        output = run_offline(tmp_path, path=write_sample_with_empty_spatial(tmp_path))

    assert "Lancez d'abord python scripts/R1/jointure_2_2.py --vides" in caplog.text
    assert "2 sans quartier ou distances" in caplog.text           # résumé
    assert pd.isna(row(output["reports"], 1)[FIELDS["quartier"]])
    # Quartier et distances protégés pour le pipeline : jamais dans les mises à jour
    assert all(not SPATIAL_COLS & set(update) for update in output["updates"])


def test_spatial_hint_when_r1_script_missing(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(pipeline, "R1_SCRIPT", tmp_path / "absent.py")
    with caplog.at_level(logging.WARNING):
        run_offline(tmp_path, path=write_sample_with_empty_spatial(tmp_path))
    assert "Lancez d'abord python scripts/R1/jointure_2_2.py --vides (script introuvable" in caplog.text


def test_no_spatial_fill(tmp_path):
    output = run_offline(tmp_path, path=write_sample_with_empty_spatial(tmp_path), spatial_fill=False)
    assert pd.isna(row(output["reports"], 1)[FIELDS["quartier"]])


def test_spatial_fields_protected_when_spatial_fill_false(tmp_path):
    q = FIELDS["quartier"]
    original = pd.DataFrame({OID: [1], q: ["Ariana"], FIELDS["score_priorite"]: [10.0]})
    final = original.assign(**{q: ["Raoued"], FIELDS["score_priorite"]: [20.0]})
    with pytest.raises(RuntimeError, match="protégé"):
        pipeline.compute_updates(original, final, set(original.columns), extra_protected=SPATIAL_COLS)
    # Inchangé : seul le score est envoyé
    same = original.assign(**{FIELDS["score_priorite"]: [20.0]})
    assert pipeline.compute_updates(original, same, set(original.columns), extra_protected=SPATIAL_COLS) == \
        [{OID: 1, FIELDS["score_priorite"]: 20.0}]

    # Et update_reports refuse ces champs pour le pipeline, avant toute sauvegarde ou écriture
    layer = FakeLayer([FakeFeature({"OBJECTID": 1}, {"x": 10.19, "y": 36.86})])
    with pytest.raises(PermissionError):
        pipeline.update_reports(layer, [{OID: 1, q: "Raoued"}], backup_dir=tmp_path, extra_protected=SPATIAL_COLS)
    assert layer.events == []


# ---------- Mode en ligne (fausse couche ArcGIS) ----------

NOW = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)


def online_layer(layer_class=FakeLayer, gravite_2=3):
    """
    Fausse couche de 3 signalements (gravité 3 par défaut, 45 jours, école à 50 m) :
    1 : score déjà juste (G=1, P=1, H=0, A=1 -> 80) ; 2 : score vide ; 3 : résolu.
    """
    old_ms = int((NOW - timedelta(days=45)).timestamp() * 1000)
    fields = [("OBJECTID", "esriFieldTypeOID")] + [
        (FIELDS[name], "esriFieldTypeDate" if name.startswith("date") else "esriFieldTypeString")
        for name in FIELDS if name not in CONFIG["optional_fields"]
    ]

    def report(objectid, statut, score, gravite=3):
        return FakeFeature({
            "OBJECTID": objectid, FIELDS["statut"]: statut, GRAV: gravite,
            FIELDS["description"]: "vrai signalement", FIELDS["date_signalement"]: old_ms,
            FIELDS["quartier"]: "Ennasr", FIELDS["dist_ecole_m"]: 50.0, FIELDS["dist_hopital_m"]: 900.0,
            FIELDS["score_priorite"]: score,
        }, {"x": 10.19, "y": 36.86})

    status = CONFIG["status"]
    layer = layer_class([report(1, status["new"], 80.0), report(2, status["in_progress"], None, gravite_2),
                         report(3, status["resolved"], 42.0)], fields=fields)
    layer.attachments = FakeAttachments(search_rows=[])
    return layer


def run_online(tmp_path, monkeypatch, layer):
    monkeypatch.setattr(pipeline, "connect", lambda: object())
    monkeypatch.setattr(pipeline, "get_layer", lambda gis, item_id=None: layer)
    monkeypatch.setattr(pipeline, "BACKUP_DIR", tmp_path / "backups")
    return pipeline.run(now=NOW, export_dir=tmp_path / "exports")


def test_online_run_sends_only_changed_fields(tmp_path, monkeypatch):
    layer = online_layer()
    output = run_online(tmp_path, monkeypatch, layer)

    assert layer.edit_batches == [[{"attributes": {"OBJECTID": 2, FIELDS["score_priorite"]: 80.0}}]]
    assert output["result"]["success"] == 1 and output["result"]["failure"] == 0
    assert not output["permission_denied"]
    assert len(list((tmp_path / "backups").glob("*.csv"))) == 1      # sauvegarde avant écriture
    assert layer.events.index("edit") > layer.events.index("query")
    assert pipeline.PREVIEW_PATH.exists()                              # aperçu toujours écrit


def test_online_run_fills_empty_gravite_and_traces_it(tmp_path, monkeypatch):
    layer = online_layer(gravite_2=None)               # 2 : gravité vide, pas de photo
    output = run_online(tmp_path, monkeypatch, layer)

    # G = 0,66 (gravité de secours 2) : 100 × (0,40 × 0,66 + 0,25 + 0 + 0,15) = 66,4
    assert layer.edit_batches == [[{"attributes": {"OBJECTID": 2, GRAV: FALLBACK,
                                                   FIELDS["score_priorite"]: 66.4}}]]
    log = pd.read_csv(pipeline.GRAVITY_LOG_PATH)
    assert log[[OID, GRAV, "source", "resultat"]].values.tolist() == [[2, FALLBACK, "fallback", "ecrit"]]


def test_online_permission_denied_stops_cleanly(tmp_path, monkeypatch, caplog):
    layer = online_layer(DeniedLayer, gravite_2=None)

    with caplog.at_level(logging.INFO):
        output = run_online(tmp_path, monkeypatch, layer)   # aucune exception ne remonte

    assert output["permission_denied"] is True
    assert layer.events.count("edit") == 1                   # aucun nouvel essai

    # Un seul message d'erreur, en français, sans trace d'appels
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(errors) == 1 and errors[0].exc_info is None
    message = errors[0].getMessage()
    assert "n'a que des droits de consultation" in message
    assert display_path(pipeline.PREVIEW_PATH) in message and pipeline.PREVIEW_PATH.exists()
    assert f"{CONFIG['arcgis']['owner']}, propriétaire de la couche, peut lancer le script" in message
    assert "Traceback" not in caplog.text

    # Gravité calculée mais non écrite : tracée comme telle
    log = pd.read_csv(pipeline.GRAVITY_LOG_PATH)
    assert log[[OID, "resultat"]].values.tolist() == [[2, "non-ecrit"]]
