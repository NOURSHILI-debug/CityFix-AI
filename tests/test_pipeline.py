"""Tests du pipeline (src/pipeline/pipeline.py), sans ArcGIS ni vrai modèle."""

import json
import logging
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from src.ai import classification
from src.config import COLUMNS, CONFIG, FIELDS
from src.pipeline import pipeline
from tests.test_arcgis_client import FakeAttachments, FakeFeature, FakeLayer

SAMPLE = pipeline.SAMPLE_DIR / "fake_reports.csv"
OID = COLUMNS["objectid"]
CITIZEN_FIELDS = [FIELDS[name] for name in CONFIG["protected_fields"]]
WRITABLE = {FIELDS[name] for name in pipeline.UPDATABLE_FIELDS}


@pytest.fixture(autouse=True)
def forget_classify(monkeypatch):
    """Chaque test démarre sans le module classify chargé (pour vérifier l'import paresseux)."""
    monkeypatch.delitem(sys.modules, "classify", raising=False)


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

def write_sample_with_gravite_ia(tmp_path, confiance=None):
    """Copie des données fictives avec un champ gravite_ia (vide) et des confiances préremplies."""
    df = pd.read_csv(SAMPLE)
    df[FIELDS["gravite_ia"]] = None
    for objectid, value in (confiance or {}).items():
        df.loc[df[OID] == objectid, FIELDS["confiance_ia"]] = value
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


def test_ai_best_detection_and_empty_list(tmp_path):
    path = write_sample_with_gravite_ia(tmp_path, confiance={3: 0.0})  # 3 : déjà traité, sans détection
    make_photos(tmp_path, [1, 2, 3])
    calls = []

    output = run_offline(tmp_path, path=path, classify_fn=fake_classify_factory(calls))
    df, original = output["reports"], output["original"]

    # Photo 3 déjà traitée (confiance 0) : pas reclassée
    assert len(calls) == 2

    # Meilleure détection choisie
    r1 = row(df, 1)
    assert r1[FIELDS["categorie_ia"]] == "POTHOLE"
    assert r1[FIELDS["confiance_ia"]] == 0.87
    assert r1[FIELDS["gravite_ia"]] == 3
    assert r1[FIELDS["gravite"]] == row(original, 1)[FIELDS["gravite"]]   # gravité citoyenne intacte

    # Liste vide : catégorie vide, confiance 0, gravité IA vide
    r2 = row(df, 2)
    assert pd.isna(r2[FIELDS["categorie_ia"]])
    assert r2[FIELDS["confiance_ia"]] == 0.0
    assert pd.isna(r2[FIELDS["gravite_ia"]])

    assert_citizen_fields_unchanged(output)
    assert output["ai"]["processed"] == 2 and output["ai"]["empty"] == 1
    assert output["ai"]["by_class"] == {"POTHOLE": 1}

    updates = {u[OID]: u for u in output["updates"]}
    assert updates[1][FIELDS["categorie_ia"]] == "POTHOLE"
    assert updates[1][FIELDS["gravite_ia"]] == 3
    assert updates[2][FIELDS["confiance_ia"]] == 0.0
    assert FIELDS["categorie_ia"] not in updates[2] and FIELDS["gravite_ia"] not in updates[2]


def test_ai_limit(tmp_path):
    make_photos(tmp_path, [1, 2, 3])
    calls = []
    run_offline(tmp_path, classify_fn=fake_classify_factory(calls), limit=1)
    assert len(calls) == 1


def test_ai_skipped_when_weights_missing(tmp_path, monkeypatch, caplog):
    make_photos(tmp_path, [1])
    monkeypatch.setattr(classification, "MODEL_PATH", tmp_path / "absent.pt")

    with caplog.at_level(logging.WARNING):
        output = run_offline(tmp_path)

    assert "poids du modèle introuvables" in caplog.text
    assert output["ai"]["skipped"] and output["ai"]["processed"] == 0
    assert "classify" not in sys.modules
    assert output["reports"][FIELDS["categorie_ia"]].isna().all()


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


def test_spatial_fill_offline(tmp_path):
    output = run_offline(tmp_path, path=write_sample_with_empty_spatial(tmp_path))
    df = output["reports"]
    for objectid in (1, 2):
        assert isinstance(row(df, objectid)[FIELDS["quartier"]], str)
        assert row(df, objectid)[FIELDS["dist_ecole_m"]] > 0
    # Les autres lignes ne changent pas
    pd.testing.assert_series_equal(df[FIELDS["quartier"]].iloc[2:], output["original"][FIELDS["quartier"]].iloc[2:])


def test_spatial_step_only_reminds_when_r1_script_exists(tmp_path, monkeypatch, caplog):
    r1_script = tmp_path / "jointure_2_2.py"
    r1_script.write_text("# script R1")
    monkeypatch.setattr(pipeline, "R1_SCRIPT", r1_script)

    with caplog.at_level(logging.WARNING):
        output = run_offline(tmp_path, path=write_sample_with_empty_spatial(tmp_path))

    assert "jointure_2_2.py --vides" in caplog.text
    assert pd.isna(row(output["reports"], 1)[FIELDS["quartier"]])


def test_no_spatial_fill(tmp_path):
    output = run_offline(tmp_path, path=write_sample_with_empty_spatial(tmp_path), spatial_fill=False)
    assert pd.isna(row(output["reports"], 1)[FIELDS["quartier"]])


# ---------- Mode en ligne (fausse couche ArcGIS) ----------

def test_online_run_sends_only_changed_fields(tmp_path, monkeypatch):
    now = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
    old_ms = int((now - timedelta(days=45)).timestamp() * 1000)
    fields = [("OBJECTID", "esriFieldTypeOID")] + [
        (FIELDS[name], "esriFieldTypeDate" if name.startswith("date") else "esriFieldTypeString")
        for name in FIELDS if name not in CONFIG["optional_fields"]
    ]

    def report(objectid, statut, score):
        return FakeFeature({
            "OBJECTID": objectid, FIELDS["statut"]: statut, FIELDS["gravite"]: 3,
            FIELDS["description"]: "vrai signalement", FIELDS["date_signalement"]: old_ms,
            FIELDS["quartier"]: "Ennasr", FIELDS["dist_ecole_m"]: 50.0, FIELDS["dist_hopital_m"]: 900.0,
            FIELDS["score_priorite"]: score,
        }, {"x": 10.19, "y": 36.86})

    status = CONFIG["status"]
    # 1 : score déjà juste (G=1, P=1, H=0, A=1 -> 80) ; 2 : score vide ; 3 : résolu
    layer = FakeLayer([report(1, status["new"], 80.0), report(2, status["in_progress"], None),
                       report(3, status["resolved"], 42.0)], fields=fields)
    layer.attachments = FakeAttachments(search_rows=[])
    monkeypatch.setattr(pipeline, "connect", lambda: object())
    monkeypatch.setattr(pipeline, "get_layer", lambda gis: layer)
    monkeypatch.setattr(pipeline, "BACKUP_DIR", tmp_path / "backups")

    output = pipeline.run(now=now, export_dir=tmp_path / "exports")

    assert layer.edit_batches == [[{"attributes": {"OBJECTID": 2, FIELDS["score_priorite"]: 80.0}}]]
    assert output["result"]["success"] == 1 and output["result"]["failure"] == 0
    assert len(list((tmp_path / "backups").glob("*.csv"))) == 1      # sauvegarde avant écriture
    assert layer.events.index("edit") > layer.events.index("query")
