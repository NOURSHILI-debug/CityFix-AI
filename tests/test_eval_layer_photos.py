"""
Tests de --from-layer (scripts/eval_real_photos.py) : photos des vrais signalements d'une FAUSSE couche
ArcGIS, en lecture seule ; classify() simulé (le modèle YOLO n'est jamais chargé).
"""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from src.ai import classification, evaluation
from src.ai.layer_photos import download_layer_photos
from src.config import FIELDS, ROOT_DIR
from src.gis import arcgis_client
from tests.test_arcgis_client import FakeFeature, FakeLayer

SIM_TEXT = "[SIM] Signalement simule #005"

# objectid : (description, categorie du citoyen, pièce jointe (nom, type, taille, format) ou None)
REPORTS = {
    1002: ("Poubelle", "WASTE", ("IMG_1.jpg", "image/jpeg", (800, 640), "JPEG")),
    1005: ("Trou", "POTHOLE", ("capture.png", "image/png", (320, 240), "PNG")),     # petite, convertie
    1006: ("Fissure", "ROAD_CRACK", None),                                          # sans photo
    1007: ("Accident", "POTHOLE", ("IMG_2.jpg", "image/jpeg", (900, 900), None)),   # téléchargement en échec
    5: (SIM_TEXT, "WASTE", ("sim.jpg", "image/jpeg", (800, 800), "JPEG")),          # [SIM] : jamais téléchargé
}
LAYER_FIELDS = [("OBJECTID", "esriFieldTypeOID"), (FIELDS["description"], "esriFieldTypeString"),
                (FIELDS["categorie"], "esriFieldTypeString"), (FIELDS["statut"], "esriFieldTypeString")]


class PhotoAttachments:
    """Pièces jointes par objectid ; download écrit une vraie image (ou échoue si format None)."""

    def __init__(self):
        self.downloads = []

    def get_list(self, oid):
        attachment = REPORTS[oid][2]
        return [{"id": 1, "name": attachment[0], "contentType": attachment[1]}] if attachment else []

    def download(self, oid, attachment_id, save_path):
        self.downloads.append(oid)
        name, _, size, fmt = REPORTS[oid][2]
        if fmt is None:
            raise OSError("délai dépassé")
        path = Path(save_path) / name
        Image.new("RGB", size, "gray").save(path, fmt)
        return [str(path)]

    def search(self, where="1=1", as_df=False):
        return [{"PARENTOBJECTID": oid, "CONTENTTYPE": r[2][1]} for oid, r in REPORTS.items() if r[2]]


def make_layer():
    features = [FakeFeature({"OBJECTID": oid, FIELDS["description"]: description,
                             FIELDS["categorie"]: categorie, FIELDS["statut"]: "NOUVEAU"},
                            {"x": 10.19, "y": 36.86})
                for oid, (description, categorie, _) in REPORTS.items()]
    layer = FakeLayer(features, fields=LAYER_FIELDS)
    layer.attachments = PhotoAttachments()
    return layer


@pytest.fixture(autouse=True)
def predictions_dir(tmp_path, monkeypatch):
    """Images annotées dans tmp_path, jamais dans results/R3/predictions/."""
    monkeypatch.setattr(classification, "PREDICTIONS_DIR", tmp_path / "predictions")


def fake_classify(photo):
    """1002 : WASTE détecté ; 1005 : rien. Écrit l'image annotée comme classify() de R3."""
    photo = Path(photo)
    output = classification.annotated_image_path(photo)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(b"fake")
    if photo.stem == "1002":
        return [{"categorie_ia": "WASTE", "confiance_ia": 0.82, "gravite": 2, "bbox": {}}]
    return []


# ---------- Téléchargement (lecture seule) ----------

def test_download_real_photos_and_citizen_labels(tmp_path):
    layer = make_layer()
    folder = tmp_path / "real_photos"
    (folder).mkdir()
    (folder / "labels.csv").write_text("filename,true_categorie,my_gravite\nmoi.jpg,WASTE,2\n", encoding="utf-8")

    source = download_layer_photos(layer, folder)

    # Vrais signalements avec photo seulement ; [SIM] jamais téléchargé
    assert 5 not in layer.attachments.downloads
    assert source["real_reports"] == 4 and source["with_photo"] == 3
    assert source["downloaded"] == [1002, 1005]
    assert [f["objectid"] for f in source["failed"]] == [1007]
    assert sorted(p.name for p in folder.glob("*.jpg")) == ["1002.jpg", "1005.jpg"]
    with Image.open(folder / "1005.jpg") as image:                 # PNG converti en vrai JPEG
        assert image.format == "JPEG" and image.size == (320, 240)

    # labels.csv : catégorie du citoyen, gravité vide ; l'ancien fichier est gardé en .bak
    labels = pd.read_csv(folder / "labels.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    assert labels.values.tolist() == [["1002.jpg", "WASTE", ""], ["1005.jpg", "POTHOLE", ""]]
    backups = list(folder.glob("labels_*.csv.bak"))
    assert len(backups) == 1 and "moi.jpg" in backups[0].read_text(encoding="utf-8")

    # LECTURE SEULE : aucune écriture dans la couche
    assert "edit" not in layer.events and layer.edit_batches == []


# ---------- Script complet : --from-layer puis évaluation et rapport pour R3 ----------

def load_script():
    spec = importlib.util.spec_from_file_location("eval_real_photos", ROOT_DIR / "scripts" / "eval_real_photos.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_from_layer_evaluates_and_writes_french_report(tmp_path, monkeypatch):
    layer = make_layer()
    monkeypatch.setattr(arcgis_client, "connect", lambda: object())
    monkeypatch.setattr(arcgis_client, "get_layer", lambda gis, item_id=None: layer)
    monkeypatch.setattr(evaluation, "load_classify", lambda: fake_classify)
    folder, out = tmp_path / "real_photos", tmp_path / "out"

    assert load_script().main(["--from-layer", "--photos", str(folder), "--out-dir", str(out)]) == 0
    assert "edit" not in layer.events                                # jamais d'écriture ArcGIS

    results = pd.read_csv(out / evaluation.CSV_NAME, encoding="utf-8-sig").set_index("filename")
    assert results.loc["1002.jpg", "correct"] == "yes"
    assert results.loc["1005.jpg", "correct"] == "no" and results.loc["1005.jpg", "nb_detections"] == 0

    report = (out / evaluation.REPORT_NAME).read_text(encoding="utf-8")
    for text in ("photos réelles de la couche", "Pour : Nesrine (R3)",
                 "| objectid | taille (px) | catégorie citoyen | IA | confiance |",
                 "| 1002 | 800×640 | WASTE | WASTE | 0,82 |",
                 "1002_prediction.jpg",                                   # chemin de l'image annotée
                 "| 1005 | 320×240 (petite) | POTHOLE | aucune |",
                 "Sans détection (1) : `1005`",
                 "Photo(s) non téléchargée(s) : 1007",
                 "Exactitude globale : 50 %",
                 "## Observations : pourquoi les détections échouent",
                 "catégorie choisie par le citoyen, non vérifiée"):
        assert text in report, text
    observations = report.split("## Observations : pourquoi les détections échouent")[1]
    assert all(f"\n{i}. " in observations for i in (1, 2, 3))


def test_cli_from_layer_refuses_labels_option(tmp_path):
    with pytest.raises(SystemExit):
        load_script().parse_args(["--from-layer", "--labels", str(tmp_path / "x.csv")])
