"""Tests de l'évaluation sur photos réelles, avec un classify() simulé (le modèle YOLO n'est pas chargé)."""

import importlib.util
import logging
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from src.ai import classification, evaluation
from src.config import ROOT_DIR


def detection(categorie, confiance, gravite):
    """Détection au format de classify() de R3 (avec ses alias)."""
    return {"class_id": 0, "categorie_ia": categorie, "confiance_ia": confiance, "gravite": gravite,
            "categorie": categorie, "confiance": confiance, "bbox": {"x1": 0, "y1": 0, "x2": 10, "y2": 10}}


# nom : (taille, détections renvoyées par le faux classify, true_categorie, my_gravite)
PHOTOS = {
    "a_pothole.jpg": ((800, 640), [detection("ROAD_CRACK", 0.40, 1), detection("POTHOLE", 0.90, 3)], "POTHOLE", "3"),
    "b_crack.jpg": ((1024, 768), [detection("ROAD_CRACK", 0.75, 2)], "ROAD_CRACK", "1"),
    "c_waste.png": ((320, 240), [detection("POTHOLE", 0.55, 2)], "WASTE", "2"),      # petite, erreur
    "d_crack.jpg": ((640, 480), [], "ROAD_CRACK", "2"),                                # petite, rien détecté
    "e_unknown.jpg": ((700, 700), [detection("WASTE", 0.60, 1)], "", ""),              # non étiquetée
}


@pytest.fixture
def photo_dir(tmp_path):
    folder = tmp_path / "real_photos"
    folder.mkdir()
    for name, (size, _, _, _) in PHOTOS.items():
        Image.new("RGB", size, "gray").save(folder / name)
    (folder / "notes.txt").write_text("pas une photo", encoding="utf-8")
    return folder


@pytest.fixture(autouse=True)
def predictions_dir(tmp_path, monkeypatch):
    """Images annotées dans tmp_path, jamais dans results/R3/predictions/."""
    folder = tmp_path / "predictions"
    monkeypatch.setattr(classification, "PREDICTIONS_DIR", folder)
    return folder


def write_labels(folder):
    lines = ["filename,true_categorie,my_gravite"]
    lines += [f"{name},{true},{gravite}" for name, (_, _, true, gravite) in PHOTOS.items()]
    path = folder / "labels.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


class FakeClassify:
    """Remplace classify() : renvoie les détections prévues et écrit une fausse image annotée, comme R3."""

    def __init__(self):
        self.calls = []

    def __call__(self, photo):
        photo = Path(photo)
        self.calls.append(photo.name)
        output = classification.annotated_image_path(photo)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"fake")
        print(f"\nImage annotée sauvegardée : {output}")
        return PHOTOS[photo.name][1]


def must_not_run(photo):
    raise AssertionError("classify() ne doit pas être appelé")


# ---------- Modèle d'étiquettes ----------

def test_missing_labels_creates_template_and_stops(photo_dir, tmp_path):
    output = evaluation.run_evaluation(photo_dir, out_dir=tmp_path / "out", classify_fn=must_not_run)

    assert output["status"] == "template"
    template = pd.read_csv(photo_dir / "labels.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    assert template.columns.tolist() == ["filename", "true_categorie", "my_gravite"]
    assert template["filename"].tolist() == sorted(PHOTOS)          # notes.txt n'est pas une photo
    assert (template["true_categorie"] == "").all() and (template["my_gravite"] == "").all()
    assert not (tmp_path / "out").exists()


def test_missing_photo_folder_is_created(tmp_path):
    folder = tmp_path / "absent"
    assert evaluation.run_evaluation(folder, classify_fn=must_not_run)["status"] == "no_photos"
    assert folder.is_dir()


# ---------- Évaluation complète ----------

def test_full_evaluation(photo_dir, tmp_path, caplog):
    write_labels(photo_dir)
    fake = FakeClassify()
    with caplog.at_level(logging.INFO):
        output = evaluation.run_evaluation(photo_dir, out_dir=tmp_path / "out", classify_fn=fake)

    assert output["status"] == "done"
    assert fake.calls == sorted(PHOTOS)

    # CSV photo par photo
    table = pd.read_csv(output["csv"], encoding="utf-8-sig")
    assert table.columns.tolist() == evaluation.RESULT_COLUMNS
    table = table.set_index("filename")
    a = table.loc["a_pothole.jpg"]
    assert (a["width"], a["height"]) == (800, 640)
    assert (a["categorie_ia"], a["confiance_ia"], a["gravite_ia"]) == ("POTHOLE", 0.9, 3)   # meilleure détection
    assert a["nb_detections"] == 2
    assert a["annotated_image"].endswith("a_pothole_prediction.jpg")
    assert table["correct"].fillna("").tolist() == ["yes", "yes", "no", "no", ""]
    assert table.loc["d_crack.jpg", "nb_detections"] == 0
    assert pd.isna(table.loc["d_crack.jpg", "categorie_ia"])

    # Indicateurs
    metrics = output["metrics"]
    assert metrics["overall"] == {"n": 4, "ok": 2, "accuracy": 0.5}
    assert {c: m["accuracy"] for c, m in metrics["per_class"].items()} == {
        "POTHOLE": 1.0, "ROAD_CRACK": 0.5, "WASTE": 0.0}
    assert metrics["no_detection"] == ["d_crack.jpg"]
    confusion = metrics["confusion"]
    assert confusion.loc["WASTE", "POTHOLE"] == 1
    assert confusion.loc["ROAD_CRACK", evaluation.NO_DETECTION] == 1
    assert int(confusion.to_numpy().sum()) == 4

    # Gravité : a 3/3, b 2/1, c 2/2 ; d sans détection et e sans my_gravite sont exclus
    gravity = metrics["gravity"]
    assert gravity["n"] == 3
    assert gravity["exact"] == pytest.approx(2 / 3)
    assert gravity["mae"] == pytest.approx(1 / 3)
    assert gravity["bias"] == pytest.approx(1 / 3)

    # Avec / sans les photos < 640 px (c : 320x240, d : 640x480)
    assert metrics["small_photos"] == ["c_waste.png", "d_crack.jpg"]
    assert metrics["by_size"]["all"]["accuracy"] == 0.5
    assert metrics["by_size"]["large"]["accuracy"] == 1.0
    assert metrics["by_size"]["small"]["accuracy"] == 0.0
    warnings = [r.getMessage() for r in caplog.records if "petit côté" in r.getMessage()]
    assert len(warnings) == 2

    # Rapport Markdown pour R3
    report = output["report"].read_text(encoding="utf-8")
    for text in ("Exactitude globale : 50 %", "Matrice de confusion", "## Principales erreurs",
                 "`c_waste.png` : WASTE prédit **POTHOLE**", "## Observations", "Classe la plus faible : WASTE"):
        assert text in report


def test_unreadable_photo_is_skipped(tmp_path):
    folder = tmp_path / "photos"
    folder.mkdir()
    Image.new("RGB", (800, 800)).save(folder / "ok.jpg")
    (folder / "broken.jpg").write_bytes(b"pas une image")
    (folder / "labels.csv").write_text("filename,true_categorie,my_gravite\nok.jpg,WASTE,1\nbroken.jpg,WASTE,1\n",
                                       encoding="utf-8")

    output = evaluation.run_evaluation(folder, out_dir=tmp_path / "out",
                                       classify_fn=lambda photo: [detection("WASTE", 0.8, 1)])

    assert output["results"]["filename"].tolist() == ["ok.jpg"]
    assert [e["filename"] for e in output["errors"]] == ["broken.jpg"]
    assert output["metrics"]["overall"]["accuracy"] == 1.0


# ---------- Lecture des étiquettes ----------

def test_read_labels_from_french_excel(tmp_path, caplog):
    # Excel en français : séparateur « ; », encodage Windows-1252, virgule décimale
    content = ("filename;true_categorie;my_gravite\n"
               "A.JPG; pothole ;2,0\n"
               "photo_été.jpg;road crack;1\n"
               "b.jpg;Graffiti;2\n"
               "c.jpg;WASTE;5\n"
               "d.jpg;;\n")
    path = tmp_path / "labels.csv"
    path.write_bytes(content.encode("cp1252"))

    labels = evaluation.read_labels(path)

    assert labels["a.jpg"] == {"filename": "A.JPG", "true_categorie": "POTHOLE", "my_gravite": 2}
    assert labels["photo_été.jpg"]["true_categorie"] == "ROAD_CRACK"
    assert labels["b.jpg"]["true_categorie"] is None                 # hors du domaine de la couche
    assert labels["c.jpg"] == {"filename": "c.jpg", "true_categorie": "WASTE", "my_gravite": None}
    assert labels["d.jpg"]["true_categorie"] is None and labels["d.jpg"]["my_gravite"] is None
    assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 2


def test_read_labels_missing_column(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_text("filename,categorie\na.jpg,WASTE\n", encoding="utf-8")
    with pytest.raises(ValueError, match="true_categorie"):
        evaluation.read_labels(path)


# ---------- Script ----------

def load_script():
    spec = importlib.util.spec_from_file_location("eval_real_photos", ROOT_DIR / "scripts" / "eval_real_photos.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_template_then_missing_weights(photo_dir, tmp_path, monkeypatch):
    script = load_script()
    out = tmp_path / "out"
    arguments = ["--photos", str(photo_dir), "--out-dir", str(out)]

    assert script.main(arguments) == 0                     # 1er lancement : modèle d'étiquettes
    assert (photo_dir / "labels.csv").exists()

    monkeypatch.setattr(classification, "MODEL_PATH", tmp_path / "absent.pt")
    assert script.main(arguments) == 1                     # poids absents : rien n'est écrit
    assert not out.exists()
