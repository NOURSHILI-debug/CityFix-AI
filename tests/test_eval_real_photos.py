"""
Tests de l'évaluation sur photos réelles : classify() simulé (le modèle YOLO n'est jamais chargé)
et 2-3 images générées dans un dossier temporaire (aucune vraie photo).
"""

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


# 3 images générées. nom : (taille, détections du faux classify, true_categorie, my_gravite)
PHOTOS = {
    "a_pothole.jpg": ((800, 640), [detection("ROAD_CRACK", 0.40, 1), detection("POTHOLE", 0.90, 3)], "POTHOLE", "3"),
    "b_waste.png": ((320, 240), [detection("POTHOLE", 0.55, 2)], "WASTE", "1"),       # petite, erreur
    "c_crack.jpg": ((640, 480), [], "ROAD_CRACK", "2"),                               # petite, rien détecté
}


def make_image(path, size):
    Image.new("RGB", size, "gray").save(path)


@pytest.fixture
def photo_dir(tmp_path):
    folder = tmp_path / "real_photos"
    folder.mkdir()
    for name, (size, _, _, _) in PHOTOS.items():
        make_image(folder / name, size)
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


# ---------- Dossier vide ou absent ----------

def test_empty_folder_prints_clear_message(tmp_path, caplog):
    folder = tmp_path / "real_photos"
    folder.mkdir()
    (folder / "labels.csv").write_text("filename,true_categorie,my_gravite\n", encoding="utf-8")  # pas une photo

    with caplog.at_level(logging.INFO):
        output = evaluation.run_evaluation(folder, out_dir=tmp_path / "out", classify_fn=must_not_run)

    assert output["status"] == "no_photos"
    assert f"Aucune photo dans {folder.as_posix()}/" in caplog.text
    assert not (tmp_path / "out").exists()


def test_missing_folder_is_created(tmp_path, caplog):
    folder = tmp_path / "absent"
    with caplog.at_level(logging.INFO):
        assert evaluation.run_evaluation(folder, classify_fn=must_not_run)["status"] == "no_photos"
    assert folder.is_dir()
    assert "Aucune photo dans" in caplog.text and "(dossier créé)" in caplog.text


def test_message_uses_repo_relative_folder():
    # Le message affiché pour le dossier par défaut est exactement « data/real_photos/ »
    assert evaluation._display_dir(ROOT_DIR / "data" / "real_photos") == "data/real_photos/"


# ---------- Modèle d'étiquettes ----------

def test_missing_labels_creates_template_and_stops(photo_dir, tmp_path):
    output = evaluation.run_evaluation(photo_dir, out_dir=tmp_path / "out", classify_fn=must_not_run)

    assert output["status"] == "template"
    template = pd.read_csv(photo_dir / "labels.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    assert template.columns.tolist() == ["filename", "true_categorie", "my_gravite"]
    assert template["filename"].tolist() == sorted(PHOTOS)          # notes.txt n'est pas une photo
    assert (template["true_categorie"] == "").all() and (template["my_gravite"] == "").all()
    assert not (tmp_path / "out").exists()


# ---------- Évaluation complète (3 images) ----------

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
    assert (a["categorie_ia"], a["confiance_ia"], a["gravite_predite"]) == ("POTHOLE", 0.9, 3)   # meilleure détection
    assert a["nb_detections"] == 2
    assert a["annotated_image"].endswith("a_pothole_prediction.jpg")
    assert table["correct"].tolist() == ["yes", "no", "no"]
    assert table.loc["c_crack.jpg", "nb_detections"] == 0
    assert pd.isna(table.loc["c_crack.jpg", "categorie_ia"])

    # Exactitude, sans détection, confusion
    metrics = output["metrics"]
    assert metrics["overall"] == {"n": 3, "ok": 1, "accuracy": pytest.approx(1 / 3)}
    assert {c: m["accuracy"] for c, m in metrics["per_class"].items()} == {
        "POTHOLE": 1.0, "ROAD_CRACK": 0.0, "WASTE": 0.0}
    assert metrics["no_detection"] == ["c_crack.jpg"]
    confusion = metrics["confusion"]
    assert confusion.loc["POTHOLE", "POTHOLE"] == 1
    assert confusion.loc["WASTE", "POTHOLE"] == 1
    assert confusion.loc["ROAD_CRACK", evaluation.NO_DETECTION] == 1
    assert int(confusion.to_numpy().sum()) == 3

    # Gravité : a 3/3, b 2/1 ; c sans détection est exclue
    gravity = metrics["gravity"]
    assert gravity["n"] == 2
    assert gravity["exact"] == pytest.approx(0.5)
    assert gravity["mae"] == pytest.approx(0.5)
    assert gravity["bias"] == pytest.approx(0.5)

    # Avec / sans les photos < 640 px (b : 320x240, c : 640x480)
    assert metrics["small_photos"] == ["b_waste.png", "c_crack.jpg"]
    assert metrics["by_size"]["all"]["accuracy"] == pytest.approx(1 / 3)
    assert metrics["by_size"]["large"]["accuracy"] == 1.0
    assert metrics["by_size"]["small"]["accuracy"] == 0.0
    assert len([r for r in caplog.records if "petit côté" in r.getMessage()]) == 2

    # Rapport Markdown pour R3
    report = output["report"].read_text(encoding="utf-8")
    for text in ("Exactitude globale : 33 %", "Matrice de confusion", "## Principales erreurs",
                 "`b_waste.png` : WASTE prédit **POTHOLE**", "Aucune détection sur 1 photo(s)",
                 "## Observations", "Classe la plus faible : ROAD_CRACK"):
        assert text in report


def test_unreadable_and_unlabelled_photos(tmp_path, caplog):
    # 2 images générées (une étiquetée, une absente de labels.csv) et un faux .jpg illisible
    folder = tmp_path / "photos"
    folder.mkdir()
    make_image(folder / "ok.jpg", (800, 800))
    make_image(folder / "extra.jpg", (900, 700))
    (folder / "broken.jpg").write_bytes(b"pas une image")
    (folder / "labels.csv").write_text("filename,true_categorie,my_gravite\nok.jpg,WASTE,1\nbroken.jpg,WASTE,1\n",
                                       encoding="utf-8")

    with caplog.at_level(logging.INFO):
        output = evaluation.run_evaluation(folder, out_dir=tmp_path / "out",
                                           classify_fn=lambda photo: [detection("WASTE", 0.8, 1)])

    results = output["results"].set_index("filename")
    assert results.index.tolist() == ["extra.jpg", "ok.jpg"]
    assert [e["filename"] for e in output["errors"]] == ["broken.jpg"]
    assert pd.isna(results.loc["extra.jpg", "correct"])           # non étiquetée : hors exactitude
    assert output["metrics"]["overall"] == {"n": 1, "ok": 1, "accuracy": 1.0}
    assert "absente(s) de labels.csv" in caplog.text and "extra.jpg" in caplog.text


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


def test_cli_empty_folder_template_then_missing_weights(photo_dir, tmp_path, monkeypatch):
    script = load_script()
    out = tmp_path / "out"

    empty = tmp_path / "empty"
    empty.mkdir()
    assert script.main(["--photos", str(empty), "--out-dir", str(out)]) == 1      # dossier vide

    arguments = ["--photos", str(photo_dir), "--out-dir", str(out)]
    assert script.main(arguments) == 0                     # 1er lancement : modèle d'étiquettes
    assert (photo_dir / "labels.csv").exists()

    monkeypatch.setattr(classification, "MODEL_PATH", tmp_path / "absent.pt")
    assert script.main(arguments) == 1                     # poids absents : le modèle n'est pas chargé
    assert not out.exists()
