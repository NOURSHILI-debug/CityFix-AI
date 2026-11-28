
from pathlib import Path
import shutil


# =====================================================
# 1. CONFIGURATION DES CHEMINS
# =====================================================

RDD_ROOT = Path("data/processed/rdd_yolo")
TACO_ROOT = Path("data/processed/taco_yolo")
TACO_IMAGES_ROOT = Path("data/raw/taco/TACO/data")
TACO_SPLIT_ROOT = Path("data/processed/taco_split")

OUTPUT_ROOT = Path("data/processed/cityfix_dataset")

SPLITS = ["train", "val", "test"]


# =====================================================
# 2. VERIFIER LA DESTINATION
# =====================================================

if OUTPUT_ROOT.exists() and any(OUTPUT_ROOT.iterdir()):
    raise SystemExit(
        f"ERREUR : le dossier {OUTPUT_ROOT} existe "
        "déjà et n'est pas vide. Aucune donnée n'a été écrasée."
    )


# =====================================================
# 3. FUSIONNER RDD2022 ET TACO
# =====================================================

totals = {}

for split in SPLITS:

    print(f"\n========== {split.upper()} ==========")

    image_output = OUTPUT_ROOT / "images" / split
    label_output = OUTPUT_ROOT / "labels" / split

    image_output.mkdir(parents=True, exist_ok=True)
    label_output.mkdir(parents=True, exist_ok=True)

    count_rdd = 0
    count_taco = 0

    # -------------------------------------------------
    # A. Copier les images et labels RDD2022
    # -------------------------------------------------

    rdd_manifest = RDD_ROOT / f"{split}.txt"
    rdd_label_dir = RDD_ROOT / "labels" / split

    rdd_images = [
        Path(line.strip())
        for line in rdd_manifest.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    for image in rdd_images:

        label = rdd_label_dir / f"{image.stem}.txt"

        if not image.exists():
            raise FileNotFoundError(
                f"Image RDD introuvable : {image}"
            )

        if not label.exists():
            raise FileNotFoundError(
                f"Label RDD introuvable : {label}"
            )

        new_name = f"rdd_{image.stem}"

        shutil.copy2(
            image,
            image_output / f"{new_name}{image.suffix}"
        )

        shutil.copy2(
            label,
            label_output / f"{new_name}.txt"
        )

        count_rdd += 1

    # -------------------------------------------------
    # B. Copier les images et labels TACO
    # -------------------------------------------------

    taco_manifest = TACO_SPLIT_ROOT / f"{split}.txt"
    taco_label_dir = TACO_ROOT / "labels" / split

    taco_images = [
        line.strip()
        for line in taco_manifest.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    for relative_path in taco_images:

        relative_path = Path(relative_path)

        image = TACO_IMAGES_ROOT / relative_path

        label = (
            taco_label_dir
            / relative_path.parent
            / f"{relative_path.stem}.txt"
        )

        if not image.exists():
            raise FileNotFoundError(
                f"Image TACO introuvable : {image}"
            )

        if not label.exists():
            raise FileNotFoundError(
                f"Label TACO introuvable : {label}"
            )

        new_name = (
            f"taco_{relative_path.parent.name}_"
            f"{relative_path.stem}"
        )

        shutil.copy2(
            image,
            image_output / f"{new_name}{image.suffix}"
        )

        shutil.copy2(
            label,
            label_output / f"{new_name}.txt"
        )

        count_taco += 1

    # -------------------------------------------------
    # C. Vérifier les fichiers copiés
    # -------------------------------------------------

    image_count = sum(
        1 for p in image_output.iterdir() if p.is_file()
    )

    label_count = sum(
        1 for p in label_output.glob("*.txt")
    )

    expected_count = count_rdd + count_taco

    if image_count != expected_count:
        raise RuntimeError(
            f"Nombre d'images incorrect dans {split}"
        )

    if label_count != expected_count:
        raise RuntimeError(
            f"Nombre de labels incorrect dans {split}"
        )

    totals[split] = image_count

    print(f"Images RDD : {count_rdd}")
    print(f"Images TACO : {count_taco}")
    print(f"Total images : {image_count}")
    print(f"Total labels : {label_count}")


# =====================================================
# 4. CREER LA CONFIGURATION YOLO
# =====================================================

yaml_content = """path: .
train: images/train
val: images/val
test: images/test

names:
  0: ROAD_CRACK
  1: POTHOLE
  2: WASTE
"""

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

(OUTPUT_ROOT / "data.yaml").write_text(
    yaml_content,
    encoding="utf-8"
)


# =====================================================
# 5. AFFICHER LE BILAN FINAL
# =====================================================

print("\n========== DATASET FINAL ==========")

for split in SPLITS:
    print(f"{split.upper()} : {totals[split]} images")

print(f"TOTAL : {sum(totals.values())} images")

print("\nClasses :")
print("0 : ROAD_CRACK")
print("1 : POTHOLE")
print("2 : WASTE")

print("\nFichier de configuration :", OUTPUT_ROOT / "data.yaml")
print("\nFusion terminée avec succès !")
