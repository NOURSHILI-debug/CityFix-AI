
from pathlib import Path
import math

# =====================================================
# CONFIGURATION
# =====================================================

DATASET = Path("data/processed/cityfix_dataset")

SPLITS = ["train", "val", "test"]

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

CLASS_NAMES = {
    0: "ROAD_CRACK",
    1: "POTHOLE",
    2: "WASTE"
}


# =====================================================
# VALIDATION
# =====================================================

def validate_split(split):

    image_dir = DATASET / "images" / split
    label_dir = DATASET / "labels" / split

    errors = []
    class_counts = {class_id: 0 for class_id in CLASS_NAMES}

    images = [
        p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    labels = list(label_dir.glob("*.txt"))

    image_stems = {p.stem for p in images}
    label_stems = {p.stem for p in labels}

    missing_labels = image_stems - label_stems
    orphan_labels = label_stems - image_stems

    if missing_labels:
        errors.append(
            f"{len(missing_labels)} image(s) sans label"
        )

    if orphan_labels:
        errors.append(
            f"{len(orphan_labels)} label(s) sans image"
        )

    total_annotations = 0
    empty_labels = 0

    for label_file in labels:

        lines = label_file.read_text(
            encoding="utf-8"
        ).splitlines()

        if not lines:
            empty_labels += 1
            continue

        for line_number, line in enumerate(lines, start=1):

            values = line.split()

            if len(values) != 5:
                errors.append(
                    f"{label_file.name}, ligne {line_number}: "
                    "5 valeurs attendues"
                )
                continue

            try:
                class_id = int(values[0])
                x, y, width, height = map(float, values[1:])
            except ValueError:
                errors.append(
                    f"{label_file.name}, ligne {line_number}: "
                    "valeurs non numériques"
                )
                continue

            if class_id not in CLASS_NAMES:
                errors.append(
                    f"{label_file.name}: classe invalide {class_id}"
                )
                continue

            coordinates = [x, y, width, height]

            if not all(math.isfinite(v) for v in coordinates):
                errors.append(
                    f"{label_file.name}: coordonnée non finie"
                )
                continue

            if not all(0 <= v <= 1 for v in coordinates):
                errors.append(
                    f"{label_file.name}: coordonnées hors [0, 1]"
                )
                continue

            if width <= 0 or height <= 0:
                errors.append(
                    f"{label_file.name}: largeur ou hauteur nulle"
                )
                continue

            if (
                x - width / 2 < 0
                or x + width / 2 > 1
                or y - height / 2 < 0
                or y + height / 2 > 1
            ):
                errors.append(
                    f"{label_file.name}: boîte dépassant l'image"
                )
                continue

            class_counts[class_id] += 1
            total_annotations += 1

    return {
        "images": len(images),
        "labels": len(labels),
        "annotations": total_annotations,
        "empty_labels": empty_labels,
        "class_counts": class_counts,
        "errors": errors
    }


# =====================================================
# EXECUTION
# =====================================================

print("========== CITYFIX-AI DATASET VALIDATION ==========")

global_errors = 0
global_images = 0
global_annotations = 0
global_classes = {class_id: 0 for class_id in CLASS_NAMES}

for split in SPLITS:

    print(f"\n========== {split.upper()} ==========")

    result = validate_split(split)

    print("Images :", result["images"])
    print("Labels :", result["labels"])
    print("Annotations :", result["annotations"])
    print("Labels vides :", result["empty_labels"])

    print("\nRépartition des classes :")

    for class_id, class_name in CLASS_NAMES.items():

        count = result["class_counts"][class_id]
        global_classes[class_id] += count

        print(f"{class_id} - {class_name} : {count}")

    print("\nErreurs :", len(result["errors"]))

    for error in result["errors"][:20]:
        print(" -", error)

    if len(result["errors"]) > 20:
        print(" ... autres erreurs non affichées")

    global_errors += len(result["errors"])
    global_images += result["images"]
    global_annotations += result["annotations"]


# =====================================================
# VERIFICATION DATA.YAML
# =====================================================

yaml_file = DATASET / "data.yaml"

if not yaml_file.exists():
    print("\nERREUR : data.yaml introuvable")
    global_errors += 1
else:
    print("\ndata.yaml : présent")


# =====================================================
# BILAN FINAL
# =====================================================

print("\n========== BILAN GLOBAL ==========")

print("Images :", global_images)
print("Annotations :", global_annotations)

for class_id, class_name in CLASS_NAMES.items():
    print(f"{class_name} : {global_classes[class_id]}")

print("Nombre total d'erreurs :", global_errors)

if global_errors == 0:
    print("\nVALIDATION REUSSIE !")
else:
    print("\nVALIDATION ECHOUEE : vérifier les erreurs ci-dessus.")
