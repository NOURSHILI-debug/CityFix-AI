
from pathlib import Path
import shutil
import math

# Dataset fusionné
DATASET = Path("data/processed/cityfix_dataset")
LABELS_ROOT = DATASET / "labels"

SPLITS = ["train", "val", "test"]

# Sauvegarde créée avant toute modification
BACKUP_ROOT = DATASET / "labels_backup_before_box_fix"

# Petite marge intérieure pour éviter les erreurs d'arrondi
EPSILON = 0.0000001

total_boxes = 0
corrected_boxes = 0
skipped_boxes = 0


# =====================================================
# 1. SAUVEGARDER LES LABELS ORIGINAUX
# =====================================================

if BACKUP_ROOT.exists():
    raise SystemExit(
        f"ERREUR : la sauvegarde existe déjà : {BACKUP_ROOT}\n"
        "Aucune modification effectuée."
    )

print("Création de la sauvegarde...")

shutil.copytree(LABELS_ROOT, BACKUP_ROOT)

print("Sauvegarde créée :", BACKUP_ROOT)


# =====================================================
# 2. CORRIGER LES BOÎTES YOLO
# =====================================================

for split in SPLITS:

    label_dir = LABELS_ROOT / split

    print(f"\n========== {split.upper()} ==========")

    split_corrected = 0
    split_skipped = 0

    for label_file in label_dir.glob("*.txt"):

        lines = label_file.read_text(
            encoding="utf-8"
        ).splitlines()

        new_lines = []

        for line_number, line in enumerate(lines, start=1):

            values = line.split()

            if len(values) != 5:
                new_lines.append(line)
                split_skipped += 1
                continue

            try:
                class_id = int(values[0])
                x, y, width, height = map(float, values[1:])
            except ValueError:
                new_lines.append(line)
                split_skipped += 1
                continue

            coordinates = [x, y, width, height]

            if not all(math.isfinite(v) for v in coordinates):
                new_lines.append(line)
                split_skipped += 1
                continue

            if width <= 0 or height <= 0:
                new_lines.append(line)
                split_skipped += 1
                continue

            total_boxes += 1

            # YOLO centre/largeur/hauteur -> bords
            x_min = x - width / 2
            x_max = x + width / 2
            y_min = y - height / 2
            y_max = y + height / 2

            # Couper la boîte aux limites de l'image
            x_min = max(EPSILON, min(1 - EPSILON, x_min))
            x_max = max(EPSILON, min(1 - EPSILON, x_max))
            y_min = max(EPSILON, min(1 - EPSILON, y_min))
            y_max = max(EPSILON, min(1 - EPSILON, y_max))

            # Vérifier que la boîte reste valide
            if x_max <= x_min or y_max <= y_min:
                new_lines.append(line)
                split_skipped += 1
                continue

            # Recalculer le format YOLO
            new_x = (x_min + x_max) / 2
            new_y = (y_min + y_max) / 2
            new_width = x_max - x_min
            new_height = y_max - y_min

            new_line = (
                f"{class_id} "
                f"{new_x:.8f} "
                f"{new_y:.8f} "
                f"{new_width:.8f} "
                f"{new_height:.8f}"
            )

            if new_line != line:
                split_corrected += 1

            new_lines.append(new_line)

        label_file.write_text(
            "\n".join(new_lines) + ("\n" if new_lines else ""),
            encoding="utf-8"
        )

    corrected_boxes += split_corrected
    skipped_boxes += split_skipped

    print("Boîtes corrigées :", split_corrected)
    print("Lignes ignorées :", split_skipped)


# =====================================================
# 3. BILAN
# =====================================================

print("\n========== BILAN DE CORRECTION ==========")
print("Boîtes analysées :", total_boxes)
print("Boîtes corrigées :", corrected_boxes)
print("Lignes ignorées :", skipped_boxes)
print("Sauvegarde :", BACKUP_ROOT)
print("\nCorrection terminée.")
