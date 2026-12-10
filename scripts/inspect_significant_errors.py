
from pathlib import Path

DATASET = Path("data/processed/cityfix_dataset")
SPLITS = ["train", "val", "test"]

TOLERANCE = 0.00001

for split in SPLITS:

    label_dir = DATASET / "labels" / split

    print(f"\n========== {split.upper()} ==========")

    significant_count = 0

    for label_file in sorted(label_dir.glob("*.txt")):

        lines = label_file.read_text(
            encoding="utf-8"
        ).splitlines()

        for line_number, line in enumerate(lines, start=1):

            values = line.split()

            if len(values) != 5:
                continue

            class_id = int(values[0])
            x, y, w, h = map(float, values[1:])

            left = x - w / 2
            right = x + w / 2
            top = y - h / 2
            bottom = y + h / 2

            excess = max(
                0,
                -left,
                right - 1,
                -top,
                bottom - 1
            )

            if excess > TOLERANCE:

                significant_count += 1

                print(f"\nFichier : {label_file.name}")
                print("Ligne :", line_number)
                print("Classe :", class_id)

                print("x, y, width, height :", x, y, w, h)

                print("Bord gauche :", left)
                print("Bord droit :", right)
                print("Bord haut :", top)
                print("Bord bas :", bottom)

                print("Dépassement :", excess)

    print(
        f"\nNombre d'annotations significatives : "
        f"{significant_count}"
    )
