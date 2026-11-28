
from pathlib import Path

DATASET = Path("data/processed/cityfix_dataset")
SPLITS = ["train", "val", "test"]

# Tolérance pour les petites erreurs numériques
TOLERANCE = 0.00001

for split in SPLITS:

    label_dir = DATASET / "labels" / split

    slight_errors = 0
    significant_errors = 0
    invalid_format = 0
    total_boxes = 0

    max_excess = 0.0
    examples = []

    for label_file in label_dir.glob("*.txt"):

        for line_number, line in enumerate(
            label_file.read_text(encoding="utf-8").splitlines(),
            start=1
        ):

            values = line.split()

            if len(values) != 5:
                invalid_format += 1
                continue

            try:
                class_id = int(values[0])
                x, y, w, h = map(float, values[1:])
            except ValueError:
                invalid_format += 1
                continue

            total_boxes += 1

            if not all(0 <= v <= 1 for v in [x, y, w, h]):
                significant_errors += 1
                continue

            excess = max(
                0,
                -(x - w / 2),
                (x + w / 2) - 1,
                -(y - h / 2),
                (y + h / 2) - 1
            )

            if excess > 0:

                if excess <= TOLERANCE:
                    slight_errors += 1
                else:
                    significant_errors += 1

                max_excess = max(max_excess, excess)

                if len(examples) < 10:
                    examples.append(
                        (label_file.name, line_number, excess)
                    )

    print(f"\n========== {split.upper()} ==========")
    print("Annotations analysées :", total_boxes)
    print("Petits dépassements :", slight_errors)
    print("Dépassements importants :", significant_errors)
    print("Lignes au format incorrect :", invalid_format)
    print("Dépassement maximal :", max_excess)

    print("\nExemples :")
    for filename, line_number, excess in examples:
        print(
            f"{filename}, ligne {line_number}, "
            f"dépassement = {excess}"
        )
