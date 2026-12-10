
from pathlib import Path
from PIL import Image

DATASET = Path("data/processed/cityfix_dataset")
RDD_SOURCE = Path("data/raw/rdd2022/RDD_SPLIT")

SPLIT = "train"
LABEL_NAME = "rdd_China_Drone_000024.txt"

label_path = DATASET / "labels" / SPLIT / LABEL_NAME

if not label_path.exists():
    raise FileNotFoundError(label_path)

# Retrouver l'image correspondante
image_stem = label_path.stem.removeprefix("rdd_")

image_matches = []

for folder in ["train", "val", "test"]:
    image_dir = RDD_SOURCE / folder / "images"

    for image in image_dir.glob(f"{image_stem}.*"):
        image_matches.append(image)

print("LABEL :", label_path)
print("\nCONTENU DU LABEL :")

lines = label_path.read_text(encoding="utf-8").splitlines()

for number, line in enumerate(lines, start=1):
    values = line.split()

    if len(values) != 5:
        print(f"Ligne {number}: format incorrect")
        continue

    class_id = int(values[0])
    x, y, w, h = map(float, values[1:])

    print(f"\nAnnotation {number}")
    print("Classe :", class_id)
    print("x_center :", x)
    print("y_center :", y)
    print("width :", w)
    print("height :", h)
    print("Bord gauche :", x - w / 2)
    print("Bord droit :", x + w / 2)
    print("Bord haut :", y - h / 2)
    print("Bord bas :", y + h / 2)

print("\nIMAGES ORIGINALES TROUVEES :", len(image_matches))

for image_path in image_matches:
    with Image.open(image_path) as image:
        print("Image :", image_path)
        print("Dimensions :", image.size)
