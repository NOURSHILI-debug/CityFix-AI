
import json
from pathlib import Path

JSON_PATH = Path("data/raw/taco/TACO/data/annotations.json")

TARGETS = {
    "batch_10/000008.jpg": 3,
    "batch_10/000011.jpg": 12,
    "batch_11/000077.jpg": 2,
    "batch_14/000048.jpg": 1,
    "batch_15/000078.jpg": 6,
    "batch_11/000008.jpg": 1,
    "batch_13/000056.jpg": 5,
}

with JSON_PATH.open("r", encoding="utf-8") as file:
    data = json.load(file)

images_by_id = {
    image["id"]: image
    for image in data["images"]
}

images_by_path = {
    image["file_name"].replace("\\", "/"): image
    for image in data["images"]
}

annotations_by_image = {}

for annotation in data["annotations"]:
    annotations_by_image.setdefault(
        annotation["image_id"], []
    ).append(annotation)

for relative_path, target_line in TARGETS.items():

    print(f"\n========== {relative_path} ==========")

    image = images_by_path.get(relative_path)

    if image is None:
        print("Image introuvable dans annotations.json")
        continue

    width = image["width"]
    height = image["height"]

    print("Dimensions :", width, "x", height)

    annotations = annotations_by_image.get(image["id"], [])

    print("Nombre d'annotations COCO :", len(annotations))
    print("Ligne YOLO à examiner :", target_line)

    if target_line > len(annotations):
        print("Ligne YOLO hors du nombre d'annotations")
        continue

    annotation = annotations[target_line - 1]

    x, y, box_width, box_height = annotation["bbox"]

    print("\nAnnotation COCO correspondante :")
    print("Category ID :", annotation["category_id"])
    print("BBox COCO :", annotation["bbox"])

    print("\nBords en pixels :")
    print("Gauche :", x)
    print("Droite :", x + box_width)
    print("Haut :", y)
    print("Bas :", y + box_height)

    print("\nBords normalisés :")
    print("Gauche :", x / width)
    print("Droite :", (x + box_width) / width)
    print("Haut :", y / height)
    print("Bas :", (y + box_height) / height)
