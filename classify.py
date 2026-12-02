from pathlib import Path
from ultralytics import YOLO
import cv2

# Chemins du projet
PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "results" / "R3" / "weights" / "best_v2.pt"
OUTPUT_DIR = PROJECT_DIR / "results" / "R3" / "predictions"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Charger le modèle V2
model = YOLO(str(MODEL_PATH))


def estimate_severity(x1, y1, x2, y2, image_width, image_height):
    """
    Estime la gravité selon la surface de la bounding box.

    Retourne l'échelle ArcGIS R1 : 1 faible, 2 moyenne, 3 élevée.
    Cette estimation reste une heuristique, pas une mesure réelle.
    """

    box_width = max(0, x2 - x1)
    box_height = max(0, y2 - y1)

    box_area = box_width * box_height
    image_area = image_width * image_height

    if image_area == 0:
        return None

    area_ratio = box_area / image_area

    if area_ratio < 0.01:
        return 1
    if area_ratio <= 0.05:
        return 2
    return 3


def classify(photo, confidence_threshold=0.25):
    """
    Détecte les objets dans une photo et retourne :
    catégorie, gravité estimée, confiance et bounding box.
    Sauvegarde également une image annotée.
    """

    photo = Path(photo)

    if not photo.exists():
        raise FileNotFoundError(f"Image introuvable : {photo}")

    results = model.predict(
        source=str(photo),
        conf=confidence_threshold,
        imgsz=640,
        verbose=False
    )

    detections = []

    for result in results:

        image_height, image_width = result.orig_shape

        for box in result.boxes:

            class_id = int(box.cls[0])
            class_name = model.names[class_id]
            confidence = float(box.conf[0])

            x1, y1, x2, y2 = box.xyxy[0].tolist()

            severity = estimate_severity(
                x1, y1, x2, y2,
                image_width,
                image_height
            )

            detections.append({
                "class_id": class_id,
                "categorie_ia": class_name,
                "confiance_ia": round(confidence, 4),
                "gravite": severity,
                # Aliases rétrocompatibles
                "categorie": class_name,
                "confiance": round(confidence, 4),
                "bbox": {
                    "x1": round(x1, 2),
                    "y1": round(y1, 2),
                    "x2": round(x2, 2),
                    "y2": round(y2, 2)
                }
            })

        # Sauvegarder l'image annotée
        annotated_image = result.plot()

        output_path = OUTPUT_DIR / f"{photo.stem}_prediction.jpg"

        cv2.imwrite(str(output_path), annotated_image)

        print(f"\nImage annotée sauvegardée : {output_path}")

    return detections


if __name__ == "__main__":

    image_path = input("Chemin de la photo : ").strip().strip('"')

    try:
        predictions = classify(
            image_path,
            confidence_threshold=0.25
        )

        if not predictions:
            print("\nAucun objet détecté.")

        else:
            print(f"\nNombre de détections : {len(predictions)}")

            for i, detection in enumerate(predictions, start=1):
                print(f"\nDétection {i}")
                print("Catégorie IA :", detection["categorie_ia"])
                print("Gravité :", detection["gravite"])
                print("Confiance IA :", detection["confiance_ia"])
                print("Bounding box :", detection["bbox"])

    except Exception as error:
        print("Erreur :", error)
