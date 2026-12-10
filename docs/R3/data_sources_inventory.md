
# Inventaire des sources de données — R3

## 1. Objectif

Cette étape consiste à préparer les données nécessaires au module IA de CityFix-AI.

Le dataset final regroupe deux sources :
- RDD2022 : détection des fissures et des nids-de-poule.
- TACO : détection des déchets présents dans les images.

Les données sont organisées en trois classes :
- `ROAD_CRACK`
- `POTHOLE`
- `WASTE`

Les données brutes sont conservées dans `data/raw/`. Les données préparées sont stockées dans `data/processed/`.

## 2. Source 1 — RDD2022

**Emplacement :** `data/raw/rdd2022/RDD_SPLIT/`

RDD2022 est utilisé pour détecter les défauts de la chaussée.

### Organisation initiale

| Split | Images | Fichiers d'annotations |
|---|---:|---:|
| Train | 26 869 | 26 869 |
| Validation | 5 758 | 5 758 |
| Test | 5 758 | 5 758 |
| **Total** | **38 385** | **38 385** |

### Classes retenues

| ID original | Catégorie | Classe finale |
|---:|---|---|
| 0 | D00 — Fissure longitudinale | ROAD_CRACK |
| 1 | D10 — Fissure transversale | ROAD_CRACK |
| 2 | D20 — Fissure en peau de crocodile | ROAD_CRACK |
| 3 | D40 — Nid-de-poule | POTHOLE |
| 4 | Other | Exclue |

Les annotations sont converties vers le format YOLO avec les identifiants des classes finales.

### Résultat après préparation

| Split | Images conservées | Annotations |
|---|---:|---:|
| Train | 17 902 | 41 668 |
| Validation | 3 743 | 8 776 |
| Test | 3 785 | 8 724 |
| **Total** | **25 430** | **59 168** |

Les images ne contenant que la catégorie exclue `Other` ne sont pas intégrées au dataset préparé.

**Dossier préparé :** `data/processed/rdd_yolo/`

## 3. Source 2 — TACO

**Emplacement :** `data/raw/taco/TACO/`

TACO est utilisé pour détecter les objets liés aux déchets dans les images.

### Données initiales

- 1 500 images.
- 4 784 annotations.
- 60 catégories.
- Fichier d'annotations : `data/annotations.json`.

Toutes les catégories TACO sont regroupées dans la classe finale `WASTE`.

Attention : cette classe représente les déchets visibles dans les images. Elle ne signifie pas nécessairement qu'une zone constitue un dépôt sauvage.

### Découpage des données

Les images sont réparties selon les proportions suivantes :
- 70 % pour l'entraînement.
- 15 % pour la validation.
- 15 % pour le test.

Le découpage est effectué avec une graine aléatoire fixe de 42 afin de garantir sa reproductibilité.

| Split | Images | Annotations |
|---|---:|---:|
| Train | 1 050 | 3 215 |
| Validation | 225 | 823 |
| Test | 225 | 746 |
| **Total** | **1 500** | **4 784** |

Les annotations COCO sont converties au format YOLO.

**Dossiers préparés :**
- `data/processed/taco_split/`
- `data/processed/taco_yolo/`

## 4. Dataset final fusionné

Les données préparées de RDD2022 et TACO sont regroupées dans :

`data/processed/cityfix_dataset/`

### Structure

```text
cityfix_dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
└── data.yaml
```

### Répartition finale

| Split | Images RDD2022 | Images TACO | Total |
|---|---:|---:|---:|
| Train | 17 902 | 1 050 | 18 952 |
| Validation | 3 743 | 225 | 3 968 |
| Test | 3 785 | 225 | 4 010 |
| **Total** | **25 430** | **1 500** | **26 930** |

Chaque image possède un fichier d'annotation correspondant.

### Classes finales

| ID YOLO | Nom |
|---:|---|
| 0 | ROAD_CRACK |
| 1 | POTHOLE |
| 2 | WASTE |

Le fichier `data.yaml` définit les chemins des images et les noms des classes pour l'entraînement du modèle.

## 5. Vérifications effectuées

Les contrôles suivants ont été réalisés :

- Vérification de la présence des images référencées dans les annotations TACO.
- Vérification du nombre d'images et d'annotations après conversion.
- Vérification de la correspondance entre les images et les fichiers d'annotations.
- Vérification de la structure du dataset final.
- Vérification préliminaire des coordonnées des bounding boxes.

Un contrôle géométrique complémentaire reste nécessaire : certaines bounding boxes dépassent légèrement les limites de l'image. Ces anomalies doivent être analysées avant de considérer le dataset comme entièrement validé.

## 6. Scripts associés

| Script | Rôle |
|---|---|
| `scripts/merge_datasets.py` | Fusion des données préparées RDD2022 et TACO |
| `scripts/validate_dataset.py` | Vérification des images et des annotations |
| `scripts/analyze_box_errors.py` | Analyse des dépassements des bounding boxes |

## 7. Conclusion

Le dataset CityFix-AI R3 est constitué de 26 930 images réparties entre trois classes.

Les sources ont été converties vers un format commun YOLO et regroupées dans une structure compatible avec les outils de détection d'objets.

La validation géométrique des annotations reste une étape à finaliser avant l'entraînement.
