
# R3 - Préparation du jeu de données CityFix-AI

## 1. Objectif

L'objectif de cette étape est de construire un jeu de données
d'images pour le module d'intelligence artificielle de CityFix-AI.

Le dataset final doit permettre de détecter trois catégories :

- ROAD_CRACK : fissures de la chaussée.
- POTHOLE : nids-de-poule.
- WASTE : déchets présents dans les images.

Les annotations sont préparées au format YOLO pour la détection
d'objets.

## 2. Sources des données

Deux datasets publics ont été utilisés.

### 2.1 RDD2022

RDD2022 (Road Damage Dataset 2022) est utilisé pour les
dégradations de la chaussée.

Données originales :

| Split | Images |
|---|---:|
| Train | 26 869 |
| Validation | 5 758 |
| Test | 5 758 |
| Total | 38 385 |

Les annotations originales utilisent le format YOLO :

class_id x_center y_center width height

Les classes ont été regroupées comme suit :

| Classe originale | Classe finale |
|---|---|
| ID 0 | ROAD_CRACK |
| ID 1 | ROAD_CRACK |
| ID 2 | ROAD_CRACK |
| ID 3 | POTHOLE |
| ID 4 | Exclue |

Les images sans annotation appartenant aux classes retenues
ont été exclues du dataset préparé.

Résultat après filtrage :

| Split | Images retenues |
|---|---:|
| Train | 17 902 |
| Validation | 3 743 |
| Test | 3 785 |
| Total | 25 430 |

### 2.2 TACO

TACO (Trash Annotations in Context) est utilisé pour la
détection des déchets.

Données originales :

- 1 500 images.
- 4 784 annotations.
- 60 catégories de déchets.

Les différentes catégories ont été regroupées dans une
seule classe : WASTE.

Les annotations originales sont au format COCO.
Les bounding boxes COCO ont été converties au format YOLO.

Un découpage déterministe avec une graine aléatoire de 42
a été utilisé :

| Split | Images |
|---|---:|
| Train | 1 050 |
| Validation | 225 |
| Test | 225 |
| Total | 1 500 |

Remarque : WASTE représente des objets déchets détectés
dans une image. Cette classe ne constitue pas à elle seule
une détection de dépôt sauvage ou d'une zone de décharge.

## 3. Classes finales

Le dataset final contient trois classes :

| ID | Nom | Source |
|---|---|---|
| 0 | ROAD_CRACK | RDD2022 |
| 1 | POTHOLE | RDD2022 |
| 2 | WASTE | TACO |

## 4. Fusion des datasets

Les données préparées provenant de RDD2022 et TACO ont
été fusionnées dans :

data/processed/cityfix_dataset/

Les images et les annotations ont été copiées dans des
dossiers séparés.

Pour éviter les collisions de noms, les fichiers ont reçu
des préfixes :

- rdd_ pour les images RDD2022.
- taco_ pour les images TACO.

Les datasets sources et les données brutes ont été conservés.

## 5. Répartition finale

| Split | RDD2022 | TACO | Total |
|---|---:|---:|---:|
| Train | 17 902 | 1 050 | 18 952 |
| Validation | 3 743 | 225 | 3 968 |
| Test | 3 785 | 225 | 4 010 |
| Total | 25 430 | 1 500 | 26 930 |

Chaque image possède un fichier d'annotation associé.

## 6. Format des annotations

Les annotations finales utilisent le format YOLO :

class_id x_center y_center width height

Les coordonnées sont normalisées entre 0 et 1.

Chaque ligne représente une bounding box.

Le fichier de configuration YOLO est :

data/processed/cityfix_dataset/data.yaml

Il définit les chemins des trois splits et les noms des classes.

## 7. Structure finale

cityfix_dataset/
    images/
        train/
        val/
        test/
    labels/
        train/
        val/
        test/
    data.yaml

## 8. Contrôles effectués

Les contrôles suivants ont été réalisés :

- Vérification de la présence des images sources.
- Vérification de la présence des annotations.
- Vérification des correspondances image-label.
- Vérification du format des annotations YOLO.
- Vérification des identifiants de classes.
- Vérification des coordonnées des bounding boxes.

Les correspondances entre images et labels sont correctes
pour les trois splits.

Cependant, le contrôle géométrique a détecté des bounding
boxes dépassant légèrement les limites de certaines images.
Une analyse complémentaire est nécessaire avant de déclarer
la validation finale réussie.

## 9. Conclusion

La construction du dataset CityFix-AI à trois classes et
sa répartition train / validation / test ont été réalisées.

Le dataset contient 26 930 images et leurs fichiers
d'annotations.

Le contrôle qualité géométrique reste à finaliser avant
l'utilisation définitive du dataset pour l'entraînement.
