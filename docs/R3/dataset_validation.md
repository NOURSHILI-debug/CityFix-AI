
# Validation du dataset — CityFix-AI R3

## 1. Objectif

Ce document présente les vérifications effectuées sur le dataset final de CityFix-AI.

L'objectif est de vérifier :
- La présence des images et des annotations.
- La correspondance entre chaque image et son fichier YOLO.
- La validité du format des annotations.
- La validité des identifiants de classes.
- La cohérence géométrique des bounding boxes.

Le dataset étudié se trouve dans :

`data/processed/cityfix_dataset/`

## 2. Structure du dataset

Le dataset contient trois ensembles :

- Train : données utilisées pour entraîner le modèle.
- Validation : données utilisées pour suivre et ajuster l'entraînement.
- Test : données réservées à l'évaluation finale.

| Split | Images | Fichiers d'annotations |
|---|---:|---:|
| Train | 18 952 | 18 952 |
| Validation | 3 968 | 3 968 |
| Test | 4 010 | 4 010 |
| **Total** | **26 930** | **26 930** |

Chaque image possède un fichier d'annotation correspondant.

## 3. Vérification des annotations YOLO

Le format YOLO utilisé est :

`class_id x_center y_center width height`

Les coordonnées sont normalisées entre 0 et 1.

Les contrôles effectués vérifient notamment :
- La présence de cinq valeurs par annotation.
- La validité de l'identifiant de classe (0, 1 ou 2).
- Des coordonnées normalisées.
- Une largeur et une hauteur strictement positives.
- Le maintien de la bounding box à l'intérieur des limites de l'image.

### Résultats du validateur

| Split | Annotations comptabilisées comme valides | Erreurs détectées |
|---|---:|---:|
| Train | 42 596 | 2 287 |
| Validation | 9 133 | 466 |
| Test | 9 007 | 463 |
| **Total** | **60 736** | **3 216** |

Les erreurs concernent principalement les contrôles des limites géométriques des bounding boxes.

## 4. Répartition des annotations valides par classe

Les annotations comptabilisées comme valides par le script de validation sont réparties comme suit :

| Classe | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| ROAD_CRACK | 32 373 | 6 852 | 6 770 | 45 995 |
| POTHOLE | 7 032 | 1 460 | 1 496 | 9 988 |
| WASTE | 3 191 | 821 | 741 | 4 753 |
| **Total** | **42 596** | **9 133** | **9 007** | **60 736** |

Ces nombres correspondent aux annotations acceptées par le validateur, et non au nombre total d'annotations présentes dans les fichiers avant validation.

## 5. Analyse complémentaire des bounding boxes

Un deuxième script, `scripts/analyze_box_errors.py`, a été utilisé pour analyser plus précisément les dépassements des limites des images.

Il distingue :
- Les petits dépassements : supérieurs à 0 et inférieurs ou égaux à 0,00001.
- Les dépassements significatifs : supérieurs à 0,00001.
- Les erreurs de format.

### Résultats de l'analyse

| Split | Annotations analysées | Petits dépassements | Dépassements significatifs | Erreurs de format |
|---|---:|---:|---:|---:|
| Train | 44 883 | 2 281 | 5 | 0 |
| Validation | 9 599 | 466 | 0 | 0 |
| Test | 9 470 | 461 | 2 | 0 |
| **Total** | **63 952** | **3 208** | **7** | **0** |

Les sept dépassements significatifs identifiés proviennent d'annotations TACO.

La majorité des dépassements détectés sont très faibles. Ils peuvent être liés aux conversions et aux arrondis des coordonnées, mais leur origine doit être confirmée avant toute correction.

## 6. Point à clarifier

Une différence d'une annotation apparaît entre les deux scripts :

- Le validateur détecte 3 216 erreurs.
- L'analyseur géométrique identifie 3 215 dépassements.

Cette différence n'est pas encore expliquée.

Il faut donc effectuer une vérification complémentaire pour identifier précisément l'annotation concernée et comprendre l'origine de cette différence.

Aucune correction automatique des annotations n'est appliquée à ce stade.

## 7. Scripts de validation

| Script | Fonction |
|---|---|
| `scripts/validate_dataset.py` | Vérifie la structure et la validité des annotations |
| `scripts/analyze_box_errors.py` | Analyse les dépassements des bounding boxes |

## 8. État actuel du dataset

### Vérifications réussies

- 26 930 images présentes.
- 26 930 fichiers d'annotations présents.
- Trois classes définies.
- Structure Train / Validation / Test créée.
- Conversion des annotations au format YOLO effectuée.
- Aucun fichier d'annotation vide détecté.
- Aucun problème de format détecté par l'analyseur complémentaire.

### Vérifications restant à finaliser

- Identifier la différence d'une annotation entre les deux scripts.
- Comprendre les dépassements géométriques détectés.
- Décider si certaines coordonnées doivent être corrigées.
- Relancer les scripts de validation après toute éventuelle correction.

## 9. Conclusion

Le dataset CityFix-AI R3 est préparé et fusionné. Il contient 26 930 images réparties entre les classes ROAD_CRACK, POTHOLE et WASTE.

Les contrôles confirment la présence des images et des fichiers d'annotations correspondants. Toutefois, la validation géométrique n'est pas encore terminée.

Le dataset ne doit donc pas être considéré comme entièrement validé avant la résolution des anomalies identifiées.
