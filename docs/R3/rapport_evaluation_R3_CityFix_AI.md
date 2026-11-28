# Rapport d’évaluation du modèle — CityFix-AI

> **Module :** R3 — Intelligence artificielle  
> **Modèle :** YOLO11n V2  
> **Date :** 28 novembre 2026

---

## 1. Objectif

Évaluer le modèle CityFix-AI pour la détection de trois catégories d’incidents urbains à partir d’images.

| ID | Classe | Description |
|---:|---|---|
| 0 | `ROAD_CRACK` | Fissure de chaussée |
| 1 | `POTHOLE` | Nid-de-poule |
| 2 | `WASTE` | Déchets |

Le modèle est un prototype d’aide à la détection. Ses prédictions doivent être vérifiées par un utilisateur.

## 2. Dataset

Sources utilisées :
- **RDD2022** : `ROAD_CRACK` et `POTHOLE`.
- **TACO** : `WASTE`.

| Ensemble | Nombre d’images |
|---|---:|
| Train | 18 952 |
| Validation | 3 968 |
| Test | 4 010 |
| **Total** | **26 930** |

Après correction des boîtes englobantes, la dernière validation du dataset a indiqué **0 erreur**.

## 3. Entraînement

Le modèle utilisé est **YOLO11n**, entraîné par *transfer learning* à partir des poids pré-entraînés `yolo11n.pt`.

La version V2 a été entraînée sur Kaggle avec un maximum de 30 epochs et un mécanisme d’arrêt anticipé (*early stopping*).

Poids du meilleur modèle dans le projet local :

```text
results/R3/weights/best_v2.pt
```

## 4. Résultats de l’évaluation

### 4.1 Validation

| Métrique | Résultat |
|---|---:|
| Precision | **64,7 %** |
| Recall | 52,4 % |
| mAP@50 | 57,2 % |
| mAP@50-95 | 34,1 % |

### 4.2 Test

| Métrique | Résultat |
|---|---:|
| Precision | **66,2 %** |
| Recall | 53,3 % |
| mAP@50 | 57,7 % |
| mAP@50-95 | 34,7 % |

### 4.3 Résultats par classe — test

| Classe | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---:|---:|---:|---:|
| ROAD_CRACK | 66,7 % | 50,0 % | 57,1 % | 29,9 % |
| POTHOLE | 70,0 % | 72,1 % | 73,4 % | 45,0 % |
| WASTE | 61,9 % | 37,7 % | 42,5 % | 29,1 % |

### 4.4 Analyse

- `POTHOLE` obtient les meilleurs résultats sur le test : précision de 70,0 % et mAP@50 de 73,4 %.
- `ROAD_CRACK` atteint une précision de 66,7 % et un recall de 50,0 %.
- `WASTE` est la classe la plus difficile : recall de 37,7 % et mAP@50 de 42,5 %.
- Les résultats globaux du test sont légèrement supérieurs à ceux de la validation.

La précision obtenue sur la validation est de **64,7 %**. L’objectif de 80 % mentionné dans le plan n’est pas atteint. Ce rapport conserve les résultats réellement mesurés.

## 5. Matrice de confusion

La matrice a été générée avec Ultralytics lors de l’évaluation du modèle V2 sur le jeu de test (`split="test"`, `plots=True`).

Placer les fichiers dans :

```text
results/R3/evaluation/
```

Fichiers attendus :
- `confusion_matrix.png`
- `confusion_matrix_normalized.png`

> **À compléter :** insérer les matrices et ajouter leur interprétation après vérification des valeurs. Aucune valeur de confusion n’est supposée ici.

## 6. Tests fonctionnels de `classify(photo)`

La fonction charge le modèle V2 et effectue une prédiction sur une image. Elle retourne notamment la classe, la confiance, la boîte englobante, la gravité estimée et le chemin de l’image annotée.

Six images représentatives ont été testées :

| Image | Résultat observé |
|---|---|
| `test1_POTHOLE.jpg` | Des régions ont été détectées, mais le nid-de-poule présent a été classé comme `ROAD_CRACK`. |
| `test1_ROAD_CRACK.jpg` | `ROAD_CRACK` détecté avec une confiance de 71,37 %. |
| `test1_WASTE.jpg` | Une détection `WASTE` a été obtenue avec un seuil de confiance réduit. |
| `test2_POTHOLE.jpg` | Des détections `POTHOLE` ont été obtenues. |
| `test2_ROAD_CRACK.jpg` | `ROAD_CRACK` détecté. |
| `test2_WASTE.jpg` | Détection faible ; une prédiction `WASTE` a été observée avec un seuil réduit. |

Ces tests sont illustratifs et ne remplacent pas l’évaluation statistique sur le jeu de test complet.

## 7. Estimation de la gravité

La fonction retourne une gravité estimée : `faible`, `moyenne` ou `élevée`. L’estimation actuelle repose sur la proportion de l’image occupée par la boîte englobante :

| Surface de la boîte par rapport à l’image | Gravité estimée |
|---|---|
| Moins de 1 % | Faible |
| De 1 % à 5 % | Moyenne |
| Plus de 5 % | Élevée |

Cette méthode est une **heuristique basée sur la taille apparente de l’objet**. Elle ne mesure pas directement le danger réel et devra être validée ou améliorée avec des règles métier ou des données annotées pour la gravité.

## 8. Limites

1. La précision globale sur la validation est de 64,7 %, inférieure à l’objectif de 80 %.
2. Des confusions peuvent apparaître entre fissures et nids-de-poule.
3. La classe `WASTE` présente un recall plus faible que les autres classes.
4. Les performances peuvent varier selon la qualité de l’image, l’éclairage, l’angle de prise de vue et la taille de l’objet.
5. L’estimation de la gravité repose sur la taille de la boîte et non sur une analyse directe du risque.
6. Les six tests individuels ne suffisent pas à généraliser les performances.
7. Les tests fonctionnels ont été réalisés sur des photos locales. Le test de la chaîne complète avec des photos provenant de Survey123 reste à confirmer avec l’équipe.

## 9. Conclusion

Le modèle YOLO11n V2 et la fonction `classify(photo)` constituent un prototype fonctionnel pour détecter les fissures, les nids-de-poule et les déchets.

Sur le jeu de test, le modèle obtient une précision globale de 66,2 % et un mAP@50 de 57,7 %. La classe `POTHOLE` présente les meilleurs résultats, tandis que `WASTE` nécessite encore des améliorations.

L’objectif de précision de 80 % en validation n’a pas été atteint : la précision mesurée est de 64,7 %. Le prototype peut être présenté comme une première solution d’aide à la détection, avec validation humaine nécessaire et des améliorations à prévoir, notamment pour `WASTE`, la distinction entre fissures et nids-de-poule et l’estimation de la gravité.

## 10. État des livrables R3

| Livrable | État |
|---|---|
| Inventaire des sources et licences | À vérifier dans le dossier documentaire |
| Dataset à trois classes et splits train/validation/test | Réalisé |
| Modèle YOLO11n V2 (`best_v2.pt`) | Réalisé |
| Fonction `classify(photo)` | Réalisée et testée sur des photos locales |
| Rapport d’évaluation | Présent document, à compléter avec les matrices |
| Matrice de confusion | Générée sur Kaggle, fichiers à récupérer/ajouter |
| Jeu de cas de test pour la démonstration | Six images testées |
| Fourniture de `classify` à R4 pour le pipeline | À confirmer avec R4 |

---

**Fin du rapport — R3, CityFix-AI**
