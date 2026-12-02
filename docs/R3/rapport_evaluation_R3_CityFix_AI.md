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

Les matrices suivantes ont été générées avec Ultralytics lors de l’évaluation du modèle V2 sur le jeu de test (`split="test"`, `plots=True`).

### 5.1 Matrice brute

![Matrice de confusion](../../results/R3/evaluation/confusion_matrix.png)

La matrice comprend les trois classes ainsi que `background`. Les nombres les plus élevés sont situés sur la diagonale pour les détections des trois classes :

- `ROAD_CRACK` : 6 490 vraies détections.
- `POTHOLE` : 1 508 vraies détections.
- `WASTE` : 538 vraies détections.

Une proportion importante de prédictions est également comptabilisée dans `background`, ce qui confirme que la détection des objets reste difficile dans certaines images.

### 5.2 Matrice normalisée

![Matrice de confusion normalisée](../../results/R3/evaluation/confusion_matrix_normalized.png)

Sur la matrice normalisée :

- `ROAD_CRACK` atteint 0,91 sur sa classe réelle.
- `POTHOLE` atteint 0,95 sur sa classe réelle.
- `WASTE` atteint 0,72 sur sa classe réelle.

Cette matrice indique que `POTHOLE` est la classe la mieux reconnue dans les prédictions représentées, tandis que `WASTE` reste la plus difficile. Les confusions entre les classes doivent être interprétées avec prudence sur un modèle de détection, car la matrice normalisée inclut aussi les prédictions `background`.

## 7. Estimation de la gravité

La fonction retourne désormais une gravité conforme au domaine ArcGIS R1 :

| Valeur | Signification |
|---:|---|
| 1 | Faible |
| 2 | Moyenne |
| 3 | Élevée |

L’estimation repose sur la proportion de l’image occupée par la boîte englobante :

| Surface de la boîte par rapport à l’image | Gravité |
|---|---:|
| Strictement inférieure à 1 % | 1 |
| De 1 % à 5 % inclus | 2 |
| Strictement supérieure à 5 % | 3 |

Cette méthode est une **heuristique basée sur la taille apparente de l’objet**. Elle ne mesure pas directement le danger réel, ni la profondeur d’un nid-de-poule ou l’ampleur d’un dépôt. Elle devra être validée par R3/R4 avant utilisation opérationnelle.

## 10. État des livrables R3

| Livrable | État |
|---|---|
| Inventaire des sources et licences | Réalisé |
| Dataset à trois classes et splits train/validation/test | Réalisé |
| Modèle YOLO11n V2 (`best_v2.pt`) | Réalisé |
| Fonction `classify(photo)` | Réalisée avec sortie compatible R1 |
| Rapport d’évaluation | Finalisé, à compléter après les tests Survey123 |
| Matrice de confusion | Finalisée avec les figures disponibles |
| Jeu de cas de test pour la démonstration | Six images locales testées |
| Matrice de sortie ArcGIS | `categorie_ia`, `confiance_ia`, `gravite` ajoutés |
| Test des photos Survey123 | À effectuer avec les vraies pièces jointes R2 |
| Fourniture de `classify` à R4 | Contrat local préparé ; test bout-en-bout à confirmer avec R4 |

Pour l’intégration, R3 fournit une détection sous la forme suivante :

```json
{
  "categorie_ia": "POTHOLE",
  "confiance_ia": 0.7137,
  "gravite": 2
}
```

Les valeurs autorisées de `categorie_ia` sont `POTHOLE`, `ROAD_CRACK` et `WASTE`. `confiance_ia` est comprise entre 0 et 1. `gravite` vaut 1, 2 ou 3. Aucun autre alias ne doit être écrit directement dans les champs ArcGIS R1.

---

**Fin du rapport — R3, CityFix-AI**
