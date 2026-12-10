# Lancer le pipeline CityFix-AI (R4)

Guide pour Ines (R1), propriétaire de la couche `signalements_cityfix` (droits d'écriture). Toutes les
commandes se lancent dans PowerShell, **depuis la racine du dépôt**.

## 1. Installation (une seule fois)

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**Poids du modèle IA** : demander `best_v2.pt` à R3 et le placer dans `results\R3\weights\best_v2.pt`
(fichier jamais commité). Sans lui, l'IA est ignorée et toute gravité vide reçoit la valeur de secours 2, qui ne
sera **plus jamais remplacée** : placez les poids **avant** le premier lancement réel.

**Fichier `.env`** : copier `.env.example` en `.env`, puis compléter :

```
ARCGIS_URL=https://supcom.maps.arcgis.com
ARCGIS_USERNAME=votre_identifiant_arcgis
```

Le mot de passe est demandé au lancement ; ne pas l'écrire dans `.env`.

## 2. Les trois étapes

| Étape | Commande | Effet |
|---|---|---|
| 1. Vérifier | `.venv\Scripts\python.exe scripts\check_arcgis.py` | Lecture seule : champs, nombres de signalements, couches de référence, photos. « Tout est OK » attendu. |
| 2. Simuler | `.venv\Scripts\python.exe scripts\run_pipeline.py --dry-run` | Tout est calculé, **rien n'est écrit**. Ouvrir `data\processed\pipeline_preview.csv` : la colonne `champs_modifies` liste ce qui serait écrit pour chaque signalement. |
| 3. Écrire | `.venv\Scripts\python.exe scripts\run_pipeline.py` | Écrit dans ArcGIS **uniquement les champs modifiés**. |

Options utiles : `--limit N` (au plus N photos analysées), `--only-real` / `--only-sim`, `--item-id ID`.

## 3. Sécurités et traces

- **Sauvegarde automatique** avant toute écriture : `data\backups\signalements_cityfix_<date UTC>.csv`
  (toute la couche). Elle sert à revenir en arrière en cas de problème.
- **Jamais modifiés** : `statut`, `date_resolution`, les champs citoyens, et toute **gravité déjà remplie**
  (les 400 points [SIM] gardent la leur).
- **Gravité** : un seul champ, `gravite`. S'il est vide, le pipeline le remplit avec la gravité estimée par l'IA,
  sinon avec 2 (pas de photo, aucune détection, poids absents). `confiance_ia` vide ou 0 indique alors une gravité
  qui ne vient pas de l'IA. Cette gravité est estimée par l'IA (heuristique sur la taille de la boîte) et n'est
  pas validée : à préciser dans le rapport.
- **Journal des gravités** (demandé par R5) : chaque gravité remplie est notée dans `logs\pipeline.log` et ajoutée à
  `data\processed\gravite_remplie_log.csv` : objectid, valeur, source (`ia` ou `fallback`), `confiance_ia`,
  `categorie_ia`, heure UTC, et `resultat` (`ecrit`, `non-ecrit`, `dry-run`). Le résumé final donne le nombre
  par source.
- **Droits insuffisants** : si le compte n'a que des droits de consultation, l'écriture s'arrête proprement avec un
  message en français ; rien d'autre n'est tenté et l'aperçu reste disponible.
