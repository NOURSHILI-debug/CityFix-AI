# Lancer le pipeline CityFix-AI (R4)

Guide pour Ines (R1), propriétaire de la couche `signalements_cityfix` (droits d'écriture). Toutes les
commandes se lancent dans PowerShell, **depuis la racine du dépôt**.

## 1. Installation (une seule fois)

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**Poids du modèle IA** : demander `best_v2.pt` à R3 et le placer dans `results\R3\weights\best_v2.pt`
(fichier jamais commité). Sans lui, l'IA est ignorée : les signalements avec photo gardent une gravité **vide**
(« en attente de l'IA ») jusqu'à un lancement avec les poids. Rien de définitif n'est écrit pour eux.

**Fichier `.env`** : copier `.env.example` en `.env`, puis compléter :

```
ARCGIS_URL=https://supcom.maps.arcgis.com
ARCGIS_USERNAME=votre_identifiant_arcgis
```

Le mot de passe est demandé au lancement ; ne pas l'écrire dans `.env`.

## 2. Les quatre étapes

| Étape | Commande | Effet |
|---|---|---|
| 1. Vérifier | `.venv\Scripts\python.exe scripts\check_arcgis.py` | Lecture seule : champs, nombres de signalements, couches de référence, photos. « Tout est OK » attendu. |
| 2. Jointure (R1) | `.venv\Scripts\python.exe scripts\R1\jointure_2_2.py --vides` | Quartier et distances des signalements où ils manquent (`--apercu` d'abord pour voir sans écrire ; sans option : tout recalculer). **Toujours avant le pipeline.** |
| 3. Simuler | `.venv\Scripts\python.exe scripts\run_pipeline.py --dry-run` | Tout est calculé, **rien n'est écrit**. Ouvrir `data\processed\pipeline_preview.csv` : la colonne `champs_modifies` liste ce qui serait écrit pour chaque signalement. |
| 4. Écrire | `.venv\Scripts\python.exe scripts\run_pipeline.py` | Écrit dans ArcGIS **uniquement les champs modifiés**. |

Options utiles : `--limit N` (au plus N photos analysées), `--only-real` / `--only-sim`, `--item-id ID`.
Le pipeline n'écrit jamais quartier ni distances : s'il en manque, il affiche « Lancez d'abord
python scripts/R1/jointure_2_2.py --vides ».

## 3. Sécurités et traces

- **Sauvegarde automatique** avant toute écriture : `data\backups\signalements_cityfix_<date UTC>.csv`
  (toute la couche). Elle sert à revenir en arrière en cas de problème.
- **Jamais modifiés** : `statut`, `date_resolution`, les champs citoyens, et toute **gravité déjà remplie**
  (les 400 points [SIM] gardent la leur).
- **Gravité** : un seul champ, `gravite`. S'il est vide, le pipeline le remplit avec la gravité estimée par l'IA,
  ou avec 2 seulement quand c'est définitif : aucune photo jointe, ou photo analysée sans détection. Une photo
  **pas encore analysée** (poids absents, `--limit`, téléchargement ou analyse en échec) laisse `gravite` **vide** :
  le résumé la compte en « gravité en attente de l'IA » et son score est calculé avec 2 (sans l'écrire). Le
  lancement suivant reprend ces photos. `confiance_ia` vide ou 0 indique une gravité qui ne vient pas de l'IA.
  Cette gravité est estimée par l'IA (heuristique sur la taille de la boîte) et n'est pas validée : à préciser
  dans le rapport.
- **Journal des gravités** (demandé par R5) : chaque gravité remplie est notée dans `logs\pipeline.log` et ajoutée à
  `data\processed\gravite_remplie_log.csv` : objectid, valeur, source (`ia` ou `fallback`), `confiance_ia`,
  `categorie_ia`, heure UTC, et `resultat` (`ecrit`, `non-ecrit`, `dry-run`). Le résumé final donne le nombre
  par source, et le nombre de gravités en attente de l'IA (non écrites, donc absentes de ce journal).
- **Droits insuffisants** : si le compte n'a que des droits de consultation, l'écriture s'arrête proprement avec un
  message en français ; rien d'autre n'est tenté et l'aperçu reste disponible.
