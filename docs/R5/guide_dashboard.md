# R5 - Dashboard CityFix AI (tâches 2.9 et 3.5)

Le Dashboard affiche les **4 indicateurs du plan**, filtrables, à partir de la couche
`signalements_cityfix` (item `c152c15341d844808844a03305f969c2`) et de la Web Map
« CityFix AI - Carte des signalements » (créée par `scripts/R5/build_webmap.py`).

- **Lecture seule :** le Dashboard ne modifie aucune donnée de l'équipe.
- **Catégories :** `POTHOLE`, `ROAD_CRACK`, `WASTE`. **Statuts :** `NOUVEAU`, `EN_COURS`, `RESOLU`.
- **Signalement ouvert** = `statut` différent de `RESOLU`.

> **Création automatique (recommandée).** Le Dashboard est généré par script, à partir de la Web Map R5 :
>
> ```
> .venv\Scripts\python.exe scripts/R5/build_webmap.py       # d'abord la carte
> .venv\Scripts\python.exe scripts/R5/build_dashboard.py    # puis le tableau de bord (--dry-run pour tester)
> ```
>
> Le script met à jour le Dashboard existant au lieu d'en créer un second, et le partage au groupe « CityFix AI ».
> La procédure manuelle ci-dessous sert à le retoucher dans l'éditeur Dashboards, ou à le refaire à la main.
> Attention : relancer le script écrase les retouches faites à la main.

## 0. Créer le Dashboard

1. Sur ArcGIS Online : lanceur d'applications (grille en haut à droite) → **Dashboards** → **Créer un tableau de bord**.
2. Titre : `CityFix AI - Tableau de bord` · Balises : `CityFix AI, TER IDS, R5`.
3. Résumé : « Suivi des signalements urbains d'Ariana Ville + Raoued : incidents ouverts, délai de résolution, priorités et quartiers. »
4. Thème : **Clair**. Enregistrer.

## 1. Disposition (v2, tâche 3.5)

```
+---------------------------------------------------------------+
| En-tête : titre + sélecteurs (catégorie, statut, quartier, date) |
+------------------+------------------+-------------------------+
| Incidents ouverts | Délai moyen (j)  | Score moyen (ouverts)   |
+------------------+------------------+-------------------------+
|                                     | Top 10 des priorités    |
|        Carte (Web Map R5)           | (liste)                 |
|                                     |                         |
+-------------------------------------+-------------------------+
| Incidents ouverts par quartier (barres) | Répartition par catégorie |
+---------------------------------------------------------------+
```

## 2. Éléments (v1, tâche 2.9 : les 4 indicateurs du plan)

### 2.1 Carte

- **Ajouter un élément** → **Carte** → choisir « CityFix AI - Carte des signalements ».
- Onglet **Paramètres** : cocher **Légende** et **Couches** ; fenêtres contextuelles activées.

### 2.2 Indicateur 1 : incidents ouverts

- **Indicateur** → source : couche **Signalements ouverts** de la carte (ou `signalements_cityfix`).
- **Filtre :** `statut` *n'est pas égal à* `RESOLU`.
- **Valeur :** Statistique = **Nombre**.
- **Texte du milieu :** `{value}` · **Texte du haut :** `Incidents ouverts`.
- **Mise en forme conditionnelle :** si la valeur > 100, valeur en orange `#e07a2e`.

### 2.3 Indicateur 2 : délai moyen de résolution (jours)

Le délai se calcule entre `date_signalement` et `date_resolution`. Il faut donc une **expression de données** (Arcade).

1. **Indicateur** → **Sélectionner un type** → **Nouvelle expression de données**.
2. Coller ce code. Remplacer l'URL du portail si elle est différente.

```
var p = Portal('https://supcom.maps.arcgis.com');
var fs = FeatureSetByPortalItem(p, 'c152c15341d844808844a03305f969c2', 0,
                                ['date_signalement', 'date_resolution', 'statut'], false);
var resolus = Filter(fs, "statut = 'RESOLU' AND date_resolution IS NOT NULL");
var total = 0;
var n = 0;
for (var f in resolus) {
    total += DateDiff(f.date_resolution, f.date_signalement, 'days');
    n += 1;
}
var moyenne = IIf(n > 0, Round(total / n, 1), null);
return FeatureSet(Text({
    fields: [{ name: 'delai_moyen_j', type: 'esriFieldTypeDouble' },
             { name: 'nb_resolus', type: 'esriFieldTypeInteger' }],
    geometryType: '',
    features: [{ attributes: { delai_moyen_j: moyenne, nb_resolus: n } }]
}));
```

3. **Valeur :** Type = **Statistique**, champ `delai_moyen_j`, statistique **Moyenne**.
4. **Texte du milieu :** `{value} j` · **Texte du bas :** `sur {nb_resolus} incidents résolus` · **Texte du haut :** `Délai moyen de résolution`.

Cet indicateur suit tout le jeu de données : les sélecteurs ne le filtrent pas. C'est normal avec une expression de données.

### 2.4 Indicateur 3 : top 10 des priorités

- **Liste** → source : `signalements_cityfix`.
- **Filtre :** `statut` *n'est pas égal à* `RESOLU`.
- **Trier par :** `score_priorite` **décroissant** · **Nombre maximal d'entités :** `10`.
- **Modèle de ligne :**
  `<b>{score_priorite}</b> · {categorie} · {quartier}`
  puis, en petit : `{statut} - signalé le {date_signalement}`.
- **Actions :** *Lors du changement de sélection* → **Zoom** et **Clignoter** sur la Carte.

### 2.5 Indicateur 4 : incidents ouverts par quartier

- **Diagramme en série** → source : `signalements_cityfix`.
- **Filtre :** `statut` *n'est pas égal à* `RESOLU`.
- **Catégories issues de :** Regrouper les valeurs · **Champ de catégorie :** `quartier` · **Statistique :** Nombre.
- **Tri :** par valeur, décroissant. Barres horizontales si les noms sont longs.
- **Actions :** *Lors du changement de sélection* → **Filtrer** la Carte et la Liste.

### 2.6 Bonus (v2) : répartition par catégorie et score moyen

- **Diagramme circulaire** : champ `categorie`, statistique Nombre, filtre ouverts. Libellés : POTHOLE = Nid-de-poule, ROAD_CRACK = Fissure, WASTE = Déchets.
- **Indicateur** « Score moyen des ouverts » : statistique **Moyenne** de `score_priorite`, filtre ouverts, 1 décimale.

## 3. Filtres (v1 : « 4 indicateurs filtrables »)

Ajouter dans l'**en-tête** (Paramètres de l'en-tête → **Ajouter un sélecteur**) :

| Sélecteur | Type | Champ | Cibles (Actions → Filtrer) |
|---|---|---|---|
| Catégorie | Sélecteur de catégorie, liste déroulante, choix multiple | `categorie` | Carte (couche des ouverts), Indicateur 1, Liste, Barres, Camembert |
| Statut | Sélecteur de catégorie, boutons radio + « Tous » | `statut` | Indicateur 1, Liste, Barres, Camembert |
| Quartier | Sélecteur de catégorie, liste déroulante | `quartier` | Carte, Indicateur 1, Liste, Barres |
| Période | Sélecteur de date, plage | `date_signalement` | Carte, Indicateur 1, Liste, Barres |

## 4. Mise en forme (v2, tâche 3.5)

- Couleurs : vert du projet `#0f6b5c` pour les titres et les barres, orange `#e07a2e` pour les alertes, comme la charte.
- Titres d'éléments courts, en français, sans abréviation technique (`score_priorite` → « Score de priorité »).
- Vérifier l'affichage **mobile** (bouton Aperçu → téléphone).

## 5. Partage et vérification

1. **Partager** → groupe **CityFix AI** (pas Public).
2. Test « fait » (règles de pilotage) : un autre membre ouvre le Dashboard avec son compte et vérifie que
   - les 4 indicateurs s'affichent ;
   - le filtre Catégorie fait varier l'indicateur 1, la liste et les barres ;
   - un clic dans le top 10 zoome sur la carte.
3. Ensuite, `scripts/R5/inventaire_arcgis.py` doit lister le Dashboard dans le contenu du groupe.
