"""
R5 - Tâches 2.9 (Dashboard v1) et 3.5 (Dashboard v2) : « CityFix AI - Tableau de bord ».

Crée (ou met à jour si il existe déjà) UN tableau de bord ArcGIS Dashboards appartenant à l'utilisateur connecté,
construit sur la Web Map R5 (scripts/R5/build_webmap.py, à lancer AVANT) :

- en-tête vert CityFix avec 4 filtres : catégorie, statut, quartier, période (date du signalement) ;
- indicateurs : incidents ouverts, délai moyen de résolution (expression Arcade), score moyen ;
- carte (Web Map R5, légende) ;
- liste « Top 10 priorités » (score décroissant, clic = zoom sur la carte) ;
- diagramme en barres « Incidents ouverts par quartier » et camembert « Répartition par catégorie ».

Règles :
- aucune écriture dans les couches de l'équipe : le tableau de bord ne fait que les LIRE ;
- les noms de champs viennent de config/fields.yaml (FIELDS), jamais en dur ;
- --dry-run : construit le JSON et l'enregistre en local, sans rien envoyer.

Usage (depuis la racine du dépôt) :
    .venv\\Scripts\\python.exe scripts/R5/build_dashboard.py --dry-run
    .venv\\Scripts\\python.exe scripts/R5/build_dashboard.py
"""

import argparse
import json
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import CONFIG, FIELDS, ROOT_DIR  # noqa: E402

TITRE_DASHBOARD = "CityFix AI - Tableau de bord"
RESUME = "Suivi des signalements urbains de la zone pilote Ariana Ville + Raoued : incidents ouverts, délais, priorités."
TAGS = ["CityFix AI", "TER IDS", "R5", "signalements", "Ariana", "dashboard"]
NOM_GROUPE = "CityFix AI"
TITRE_CARTE = "CityFix AI - Carte des signalements"
SORTIE_JSON = ROOT_DIR / "data" / "processed" / "R5" / "dashboard.json"

# Identifiants des couches dans la Web Map R5 (voir build_webmap.py)
COUCHE_OUVERTS = "r5_ouverts"

# Charte graphique CityFix (même vert et orange que la charte et la carte)
VERT = "#0f6b5c"
ORANGE = "#e07a2e"
COULEURS_CATEGORIES = {
    "POTHOLE": [224, 122, 46, 255],     # orange
    "ROAD_CRACK": [140, 109, 63, 255],  # brun
    "WASTE": [15, 107, 92, 255],        # vert
}
LIBELLES_CATEGORIES = {"POTHOLE": "Nid-de-poule", "ROAD_CRACK": "Fissure de chaussée", "WASTE": "Déchets"}
NB_TOP = 10

VERSION_DASHBOARD = "5.2.0"


# -----------------------------------------------------
# Petits éléments réutilisables (fonctions pures, testables sans réseau)
# -----------------------------------------------------

def nouvel_id():
    return str(uuid.uuid4())


def texte_graphique(visible=True, angle=0, gras=False, texte=None):
    contenu = {"type": "esriTS", "angle": angle,
               "font": {"family": "inherit", "style": "normal", "weight": "bold" if gras else "normal"}}
    if texte is not None:
        contenu["text"] = texte
    return {"type": "chartText", "visible": visible, "content": contenu}


def couleur_rgb(hexa, alpha=255):
    hexa = hexa.lstrip("#")
    return [int(hexa[i:i + 2], 16) for i in (0, 2, 4)] + [alpha]


def remplissage(couleur):
    return {"type": "esriSFS", "style": "esriSFSSolid", "color": list(couleur),
            "outline": {"type": "esriSLS", "style": "esriSLSSolid", "color": list(couleur), "width": 1}}


def jeu_couche(webmap_id, champs_sortie, group_by=None, stats=None, tri=None, max_entites=None):
    """Jeu de données « main » qui lit la couche des signalements ouverts de la Web Map R5."""
    jeu = {
        "type": "serviceDataset", "name": "main",
        "dataSource": {"type": "layerDataSource", "itemId": webmap_id, "layerId": COUCHE_OUVERTS},
        "groupByFields": group_by or [], "orderByFields": tri or [], "statisticDefinitions": stats or [],
        "outFields": champs_sortie, "returnDistinctValues": False,
        "allowSourceDownload": False, "allowSummaryDownload": False,
    }
    if max_entites is not None:
        jeu["maxFeatures"] = max_entites
    return jeu


def stat(champ, type_stat):
    return {"onStatisticField": champ, "statisticType": type_stat,
            "outStatisticFieldName": f"{type_stat.upper()}_{champ.upper()}"}


def format_nombre(nom, decimales=1):
    return {"name": nom, "prefix": nom != "percentage", "style": "percent" if nom == "percentage" else "decimal",
            "useGrouping": True, "maximumFractionDigits": decimales}


# -----------------------------------------------------
# Expression de données Arcade : délai moyen de résolution
# -----------------------------------------------------

def script_delai(portal_url, item_id, layer_index=0):
    """
    Expression Arcade : un enregistrement par signalement RÉSOLU avec son délai en jours.
    Elle renvoie aussi catégorie et quartier pour que les filtres de l'en-tête s'appliquent.
    """
    f = FIELDS
    resolu = CONFIG["status"]["resolved"]
    return f"""// CityFix AI (R5) : délai de résolution, un enregistrement par signalement résolu
var fs = FeatureSetByPortalItem(Portal('{portal_url}'), '{item_id}', {layer_index},
    ['{f["statut"]}', '{f["date_signalement"]}', '{f["date_resolution"]}', '{f["categorie"]}', '{f["quartier"]}'], false);
var resolus = Filter(fs, "{f["statut"]} = '{resolu}' AND {f["date_resolution"]} IS NOT NULL AND {f["date_signalement"]} IS NOT NULL");
var lignes = [];
for (var s in resolus) {{
    Push(lignes, {{ attributes: {{
        delai_j: DateDiff(s['{f["date_resolution"]}'], s['{f["date_signalement"]}'], 'days'),
        {f["categorie"]}: s['{f["categorie"]}'],
        {f["quartier"]}: s['{f["quartier"]}']
    }} }});
}}
return FeatureSet(Text({{
    fields: [
        {{ name: 'delai_j', type: 'esriFieldTypeDouble' }},
        {{ name: '{f["categorie"]}', type: 'esriFieldTypeString' }},
        {{ name: '{f["quartier"]}', type: 'esriFieldTypeString' }}
    ],
    geometryType: '',
    features: lignes
}}));
"""


# -----------------------------------------------------
# Éléments du tableau de bord
# -----------------------------------------------------

def widget_base(type_widget, nom, titre=None):
    w = {"id": nouvel_id(), "dashboardItemType": "widget", "name": nom, "noDataState": {}, "noFilterState": {},
         "focusModeEnabled": False, "type": type_widget}
    if titre is not None:
        w["title"] = titre
    return w


def widget_carte(webmap_id):
    w = widget_base("mapWidget", "Carte des signalements")
    w.update({
        "flashRepeats": 3, "itemId": webmap_id, "linkedMapWidgetIds": [],
        "mapTools": [{"type": "legendTool"}, {"type": "layerVisibilityTool"}],
        "showMeasureTool": False, "showNavigation": True, "showPanRotate": False, "showLocate": False,
        "showCompass": False, "showPopup": True, "scalebarStyle": "line", "editingEnabled": False,
        "trackedFeatureRadius": 60,
        "selectTool": {"type": "selectTool", "clickToSelect": False, "advanceSketchTools": []},
    })
    return w


def widget_indicateur(nom, haut, bas, jeu, champ_valeur, couleur=None, decimales=0, suffixe=""):
    w = widget_base("indicatorWidget", nom, None)
    w["datasets"] = [jeu]
    w.update({
        "defaultSettings": {
            "topSection": {"maxHeight": 25, "textInfo": {"text": haut, "weight": "normal"}},
            "middleSection": {"maxHeight": 40, "textInfo": {"text": "{calculated/value}" + suffixe, "weight": "bold"}},
            "bottomSection": {"maxHeight": 18, "textInfo": {"text": bas, "weight": "normal"}},
        },
        "verticalAlignment": "middle", "comparison": "none",
        "valueFormat": format_nombre("value", decimales),
        "percentageFormat": format_nombre("percentage", 1),
        "ratioFormat": format_nombre("ratio", 2),
        "valueType": "statistic", "valueField": champ_valeur,
        "noValueState": {}, "showFeatureMenu": False,
    })
    if couleur:
        w["textColor"] = couleur
    return w


def widget_top10(webmap_id, id_carte, oid):
    f = FIELDS
    champs = [oid, f["score_priorite"], f["categorie"], f["quartier"], f["gravite"], f["statut"], f["date_signalement"]]
    w = widget_base("listWidget", "Top 10 priorités", "Top 10 des signalements prioritaires")
    w["datasets"] = [jeu_couche(webmap_id, champs, tri=[f"{f['score_priorite']} DESC", f"{f['gravite']} DESC"],
                                max_entites=NB_TOP)]
    w["events"] = [{"type": "selectionChanged", "actions": [
        {"type": t, "targets": [{"targetId": id_carte, "by": "geometry", "requiresSelection": False}]}
        for t in ("zoom", "flashGeometry", "identify")
    ]}]
    w.update({
        "selectionMode": "single", "iconType": "symbol", "showFilter": False,
        "text": (
            f"<p><strong>Score {{field/{f['score_priorite']}}}</strong> &middot; {{field/{f['categorie']}}}</p>"
            f"<p>{{field/{f['quartier']}}} &middot; gravité {{field/{f['gravite']}}} &middot; {{field/{f['statut']}}}</p>"
        ),
    })
    return w


def axes_barres(titre_x, titre_y):
    return [
        {"type": "chartAxis", "visible": True, "title": texte_graphique(gras=True, texte=titre_x),
         "valueFormat": {"type": "category", "characterLimit": 14},
         "lineSymbol": {"type": "esriSLS", "style": "esriSLSSolid", "width": 1},
         "labels": texte_graphique(angle=-45), "grid": {"type": "esriSLS", "style": "esriSLSSolid", "width": 1},
         "guides": [], "scrollbar": {"width": 15, "gripSize": 22}},
        {"type": "chartAxis", "visible": True, "title": texte_graphique(angle=270, gras=True, texte=titre_y),
         "valueFormat": {"type": "number", "intlOptions": {"style": "decimal", "notation": "standard",
                                                           "minimumFractionDigits": 0, "maximumFractionDigits": 0}},
         "lineSymbol": {"type": "esriSLS", "style": "esriSLSSolid", "width": 1},
         "labels": texte_graphique(), "grid": {"type": "esriSLS", "style": "esriSLSSolid", "width": 1},
         "guides": [], "buffer": True},
    ]


def widget_barres_quartier(webmap_id, oid):
    q = FIELDS["quartier"]
    s = stat(oid, "count")
    w = widget_base("serialChartWidget", "Incidents par quartier", "Incidents ouverts par quartier")
    w["datasets"] = [jeu_couche(webmap_id, [q, oid], group_by=[q], stats=[s],
                                tri=[f"{s['outStatisticFieldName']} DESC"])]
    w.update({
        "actionMode": "monoSelection", "categoryType": "groupByValues",
        "valueFormat": format_nombre("value", 0), "labelFormat": format_nombre("label", 0),
        "category": {"labelOverrides": [], "nullLabel": "Sans quartier", "blankLabel": "Sans quartier"},
        "parseDates": False, "minPeriod": "DD", "categoryAxisLabelsBehavior": "rotate",
        "chartConfig": {
            "version": "25.2.0", "type": "chart", "orderOptions": {}, "colorMatch": False,
            "axes": axes_barres("Quartier", "Incidents ouverts"),
            "series": [{
                "type": "barSeries", "id": s["outStatisticFieldName"], "name": "Incidents ouverts",
                "x": q, "y": s["outStatisticFieldName"],
                "dataLabels": texte_graphique(visible=True),
                "dataTooltipVisible": True, "dataTooltipReverseColor": True,
                "fillSymbol": remplissage(couleur_rgb(VERT)),
            }],
            "legend": {"type": "chartLegend", "visible": False, "body": texte_graphique()["content"],
                       "position": "bottom"},
            "horizontalAxisLabelsBehavior": "rotate",
            "cursorCrosshair": {"type": "cursorCrosshair", "verticalLineVisible": False,
                                "horizontalLineVisible": False},
            "stackedType": "sideBySide",
        },
    })
    return w


def widget_camembert_categorie(webmap_id, oid):
    c = FIELDS["categorie"]
    s = stat(oid, "count")
    w = widget_base("pieChartWidget", "Répartition par catégorie", "Incidents ouverts par catégorie")
    w["datasets"] = [jeu_couche(webmap_id, [c, oid], group_by=[c], stats=[s])]
    gris = [214, 214, 214, 255]
    w.update({
        "actionMode": "monoSelection", "categoryType": "groupByValues",
        "dataLabelsFormat": "percentage",
        "valueFormat": format_nombre("value", 0), "percentageFormat": format_nombre("percentage", 1),
        "chartConfig": {
            "version": "25.2.0", "type": "chart", "orderOptions": {}, "colorMatch": True,
            "chartRenderer": {"type": "uniqueValue", "field1": c, "uniqueValueInfos": [
                {"label": LIBELLES_CATEGORIES[code], "value": code, "symbol": remplissage(couleur)}
                for code, couleur in COULEURS_CATEGORIES.items()
            ]},
            "series": [{
                "type": "pieSeries", "id": "main", "name": "main", "x": c, "y": s["outStatisticFieldName"],
                "dataLabels": texte_graphique(visible=True), "dataTooltipVisible": True,
                "dataTooltipReverseColor": True, "optimizeDataLabelsOverlapping": True, "alignDataLabels": True,
                "innerRadius": 45, "startAngle": 270,
                "ticks": {"type": "pieTick", "lineSymbol": {"type": "esriSLS", "style": "esriSLSSolid",
                                                            "color": [214, 214, 214, 127.5]}},
                "fillSymbol": remplissage(gris), "dataLabelsOffset": 10,
                "sliceGrouping": {"sliceId": "__other-slice__", "percentageThreshold": 0,
                                  "fillSymbol": remplissage(gris)},
            }],
            "legend": {"type": "chartLegend", "visible": True, "body": texte_graphique()["content"],
                       "position": "bottom", "displayPercentage": False, "displayNumericValue": True,
                       "labelMaxWidth": 120, "valueLabelMaxWidth": 50},
        },
    })
    return w


# -----------------------------------------------------
# Filtres de l'en-tête
# -----------------------------------------------------

def cibles_filtre(cibles_couche, cibles_delai, champ, id_carte, champ_source=None):
    """Cibles d'un filtre : la couche de la carte, les éléments de la couche, et l'indicateur délai si utile."""
    cibles = [{"targetId": f"{id_carte}#{COUCHE_OUVERTS}", "by": "whereClause", "requiresSelection": False}]
    if champ_source:  # sélecteur de date : le champ « filterField » est relié à date_signalement
        cibles[0]["fieldMap"] = [{"sourceName": champ_source, "targetName": champ}]
    for wid in cibles_couche:
        cible = {"targetId": f"{wid}#main", "by": "whereClause", "requiresSelection": False}
        if champ_source:
            cible["fieldMap"] = [{"sourceName": champ_source, "targetName": champ}]
        cibles.append(cible)
    for wid in cibles_delai:  # données Arcade : même nom de champ, relié explicitement
        cibles.append({"targetId": f"{wid}#main", "by": "whereClause", "requiresSelection": False,
                       "fieldMap": [{"sourceName": champ, "targetName": champ}]})
    return [{"type": "selectionChanged", "actions": [{"type": "filter", "targets": cibles}]}]


def selecteur_categorie(webmap_id, oid, champ, libelle, texte_vide, evenements):
    s = stat(champ, "count")
    return {
        "id": nouvel_id(), "dashboardItemType": "selector", "name": f"Filtre {libelle}",
        "noDataState": {}, "noFilterState": {}, "focusModeEnabled": False,
        "events": evenements, "label": libelle, "placeholderText": texte_vide,
        "datasets": [{**jeu_couche(webmap_id, [champ], group_by=[champ], stats=[s], tri=[f"{champ} ASC"],
                                   max_entites=200)}],
        "type": "categorySelectorWidget",
        "category": {"type": "groupByValues", "labelOverrides": []},
        "selection": {"operator": "equal", "type": "multiple", "requireDefault": False},
        "showFilter": True, "displayType": "list", "maxSize": "compact", "presentationMode": "dropdown",
    }


def selecteur_date(evenements):
    return {
        "id": nouvel_id(), "dashboardItemType": "selector", "name": "Filtre période",
        "noDataState": {}, "noFilterState": {}, "focusModeEnabled": False,
        "events": evenements, "label": "Période du signalement", "showActionButtons": False,
        "type": "dateSelectorWidget", "optionType": "datePicker",
        "datePickerOption": {
            "type": "datePicker", "displayType": "calendar", "selectionType": "range",
            "requiredSelection": False, "unit": "day", "operator": "between",
            "minDefaultType": "none", "maxDefaultType": "none", "monthFormat": "numeric",
        },
        "presentationMode": "dropdown",
    }


# -----------------------------------------------------
# Assemblage
# -----------------------------------------------------

def element(identifiant, largeur, hauteur):
    return {"type": "itemLayoutElement", "id": identifiant, "width": largeur, "height": hauteur}


def pile(orientation, largeur, hauteur, enfants):
    return {"type": "stackLayoutElement", "orientation": orientation, "id": nouvel_id(),
            "width": largeur, "height": hauteur, "elements": enfants}


def construire_dashboard(webmap_id, portal_url, item_id, oid="objectid", layer_index=0):
    """
    Assemble le JSON du tableau de bord.
    `webmap_id` : item de la Web Map R5 ; `item_id` / `layer_index` : couche signalements_cityfix (lecture seule) ;
    `oid` : nom du champ ObjectID de la couche.
    """
    f = FIELDS
    carte = widget_carte(webmap_id)
    id_carte = carte["id"]

    ouverts = widget_indicateur(
        "Incidents ouverts", "Incidents ouverts", "statut NOUVEAU ou EN COURS",
        jeu_couche(webmap_id, [oid], stats=[stat(oid, "count")]), oid, couleur=ORANGE)

    id_expression = nouvel_id()
    jeu_delai = {
        "type": "serviceDataset", "name": "main",
        "dataSource": {"type": "arcadeDataSource", "itemId": id_expression},
        "groupByFields": [], "orderByFields": [], "statisticDefinitions": [stat("delai_j", "avg")],
        "outFields": ["delai_j"], "returnDistinctValues": False,
        "allowSourceDownload": False, "allowSummaryDownload": False,
    }
    delai = widget_indicateur("Délai moyen", "Délai moyen de résolution", "jours, sur les signalements résolus",
                              jeu_delai, "delai_j", couleur=VERT, decimales=1, suffixe=" j")

    score = widget_indicateur(
        "Score moyen", "Score de priorité moyen", "sur 100, incidents ouverts",
        jeu_couche(webmap_id, [f["score_priorite"]], stats=[stat(f["score_priorite"], "avg")]),
        f["score_priorite"], couleur=VERT, decimales=1)

    top10 = widget_top10(webmap_id, id_carte, oid)
    barres = widget_barres_quartier(webmap_id, oid)
    camembert = widget_camembert_categorie(webmap_id, oid)

    widgets = [carte, ouverts, delai, score, top10, barres, camembert]
    elements_couche = [ouverts["id"], score["id"], top10["id"], barres["id"], camembert["id"]]

    selecteurs = [
        selecteur_categorie(webmap_id, oid, f["categorie"], "Catégorie", "Toutes",
                            cibles_filtre(elements_couche, [delai["id"]], f["categorie"], id_carte)),
        selecteur_categorie(webmap_id, oid, f["statut"], "Statut", "Tous (ouverts)",
                            cibles_filtre(elements_couche, [], f["statut"], id_carte)),
        selecteur_categorie(webmap_id, oid, f["quartier"], "Quartier", "Tous",
                            cibles_filtre(elements_couche, [delai["id"]], f["quartier"], id_carte)),
        selecteur_date(cibles_filtre(elements_couche, [], f["date_signalement"], id_carte,
                                     champ_source="filterField")),
    ]

    # Mise en page : indicateurs + camembert à gauche, carte + barres au centre, top 10 à droite
    racine = pile("col", 1, 1, [
        pile("row", 0.22, 1, [
            element(ouverts["id"], 1, 0.18), element(delai["id"], 1, 0.18),
            element(score["id"], 1, 0.18), element(camembert["id"], 1, 0.46),
        ]),
        pile("row", 0.50, 1, [element(id_carte, 1, 0.64), element(barres["id"], 1, 0.36)]),
        element(top10["id"], 0.28, 1),
    ])

    return {
        "version": VERSION_DASHBOARD,
        "authoringApp": "ArcGIS Dashboards",
        "authoringAppVersion": VERSION_DASHBOARD,
        "maxPaginationRecords": 50000, "maxChartRecords": 10000,
        "timeZone": "system",
        "theme": {"id": "light", "type": "defined"},
        "arcadeDataSourceItems": [{
            "type": "arcadeItem", "itemId": id_expression, "name": "Délai de résolution (jours)",
            "script": script_delai(portal_url, item_id, layer_index), "refreshInterval": 0,
        }],
        "desktopView": {
            "type": "desktop",
            "layout": {"type": "dockingLayout", "rootElement": racine},
            "widgets": widgets,
            "settings": {"allowElementResizing": False, "allowReset": True},
            "header": {
                "dashboardItemType": "panel", "type": "header",
                "title": "CityFix AI - Suivi des signalements",
                "subtitle": "Ariana Ville + Raoued", "subtitlePlacement": "sameLine",
                "backgroundColor": VERT, "textColor": "#ffffff", "titleTextColor": "#ffffff",
                "logoSize": "small", "backgroundImageSizing": "fit-height",
                "normalBackgroundImagePlacement": "left", "horizontalBackgroundImagePlacement": "top",
                "showSignOutMenu": False, "showMargin": True, "menuContents": [],
                "selectors": selecteurs,
            },
        },
        "elementMappings": {},
    }


# -----------------------------------------------------
# Accès ArcGIS (lecture des couches, écriture du seul tableau de bord R5)
# -----------------------------------------------------

def trouver_element(gis, titre, type_element):
    me = gis.users.me.username
    for item in gis.content.search(f'title:"{titre}" AND owner:{me}', item_type=type_element, max_items=20):
        if item.title == titre:
            return item
    return None


def partager_au_groupe(gis, item):
    groupes = [g for g in (gis.users.me.groups or []) if g.title.strip().lower() == NOM_GROUPE.lower()]
    if not groupes:
        print(f"Attention : groupe « {NOM_GROUPE} » introuvable, tableau de bord non partagé.")
        return
    try:
        item.sharing.groups.add(groupes[0])
    except AttributeError:  # anciennes versions de l'API
        item.share(groups=[groupes[0]])
    print(f"Tableau de bord partagé avec le groupe « {NOM_GROUPE} ».")


def main():
    parser = argparse.ArgumentParser(description="Crée ou met à jour le tableau de bord CityFix AI (R5).")
    parser.add_argument("--dry-run", action="store_true", help="n'envoie rien, écrit le JSON en local")
    args = parser.parse_args()

    from src.gis.arcgis_client import connect, first_layer

    gis = connect()
    carte = trouver_element(gis, TITRE_CARTE, "Web Map")
    if carte is None:
        raise SystemExit(f"Web Map « {TITRE_CARTE} » introuvable : lancer d'abord scripts/R5/build_webmap.py.")
    couche_item = gis.content.get(CONFIG["arcgis"]["item_id"])
    couche = first_layer(couche_item)
    oid = couche.properties.objectIdField
    champs = {c["name"] for c in couche.properties.fields}
    manquants = [FIELDS[k] for k in ("score_priorite", "quartier", "categorie", "statut", "gravite",
                                     "date_signalement", "date_resolution") if FIELDS[k] not in champs]
    if manquants:
        raise SystemExit(f"Champs absents de la couche, tableau de bord non construit : {manquants}")

    dashboard = construire_dashboard(carte.id, gis.url.rstrip("/"), couche_item.id, oid=oid,
                                     layer_index=couche.properties.id)

    SORTIE_JSON.parent.mkdir(parents=True, exist_ok=True)
    SORTIE_JSON.write_text(json.dumps(dashboard, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"JSON du tableau de bord écrit dans {SORTIE_JSON.relative_to(ROOT_DIR)} "
          f"({len(dashboard['desktopView']['widgets'])} éléments, "
          f"{len(dashboard['desktopView']['header']['selectors'])} filtres).")
    if args.dry_run:
        print("--dry-run : rien n'a été envoyé à ArcGIS Online.")
        return

    proprietes = {
        "title": TITRE_DASHBOARD, "type": "Dashboard", "snippet": RESUME, "tags": ",".join(TAGS),
        "typeKeywords": "Dashboard,Operations Dashboard,ArcGIS Dashboards",
        "description": RESUME + " Tableau de bord créé par R5 (pilotage et visualisation).",
        "text": json.dumps(dashboard),
    }
    existant = trouver_element(gis, TITRE_DASHBOARD, "Dashboard")
    if existant:
        existant.update(item_properties=proprietes)
        item = existant
        print(f"Tableau de bord existant mis à jour : {item.id}")
    else:
        item = gis.content.add(item_properties=proprietes)
        print(f"Tableau de bord créé : {item.id}")
    partager_au_groupe(gis, item)
    print(f"Lien : {gis.url.rstrip('/')}/apps/dashboards/{item.id}")


if __name__ == "__main__":
    main()
