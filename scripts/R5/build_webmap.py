"""
R5 - Tâches 1.7 et 2.8 : Web Map « CityFix AI - Carte des signalements ».

Crée (ou met à jour si elle existe déjà) UNE Web Map appartenant à l'utilisateur connecté :
- fond de plan gris clair ;
- limites de la zone, quartiers (avec étiquettes), écoles, hôpitaux ;
- signalements ouverts : COULEUR selon score_priorite, TAILLE selon gravite ;
- signalements résolus : gris, masqués par défaut ;
- hot spots (cercles rouges) et tournée d'intervention (carrés numérotés), seulement si les
  champs hotspot / ordre_tournee existent dans la couche ;
- fenêtres contextuelles en français.

Règles :
- ce script n'écrit JAMAIS dans les couches de l'équipe : il les référence par leur URL ;
- les noms de champs viennent de config/fields.yaml (FIELDS), jamais en dur ;
- --dry-run : construit la carte et l'enregistre en JSON local, sans rien envoyer.

Usage (depuis la racine du dépôt) :
    .venv\\Scripts\\python.exe scripts/R5/build_webmap.py --dry-run
    .venv\\Scripts\\python.exe scripts/R5/build_webmap.py
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import CONFIG, FIELDS, ROOT_DIR, reference_name_candidates  # noqa: E402

TITRE_CARTE = "CityFix AI - Carte des signalements"
RESUME = "Signalements urbains de la zone pilote Ariana Ville + Raoued : couleur = score de priorité, taille = gravité."
TAGS = ["CityFix AI", "TER IDS", "R5", "signalements", "Ariana"]
NOM_GROUPE = "CityFix AI"
SORTIE_JSON = ROOT_DIR / "data" / "processed" / "R5" / "webmap.json"

# Seuils du score (0-100) : vert -> jaune -> orange -> rouge.
# Calés sur les scores réels écrits par le pipeline le 10/12/2026, avec hot spots et IA
# (264 ouverts, de 25 à 100, médiane 69) : environ 10 % des signalements ouverts sont rouges.
STOPS_SCORE = [
    (40, [56, 168, 0, 230]),
    (60, [255, 211, 0, 230]),
    (75, [255, 128, 0, 230]),
    (90, [215, 25, 28, 240]),
]
# Couleur de la tournée d'intervention (numéros d'arrêt)
COULEUR_TOURNEE = [33, 33, 33, 255]
# Taille selon la gravité 1 / 3 (citoyen, ou estimée par l'IA quand elle était vide)
TAILLE_GRAVITE = {1: 7, 3: 17}

# Libellés français des catégories (domaine de la couche)
LIBELLES_CATEGORIES = {"POTHOLE": "Nid-de-poule", "ROAD_CRACK": "Fissure de chaussée", "WASTE": "Déchets"}


# -----------------------------------------------------
# Construction des éléments de la carte (fonctions pures, testables sans réseau)
# -----------------------------------------------------

def vers_web_mercator(lon, lat):
    """Convertit des degrés WGS84 en mètres Web Mercator (EPSG:3857)."""
    x = lon * 20037508.34 / 180
    y = math.log(math.tan((90 + lat) * math.pi / 360)) / (math.pi / 180) * 20037508.34 / 180
    return x, y


def symbole_point(couleur, taille, contour=(255, 255, 255, 255)):
    return {
        "type": "esriSMS", "style": "esriSMSCircle", "color": list(couleur), "size": taille,
        "outline": {"type": "esriSLS", "style": "esriSLSSolid", "color": list(contour), "width": 0.75},
    }


def expression_gravite():
    """Arcade : gravité (citoyen ou IA), ou 1 si elle est vide (sinon le point n'est pas dessiné)."""
    g = FIELDS["gravite"]
    return f"IIf(IsEmpty($feature.{g}), 1, $feature.{g})"


def renderer_signalements():
    """Renderer des signalements ouverts : couleur = score_priorite, taille = gravite."""
    return {
        "type": "simple",
        "symbol": symbole_point([150, 150, 150, 230], 9),
        "label": "Signalement ouvert",
        "visualVariables": [
            {
                "type": "colorInfo",
                "field": FIELDS["score_priorite"],
                "legendOptions": {"title": "Score de priorité (0-100)"},
                "stops": [{"value": v, "color": c, "label": str(v)} for v, c in STOPS_SCORE],
            },
            {
                # Expression plutôt que champ : une gravité VIDE (formulaire citoyen sans gravité)
                # ferait disparaître le point ; on la dessine comme une gravité 1.
                "type": "sizeInfo",
                "valueExpression": expression_gravite(),
                "valueExpressionTitle": "Gravité (1 à 3)",
                "legendOptions": {"title": "Gravité (1 à 3)"},
                "minDataValue": 1, "maxDataValue": 3,
                "minSize": TAILLE_GRAVITE[1], "maxSize": TAILLE_GRAVITE[3],
            },
        ],
    }


def popup_signalements(titre, champs_couche=None):
    """
    Fenêtre contextuelle en français.
    `champs_couche` : noms des champs réellement présents ; les autres (ex. hotspot pas encore créé) sont ignorés.
    """
    champs = [
        ("categorie", "Catégorie (citoyen)"),
        ("categorie_ia", "Catégorie (IA)"),
        ("confiance_ia", "Confiance IA"),
        ("gravite", "Gravité"),
        ("score_priorite", "Score de priorité"),
        ("statut", "Statut"),
        ("quartier", "Quartier"),
        ("dist_ecole_m", "Distance à l'école (m)"),
        ("dist_hopital_m", "Distance à l'hôpital (m)"),
        ("hotspot", "Dans un hot spot (1 = oui)"),
        ("ordre_tournee", "Ordre dans la tournée"),
        ("date_signalement", "Date du signalement"),
        ("description", "Description"),
    ]
    infos = []
    for logique, libelle in champs:
        if champs_couche is not None and FIELDS[logique] not in champs_couche:
            continue
        info = {"fieldName": FIELDS[logique], "label": libelle, "visible": True}
        if logique in ("score_priorite", "confiance_ia", "dist_ecole_m", "dist_hopital_m"):
            info["format"] = {"places": 0 if logique.startswith("dist") else 2, "digitSeparator": True}
        if logique == "date_signalement":
            info["format"] = {"dateFormat": "shortDateShortTime"}
        infos.append(info)
    return {
        "title": titre + " - {" + FIELDS["categorie"] + "}",
        "fieldInfos": infos,
        "popupElements": [{"type": "fields"}, {"type": "attachments", "displayType": "preview"}],
        "showAttachments": True,
    }


def couche_operationnelle(identifiant, titre, url, item_id=None, renderer=None, popup=None,
                          filtre=None, visible=True, opacite=1, labels=None):
    couche = {
        "id": identifiant, "title": titre, "url": url, "layerType": "ArcGISFeatureLayer",
        "visibility": visible, "opacity": opacite,
    }
    if item_id:
        couche["itemId"] = item_id
    definition = {}
    if renderer:
        definition["drawingInfo"] = {"renderer": renderer}
        if labels:
            definition["drawingInfo"]["labelingInfo"] = labels
            couche["showLabels"] = True
    if filtre:
        definition["definitionExpression"] = filtre
    if definition:
        couche["layerDefinition"] = definition
    if popup:
        couche["popupInfo"] = popup
    return couche


def champ_nom(champs_couche, candidats):
    """
    Champ de nom d'une couche de référence (même règle que find_name_field de R4) :
    premier candidat présent avec la casse exacte, puis sans tenir compte de la casse ;
    à défaut (champs inconnus), le premier candidat.
    """
    for candidat in candidats:
        if candidat in champs_couche:
            return candidat
    minuscules = {c.lower(): c for c in champs_couche}
    for candidat in candidats:
        if candidat.lower() in minuscules:
            return minuscules[candidat.lower()]
    return candidats[0]


def construire_webmap(sources, centre_lonlat, echelle=40000, champs=None, etendue=None):
    """
    Assemble le JSON de la Web Map.
    `sources` : dict nom -> (url, item_id) pour signalements, limites_zone, quartiers, ecoles, hopitaux.
    `champs` : dict nom -> liste des champs réels de chaque couche (facultatif, sert aux étiquettes et popups).
    `etendue` : [[xmin, ymin], [xmax, ymax]] en WGS84 pour la vue initiale (sinon carré autour du centre).
    """
    champs = champs or {}
    statut = FIELDS["statut"]
    resolu = CONFIG["status"]["resolved"]
    # Champ d'étiquette des quartiers : premier candidat de fields.yaml (name_field) présent dans la couche
    nom_ref = champ_nom(champs.get("quartiers") or [], reference_name_candidates("quartiers"))
    champs_signalements = champs.get("signalements")

    couches = []
    if "limites_zone" in sources:
        url, item_id = sources["limites_zone"]
        couches.append(couche_operationnelle(
            "r5_limites", "Limite de la zone pilote", url, item_id,
            renderer={"type": "simple", "symbol": {
                "type": "esriSFS", "style": "esriSFSNull", "color": [0, 0, 0, 0],
                "outline": {"type": "esriSLS", "style": "esriSLSDash", "color": [15, 107, 92, 255], "width": 2}}},
        ))
    if "quartiers" in sources:
        url, item_id = sources["quartiers"]
        couches.append(couche_operationnelle(
            "r5_quartiers", "Quartiers", url, item_id,
            renderer={"type": "simple", "symbol": {
                "type": "esriSFS", "style": "esriSFSSolid", "color": [15, 107, 92, 18],
                "outline": {"type": "esriSLS", "style": "esriSLSSolid", "color": [110, 110, 110, 160], "width": 0.8}}},
            labels=[{
                "labelExpressionInfo": {"expression": f"$feature.{nom_ref}"},
                "labelPlacement": "esriServerPolygonPlacementAlwaysHorizontal",
                "symbol": {"type": "esriTS", "color": [70, 70, 70, 255], "haloColor": [255, 255, 255, 255],
                           "haloSize": 1, "font": {"family": "Arial", "size": 9}},
                "minScale": 60000, "maxScale": 0,
            }],
        ))
    for cle, titre, couleur in (("ecoles", "Écoles", [41, 98, 255, 255]), ("hopitaux", "Hôpitaux", [190, 30, 160, 255])):
        if cle in sources:
            url, item_id = sources[cle]
            symbole = symbole_point(couleur, 7)
            symbole["style"] = "esriSMSSquare" if cle == "ecoles" else "esriSMSDiamond"
            couches.append(couche_operationnelle(
                f"r5_{cle}", titre, url, item_id,
                renderer={"type": "simple", "symbol": symbole, "label": titre},
            ))

    url, item_id = sources["signalements"]
    couches.append(couche_operationnelle(
        "r5_resolus", "Signalements résolus", url, item_id,
        renderer={"type": "simple", "label": "Résolu", "symbol": symbole_point([170, 170, 170, 180], 6)},
        popup=popup_signalements("Signalement résolu", champs_signalements),
        filtre=f"{statut} = '{resolu}'", visible=False, opacite=0.8,
    ))
    # Hotspots et tournée (R4) : seulement si les champs existent dans la couche (champs DEMANDÉS à R1).
    # Tant qu'ils manquent, la carte reste identique.
    ouvert = f"({statut} <> '{resolu}' OR {statut} IS NULL)"
    if champs_signalements and FIELDS["hotspot"] in champs_signalements:
        couches.append(couche_operationnelle(
            "r5_hotspots", "Hot spots (zones à forte concentration)", url, item_id,
            renderer={"type": "simple", "label": "Signalement dans un hot spot", "symbol": {
                "type": "esriSMS", "style": "esriSMSCircle", "color": [215, 25, 28, 40], "size": 24,
                "outline": {"type": "esriSLS", "style": "esriSLSSolid", "color": [215, 25, 28, 200], "width": 1.5}}},
            popup=popup_signalements("Signalement en hot spot", champs_signalements),
            filtre=f"{FIELDS['hotspot']} = 1 AND {ouvert}",
        ))
    couches.append(couche_operationnelle(
        "r5_ouverts", "Signalements ouverts (couleur = score, taille = gravité)", url, item_id,
        renderer=renderer_signalements(),
        popup=popup_signalements("Signalement", champs_signalements),
        filtre=f"{statut} <> '{resolu}' OR {statut} IS NULL",
    ))
    # Tournée au-dessus de tout : les numéros d'arrêt restent lisibles
    if champs_signalements and FIELDS["ordre_tournee"] in champs_signalements:
        ordre = FIELDS["ordre_tournee"]
        symbole = symbole_point(COULEUR_TOURNEE, 20, contour=(255, 255, 255, 255))
        symbole["style"] = "esriSMSSquare"
        couches.append(couche_operationnelle(
            "r5_tournee", "Tournée d'intervention (ordre de passage)", url, item_id,
            renderer={"type": "simple", "label": "Arrêt de la tournée", "symbol": symbole},
            popup=popup_signalements("Arrêt de la tournée", champs_signalements),
            filtre=f"{ordre} IS NOT NULL AND {ordre} > 0",
            labels=[{
                "labelExpressionInfo": {"expression": f"Text($feature.{ordre})"},
                "labelPlacement": "esriServerPointLabelPlacementCenterCenter",
                "symbol": {"type": "esriTS", "color": [255, 255, 255, 255],
                           "font": {"family": "Arial", "size": 10, "weight": "bold"}},
                "minScale": 0, "maxScale": 0,
            }],
        ))

    # Vue initiale : une ÉTENDUE (comme Map Viewer), pas un point + échelle.
    # Avec un point, le widget carte de Dashboards zoome à l'infini et la carte reste vide.
    if etendue:
        (xmin, ymin), (xmax, ymax) = etendue
        xmin, ymin = vers_web_mercator(xmin, ymin)
        xmax, ymax = vers_web_mercator(xmax, ymax)
    else:
        x, y = vers_web_mercator(*centre_lonlat)
        demi = echelle / 8  # environ 5 km de part et d'autre pour 1:40 000
        xmin, ymin, xmax, ymax = x - demi, y - demi, x + demi, y + demi
    return {
        "operationalLayers": couches,
        "baseMap": {
            "title": "Gris clair",
            "baseMapLayers": [
                {"id": "r5_fond", "title": "Fond gris clair", "layerType": "ArcGISTiledMapServiceLayer",
                 "url": "https://services.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer",
                 "visibility": True, "opacity": 1},
                {"id": "r5_fond_ref", "title": "Référence gris clair", "layerType": "ArcGISTiledMapServiceLayer",
                 "url": "https://services.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Reference/MapServer",
                 "visibility": True, "opacity": 1, "isReference": True},
            ],
        },
        "spatialReference": {"wkid": 102100, "latestWkid": 3857},
        "initialState": {"viewpoint": {
            "targetGeometry": {"xmin": xmin, "ymin": ymin, "xmax": xmax, "ymax": ymax,
                               "spatialReference": {"wkid": 102100, "latestWkid": 3857}},
        }},
        "authoringApp": "CityFix-AI R5 build_webmap.py",
        "authoringAppVersion": "1.0",
        "version": "2.31",
    }


# -----------------------------------------------------
# Accès ArcGIS (lecture des couches de l'équipe, écriture de la seule Web Map R5)
# -----------------------------------------------------

def collecter_sources(gis):
    """URL et item ID des couches de l'équipe (lecture seule)."""
    from src.gis.arcgis_client import first_layer, get_reference_item

    item = gis.content.get(CONFIG["arcgis"]["item_id"])
    if item is None:
        raise LookupError("Couche signalements_cityfix introuvable (item_id de config/fields.yaml).")
    couche = first_layer(item)
    sources = {"signalements": (couche.url, item.id)}
    champs = {"signalements": [c["name"] for c in couche.properties.fields]}
    etendue = item.extent  # [[xmin, ymin], [xmax, ymax]] en WGS84

    # Couches de référence : par item_id puis par titre (fonctions R4, format de fields.yaml)
    for cle in CONFIG["reference_layers"]:
        try:
            ref = get_reference_item(gis, cle)
            ref_couche = first_layer(ref)
            sources[cle] = (ref_couche.url, ref.id)
            champs[cle] = [c["name"] for c in ref_couche.properties.fields]
            if cle == "limites_zone" and ref.extent:
                etendue = ref.extent
        except Exception as erreur:  # couche facultative : la carte se construit sans elle
            print(f"Attention : couche de référence « {cle} » ignorée : {erreur}")

    (xmin, ymin), (xmax, ymax) = etendue
    centre = ((xmin + xmax) / 2, (ymin + ymax) / 2)
    return sources, centre, etendue, champs


def trouver_carte_existante(gis):
    """Web Map R5 déjà créée par l'utilisateur (même titre), pour la mettre à jour au lieu de la dupliquer."""
    me = gis.users.me.username
    for item in gis.content.search(f'title:"{TITRE_CARTE}" AND owner:{me}', item_type="Web Map", max_items=20):
        if item.title == TITRE_CARTE:
            return item
    return None


def partager_au_groupe(gis, item):
    groupes = [g for g in (gis.users.me.groups or []) if g.title.strip().lower() == NOM_GROUPE.lower()]
    if not groupes:
        print(f"Attention : groupe « {NOM_GROUPE} » introuvable, carte non partagée.")
        return
    try:
        item.sharing.groups.add(groupes[0])
    except AttributeError:  # anciennes versions de l'API
        item.share(groups=[groupes[0]])
    print(f"Carte partagée avec le groupe « {NOM_GROUPE} ».")


def main():
    parser = argparse.ArgumentParser(description="Crée ou met à jour la Web Map CityFix AI (R5).")
    parser.add_argument("--dry-run", action="store_true", help="n'envoie rien, écrit le JSON en local")
    args = parser.parse_args()

    from src.gis.arcgis_client import connect

    gis = connect()
    sources, centre, etendue, champs = collecter_sources(gis)
    webmap = construire_webmap(sources, centre, champs=champs, etendue=etendue)

    SORTIE_JSON.parent.mkdir(parents=True, exist_ok=True)
    SORTIE_JSON.write_text(json.dumps(webmap, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"JSON de la carte écrit dans {SORTIE_JSON.relative_to(ROOT_DIR)} ({len(webmap['operationalLayers'])} couches).")
    if args.dry_run:
        print("--dry-run : rien n'a été envoyé à ArcGIS Online.")
        return

    proprietes = {
        "title": TITRE_CARTE, "type": "Web Map", "snippet": RESUME, "tags": ",".join(TAGS),
        "typeKeywords": "ArcGIS API for JavaScript,ArcGIS Online,Explorer Web Map,Map,Online Map,Web Map",
        "description": RESUME + " Carte créée par R5 (pilotage et visualisation).",
        "extent": etendue, "text": json.dumps(webmap),
    }
    existante = trouver_carte_existante(gis)
    if existante:
        existante.update(item_properties=proprietes)
        item = existante
        print(f"Carte existante mise à jour : {item.id}")
    else:
        item = gis.content.add(item_properties=proprietes)
        print(f"Carte créée : {item.id}")
    partager_au_groupe(gis, item)
    print(f"Lien : {gis.url.rstrip('/')}/apps/mapviewer/index.html?webmap={item.id}")


if __name__ == "__main__":
    main()
