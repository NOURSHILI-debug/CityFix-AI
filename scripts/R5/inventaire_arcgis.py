"""
R5 - Inventaire ArcGIS Online, en LECTURE SEULE.

Liste :
- les Web Maps, Dashboards et applications de l'utilisateur connecté et du groupe CityFix AI ;
- les couches de l'équipe (signalements_cityfix, vue publique, couches de référence) avec leurs champs.

Aucune écriture : ce script ne crée, ne modifie et ne supprime rien.

Usage (depuis la racine du dépôt) :
    .venv\\Scripts\\python.exe scripts/R5/inventaire_arcgis.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import CONFIG, FIELDS  # noqa: E402
from src.gis.arcgis_client import (  # noqa: E402
    connect, find_item_by_title, first_layer, get_layer, get_reference_item,
)

TYPES_VISU = ["Web Map", "Dashboard", "Web Mapping Application", "Web Experience", "Form"]


def lister_contenu(gis):
    """Web Maps, Dashboards, applis et formulaires de l'utilisateur et de ses groupes."""
    me = gis.users.me
    portees = [("mon contenu", f"owner:{me.username}")]
    portees += [(f"groupe « {g.title} »", f"group:{g.id}") for g in (me.groups or [])]

    vus = set()
    for nom_portee, portee in portees:
        for type_item in TYPES_VISU:
            for item in gis.content.search(query=portee, item_type=type_item, max_items=200):
                if item.id in vus:
                    continue
                vus.add(item.id)
                print(f"  [{item.type}] « {item.title} »  propriétaire={item.owner}  id={item.id}  ({nom_portee})")
    if not vus:
        print("  (aucune Web Map, aucun Dashboard ni application trouvé)")


def decrire_couche(titre, couche):
    """Nombre d'entités et liste des champs d'une couche."""
    try:
        nb = couche.query(where="1=1", return_count_only=True)
    except Exception as erreur:
        nb = f"illisible ({erreur})"
    noms = [champ["name"] for champ in couche.properties.fields]
    print(f"  {titre} : {nb} entités, géométrie {couche.properties.get('geometryType')}")
    print(f"    champs : {', '.join(noms)}")
    return noms


def main():
    gis = connect()
    me = gis.users.me
    print(f"Connecté : {me.username}  (rôle {me.role}, type {getattr(me, 'userLicenseTypeId', '?')})\n")

    print("== Web Maps, Dashboards et applications ==")
    lister_contenu(gis)

    print("\n== Couche principale ==")
    couche = get_layer(gis)
    noms = decrire_couche(CONFIG["arcgis"]["layer_title"], couche)
    manquants = [reel for reel in FIELDS.values() if reel not in noms]
    print(f"    champs de fields.yaml absents de la couche : {manquants or 'aucun'}")
    for champ in couche.properties.fields:
        domaine = champ.get("domain") or {}
        valeurs = [v["code"] for v in domaine.get("codedValues", [])]
        if valeurs:
            print(f"    domaine {champ['name']} : {valeurs}")

    print("\n== Vue publique et couches de référence ==")
    # Vue publique (par titre) puis couches de référence (par item_id puis titre, format de fields.yaml)
    recherches = [(CONFIG["arcgis"]["public_view_title"], lambda: find_item_by_title(gis, CONFIG["arcgis"]["public_view_title"]))]
    recherches += [(cle, lambda cle=cle: get_reference_item(gis, cle)) for cle in CONFIG["reference_layers"]]
    for nom, chercher in recherches:
        try:
            item = chercher()
            print(f"  item « {nom} » id={item.id} propriétaire={item.owner}")
            decrire_couche(nom, first_layer(item))
        except Exception as erreur:
            print(f"  « {nom} » : {erreur}")


if __name__ == "__main__":
    main()
