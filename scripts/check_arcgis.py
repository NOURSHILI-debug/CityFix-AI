"""
Vérification en LECTURE SEULE de la couche signalements_cityfix (R4).

Ce script ne modifie RIEN : il n'utilise que des requêtes (query, recherche
d'items, liste des pièces jointes). Il n'appelle jamais update_reports
ni edit_features.

Affiche :
- les champs réels et leur type, comparés à config/fields.yaml ;
- le nombre de signalements (total, [SIM], réels, par statut) ;
- les quartiers / distances vides ;
- les couches de référence limites_zone, quartiers, ecoles, hopitaux (ID d'item, nombre
  d'entités, champs, champ de nom retenu) ;
- le nombre de signalements avec photo.

Usage (depuis la racine du dépôt) : python scripts/check_arcgis.py [--item-id ID]
(ID : sinon ARCGIS_ITEM_ID du .env, sinon config/fields.yaml)
Code de sortie : 0 si tout est OK, 1 sinon.
"""

import argparse
import sys
from pathlib import Path

# Rendre le paquet src importable depuis scripts/
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.config import CONFIG, FIELDS, get_item_id, reference_name_candidates  # noqa: E402
from src.gis.arcgis_client import (  # noqa: E402  (fonctions de lecture uniquement)
    connect,
    count_features,
    count_reports_with_photos,
    find_name_field,
    first_layer,
    get_layer,
    get_reference_item,
    layer_field_names,
)

# Types ArcGIS attendus pour les champs typés de fields.yaml
EXPECTED_TYPES = {
    "dates": {"esriFieldTypeDate"},
    "integers": {"esriFieldTypeSmallInteger", "esriFieldTypeInteger", "esriFieldTypeBigInteger"},
    "doubles": {"esriFieldTypeDouble", "esriFieldTypeSingle"},
}


def title(text):
    print(f"\n=== {text} ===")


def short_type(esri_type):
    return esri_type.replace("esriFieldType", "")


def check_fields(layer):
    """Compare les champs réels avec fields.yaml. Retourne le nombre de champs MISSING."""
    real_fields = {field["name"]: field for field in layer.properties.fields}
    lower_names = {name.lower(): name for name in real_fields}

    title("Champs réels de la couche")
    for name, field in real_fields.items():
        print(f"  {name:<24} {short_type(field['type']):<12} {field.get('alias') or ''}")

    # Type attendu de chaque champ logique
    expected = {}
    for kind, names in CONFIG["field_types"].items():
        for logical in names:
            expected[logical] = EXPECTED_TYPES[kind]

    title("Comparaison avec config/fields.yaml")
    missing = 0
    for logical, real_name in FIELDS.items():
        if real_name in real_fields:
            status, note = "OK", ""
            real_type = real_fields[real_name]["type"]
            if logical in expected and real_type not in expected[logical]:
                status, note = "OK", f"(type inattendu : {short_type(real_type)})"
        elif real_name.lower() in lower_names:
            status, note = "OK", f"(casse différente : {lower_names[real_name.lower()]})"
        elif logical in CONFIG["optional_fields"]:
            status, note = "OPTIONAL-MISSING", "(demandé à R1)"
        else:
            status, note = "MISSING", ""
            missing += 1
        print(f"  {status:<17} {real_name:<24} {note}")

    configured = {name.lower() for name in FIELDS.values()}
    others = [name for name in real_fields if name.lower() not in configured]
    print(f"\n  Autres champs de la couche (hors fields.yaml) : {', '.join(others) or 'aucun'}")
    return missing


def check_counts(layer):
    """Nombre de signalements : total, simulés, réels, ouverts, par statut."""
    title("Nombre de signalements")
    total = count_features(layer)
    sim = count_features(layer, CONFIG["sim"]["sql_filter"])
    print(f"  Total              : {total}")
    print(f"  Simulés [SIM]      : {sim}  (filtre : {CONFIG['sim']['sql_filter']})")
    print(f"  Réels              : {total - sim}")
    print(f"  Ouverts            : {count_features(layer, CONFIG['open_filter'])}  ({CONFIG['open_filter']})")

    statut = FIELDS["statut"]
    counted = 0
    for key in ("new", "in_progress", "resolved"):
        value = CONFIG["status"][key]
        n = count_features(layer, f"{statut} = '{value}'")
        counted += n
        print(f"  statut = {value:<9} : {n}")
    print(f"  statut vide/autre  : {total - counted}")


def check_empty_spatial(layer):
    """Lignes dont le quartier ou les distances sont vides (à remplir par R1)."""
    title("Champs spatiaux vides (jointure_2_2.py --vides de R1)")
    names = {field["name"] for field in layer.properties.fields}
    for logical in ("quartier", "dist_ecole_m", "dist_hopital_m"):
        field = FIELDS[logical]
        if field not in names:
            print(f"  {field:<16} : champ absent")
            continue
        where = f"{field} IS NULL"
        if logical == "quartier":
            where += f" OR {field} = ''"
        print(f"  {field:<16} vide : {count_features(layer, where)}")


def check_references(gis):
    """
    Couches de référence de fields.yaml (par item_id, sinon par titre) : ID, nombre
    d'entités, géométrie, champs, et champ de nom retenu. Retourne le nombre de problèmes.
    """
    title("Couches de référence")
    problems = 0
    for key, ref in CONFIG["reference_layers"].items():
        try:
            item = get_reference_item(gis, key)
            layer = first_layer(item)
            print(f"  {key:<13} {item.id:<32}  {count_features(layer):>4} entités  "
                  f"{layer.properties.geometryType.replace('esriGeometry', '')}")

            if item.id != ref.get("item_id"):
                problems += 1
                print(f"  {'':<13} ATTENTION : trouvée par titre, item_id de fields.yaml "
                      f"({ref.get('item_id') or 'vide'}) à remplacer par {item.id}")

            # Champs de la couche, pour choisir le champ de nom
            print(f"  {'':<13} champs : {', '.join(layer_field_names(layer))}")
            candidates = reference_name_candidates(key)
            name_field = find_name_field(layer, candidates)
            if name_field is None:
                problems += 1
                print(f"  {'':<13} champ de nom : AUCUN parmi {' / '.join(candidates)} "
                      f"-> corriger reference_layers.{key}.name_field")
            elif len(candidates) > 1:
                print(f"  {'':<13} champ de nom : {name_field}  (premier trouvé parmi "
                      f"{' / '.join(candidates)} ; le fixer dans fields.yaml)")
            else:
                print(f"  {'':<13} champ de nom : {name_field}")
        except Exception as error:
            problems += 1
            print(f"  {key:<13} ERREUR : {error}")
    return problems


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Vérification ArcGIS CityFix-AI, en lecture seule")
    parser.add_argument("--item-id", metavar="ID",
                        help="item de la couche signalements_cityfix (sinon ARCGIS_ITEM_ID du .env, "
                             "sinon config/fields.yaml)")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    print("Vérification ArcGIS CityFix-AI — LECTURE SEULE (aucune modification)")

    item_id = get_item_id(args.item_id)
    try:
        gis = connect()
        layer = get_layer(gis, item_id)
    except (ConnectionError, LookupError) as error:
        print(f"\nERREUR : {error}")
        return 1

    if item_id != CONFIG["arcgis"]["item_id"]:
        origin = "option --item-id" if args.item_id else "ARCGIS_ITEM_ID du .env"
        print(f"Item {item_id} ({origin}, différent de config/fields.yaml)")
    print(f"Connecté en tant que : {gis.users.me.username}")
    print(f"Couche : {layer.properties.name}  (item {item_id})")
    print(f"URL    : {layer.url}")

    problems = 0
    # Chaque étape est indépendante : une erreur n'empêche pas les suivantes
    steps = [
        ("champs", lambda: check_fields(layer)),
        ("comptages", lambda: check_counts(layer)),
        ("champs vides", lambda: check_empty_spatial(layer)),
        ("références", lambda: check_references(gis)),
    ]
    for label, step in steps:
        try:
            problems += step() or 0
        except Exception as error:
            problems += 1
            print(f"\nERREUR pendant l'étape « {label} » : {error}")

    title("Photos")
    try:
        with_photo = count_reports_with_photos(layer)
        print(f"  Signalements avec au moins une photo : {with_photo} / {count_features(layer)}")
    except Exception as error:
        problems += 1
        print(f"  ERREUR : {error}")

    title("Bilan")
    print("  Tout est OK." if problems == 0 else f"  {problems} problème(s) à corriger (voir ci-dessus).")
    return 0 if problems == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
