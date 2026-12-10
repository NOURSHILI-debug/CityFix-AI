"""
Jointure spatiale CityFix-AI — tâche 2.2 (R1, Ines).

Rôle : lit les signalements de la couche signalements_cityfix et écrit SEULEMENT 3 champs :
- quartier : nom du quartier qui contient le point ; un signalement hors de tout quartier reçoit
  le quartier LE PLUS PROCHE, le champ est donc toujours rempli ;
- dist_ecole_m, dist_hopital_m : distance à vol d'oiseau, en mètres, à l'école et à l'hôpital les
  plus proches, calculée en UTM 32N (EPSG:32632), jamais en degrés, arrondie à 0,1 m.
Couches de référence : quartiers (champ de nom « quartier »), ecoles, hopitaux, trouvées par leur
item_id dans config/fields.yaml. Calcul : compute_spatial (src/gis/spatial_analysis.py).

Options :
  --apercu      lecture seule : nombre de signalements qui changeraient et les 10 premiers
                (objectid, valeurs actuelles, nouvelles valeurs) ; rien n'est écrit ;
  (sans option) recalcule et écrit les 3 champs pour TOUS les signalements ;
  --vides       seulement les signalements dont au moins un des 3 champs est vide, et seulement
                ces champs vides (mode à utiliser après de nouveaux signalements Survey123).
  --apercu se combine avec --vides.

À lancer AVANT python scripts/run_pipeline.py : le score de priorité utilise les distances.

Sécurité :
- mot de passe demandé avec getpass, jamais lu dans un fichier ; organisation : ARCGIS_URL du .env,
  sinon arcgis.url de config/fields.yaml (https://supcom.maps.arcgis.com) ;
- seules les valeurs qui changent sont envoyées, par lots, après une sauvegarde complète de la
  couche dans data/backups/ ;
- compte en consultation seule : arrêt propre avec un message en français.

Usage (depuis la racine du dépôt) :
    python scripts/R1/jointure_2_2.py --apercu
    python scripts/R1/jointure_2_2.py --vides
    python scripts/R1/jointure_2_2.py
Code de sortie : 0 si tout est écrit (ou en aperçu), 1 sinon.
"""

import argparse
import sys
from pathlib import Path

# Rendre le paquet src importable depuis scripts/R1/
ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

import pandas as pd  # noqa: E402

from src.config import COLUMNS, FIELDS  # noqa: E402
from src.data.preprocessing import is_missing, same_value  # noqa: E402
from src.gis.arcgis_client import (  # noqa: E402
    BACKUP_DIR,
    WritePermissionError,
    connect,
    fetch_reference,
    fetch_reports,
    get_layer,
    layer_field_names,
    permission_message,
    update_reports,
)
from src.gis.spatial_analysis import (  # noqa: E402
    OUTSIDE_COLUMN,
    SPATIAL_FIELDS,
    compute_spatial,
    located_mask,
    spatial_empty_mask,
)

SCRIPT = "python scripts/R1/jointure_2_2.py"
N_APERCU = 10                                         # lignes affichées


def _is_empty(value):
    """Valeur vide : None/NaN ou texte blanc."""
    return is_missing(value) or (isinstance(value, str) and not value.strip())


def plan_join(reports, quartiers, ecoles, hopitaux, only_empty=False):
    """
    Prépare la jointure, sans rien écrire.
    - only_empty False : recalcule les 3 champs de TOUS les signalements ;
    - only_empty True (--vides) : signalements dont au moins un des 3 champs est vide, et
      seulement leurs champs vides (les valeurs déjà présentes sont gardées).
    Retourne un dict :
      read (signalements lus), processed (traités), updates ({objectid, champ: valeur} pour les
      seuls champs qui changent), changes (DataFrame objectid / valeurs actuelles / nouvelles),
      outside (hors de tout quartier : quartier le plus proche utilisé), no_location (sans
      coordonnées, non calculés), final (3 champs des signalements traités après la jointure).
    """
    oid = COLUMNS["objectid"]
    cols = [FIELDS[name] for name in SPATIAL_FIELDS]
    q_col = FIELDS["quartier"]

    selected = reports[spatial_empty_mask(reports)] if only_empty else reports
    located = located_mask(selected)
    computed = compute_spatial(selected, quartiers, ecoles, hopitaux)

    final = selected[cols].copy()
    final[q_col] = final[q_col].astype(object)
    quartier_computed = pd.Series(False, index=selected.index)
    updates, rows = [], []
    for index in selected.index[located.to_numpy()]:
        current = {col: selected.at[index, col] for col in cols}
        changes = {}
        for col in cols:
            if only_empty and not _is_empty(current[col]):
                continue                              # --vides : valeur présente gardée
            if col == q_col:
                quartier_computed[index] = True
            new = computed.at[index, col]
            if not same_value(current[col], new):
                changes[col] = new
                final.at[index, col] = new
        if changes:
            updates.append({oid: selected.at[index, oid], **changes})
            row = {oid: selected.at[index, oid]}
            for col in cols:
                row[f"{col}_actuel"] = current[col]
                row[f"{col}_nouveau"] = final.at[index, col]
            rows.append(row)

    return {
        "read": len(reports),
        "processed": len(selected),
        "updates": updates,
        "changes": pd.DataFrame(rows),
        "outside": int((computed[OUTSIDE_COLUMN] & quartier_computed).sum()),
        "no_location": int((~located).sum()),
        "final": final,
    }


def _distance_stats(values):
    """« médiane X m | max Y m » d'une colonne de distances (valeurs vides ignorées)."""
    values = pd.to_numeric(values, errors="coerce").dropna()
    if values.empty:
        return "aucune valeur"
    return f"médiane {values.median():.1f} m | max {values.max():.1f} m"


def print_changes(plan, apercu):
    """Nombre de signalements qui changent et les N_APERCU premiers."""
    verb = "changeraient" if apercu else "à mettre à jour"
    print(f"\nSignalements {verb} : {len(plan['updates'])} sur {plan['processed']} traité(s)")
    if len(plan["changes"]):
        print(f"{min(N_APERCU, len(plan['changes']))} premier(s) (valeurs actuelles -> nouvelles) :")
        print(plan["changes"].head(N_APERCU).to_string(index=False))


def print_summary(plan, updated, status):
    """Résumé final de la jointure."""
    print("\n=== Résumé de la jointure spatiale (tâche 2.2) ===")
    print(f"Signalements lus : {plan['read']}  |  traités : {plan['processed']}")
    print(f"Signalements mis à jour : {updated}")
    print(f"Hors de tout quartier (quartier le plus proche utilisé) : {plan['outside']}")
    if plan["no_location"]:
        print(f"Sans coordonnées (non calculés, laissés tels quels) : {plan['no_location']}")
    for name in ("dist_ecole_m", "dist_hopital_m"):
        print(f"{FIELDS[name]:<15}: {_distance_stats(plan['final'][FIELDS[name]])}")
    print(status)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Jointure spatiale CityFix-AI (tâche 2.2, R1) : quartier, dist_ecole_m, dist_hopital_m. "
                    "À lancer avant scripts/run_pipeline.py.")
    parser.add_argument("--apercu", action="store_true",
                        help="lecture seule : affiche ce qui changerait, n'écrit rien")
    parser.add_argument("--vides", action="store_true",
                        help="seulement les signalements dont au moins un des 3 champs est vide "
                             "(après de nouveaux signalements Survey123)")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    command = SCRIPT + (" --vides" if args.vides else "")
    mode = "signalements avec au moins un champ vide (--vides)" if args.vides else "TOUS les signalements"
    print(f"Jointure spatiale CityFix-AI (tâche 2.2, R1) : {mode}")
    if args.apercu:
        print("APERÇU : lecture seule, rien ne sera écrit.")

    cols = [FIELDS[name] for name in SPATIAL_FIELDS]
    try:
        gis = connect(ask_password=True)              # mot de passe toujours demandé (getpass)
        layer = get_layer(gis)
        missing = [col for col in cols if col not in layer_field_names(layer)]
        if missing:
            raise LookupError(f"Champs absents de la couche {layer.properties.name} : {', '.join(missing)}")
        reports = fetch_reports(layer)
        quartiers = fetch_reference(gis, "quartiers")
        ecoles = fetch_reference(gis, "ecoles")
        hopitaux = fetch_reference(gis, "hopitaux")
    except (ConnectionError, LookupError) as error:
        print(f"\nERREUR : {error}")
        return 1

    plan = plan_join(reports, quartiers, ecoles, hopitaux, only_empty=args.vides)
    print_changes(plan, args.apercu)

    if args.apercu:
        print_summary(plan, 0, f"Aperçu : rien n'a été écrit. Pour écrire : {command}")
        return 0
    if not plan["updates"]:
        print_summary(plan, 0, "Rien à écrire : toutes les valeurs sont déjà à jour.")
        return 0

    try:
        # update_reports sauvegarde toute la couche dans data/backups/ avant d'écrire, par lots
        result = update_reports(layer, plan["updates"], backup_dir=BACKUP_DIR)
    except WritePermissionError as error:
        # Compte en consultation seule : arrêt propre, sans nouvel essai ni trace d'appels
        print("\n" + permission_message(
            error, command, f"Modifications prévues : {SCRIPT} --apercu{' --vides' if args.vides else ''}"))
        print_summary(plan, error.result["success"], "Écriture arrêtée : droits de consultation seulement.")
        return 1
    except PermissionError as error:
        print(f"\nERREUR : {error}")
        return 1

    status = (f"Écriture : {result['success']} réussie(s), {result['failure']} échouée(s) ; "
              f"sauvegarde préalable dans data/backups/")
    for failure in result["errors"][:10]:
        status += f"\n     échec objectid {failure['objectid']} : {failure['error']}"
    print_summary(plan, result["success"], status)
    return 1 if result["failure"] else 0


if __name__ == "__main__":
    sys.exit(main())
