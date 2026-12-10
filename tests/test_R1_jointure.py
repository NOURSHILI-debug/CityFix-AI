"""Tests du script de R1 scripts/R1/jointure_2_2.py (tâche 2.2), sans ArcGIS (fausse couche)."""

import importlib.util

import numpy as np
import pandas as pd
import pytest

from src.config import COLUMNS, FIELDS, ROOT_DIR
from src.gis.spatial_analysis import compute_spatial
from tests.test_arcgis_client import DeniedLayer, FakeFeature, FakeLayer
from tests.test_spatial import ECOLES, HOPITAUX, QUARTIERS

# Chargement du script comme un module (il n'est pas dans un paquet)
_spec = importlib.util.spec_from_file_location("jointure_2_2", ROOT_DIR / "scripts" / "R1" / "jointure_2_2.py")
jointure = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(jointure)

OID, LAT, LON = COLUMNS["objectid"], COLUMNS["lat"], COLUMNS["lon"]
Q, DE, DH = FIELDS["quartier"], FIELDS["dist_ecole_m"], FIELDS["dist_hopital_m"]
SPATIAL = {Q, DE, DH}


def make_reports():
    """
    1 : déjà juste ; 2 : valeurs fausses ; 3 : tout vide, hors de tout quartier ;
    4 : quartier rempli, distances vides ; 5 : sans coordonnées, vide.
    """
    df = pd.DataFrame({
        OID: [1, 2, 3, 4, 5],
        Q: ["?", "Faux", None, "Gardé", None],
        DE: [np.nan, 1.0, np.nan, np.nan, np.nan],
        DH: [np.nan, 2.0, np.nan, np.nan, np.nan],
        LAT: [36.85, 36.90, 36.86, 36.91, np.nan],
        LON: [10.19, 10.20, 10.10, 10.20, np.nan],
    })
    # Ligne 1 : valeurs exactes de la méthode de R1
    exact = compute_spatial(df.iloc[[0]], QUARTIERS, ECOLES, HOPITAUX)
    df.loc[0, [Q, DE, DH]] = exact.loc[0, [Q, DE, DH]].tolist()
    return df


# ---------- plan_join ----------

def test_plan_all_reports_recomputes_and_sends_only_changes():
    plan = jointure.plan_join(make_reports(), QUARTIERS, ECOLES, HOPITAUX)
    updates = {u[OID]: u for u in plan["updates"]}

    assert plan["read"] == 5 and plan["processed"] == 5
    assert 1 not in updates                                   # déjà juste : rien à envoyer
    assert updates[2][Q] == "Nord" and set(updates[2]) == {OID} | SPATIAL   # valeurs fausses corrigées
    assert updates[3][Q] == "Sud"                             # hors zone : quartier le plus proche
    assert updates[4][Q] == "Nord"                            # mode complet : quartier recalculé
    assert 5 not in updates                                   # sans coordonnées
    assert all(set(u) <= {OID} | SPATIAL for u in plan["updates"])   # seulement les 3 champs
    assert plan["outside"] == 1 and plan["no_location"] == 1
    # Distances en mètres arrondies à 0,1 m
    assert updates[3][DE] > 0 and updates[3][DE] == round(updates[3][DE], 1)
    # Aperçu : valeurs actuelles et nouvelles
    first = plan["changes"].iloc[0]
    assert (first[OID], first[f"{Q}_actuel"], first[f"{Q}_nouveau"]) == (2, "Faux", "Nord")


def test_plan_vides_only_empty_fields_of_incomplete_reports():
    plan = jointure.plan_join(make_reports(), QUARTIERS, ECOLES, HOPITAUX, only_empty=True)
    updates = {u[OID]: u for u in plan["updates"]}

    assert plan["processed"] == 3                             # 3, 4, 5 : au moins un champ vide
    assert set(updates) == {3, 4}                             # 1 et 2 complets : pas touchés
    assert set(updates[3]) == {OID} | SPATIAL
    assert set(updates[4]) == {OID, DE, DH}                   # quartier « Gardé » conservé
    assert plan["final"].loc[3, Q] == "Gardé"
    assert plan["outside"] == 1 and plan["no_location"] == 1


# ---------- main (fausse couche ArcGIS) ----------

LAYER_FIELDS = [("OBJECTID", "esriFieldTypeOID"), (Q, "esriFieldTypeString"),
                (DE, "esriFieldTypeDouble"), (DH, "esriFieldTypeDouble")]


def make_layer(layer_class=FakeLayer):
    features = []
    for record in make_reports().to_dict("records"):
        geometry = None if pd.isna(record[LAT]) else {"x": record[LON], "y": record[LAT]}
        attributes = {"OBJECTID": record[OID]}
        attributes.update({col: (None if pd.isna(record[col]) else record[col]) for col in (Q, DE, DH)})
        features.append(FakeFeature(attributes, geometry))
    return layer_class(features, fields=LAYER_FIELDS)


@pytest.fixture
def fake_arcgis(monkeypatch, tmp_path):
    """Remplace la connexion et les couches de référence ; retourne une fonction qui installe la couche."""
    calls = {}

    def install(layer):
        def fake_connect(ask_password=False):
            calls["ask_password"] = ask_password
            return object()
        monkeypatch.setattr(jointure, "connect", fake_connect)
        monkeypatch.setattr(jointure, "get_layer", lambda gis: layer)
        references = {"quartiers": QUARTIERS, "ecoles": ECOLES, "hopitaux": HOPITAUX}
        monkeypatch.setattr(jointure, "fetch_reference", lambda gis, key: references[key])
        monkeypatch.setattr(jointure, "BACKUP_DIR", tmp_path / "backups")
        return calls
    return install


def test_main_apercu_writes_nothing(fake_arcgis, capsys):
    layer = make_layer()
    calls = fake_arcgis(layer)

    assert jointure.main(["--apercu"]) == 0
    out = capsys.readouterr().out
    assert calls["ask_password"] is True                      # mot de passe toujours demandé
    assert "edit" not in layer.events                         # rien d'écrit
    assert "Signalements changeraient : 3 sur 5" in out
    assert "Hors de tout quartier (quartier le plus proche utilisé) : 1" in out
    assert "dist_ecole_m" in out and "médiane" in out


def test_main_writes_only_the_three_fields_after_backup(fake_arcgis, tmp_path, capsys):
    layer = make_layer()
    fake_arcgis(layer)

    assert jointure.main(["--vides"]) == 0
    sent = {f["attributes"]["OBJECTID"]: f["attributes"] for batch in layer.edit_batches for f in batch}
    assert set(sent) == {3, 4}
    assert set(sent[4]) == {"OBJECTID", DE, DH}
    assert layer.events.index("query") < layer.events.index("edit")            # sauvegarde d'abord
    assert len(list((tmp_path / "backups").glob("*.csv"))) == 1
    assert "Signalements mis à jour : 2" in capsys.readouterr().out


def test_main_view_only_account_stops_cleanly(fake_arcgis, capsys):
    layer = make_layer(DeniedLayer)
    fake_arcgis(layer)

    assert jointure.main([]) == 1
    out = capsys.readouterr().out
    assert layer.events.count("edit") == 1                    # aucun nouvel essai
    assert "n'a que des droits de consultation" in out
    assert "peut lancer le script : python scripts/R1/jointure_2_2.py" in out
    assert "python scripts/R1/jointure_2_2.py --apercu" in out
    assert "Traceback" not in out
