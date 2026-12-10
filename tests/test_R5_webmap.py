"""Tests R5 : construction de la Web Map, sans réseau."""

import importlib.util
from pathlib import Path

import pytest

from src.config import CONFIG, FIELDS

CHEMIN = Path(__file__).resolve().parents[1] / "scripts" / "R5" / "build_webmap.py"
spec = importlib.util.spec_from_file_location("build_webmap", CHEMIN)
build_webmap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_webmap)

SOURCES = {
    "signalements": ("https://exemple/FeatureServer/0", "c152"),
    "limites_zone": ("https://exemple/limites/FeatureServer/0", "l1"),
    "quartiers": ("https://exemple/quartiers/FeatureServer/0", "q1"),
    "ecoles": ("https://exemple/ecoles/FeatureServer/0", "e1"),
    "hopitaux": ("https://exemple/hopitaux/FeatureServer/0", "h1"),
}


def test_couleur_par_score_et_taille_par_gravite():
    renderer = build_webmap.renderer_signalements()
    variables = {v["type"]: v for v in renderer["visualVariables"]}
    assert variables["colorInfo"]["field"] == FIELDS["score_priorite"]
    # taille par expression : une gravité vide est dessinée comme 1 (sinon le point disparaît)
    assert "field" not in variables["sizeInfo"]
    assert f"$feature.{FIELDS['gravite']}" in variables["sizeInfo"]["valueExpression"]
    assert "IsEmpty" in variables["sizeInfo"]["valueExpression"]
    valeurs = [stop["value"] for stop in variables["colorInfo"]["stops"]]
    assert valeurs == sorted(valeurs)


def test_carte_complete_et_ordre_des_couches():
    webmap = build_webmap.construire_webmap(SOURCES, (10.19, 36.87))
    titres = [c["title"] for c in webmap["operationalLayers"]]
    assert len(titres) == 6
    # Les signalements ouverts sont dessinés en dernier (au-dessus de tout)
    assert titres[-1].startswith("Signalements ouverts")
    resolu = CONFIG["status"]["resolved"]
    filtres = [c.get("layerDefinition", {}).get("definitionExpression") for c in webmap["operationalLayers"]]
    assert f"{FIELDS['statut']} = '{resolu}'" in filtres
    assert any(f and "<>" in f for f in filtres)


def test_couches_de_reference_optionnelles():
    webmap = build_webmap.construire_webmap({"signalements": SOURCES["signalements"]}, (10.19, 36.87))
    assert len(webmap["operationalLayers"]) == 2


def test_champs_absents_ignores_et_etiquette_quartier():
    champs = {
        "signalements": [FIELDS["categorie"], FIELDS["statut"], FIELDS["score_priorite"], FIELDS["gravite"]],
        "quartiers": ["quartier", "nom_ar"],
    }
    webmap = build_webmap.construire_webmap(SOURCES, (10.19, 36.87), champs=champs)
    ouverts = webmap["operationalLayers"][-1]
    noms_popup = [f["fieldName"] for f in ouverts["popupInfo"]["fieldInfos"]]
    assert FIELDS["hotspot"] not in noms_popup
    assert FIELDS["score_priorite"] in noms_popup
    quartiers = next(c for c in webmap["operationalLayers"] if c["id"] == "r5_quartiers")
    expression = quartiers["layerDefinition"]["drawingInfo"]["labelingInfo"][0]["labelExpressionInfo"]["expression"]
    assert expression == "$feature.quartier"


def test_couleurs_couvrent_les_scores_reels():
    # Scores réels écrits par le pipeline : de 25 à 100 ; le vert et le rouge doivent être atteints
    valeurs = [v for v, _ in build_webmap.STOPS_SCORE]
    assert 25 <= valeurs[0] and valeurs[-1] < 100


def test_hotspots_et_tournee_seulement_si_les_champs_existent():
    base = [FIELDS["categorie"], FIELDS["statut"], FIELDS["score_priorite"], FIELDS["gravite"]]
    sans = build_webmap.construire_webmap(SOURCES, (10.19, 36.87), champs={"signalements": base})
    ids_sans = [c["id"] for c in sans["operationalLayers"]]
    assert "r5_hotspots" not in ids_sans and "r5_tournee" not in ids_sans

    avec = build_webmap.construire_webmap(
        SOURCES, (10.19, 36.87), champs={"signalements": base + [FIELDS["hotspot"], FIELDS["ordre_tournee"]]})
    couches = {c["id"]: c for c in avec["operationalLayers"]}
    ids = [c["id"] for c in avec["operationalLayers"]]
    assert len(ids) == 8
    # hot spots sous les signalements ouverts, tournée au-dessus (numéros lisibles)
    assert ids.index("r5_hotspots") < ids.index("r5_ouverts") < ids.index("r5_tournee")
    filtre_hotspot = couches["r5_hotspots"]["layerDefinition"]["definitionExpression"]
    assert f"{FIELDS['hotspot']} = 1" in filtre_hotspot and CONFIG["status"]["resolved"] in filtre_hotspot
    tournee = couches["r5_tournee"]
    assert FIELDS["ordre_tournee"] in tournee["layerDefinition"]["definitionExpression"]
    etiquette = tournee["layerDefinition"]["drawingInfo"]["labelingInfo"][0]["labelExpressionInfo"]["expression"]
    assert f"$feature.{FIELDS['ordre_tournee']}" in etiquette


def test_web_mercator():
    x, y = build_webmap.vers_web_mercator(0, 0)
    assert x == pytest.approx(0)
    assert y == pytest.approx(0, abs=1e-6)
    x, _ = build_webmap.vers_web_mercator(10.19, 36.87)
    assert x == pytest.approx(1134330, rel=1e-3)


def test_vue_initiale_est_une_etendue():
    # Un point + échelle laisse la carte vide dans Dashboards : il faut une étendue
    etendue = [[10.11, 36.84], [10.24, 36.98]]
    for args in ({}, {"etendue": etendue}):
        cible = build_webmap.construire_webmap(SOURCES, (10.19, 36.87), **args)["initialState"]["viewpoint"]["targetGeometry"]
        assert cible["xmin"] < cible["xmax"] and cible["ymin"] < cible["ymax"]
        assert "x" not in cible


def test_champ_nom_suit_les_candidats_de_la_config():
    # casse exacte d'abord, puis sans casse, sinon le premier candidat
    assert build_webmap.champ_nom(["NAME", "quartier"], ["name", "quartier"]) == "quartier"
    assert build_webmap.champ_nom(["NAME"], ["name", "quartier"]) == "NAME"
    assert build_webmap.champ_nom([], ["name", "quartier"]) == "name"
