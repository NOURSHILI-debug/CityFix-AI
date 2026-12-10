"""Tests hors ligne du tableau de bord R5 (scripts/R5/build_dashboard.py) : aucun accès réseau."""

import importlib.util
import json
from pathlib import Path

from src.config import CONFIG, FIELDS

_CHEMIN = Path(__file__).resolve().parents[1] / "scripts" / "R5" / "build_dashboard.py"
_spec = importlib.util.spec_from_file_location("build_dashboard", _CHEMIN)
bd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bd)

WEBMAP = "webmap123"
ITEM = CONFIG["arcgis"]["item_id"]


def _dashboard():
    return bd.construire_dashboard(WEBMAP, "https://exemple.maps.arcgis.com", ITEM, oid="objectid")


def _ids_mise_en_page(element):
    if element["type"] == "itemLayoutElement":
        return [element["id"]]
    return [i for enfant in element["elements"] for i in _ids_mise_en_page(enfant)]


def test_elements_attendus():
    vue = _dashboard()["desktopView"]
    types = sorted(w["type"] for w in vue["widgets"])
    assert types == sorted(["mapWidget", "indicatorWidget", "indicatorWidget", "indicatorWidget",
                            "listWidget", "serialChartWidget", "pieChartWidget"])
    assert len(vue["header"]["selectors"]) == 4


def test_mise_en_page_coherente():
    vue = _dashboard()["desktopView"]
    ids_widgets = {w["id"] for w in vue["widgets"]}
    ids_page = _ids_mise_en_page(vue["layout"]["rootElement"])
    assert sorted(ids_page) == sorted(ids_widgets)


def test_largeurs_et_hauteurs_somment_a_un():
    def verifier(e):
        if e["type"] != "stackLayoutElement":
            return
        cle = "width" if e["orientation"] == "col" else "height"
        assert abs(sum(enfant[cle] for enfant in e["elements"]) - 1) < 1e-9
        for enfant in e["elements"]:
            verifier(enfant)
    verifier(_dashboard()["desktopView"]["layout"]["rootElement"])


def test_filtres_visent_des_elements_existants():
    vue = _dashboard()["desktopView"]
    ids = {w["id"] for w in vue["widgets"]}
    carte = next(w for w in vue["widgets"] if w["type"] == "mapWidget")
    for selecteur in vue["header"]["selectors"]:
        cibles = selecteur["events"][0]["actions"][0]["targets"]
        assert f"{carte['id']}#{bd.COUCHE_OUVERTS}" in [c["targetId"] for c in cibles]
        for c in cibles:
            assert c["targetId"].split("#")[0] in ids


def test_champs_de_la_config():
    tout = json.dumps(_dashboard())
    for logique in ("score_priorite", "quartier", "categorie", "statut", "date_signalement", "gravite"):
        assert FIELDS[logique] in tout


def test_top10_trie_par_score():
    vue = _dashboard()["desktopView"]
    liste = next(w for w in vue["widgets"] if w["type"] == "listWidget")
    jeu = liste["datasets"][0]
    assert jeu["orderByFields"][0] == f"{FIELDS['score_priorite']} DESC"
    assert jeu["maxFeatures"] == 10


def test_expression_delai_reliee():
    d = _dashboard()
    expr = d["arcadeDataSourceItems"][0]
    assert ITEM in expr["script"] and CONFIG["status"]["resolved"] in expr["script"]
    indicateurs = [w for w in d["desktopView"]["widgets"] if w["type"] == "indicatorWidget"]
    sources = [w["datasets"][0]["dataSource"] for w in indicateurs]
    assert {"type": "arcadeDataSource", "itemId": expr["itemId"]} in sources
    # tous les autres éléments lisent la couche des ouverts de la Web Map R5
    for w in d["desktopView"]["widgets"]:
        for jeu in w.get("datasets", []):
            if jeu["dataSource"]["type"] == "layerDataSource":
                assert jeu["dataSource"] == {"type": "layerDataSource", "itemId": WEBMAP,
                                             "layerId": bd.COUCHE_OUVERTS}
