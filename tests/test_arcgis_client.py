"""
Tests du client ArcGIS sans connexion : de faux objets imitent l'API ArcGIS
(couche, jeu d'entités, gestionnaire de pièces jointes, GIS).
"""

import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import COLUMNS, CONFIG, CREATION_DATE, FIELDS
from src.gis import arcgis_client as client
from src.gis.spatial_analysis import fill_spatial

UTC = timezone.utc


@pytest.fixture(autouse=True)
def no_item_id_override(monkeypatch):
    """ARCGIS_ITEM_ID d'un .env local ne doit pas changer l'item par défaut des tests."""
    monkeypatch.delenv("ARCGIS_ITEM_ID", raising=False)


# ---------- Faux objets ArcGIS ----------

class Props(dict):
    """Imite PropertyMap : accès par clé et par attribut."""
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key) from None


class FakeFeature:
    def __init__(self, attributes, geometry=None):
        self.attributes = attributes
        self.geometry = geometry


class FakeFeatureSet:
    def __init__(self, features):
        self.features = features


class FakeAttachments:
    def __init__(self, attachments=None, search_rows=None):
        self.attachments = attachments or []
        self.search_rows = search_rows or []
        self.downloads = []

    def get_list(self, oid):
        return self.attachments

    def download(self, oid, attachment_id, save_path):
        self.downloads.append((oid, attachment_id, save_path))
        return [str(Path(save_path) / "photo.jpg")]

    def search(self, where="1=1", as_df=False):
        return self.search_rows


LAYER_FIELDS = [
    ("OBJECTID", "esriFieldTypeOID"),
    (FIELDS["statut"], "esriFieldTypeString"),
    (FIELDS["gravite"], "esriFieldTypeSmallInteger"),
    (FIELDS["date_signalement"], "esriFieldTypeDate"),
    (FIELDS["score_priorite"], "esriFieldTypeDouble"),
    (FIELDS["categorie_ia"], "esriFieldTypeString"),
    ("date_test", "esriFieldTypeDate"),  # champ date non protégé, pour tester la conversion
]


class FakeLayer:
    def __init__(self, features=(), url="https://x/signalements_cityfix/FeatureServer/0",
                 fail_oids=(), geometry_type="esriGeometryPoint", fields=LAYER_FIELDS):
        self.url = url
        self.properties = Props(
            name="signalements_cityfix", objectIdField="OBJECTID", geometryType=geometry_type,
            hasAttachments=True, fields=[Props(name=n, type=t) for n, t in fields],
        )
        self.features = list(features)
        self.fail_oids = set(fail_oids)
        self.events = []          # ordre des appels : "query" / "edit"
        self.edit_batches = []
        self.attachments = FakeAttachments()

    def query(self, where="1=1", out_fields="*", out_sr=None, return_geometry=True, return_count_only=False):
        self.events.append("query")
        if return_count_only:
            return len(self.features)
        return FakeFeatureSet(self.features)

    def edit_features(self, updates=None, rollback_on_failure=True):
        self.events.append("edit")
        self.edit_batches.append(updates)
        results = []
        for feature in updates:
            oid = feature["attributes"]["OBJECTID"]
            if oid in self.fail_oids:
                results.append({"objectId": oid, "success": False,
                                "error": {"code": 1000, "description": "erreur simulée"}})
            else:
                results.append({"objectId": oid, "success": True})
        return {"addResults": [], "updateResults": results, "deleteResults": []}


def make_features(n):
    return [FakeFeature({"OBJECTID": i, FIELDS["statut"]: "NOUVEAU"}, {"x": 10.19, "y": 36.86})
            for i in range(1, n + 1)]


# ---------- update_reports ----------

def test_update_reports_batches_counts_and_backup_first(tmp_path):
    layer = FakeLayer(make_features(250), fail_oids={5})
    updates = [{COLUMNS["objectid"]: i, FIELDS["score_priorite"]: 50.0} for i in range(1, 251)]

    result = client.update_reports(layer, updates, backup_dir=tmp_path)

    assert [len(batch) for batch in layer.edit_batches] == [100, 100, 50]
    assert result["success"] == 249 and result["failure"] == 1 and result["skipped"] == 0
    assert result["errors"] == [{"objectid": 5, "error": "erreur simulée"}]
    # Sauvegarde (query) avant la première écriture
    assert layer.events.index("query") < layer.events.index("edit")
    assert len(list(tmp_path.glob("signalements_cityfix_*.csv"))) == 1


def test_update_reports_drops_missing_fields_with_warning(tmp_path, caplog):
    layer = FakeLayer(make_features(1))
    updates = [{COLUMNS["objectid"]: 1, FIELDS["score_priorite"]: 12.5,
                FIELDS["hotspot"]: 1, "champ_bidon": "x"}]

    with caplog.at_level(logging.WARNING):
        result = client.update_reports(layer, updates, backup_dir=tmp_path)

    assert layer.edit_batches[0] == [{"attributes": {"OBJECTID": 1, FIELDS["score_priorite"]: 12.5}}]
    assert result["success"] == 1
    assert "optionnel" in caplog.text and FIELDS["hotspot"] in caplog.text
    assert "inconnu" in caplog.text and "champ_bidon" in caplog.text


@pytest.mark.parametrize("logical", ["statut", "date_resolution", "description", "categorie"])
def test_update_reports_refuses_protected_fields(tmp_path, logical):
    layer = FakeLayer(make_features(1))
    with pytest.raises(PermissionError):
        client.update_reports(layer, [{COLUMNS["objectid"]: 1, FIELDS[logical]: "x"}], backup_dir=tmp_path)
    assert layer.events == []                 # ni sauvegarde ni écriture
    assert list(tmp_path.iterdir()) == []


def test_update_reports_refuses_public_view(tmp_path):
    layer = FakeLayer(make_features(1), url="https://x/signalements_public/FeatureServer/0")
    with pytest.raises(PermissionError):
        client.update_reports(layer, [{COLUMNS["objectid"]: 1, FIELDS["score_priorite"]: 1.0}], backup_dir=tmp_path)
    assert layer.events == []


def test_update_reports_converts_values(tmp_path):
    layer = FakeLayer(make_features(1))
    date = datetime(2026, 12, 1, 8, 30, tzinfo=UTC)
    updates = [{COLUMNS["objectid"]: np.int64(1), FIELDS["score_priorite"]: np.float64(42.5),
                FIELDS["categorie_ia"]: np.nan, "date_test": pd.Timestamp(date)}]

    client.update_reports(layer, updates, backup_dir=tmp_path)

    attributes = layer.edit_batches[0][0]["attributes"]
    assert attributes["date_test"] == int(date.timestamp() * 1000)
    assert attributes[FIELDS["score_priorite"]] == 42.5
    assert type(attributes[FIELDS["score_priorite"]]) is float
    assert attributes[FIELDS["categorie_ia"]] is None


def test_update_reports_nothing_to_send(tmp_path):
    layer = FakeLayer(make_features(1))
    result = client.update_reports(layer, [{COLUMNS["objectid"]: 1, FIELDS["hotspot"]: 1}], backup_dir=tmp_path)
    assert result == client.empty_result(skipped=1)
    assert layer.events == []


def test_update_reports_requires_objectid(tmp_path):
    with pytest.raises(ValueError):
        client.update_reports(FakeLayer(), [{FIELDS["score_priorite"]: 1.0}], backup_dir=tmp_path)


# ---------- gravite : remplie seulement si vide dans la couche ----------

def test_update_reports_never_overwrites_existing_gravite(tmp_path, caplog):
    # Valeur ACTUELLE de la couche : 1 pour l'objectid 1 (ex. saisie entre la lecture et l'écriture),
    # vide pour l'objectid 2
    layer = FakeLayer([
        FakeFeature({"OBJECTID": 1, FIELDS["gravite"]: 1}, {"x": 10.19, "y": 36.86}),
        FakeFeature({"OBJECTID": 2, FIELDS["gravite"]: None}, {"x": 10.19, "y": 36.86}),
        FakeFeature({"OBJECTID": 3, FIELDS["gravite"]: 2}, {"x": 10.19, "y": 36.86}),
    ])
    updates = [
        {COLUMNS["objectid"]: 1, FIELDS["gravite"]: 3, FIELDS["score_priorite"]: 50.0},
        {COLUMNS["objectid"]: 2, FIELDS["gravite"]: 3},
        {COLUMNS["objectid"]: 3, FIELDS["gravite"]: 3},      # seulement la gravité : rien à envoyer
    ]
    with caplog.at_level(logging.WARNING):
        result = client.update_reports(layer, updates, backup_dir=tmp_path)

    sent = {f["attributes"]["OBJECTID"]: f["attributes"] for batch in layer.edit_batches for f in batch}
    assert sent == {1: {"OBJECTID": 1, FIELDS["score_priorite"]: 50.0},
                    2: {"OBJECTID": 2, FIELDS["gravite"]: 3}}
    assert result["not_overwritten"] == [1, 3]
    assert result["skipped"] == 1 and result["updated"] == [1, 2]
    assert "jamais écrasé" in caplog.text


# ---------- Droits insuffisants : arrêt sans nouvel essai ----------

class DeniedLayer(FakeLayer):
    """Compte en consultation seule : edit_features lève une erreur de droits ArcGIS."""
    def edit_features(self, updates=None, rollback_on_failure=True):
        self.events.append("edit")
        self.edit_batches.append(updates)
        raise Exception("You do not have permissions to access this resource or perform this operation.\n"
                        "(Error Code: 403)")


def test_update_reports_stops_on_permission_error(tmp_path):
    layer = DeniedLayer(make_features(250))
    updates = [{COLUMNS["objectid"]: i, FIELDS["score_priorite"]: 50.0} for i in range(1, 251)]

    with pytest.raises(client.WritePermissionError) as info:
        client.update_reports(layer, updates, backup_dir=tmp_path)

    assert layer.events.count("edit") == 1          # 3 lots prévus, arrêt au premier, aucun nouvel essai
    assert info.value.result["success"] == 0
    assert isinstance(info.value, PermissionError)
    assert len(list(tmp_path.glob("*.csv"))) == 1    # la sauvegarde a bien eu lieu avant


def test_update_reports_stops_on_permission_error_in_results(tmp_path):
    class DeniedPerFeature(FakeLayer):
        def edit_features(self, updates=None, rollback_on_failure=True):
            self.events.append("edit")
            return {"updateResults": [{"objectId": f["attributes"]["OBJECTID"], "success": False,
                                       "error": {"code": 403, "description": "User not authorized"}}
                                      for f in updates]}

    layer = DeniedPerFeature(make_features(150))
    updates = [{COLUMNS["objectid"]: i, FIELDS["score_priorite"]: 50.0} for i in range(1, 151)]
    with pytest.raises(client.WritePermissionError):
        client.update_reports(layer, updates, backup_dir=tmp_path)
    assert layer.events.count("edit") == 1


@pytest.mark.parametrize("message, expected", [
    ("Error Code: 403", True),
    ("User not authorized to perform this operation", True),
    ("User does not have permissions to edit", True),
    ("You do not have permissions to access this resource", True),
    ("Unable to complete operation. Field gravite is invalid. (Error Code: 400)", False),
])
def test_is_permission_error(message, expected):
    assert client._is_permission_error(message) is expected


# ---------- ID de l'item : --item-id > ARCGIS_ITEM_ID > fields.yaml ----------

def test_get_item_id_priority(monkeypatch):
    from src.config import get_item_id
    monkeypatch.delenv("ARCGIS_ITEM_ID", raising=False)
    assert get_item_id() == CONFIG["arcgis"]["item_id"]
    monkeypatch.setenv("ARCGIS_ITEM_ID", " envid ")
    assert get_item_id() == "envid"
    assert get_item_id("cliid") == "cliid"
    monkeypatch.setenv("ARCGIS_ITEM_ID", "")
    assert get_item_id() == CONFIG["arcgis"]["item_id"]


def test_get_layer_uses_env_item_id(monkeypatch):
    monkeypatch.setenv("ARCGIS_ITEM_ID", "envid")
    gis = FakeGIS({}, items_by_id={"envid": FakeItem("envid", "signalements_cityfix"),
                                   "cliid": FakeItem("cliid", "signalements_test")})
    assert client.get_layer(gis) == "layer-envid"
    assert client.get_layer(gis, "cliid") == "layer-cliid"


# ---------- Lecture ----------

def test_fetch_reports_types_and_coordinates():
    epoch_ms = int(datetime(2026, 11, 20, 10, 0, tzinfo=UTC).timestamp() * 1000)
    layer = FakeLayer([
        FakeFeature({"OBJECTID": 1, FIELDS["statut"]: "NOUVEAU", FIELDS["gravite"]: 2,
                     FIELDS["date_signalement"]: epoch_ms, FIELDS["score_priorite"]: None},
                    {"x": 10.19, "y": 36.86}),
        FakeFeature({"OBJECTID": 2, FIELDS["statut"]: "RESOLU", FIELDS["gravite"]: None,
                     FIELDS["date_signalement"]: None, FIELDS["score_priorite"]: 33.3}, None),
    ])
    df = client.fetch_reports(layer)

    assert df[COLUMNS["objectid"]].tolist() == [1, 2]
    assert df.loc[0, COLUMNS["lat"]] == 36.86 and df.loc[0, COLUMNS["lon"]] == 10.19
    assert pd.isna(df.loc[1, COLUMNS["lat"]])
    assert str(df[FIELDS["date_signalement"]].dtype).endswith("UTC]")
    assert df.loc[0, FIELDS["date_signalement"]] == pd.Timestamp("2026-11-20 10:00", tz="UTC")
    assert str(df[FIELDS["gravite"]].dtype) == "Int64"


def test_fetch_reports_reads_creation_date_as_utc():
    created_ms = int(datetime(2026, 12, 8, 13, 31, tzinfo=UTC).timestamp() * 1000)
    fields = LAYER_FIELDS + [(CREATION_DATE, "esriFieldTypeDate")]
    layer = FakeLayer([FakeFeature({"OBJECTID": 1002, FIELDS["date_signalement"]: None, CREATION_DATE: created_ms},
                                   {"x": 10.19, "y": 36.86})], fields=fields)
    df = client.fetch_reports(layer)
    assert str(df[CREATION_DATE].dtype).endswith("UTC]")
    assert df.loc[0, CREATION_DATE] == pd.Timestamp("2026-12-08 13:31", tz="UTC")
    assert pd.isna(df.loc[0, FIELDS["date_signalement"]])


def test_update_reports_refuses_creation_date(tmp_path):
    with pytest.raises(PermissionError):
        client.update_reports(FakeLayer(make_features(1)), [{COLUMNS["objectid"]: 1, CREATION_DATE: 0}],
                              backup_dir=tmp_path)


def test_credentials_warn_when_env_url_is_not_the_team_org(monkeypatch, caplog):
    from src import config
    monkeypatch.setenv("ARCGIS_URL", "https://www.arcgis.com")
    monkeypatch.setenv("ARCGIS_USERNAME", "ines")
    monkeypatch.setenv("ARCGIS_PASSWORD", "x")
    with caplog.at_level(logging.WARNING):
        url, _, _ = config.get_arcgis_credentials()
    assert url == "https://www.arcgis.com"                  # .env respecté...
    assert "corriger la ligne ARCGIS_URL" in caplog.text    # ...mais signalé


def test_esri_polygon_with_hole():
    outer = [[0, 0], [0, 10], [10, 10], [10, 0], [0, 0]]   # sens horaire (Esri : extérieur)
    hole = [[2, 2], [4, 2], [4, 4], [2, 4], [2, 2]]
    polygon = client._esri_polygon_to_shapely({"rings": [outer, hole]})
    assert polygon.area == pytest.approx(100 - 4)


def test_fetch_reference_polygons_work_with_fill_spatial(monkeypatch):
    # Le champ réel de la couche (ici "NAME") est renommé en colonne reference_name_column
    name_field = "NAME"
    monkeypatch.setitem(CONFIG["reference_layers"]["quartiers"], "name_field", ["name", "nom", "NAME"])
    ring = [[10.15, 36.84], [10.15, 36.92], [10.24, 36.92], [10.24, 36.84], [10.15, 36.84]]
    layer = FakeLayer([FakeFeature({"OBJECTID": 1, name_field: "Ariana Centre"}, {"rings": [ring]})],
                      geometry_type="esriGeometryPolygon",
                      fields=[("OBJECTID", "esriFieldTypeOID"), (name_field, "esriFieldTypeString")])
    monkeypatch.setattr(client, "get_reference_layer", lambda gis, key: layer)

    quartiers = client.fetch_reference(gis=None, key="quartiers")
    assert quartiers[CONFIG["reference_name_column"]].tolist() == ["Ariana Centre"]

    reports = pd.DataFrame({FIELDS["quartier"]: [None], COLUMNS["lat"]: [36.88], COLUMNS["lon"]: [10.20]})
    ecoles = pd.DataFrame({COLUMNS["lat"]: [36.88], COLUMNS["lon"]: [10.21]})
    out = fill_spatial(reports, quartiers, ecoles, ecoles)
    assert out.loc[0, FIELDS["quartier"]] == "Ariana Centre"


def test_fetch_reference_polygons_require_name_field(monkeypatch):
    layer = FakeLayer([], geometry_type="esriGeometryPolygon",
                      fields=[("OBJECTID", "esriFieldTypeOID"), ("Shape__Area", "esriFieldTypeDouble")])
    monkeypatch.setattr(client, "get_reference_layer", lambda gis, key: layer)
    with pytest.raises(LookupError, match="Shape__Area"):   # le message liste les champs réels
        client.fetch_reference(gis=None, key="quartiers")


def test_fetch_reference_points_without_name_field_warn(monkeypatch, caplog):
    layer = FakeLayer([FakeFeature({"OBJECTID": 1}, {"x": 10.2, "y": 36.9})],
                      fields=[("OBJECTID", "esriFieldTypeOID")])
    monkeypatch.setattr(client, "get_reference_layer", lambda gis, key: layer)
    with caplog.at_level(logging.WARNING):
        ecoles = client.fetch_reference(gis=None, key="ecoles")
    assert "Aucun champ de nom" in caplog.text
    assert ecoles.loc[0, COLUMNS["lat"]] == 36.9 and pd.isna(ecoles.loc[0, CONFIG["reference_name_column"]])


# ---------- Champ de nom des couches de référence ----------

def name_layer(*names):
    return FakeLayer(fields=[("OBJECTID", "esriFieldTypeOID")] + [(n, "esriFieldTypeString") for n in names])


def test_find_name_field_first_candidate_that_exists():
    candidates = ["name", "nom", "NAME", "Nom", "name_fr", "quartier"]
    assert client.find_name_field(name_layer("quartier", "NAME"), candidates) == "NAME"
    assert client.find_name_field(name_layer("quartier", "name_fr"), candidates) == "name_fr"
    assert client.find_name_field(name_layer("Shape__Area"), candidates) is None


def test_find_name_field_exact_case_before_any_case():
    # "NOM" n'est pas un candidat exact : retenu seulement si aucun candidat n'existe tel quel
    assert client.find_name_field(name_layer("NOM", "quartier"), ["nom", "quartier"]) == "quartier"
    assert client.find_name_field(name_layer("NOM"), ["nom", "quartier"]) == "NOM"


def test_reference_name_candidates_text_or_list(monkeypatch):
    from src.config import reference_name_candidates
    monkeypatch.setitem(CONFIG["reference_layers"]["ecoles"], "name_field", "nom")
    monkeypatch.setitem(CONFIG["reference_layers"]["quartiers"], "name_field", ["name", "nom"])
    assert reference_name_candidates("ecoles") == ["nom"]
    assert reference_name_candidates("quartiers") == ["name", "nom"]


# ---------- Photos ----------

def test_download_photo_first_image(tmp_path):
    layer = FakeLayer()
    layer.attachments = FakeAttachments(attachments=[
        {"id": 1, "contentType": "application/pdf", "name": "doc.pdf"},
        {"id": 2, "contentType": "image/jpeg", "name": "photo.jpg"},
    ])
    path = client.download_photo(layer, 7, tmp_path)
    assert layer.attachments.downloads == [(7, 2, str(tmp_path / "7"))]
    assert path == tmp_path / "7" / "photo.jpg"


def test_download_photo_without_image(tmp_path):
    layer = FakeLayer()
    layer.attachments = FakeAttachments(attachments=[{"id": 1, "contentType": "application/pdf"}])
    assert client.download_photo(layer, 7, tmp_path) is None


def test_count_reports_with_photos():
    layer = FakeLayer()
    layer.attachments = FakeAttachments(search_rows=[
        {"PARENTOBJECTID": 1, "CONTENTTYPE": "image/jpeg"},
        {"PARENTOBJECTID": 1, "CONTENTTYPE": "image/png"},
        {"PARENTOBJECTID": 2, "CONTENTTYPE": "application/pdf"},
        {"PARENTOBJECTID": 3, "CONTENTTYPE": "image/jpeg"},
    ])
    assert client.count_reports_with_photos(layer) == 2


# ---------- Recherche par titre ----------

class FakeItem:
    def __init__(self, item_id, title, owner="me"):
        self.id, self.title, self.owner, self.type = item_id, title, owner, "Feature Service"
        self.layers = ["layer-" + item_id]


class FakeGIS:
    def __init__(self, results_by_scope, items_by_id=None, get_error=None):
        group = type("Group", (), {"id": "g1"})()
        me = type("Me", (), {"username": "me", "groups": [group]})()
        self.users = type("Users", (), {"me": me})()
        self.results_by_scope = results_by_scope
        self.items_by_id = items_by_id or {}
        self.get_error = get_error
        self.content = self

    def search(self, query, item_type=None, max_items=None):
        scope = query.split(" AND ")[-1]
        return self.results_by_scope.get(scope, [])

    def get(self, item_id):
        if self.get_error:
            raise self.get_error
        return self.items_by_id.get(item_id)


def test_find_item_by_title_exact_match_and_dedup():
    item = FakeItem("a1", "quartiers")
    gis = FakeGIS({"owner:me": [item, FakeItem("a2", "quartiers_old")], "group:g1": [item]})
    assert client.find_item_by_title(gis, "Quartiers").id == "a1"
    assert client.find_layer_by_title(gis, "quartiers") == "layer-a1"


def test_find_item_by_title_errors():
    with pytest.raises(LookupError, match="Aucune couche"):
        client.find_item_by_title(FakeGIS({}), "ecoles")
    gis = FakeGIS({"owner:me": [FakeItem("a1", "ecoles")], "group:g1": [FakeItem("b2", "ecoles", "ines")]})
    with pytest.raises(LookupError, match="2 couches"):
        client.find_item_by_title(gis, "ecoles")


# ---------- Couches de référence : par ID, puis par titre ----------

def test_get_reference_item_uses_configured_id():
    item_id = CONFIG["reference_layers"]["quartiers"]["item_id"]
    by_title = FakeItem("autre", "quartiers")
    gis = FakeGIS({"owner:me": [by_title]}, items_by_id={item_id: FakeItem(item_id, "quartiers")})
    assert client.get_reference_item(gis, "quartiers").id == item_id
    assert client.get_reference_layer(gis, "quartiers") == "layer-" + item_id


@pytest.mark.parametrize("get_error", [None, RuntimeError("403 accès refusé")])
def test_get_reference_item_falls_back_to_title(get_error, caplog):
    # ID introuvable (None) ou illisible (exception) -> recherche par titre, avec avertissement
    gis = FakeGIS({"owner:me": [FakeItem("t1", CONFIG["reference_layers"]["ecoles"]["title"])]},
                  get_error=get_error)
    with caplog.at_level(logging.WARNING):
        assert client.get_reference_item(gis, "ecoles").id == "t1"
    assert "recherche par titre" in caplog.text


def test_get_reference_item_without_id_uses_title(monkeypatch):
    monkeypatch.setitem(CONFIG["reference_layers"]["hopitaux"], "item_id", None)
    gis = FakeGIS({"owner:me": [FakeItem("h1", CONFIG["reference_layers"]["hopitaux"]["title"])]},
                  get_error=AssertionError("content.get ne doit pas être appelé"))
    assert client.get_reference_item(gis, "hopitaux").id == "h1"


# ---------- Item sans couche : erreur réelle remontée ----------

class BrokenItem(FakeItem):
    """Imite Item.layers de l'API ArcGIS : l'erreur de chargement est avalée -> liste vide."""
    def __init__(self, error):
        super().__init__("x1", "quartiers")
        self.layers = []
        self.error = error

    def _populate_layers(self):
        raise self.error


def test_first_layer_surfaces_real_exception():
    error = ModuleNotFoundError("No module named 'six'")
    with pytest.raises(LookupError, match="six") as info:
        client.first_layer(BrokenItem(error))
    assert "ModuleNotFoundError" in str(info.value) and "requirements.txt" in str(info.value)
    assert info.value.__cause__ is error


def test_get_layer_surfaces_real_exception():
    item_id = CONFIG["arcgis"]["item_id"]
    gis = FakeGIS({}, items_by_id={item_id: BrokenItem(ValueError("jeton expiré"))})
    with pytest.raises(LookupError, match="ValueError: jeton expiré"):
        client.get_layer(gis)


def test_first_layer_really_empty_item():
    class EmptyItem(BrokenItem):
        def _populate_layers(self):
            pass   # aucune erreur : l'item n'a vraiment aucune couche

    with pytest.raises(LookupError, match="aucune couche"):
        client.first_layer(EmptyItem(None))


def test_first_layer_retry_succeeds():
    class FlakyItem(BrokenItem):
        def _populate_layers(self):
            self.layers = ["layer-x1"]   # le second chargement réussit

    assert client.first_layer(FlakyItem(None)) == "layer-x1"


# ---------- Connexion ----------

def test_connect_wrong_password_is_clear_and_hidden(monkeypatch):
    secret = "Sup3r-secret!"
    monkeypatch.setattr(client, "get_arcgis_credentials",
                        lambda ask_password=False: ("https://supcom.maps.arcgis.com", "nour", secret))

    def fake_gis(url, username, password):
        raise Exception(f"Unable to generate token. Invalid username or password. ({password})")

    monkeypatch.setattr(client, "GIS", fake_gis)
    with pytest.raises(ConnectionError) as info:
        client.connect()
    assert "mot de passe incorrect" in str(info.value)
    assert secret not in str(info.value)


def test_credentials_supcom_url_and_forced_password_prompt(monkeypatch):
    from src import config
    monkeypatch.delenv("ARCGIS_URL", raising=False)
    monkeypatch.setenv("ARCGIS_USERNAME", "ines")
    monkeypatch.setenv("ARCGIS_PASSWORD", "dans-un-fichier")
    prompts = []
    monkeypatch.setattr(config, "getpass", lambda prompt: prompts.append(prompt) or "saisi")

    # URL par défaut : organisation supcom (fields.yaml)
    assert config.get_arcgis_credentials() == ("https://supcom.maps.arcgis.com", "ines", "dans-un-fichier")
    # Scripts de R1 : mot de passe toujours demandé, jamais lu dans un fichier
    assert config.get_arcgis_credentials(ask_password=True) == ("https://supcom.maps.arcgis.com", "ines", "saisi")
    assert len(prompts) == 1
