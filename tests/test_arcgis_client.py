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

from src.config import COLUMNS, CONFIG, FIELDS
from src.gis import arcgis_client as client
from src.gis.spatial_analysis import fill_spatial

UTC = timezone.utc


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


@pytest.mark.parametrize("logical", ["statut", "date_resolution", "gravite", "categorie"])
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
    assert result == {"success": 0, "failure": 0, "skipped": 1, "errors": []}
    assert layer.events == []


def test_update_reports_requires_objectid(tmp_path):
    with pytest.raises(ValueError):
        client.update_reports(FakeLayer(), [{FIELDS["score_priorite"]: 1.0}], backup_dir=tmp_path)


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


def test_esri_polygon_with_hole():
    outer = [[0, 0], [0, 10], [10, 10], [10, 0], [0, 0]]   # sens horaire (Esri : extérieur)
    hole = [[2, 2], [4, 2], [4, 4], [2, 4], [2, 2]]
    polygon = client._esri_polygon_to_shapely({"rings": [outer, hole]})
    assert polygon.area == pytest.approx(100 - 4)


def test_fetch_reference_polygons_work_with_fill_spatial(monkeypatch):
    name = CONFIG["reference_name_field"]
    ring = [[10.15, 36.84], [10.15, 36.92], [10.24, 36.92], [10.24, 36.84], [10.15, 36.84]]
    layer = FakeLayer([FakeFeature({"OBJECTID": 1, name: "Ariana Centre"}, {"rings": [ring]})],
                      geometry_type="esriGeometryPolygon",
                      fields=[("OBJECTID", "esriFieldTypeOID"), (name, "esriFieldTypeString")])
    monkeypatch.setattr(client, "find_layer_by_title", lambda gis, title: layer)

    quartiers = client.fetch_reference(gis=None, title="quartiers")
    reports = pd.DataFrame({FIELDS["quartier"]: [None], COLUMNS["lat"]: [36.88], COLUMNS["lon"]: [10.20]})
    ecoles = pd.DataFrame({COLUMNS["lat"]: [36.88], COLUMNS["lon"]: [10.21]})

    out = fill_spatial(reports, quartiers, ecoles, ecoles)
    assert out.loc[0, FIELDS["quartier"]] == "Ariana Centre"


def test_fetch_reference_polygons_require_name_field(monkeypatch):
    layer = FakeLayer([], geometry_type="esriGeometryPolygon", fields=[("OBJECTID", "esriFieldTypeOID")])
    monkeypatch.setattr(client, "find_layer_by_title", lambda gis, title: layer)
    with pytest.raises(LookupError):
        client.fetch_reference(gis=None, title="quartiers")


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
    def __init__(self, results_by_scope):
        group = type("Group", (), {"id": "g1"})()
        me = type("Me", (), {"username": "me", "groups": [group]})()
        self.users = type("Users", (), {"me": me})()
        self.results_by_scope = results_by_scope
        self.content = self

    def search(self, query, item_type=None, max_items=None):
        scope = query.split(" AND ")[-1]
        return self.results_by_scope.get(scope, [])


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


# ---------- Connexion ----------

def test_connect_wrong_password_is_clear_and_hidden(monkeypatch):
    secret = "Sup3r-secret!"
    monkeypatch.setattr(client, "get_arcgis_credentials", lambda: ("https://www.arcgis.com", "nour", secret))

    def fake_gis(url, username, password):
        raise Exception(f"Unable to generate token. Invalid username or password. ({password})")

    monkeypatch.setattr(client, "GIS", fake_gis)
    with pytest.raises(ConnectionError) as info:
        client.connect()
    assert "mot de passe incorrect" in str(info.value)
    assert secret not in str(info.value)
