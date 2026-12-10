# CityFix-AI: project memory

ArcGIS Online prototype for urban incident reporting in **Ariana Ville + Raoued (Tunisia)**.
A citizen report with a photo is classified by AI, gets a priority score, and appears on a map and a dashboard.
Charter: `docs/Charte_CityFix_AI.pdf`. University project (TER IDS).

## Team / roles
| Role | Who | Scope |
|---|---|---|
| R1 | Ines | Data: layers, schema, `quartier` and distance fields |
| R2 | Sourour | Collection: Survey123 form, Field Maps |
| R3 | Nesrine | AI: `classify.py`, model, evaluation |
| R4 | Nour (this branch) | Analysis & pipeline: scoring, hotspots, routing, automation |
| R5 | Amine | Lead; Web Map & dashboard |

Branch `feature/R4-analysis`, created from `origin/feature/R3-ai-module`.
**Do NOT modify R3's files**: `classify.py`, `docs/R3/`, `results/R3/training/`, `results/R3/evaluation/`,
and the dataset scripts (`scripts/merge_datasets.py`, `validate_dataset.py`, `analyze_box_errors.py`,
`fix_dataset_boxes.py`, `inspect_*.py`).
Model weights: `results/R3/weights/best_v2.pt` (git-ignored, **never commit**).

## ArcGIS layers
- Organisation: **https://supcom.maps.arcgis.com** (`ARCGIS_URL` in `.env`).
- **One central editable hosted layer** `signalements_cityfix`, item ID `c152c15341d844808844a03305f969c2`, with photo attachments.
  Owner: Ines (write rights). The item ID can be overridden by `ARCGIS_ITEM_ID` in `.env`, itself overridden by
  `--item-id` (`run_pipeline.py`, `check_arcgis.py`); resolved by `get_item_id()` in `src/config.py`.
- `signalements_public` is a **read-only view: never write to it**.
- Reference layers in the `CityFix` folder: `limites_zone`, `quartiers` (15 polygons),
  `ecoles`, `hopitaux` (points, with a 3 km margin around the zone). Found by `item_id`
  (`reference_layers` in fields.yaml), exact title as fallback.
- Each reference layer has a `name_field` (string, or list of candidates: first existing one wins, exact case
  first). `quartiers` has **no `nom` field**: its name field is `quartier` (confirmed with `check_arcgis.py`;
  `nom_ar` is the Arabic name). In DataFrames the name is always the `reference_name_column` (`nom`).

## Fields of `signalements_cityfix`
| Field | Type | Owner / notes |
|---|---|---|
| `categorie` | POTHOLE / ROAD_CRACK / WASTE | citizen |
| `description` | Text | citizen |
| `date_signalement`, `date_resolution` | Date, stored in UTC | citizen/R2; `date_signalement` may be EMPTY (Survey123), never written by R4 |
| `CreationDate` | Date, UTC (ArcGIS editor tracking, always filled) | read-only (`editor_tracking.creation_date`); fallback date for the age. For [SIM] points it is the bulk-load date (≥ 21 Nov 2026), not the report date |
| `categorie_ia` | same domain as `categorie` | R3/R4 |
| `confiance_ia` | Double 0–1 | R3/R4 |
| `gravite` | Integer 1–3 | the ONLY gravity field (no gravity question in the form). Filled by the pipeline only when empty, never overwritten |
| `score_priorite` | Double | R4 |
| `statut` | NOUVEAU / EN_COURS / RESOLU, default NOUVEAU | changed by field agents |
| `quartier` | Text | R1 |
| `dist_ecole_m`, `dist_hopital_m` | Double, metres | R1, computed in UTM 32N (EPSG:32632), rounded to 0.1 m |
| `hotspot` | Integer 0/1 | R4. REQUESTED |
| `ordre_tournee` | Integer | R4. REQUESTED |
| `taille_nid_de_poule`, `danger_usagers`, `type_dechets` | conditional citizen fields | citizen |

- Optional (REQUESTED) fields `hotspot`, `ordre_tournee`: code must work when they are missing.
- There is **no `gravite_ia` field** (final team decision, validated by R5): one gravity field, `gravite`.
- `quartier`, `dist_ecole_m`, `dist_hopital_m` are filled by R1's spatial join `scripts/R1/jointure_2_2.py`
  (task 2.2), run **BEFORE** `run_pipeline.py`. See "Spatial join (R1)" below.
- **Open report** = `statut <> 'RESOLU'`.
- **400 simulated points**: `description` starts with `[SIM]`. In ArcGIS SQL `[SIM]` is a character class,
  so the filter must be `description LIKE '_SIM] Signalement simule%'`.
- Charter lists "Graffitis et tags" as a category, but the layer domain is only POTHOLE / ROAD_CRACK / WASTE.

## Config: never hard-code field names
- `config/fields.yaml` is the single source of field names (logical → real; identical today), status values,
  SIM filter, item ID and owner, reference layers (item ID, title, name field), `protected_fields`,
  `fill_only_fields` (`[gravite]`), `gravite_fallback` (2), `editor_tracking` (`CreationDate`), CRS, hotspot params, depot.
- `get_arcgis_credentials` warns when `ARCGIS_URL` from `.env` differs from `arcgis.url` (supcom): an old `.env`
  copied from the first template still says `https://www.arcgis.com` (it works, but fix the `.env` line).
- Load it via `src/config.py`: `from src.config import CONFIG, FIELDS, COLUMNS, get_arcgis_credentials`.
  Use `FIELDS["statut"]`, never the literal `"statut"`.
- Credentials: `.env` (template `.env.example`: `ARCGIS_URL=https://supcom.maps.arcgis.com`, `ARCGIS_USERNAME`,
  optional `ARCGIS_ITEM_ID`). URL fallback: `arcgis.url` in fields.yaml (supcom). If `ARCGIS_PASSWORD` is unset,
  `get_arcgis_credentials()` asks with `getpass`; `get_arcgis_credentials(ask_password=True)` / `connect(ask_password=True)`
  ALWAYS ask (R1's scripts: no password read from a file).
- `spatial_fill` (config, default `false`): whether the pipeline may fill empty quartier/distances itself (fallback).

## Dates
- All Python dates are **timezone-aware UTC**. ArcGIS returns dates as **epoch milliseconds in UTC**.

## AI: `classify.py` (R3, do not edit)
- `classify(photo_path)` returns a **LIST** of detections, possibly **empty**. Each detection is a dict with
  `categorie_ia`, `confiance_ia`, `gravite`, `bbox` (plus aliases `class_id`, `categorie`, `confiance`:
  **never write aliases to ArcGIS**). The pipeline must pick one detection per photo.
- The detection's `gravite` is the **AI** gravity. It goes into `gravite` **only when `gravite` is empty**; an existing
  value is **never overwritten** (the 400 [SIM] points keep theirs). `gravite_fallback` (2) is written **only when
  final**: no photo attachment at all, or the photo was analysed and has no detection. A photo NOT YET analysed
  (missing weights, `--limit`, failed download, any error) keeps `gravite` **EMPTY** ("gravité en attente de l'IA");
  its score uses `gravite_fallback` in the calculation only (never written). `confiance_ia` empty or 0 shows the
  gravity is not from the AI. Every filled gravity is logged (see the pipeline below).
  Cette gravité est estimée par l'IA (heuristique sur la taille de la boîte) et n'est pas validée : à préciser dans le rapport.
- Loads the YOLO model **at import** (slow, needs the weights) and writes an annotated image to
  `results/R3/predictions/` on each call (git-ignored). Raises `FileNotFoundError` if the photo is missing.
- Classes: ROAD_CRACK, POTHOLE, WASTE (identical to the layer domain). Test precision ≈ 66 %. The gravity heuristic (box area) is not validated.

## Priority score (charter)
`score = 100 × (0.40·G + 0.25·P + 0.20·H + 0.15·A)`
- G = 0.33 / 0.66 / 1.0 for `gravite` 1 / 2 / 3 (the single gravity field); invalid → treated as 1 with a
  warning. Empty: the pipeline calls `score_dataframe(..., empty_gravity=gravite_fallback)`, so a gravity still
  waiting for the AI counts as 2 in the score (never written); without `empty_gravity`, empty → 1 with a warning.
- P = 1 if min(dist_ecole_m, dist_hopital_m) ≤ 200, 0 if ≥ 1000, linear in between.
- H = hotspot (0/1). A = min(age_days / 30, 1); age from `date_signalement`, or `CreationDate` when it is empty
  (`report_dates`, logged with the objectids; `date_signalement` is never written). Both empty → A = 0 with a warning.
- Hotspots: DBSCAN on ALL open reports, `eps_m: 300`, `min_samples: 8`, `window_days: null` (config; **no time
  window**: the 400 [SIM] points have fixed dates, 21 Sep → 21 Nov 2026, so any window would empty the hotspots
  day by day before the demo; a positive number of days restores a window on `report_dates`).
  Chosen on 10 Dec 2026 on the real layer (eps 150–300 × min_samples 5–10 tested): the only setting that finds
  exactly R1's 4 urban hotspots: Ariana centre (Ettaamir I, ~53 reports), Ennasr / Riadh (Nasr 1 / Ennasr 2, ~42),
  El Ghazala (OSM quartiers Nkhilet / Jaafar: the "El Ghazela" polygon holds 1 report, ~32), route de Raoued
  (Jaafar / El Medina El Fadhla, ~27). Re-checked with no window (408 reports, 262 open): same 4 clusters, identical
  on 10 Dec 2026 and 1 Mar 2027; still 4 with min_samples 7–9 at eps 300, but eps 275 splits them into 6.
- Ties (many open reports share a score): `sort_by_priority` = score desc, then gravity desc (same effective gravity
  as the score: empty → `gravite_fallback`), then oldest report date (`report_dates`), then smallest objectid.
  Used by the summary top 10, the tour selection and `score_local.py`.
- Routing depot: Ariana city hall, approx. lat 36.8625, lon 10.1956 (to confirm). Routing and public portal are droppable if late (charter).

## Rules
- **Never edit** `statut`, `date_resolution` or citizen fields.
- `gravite` (`fill_only_fields`): written **only when empty**, never overwritten. Enforced twice: `compute_updates`
  raises if a non-empty value changes, and `update_reports` drops it when the layer's CURRENT value is not empty.
- With `spatial_fill: false` (default), `quartier`, `dist_ecole_m`, `dist_hopital_m` are **protected for the pipeline**:
  `compute_updates(..., extra_protected=...)` never sends them (raises if they changed) and
  `update_reports(..., extra_protected=...)` refuses them. Only R1's `jointure_2_2.py` writes them.
- **Always back up before writing** to ArcGIS (`data/backups/`, git-ignored).
- **Never print or log passwords.**
- Code style: simple Python, comments in French.

## Modules (R4)
- `src/config.py` helpers: `get_item_id`, `get_arcgis_credentials`, `reference_name_candidates`, `display_path`
  (path relative to the repo with `/`, for messages).
- `src/data/preprocessing.py`: `load_reports_local`, `to_utc_series`, `to_utc_timestamp` (datetime / Timestamp / epoch ms),
  `same_value(old, new)` (empty = empty, numbers to 1e-6; used to send only changed values),
  `report_dates(df)` → (UTC dates, fallback mask): `date_signalement`, else `CreationDate`; `convert_types` also
  converts `CreationDate` (CSV exports); `fetch_reports` converts every Esri date field, `CreationDate` included,
  `open_mask(df)` (statut <> RESOLU; an empty statut counts as open).
- `src/prioritization/scoring.py`: pure functions `g_component`, `p_component`, `a_component`, `priority_score`,
  `score_dataframe(df, now, empty_gravity=None)` (reads `gravite`; rescores open reports only; resolved keep their value),
  `effective_gravity`, `sort_by_priority(df, empty_gravity=None)` (tie-breaking, see Priority score).
  Weights are constants at the top.
- `src/gis/spatial_analysis.py`: `haversine_m`, `detect_hotspots` (DBSCAN haversine on open reports of the last
  `window_days`, `None` = no window, default = config via a sentinel; adds `hotspot` 0/1 and `cluster_id`, -1 = none),
  `hotspot_summary`,
  R1's method in ONE place: `compute_spatial(df, quartiers, ecoles, hopitaux)` recomputes quartier (containing
  polygon, else nearest) and both distances (UTM 32N, 0.1 m) for every located row, plus `hors_quartier`
  (`OUTSIDE_COLUMN`); `fill_spatial` (fills only EMPTY values, built on `compute_spatial`); `spatial_empty_mask`,
  `located_mask`, `SPATIAL_FIELDS`.
- Order: `detect_hotspots` → `score_dataframe` (the score reads the hotspot column).
- `src/gis/arcgis_client.py` (ArcGIS API for Python): `connect(ask_password=False)`, `get_layer(gis, item_id=None)`,
  `permission_message(error, command, preview_line)` (French view-only message shared by pipeline and R1 script),
  `first_layer(item)` (`item.layers` swallows load errors and returns `[]`, e.g. missing `six`: it re-runs
  `item._populate_layers()` and raises the real exception), `find_item_by_title` / `find_layer_by_title` (exact
  title, only the user's and their groups' items; error if 0 or >1), `get_reference_item` / `get_reference_layer`
  (by key of `reference_layers`: item_id, then title), `find_name_field`,
  `layer_field_names`, `count_features`, `fetch_reports` (out_sr 4326, UTC dates), `fetch_reference(gis, key)`
  (points → lat/lon; quartiers → shapely `geometry` column, usable directly by `fill_spatial`), `download_photo`,
  `count_reports_with_photos`, `backup_layer`, `update_reports`.
- `update_reports` refuses `protected_fields` (config) and views (`signalements_public`), drops fields missing from
  the layer with a warning, always backs up to `data/backups/` first, never overwrites a non-empty `fill_only_fields`
  value of the live layer, sends batches of 100 with `rollback_on_failure=False`. Permission error (403,
  "not authorized", "does not have permissions") → `WritePermissionError` at once, no retry. Returns
  `success`, `failure`, `skipped`, `errors`, `updated`, `not_overwritten` (`empty_result()` gives the empty shape).
- `scripts/check_arcgis.py`: READ-ONLY check of the live layer (fields vs config, counts, empty spatial fields,
  reference layers with their fields and chosen name field, photos). Never add writes to it.
- `tests/test_arcgis_client.py` uses fake layer objects: no network needed.
- `src/pipeline/pipeline.py` `run(...)` + CLI `scripts/run_pipeline.py` (flags: `--dry-run`, `--offline PATH`,
  `--limit N` = max photos sent to the AI, `--only-sim`/`--only-real`, `--item-id`,
  `--spatial-fill`/`--no-spatial-fill` = override `spatial_fill`):
  load → AI → gravity → spatial → hotspots → score → preview → send ONLY changed fields → gravity log → summary.
  Logs: console + `logs/pipeline.log`. `data/processed/pipeline_preview.csv` is ALWAYS written (column `champs_modifies`).
  - AI: reports with an image attachment AND (empty `categorie_ia` AND empty `confiance_ia`, OR empty `gravite` while
    the photo was classified earlier with a detection: re-analysed to get its gravity). No detection →
    `categorie_ia` None, `confiance_ia` 0, which marks the photo as done (never re-analysed). Best = max `confiance_ia`.
    `classify` is imported lazily, only if there is a photo; missing weights → warning, step skipped.
  - Gravity (`run_gravity_step(df, ai_gravity, photo_ids, now)`), EMPTY `gravite` only: best detection's gravity of
    this run (source `ia`); `gravite_fallback` (source `fallback`) only when final (no image attachment, or analysed
    with no detection, or a detection without usable gravity); otherwise left EMPTY and returned as `pending`
    (`output["gravity_pending"]`, summary line "Gravité en attente de l'IA"). Non-empty values are never touched.
  - Traceability (required by R5), `log_filled_gravity`: one line per filled gravity in `logs/pipeline.log`
    (logger `src.pipeline.gravite`, kept out of the console) and appended to `data/processed/gravite_remplie_log.csv`
    (header once): `horodatage_utc, objectid, gravite, source, confiance_ia, categorie_ia, resultat`
    (`resultat` = dry-run / hors-ligne / ecrit / non-ecrit). The summary prints the count per source.
  - Write refused (view-only account): the pipeline stops writing cleanly, logs one French message (view rights only,
    preview path, the owner Ines can run the script), no traceback; `output["permission_denied"]`, CLI exit code 1.
  - Spatial: with `spatial_fill: false` (default) and empty quartier/distances, only the warning
    "Lancez d'abord python scripts/R1/jointure_2_2.py --vides" (also in the summary; "(script introuvable …)" if
    missing); nothing written. `spatial_fill: true` / `--spatial-fill`: fallback `fill_spatial` on empty values.
  - Hotspot/score written for open reports only; resolved keep their values. Only fields existing in the source are written.
  - Offline mode never writes to ArcGIS (acts as dry-run); references = `data/sample/fake_*`;
    offline photos = `data/sample/photos/<objectid>.jpg|png`.
- `src/gis/tour.py` (no ArcGIS): intervention tour = top `tour_size` (10) by `sort_by_priority` among `tour_statuts`
  (config, default `[NOUVEAU]`: EN_COURS is already assigned to an agent). Order: nearest neighbour from the depot
  + 2-opt, closed loop, straight-line (haversine) distances, no road network. `ordre_tournee` = 1..n on the stops and
  CLEARED on every other row; written only if the field exists in the layer (optional field).
  GeoJSON exports ALWAYS produced (dry-run, offline, field missing): `data/processed/tournee_arrets.geojson`
  (numbered points) and `data/processed/tournee_itineraire.geojson` (depot → stops → depot line, `longueur_km`).
- Every pipeline run also writes `data/processed/hotspots.geojson` (`export_hotspots` in spatial_analysis, from
  `hotspot_summary`): one centroid point per cluster with cluster_id, nb_signalements, categorie_dominante,
  score_moyen, quartier_principal; an empty FeatureCollection when there are 0 hotspots.
- Shared helpers: `json_value` (preprocessing) and `write_geojson` (spatial_analysis) for all GeoJSON exports.
- `src/ai/classification.py` (R4, wraps R3's model without editing it): `load_classify()` (lazy import, None + warning
  if the weights are missing), `pick_best_detection`, `annotated_image_path` (`results/R3/predictions/<stem>_prediction.jpg`).
  Used by the pipeline and the evaluation.
- `src/ai/evaluation.py` + `scripts/eval_real_photos.py --photos data/real_photos/ [--labels ...]`: evaluates R3's model
  on real photos. Labels CSV `filename, true_categorie, my_gravite` (`,` or `;`, UTF-8 or Windows-1252 from Excel);
  if missing, a template is created and the script stops. Warns when the smaller side is < 640 px (training size).
  Outputs `data/processed/eval_real_photos.csv` and `eval_real_photos.md` (French report for R3); the model's
  gravity is the column `gravite_predite`, compared with `my_gravite`.
  Correct = best detection has the true category (no detection = wrong). `data/real_photos/` is git-ignored.
  - `--from-layer [--item-id ID]` (READ-ONLY, never writes to ArcGIS): `src/ai/layer_photos.py`
    `download_layer_photos(layer, dest_dir)` takes the real (non-[SIM]) reports with an image attachment, saves the
    first image as `<objectid>.jpg` (JPEG copied as-is to keep EXIF orientation, other formats converted), writes
    `labels.csv` with `true_categorie` = the citizen's `categorie` (unverified) and `my_gravite` EMPTY (the layer's
    `gravite` comes from the AI or the fallback: comparing it would be circular); an existing `labels.csv` is renamed
    `labels_<UTC>.csv.bak`, never overwritten. `--labels` is refused with `--from-layer`. ArcGIS is imported only in
    this mode. Then the same evaluation runs with `source=` → report "de la couche": source counts, failed
    downloads, no-detection list by objectid, photo table (objectid, citizen category, AI, confidence, gravity IA,
    annotated image path), and "Observations : pourquoi les détections échouent" (dominant error, photo size /
    Survey123 upload size, no-detection or confidence < 0.5 with probable causes + unverified citizen category).
  - Without `my_gravite`, the 3rd observation is about missing detections instead of gravity.
- Shared [SIM] filters: `sim_where(only_sim, only_real)` (SQL, `arcgis_client`) and `sim_mask(df, ...)` (pandas,
  `preprocessing`), used by the pipeline and `layer_photos`.
- `data/sample/photos/` (local offline test photos) is git-ignored: never commit photos.
- Tests: `pytest` from the repo root (`pytest.ini` sets `pythonpath = .`).

## Spatial join (R1): `scripts/R1/jointure_2_2.py`
- Task 2.2 of R1 (Ines), behaviour from R1's report; reuses `compute_spatial`, `arcgis_client`, config (no duplicated
  logic). Reads every report, writes ONLY `quartier`, `dist_ecole_m`, `dist_hopital_m`, only the values that change.
  References `quartiers` (name field `quartier`), `ecoles`, `hopitaux` by item ID.
- Options: `--apercu` (read-only: count of reports that would change + first 10 rows objectid / current / new;
  writes nothing), no option (recompute ALL reports), `--vides` (reports with at least one of the 3 fields empty,
  and only those empty fields; existing values kept). `--apercu` combines with `--vides`.
- Password always asked with getpass (`connect(ask_password=True)`); backup via `update_reports`; view-only →
  `permission_message`, exit 1. Summary: reports read / updated, outside every quartier (nearest used),
  median and max of each distance. Core testable function: `plan_join(reports, quartiers, ecoles, hopitaux, only_empty)`.
- Tests: `tests/test_R1_jointure.py` (loads the script with importlib, fake layer).

## Offline mode
- `python scripts/make_fake_export.py` → `data/sample/fake_reports.csv` (150 reports), `fake_ecoles.csv`,
  `fake_hopitaux.csv`, `fake_quartiers.geojson` (versioned, fictitious data).
- `src.data.preprocessing.load_reports_local(path)` reads a CSV/GeoJSON export → DataFrame with real field names
  + `objectid`, `lat`, `lon`, UTC dates.
- `python scripts/score_local.py` → hotspots + scores on the sample, writes `data/processed/scored.csv` (git-ignored).

## Environment
- Windows, Python 3.13, venv in `.venv/`: `.venv\Scripts\python.exe -m pip install -r requirements.txt`.
- Run from the repo root so `src` and `classify` are importable.
- Git-ignored: `.env`, `data/processed/`, `data/backups/`, `logs/`, `results/R3/predictions/`, `*.pt`.
