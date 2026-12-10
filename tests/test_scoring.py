"""Tests du score de priorité (src/prioritization/scoring.py)."""

import logging
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from src.config import CONFIG, FIELDS
from src.prioritization.scoring import (
    a_component,
    g_component,
    p_component,
    priority_score,
    score_dataframe,
)

# Instant de référence fixe : tests reproductibles
NOW = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
STATUS = CONFIG["status"]


def days_ago(days):
    return NOW - timedelta(days=days)


# ---------- G : gravité ----------

@pytest.mark.parametrize("gravite, expected", [(1, 0.33), (2, 0.66), (3, 1.0), (2.0, 0.66)])
def test_g_valid_values(gravite, expected):
    assert g_component(gravite) == expected


@pytest.mark.parametrize("gravite", [None, np.nan, pd.NA, 0, 4, 2.5, "abc"])
def test_g_invalid_treated_as_1_with_warning(gravite, caplog):
    with caplog.at_level(logging.WARNING):
        assert g_component(gravite) == 0.33
    assert "Gravité invalide" in caplog.text


# ---------- P : proximité ----------

@pytest.mark.parametrize("distance, expected", [(200, 1.0), (1000, 0.0), (600, 0.5), (50, 1.0), (3000, 0.0)])
def test_p_thresholds(distance, expected):
    assert p_component(distance, distance) == pytest.approx(expected)


def test_p_uses_smallest_distance():
    assert p_component(900, 600) == pytest.approx(0.5)


def test_p_one_null_distance():
    assert p_component(None, 600) == pytest.approx(0.5)
    assert p_component(150.0, np.nan) == 1.0


def test_p_both_null():
    assert p_component(None, None) == 0.0
    assert p_component(np.nan, pd.NA) == 0.0


# ---------- A : ancienneté ----------

@pytest.mark.parametrize("days, expected", [(0, 0.0), (15, 0.5), (45, 1.0)])
def test_a_age_with_all_date_types(days, expected):
    date = days_ago(days)
    epoch_ms = int(date.timestamp() * 1000)
    assert a_component(date, NOW) == pytest.approx(expected)
    assert a_component(pd.Timestamp(date), NOW) == pytest.approx(expected)
    assert a_component(epoch_ms, NOW) == pytest.approx(expected)


def test_a_never_negative_for_future_date():
    assert a_component(NOW + timedelta(days=2), NOW) == 0.0


def test_a_empty_date_gives_zero():
    assert a_component(None, NOW) == 0.0


# ---------- Score complet ----------

def test_score_maximum_is_exactly_100():
    # G = 1, P = 1, H = 1, A = 1
    assert priority_score(3, 50, 2000, 1, days_ago(45), NOW) == 100.0


def test_score_minimum():
    # G = 0,33 (gravité 1), P = 0, H = 0, A = 0 -> 100 × 0,40 × 0,33 = 13,2
    assert priority_score(1, 5000, 5000, 0, NOW, NOW) == 13.2
    assert priority_score(1, None, None, None, NOW, NOW) == 13.2


def test_score_intermediate_rounded_to_one_decimal():
    # 100 × (0,40 × 0,66 + 0,25 × 0,5 + 0 + 0,15 × 0,5) = 46,4
    assert priority_score(2, 600, None, 0, days_ago(15), NOW) == 46.4


def test_score_invalid_gravity_treated_as_1(caplog):
    with caplog.at_level(logging.WARNING):
        assert priority_score(None, 5000, 5000, 0, NOW, NOW) == 13.2
        assert priority_score(9, 5000, 5000, 0, NOW, NOW) == 13.2
    assert "Gravité invalide" in caplog.text


# ---------- Score sur un DataFrame ----------

def make_reports():
    return pd.DataFrame({
        FIELDS["statut"]: [STATUS["new"], STATUS["in_progress"], STATUS["resolved"], STATUS["resolved"]],
        FIELDS["gravite"]: [3, 1, 3, 3],
        FIELDS["dist_ecole_m"]: [50.0, 5000.0, 50.0, 50.0],
        FIELDS["dist_hopital_m"]: [np.nan] * 4,
        FIELDS["hotspot"]: [1, 0, 1, 1],
        FIELDS["date_signalement"]: [days_ago(45), NOW, days_ago(45), days_ago(45)],
        FIELDS["score_priorite"]: [np.nan, 99.9, 42.0, np.nan],
    })


def test_resolved_rows_not_rescored():
    df = make_reports()
    scores = score_dataframe(df, NOW)[FIELDS["score_priorite"]].tolist()

    assert scores[0] == 100.0      # ouvert : calculé
    assert scores[1] == 13.2       # ouvert : recalculé malgré l'ancienne valeur
    assert scores[2] == 42.0       # résolu : valeur existante gardée
    assert np.isnan(scores[3])     # résolu sans score : reste vide
    # Le DataFrame d'origine n'est pas modifié
    assert np.isnan(df[FIELDS["score_priorite"]].iloc[0])


def test_score_dataframe_without_optional_columns():
    # Pas de colonnes hotspot ni score_priorite : H = 0, la colonne est créée
    df = make_reports().drop(columns=[FIELDS["hotspot"], FIELDS["score_priorite"]])
    scores = score_dataframe(df, NOW)[FIELDS["score_priorite"]]
    assert scores.iloc[0] == 80.0  # 100 × (0,40 + 0,25 + 0 + 0,15)
    assert scores.iloc[2:].isna().all()


def test_score_dataframe_empty_gravity_in_calculation_only(caplog):
    df = make_reports()
    df[FIELDS["gravite"]] = pd.array([None, 1, 3, 3], dtype="Int64")

    # Gravité vide comptée 2 dans le calcul : 100 × (0,40 × 0,66 + 0,25 + 0,20 + 0,15) = 86,4
    scored = score_dataframe(df, NOW, empty_gravity=2)
    assert scored[FIELDS["score_priorite"]].iloc[0] == 86.4
    assert pd.isna(scored[FIELDS["gravite"]].iloc[0])          # jamais écrite

    # Sans empty_gravity : traitée comme 1, avec un avertissement
    with caplog.at_level(logging.WARNING):
        assert score_dataframe(df, NOW)[FIELDS["score_priorite"]].iloc[0] == 73.2
    assert "Gravité invalide" in caplog.text


def test_score_dataframe_uses_gravite_field():
    # Même signalement, seule la gravité change : G = 0,33 -> 1 (écart 100 × 0,40 × 0,67 = 26,8)
    df = make_reports()
    df[FIELDS["gravite"]] = 1
    low = score_dataframe(df, NOW)[FIELDS["score_priorite"]].iloc[0]
    df[FIELDS["gravite"]] = 3
    high = score_dataframe(df, NOW)[FIELDS["score_priorite"]].iloc[0]
    assert (low, high) == (73.2, 100.0)
