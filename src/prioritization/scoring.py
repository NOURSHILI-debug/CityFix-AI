"""
Score de priorité CityFix-AI (charte du projet), fonctions pures sans ArcGIS.

score = 100 × (0,40·G + 0,25·P + 0,20·H + 0,15·A)
- G : gravité 1/2/3 -> 0,33 / 0,66 / 1
- P : proximité école ou hôpital (1 sous 200 m, 0 au-delà de 1000 m, linéaire entre)
- H : hotspot (0 ou 1)
- A : ancienneté, jours / 30, maximum 1
"""

import logging

import numpy as np
import pandas as pd

from src.config import CONFIG, FIELDS, GRAVITY_SOURCES
from src.data.preprocessing import open_mask, to_utc_timestamp

logger = logging.getLogger(__name__)

# Poids de la formule (charte)
W_GRAVITE = 0.40
W_PROXIMITE = 0.25
W_HOTSPOT = 0.20
W_ANCIENNETE = 0.15

# Valeur de G pour chaque gravité (charte : 0,33 / 0,66 / 1)
G_VALUES = {1: 0.33, 2: 0.66, 3: 1.0}

# Seuils de proximité, en mètres
DIST_PROCHE_M = 200     # en dessous : P = 1
DIST_LOIN_M = 1000      # au-dessus : P = 0

# Ancienneté maximale, en jours (A = 1 au-delà)
AGE_MAX_JOURS = 30


def _is_missing(value):
    """Vrai si la valeur est vide (None, NaN, NaT, pd.NA)."""
    try:
        return value is None or bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _to_int_or_none(value):
    """Convertit en entier si la valeur est un nombre entier, sinon None."""
    if _is_missing(value):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not number.is_integer():
        return None
    return int(number)


def g_component(gravite):
    """G : gravité 1/2/3 -> 0,33/0,66/1. Valeur vide ou invalide -> traitée comme 1."""
    value = _to_int_or_none(gravite)
    if value not in G_VALUES:
        logger.warning("Gravité invalide %r, traitée comme 1", gravite)
        value = 1
    return G_VALUES[value]


def p_component(dist_ecole_m, dist_hopital_m):
    """P : proximité, à partir de la plus petite distance connue (école ou hôpital)."""
    distances = [float(d) for d in (dist_ecole_m, dist_hopital_m) if not _is_missing(d)]
    if not distances:
        return 0.0

    distance = min(distances)
    if distance <= DIST_PROCHE_M:
        return 1.0
    if distance >= DIST_LOIN_M:
        return 0.0
    # Interpolation linéaire entre 200 m (1) et 1000 m (0)
    return (DIST_LOIN_M - distance) / (DIST_LOIN_M - DIST_PROCHE_M)


def a_component(date_signalement, now=None):
    """
    A : ancienneté = jours / 30, entre 0 et 1.

    date_signalement et now : datetime UTC, Timestamp ou millisecondes epoch.
    now vide -> heure actuelle (UTC).
    """
    date = to_utc_timestamp(date_signalement)
    if date is None:
        logger.warning("Date de signalement vide, ancienneté A = 0")
        return 0.0

    now = pd.Timestamp.now(tz="UTC") if now is None else to_utc_timestamp(now)
    days = (now - date).total_seconds() / 86400
    # Jamais négatif (date dans le futur), jamais plus de 1
    return min(max(days / AGE_MAX_JOURS, 0.0), 1.0)


def priority_score(gravite, dist_ecole_m, dist_hopital_m, hotspot, date_signalement, now=None):
    """Score de priorité entre 0 et 100, arrondi à 0,1."""
    g = g_component(gravite)
    p = p_component(dist_ecole_m, dist_hopital_m)
    h = 1.0 if _to_int_or_none(hotspot) == 1 else 0.0
    a = a_component(date_signalement, now)

    score = 100 * (W_GRAVITE * g + W_PROXIMITE * p + W_HOTSPOT * h + W_ANCIENNETE * a)
    return round(min(max(score, 0.0), 100.0), 1)


def pick_gravity(row, source):
    """
    Choisit la gravité utilisée pour G.

    - citizen : gravité saisie par le citoyen ;
    - ai      : gravité IA, ou citoyenne si l'IA est vide ;
    - max     : la plus grande des deux gravités valides.
    """
    citizen = row.get(FIELDS["gravite"])
    if source == "citizen":
        return citizen

    ai = row.get(FIELDS["gravite_ia"])  # None si le champ n'existe pas encore
    if source == "ai":
        return citizen if _is_missing(ai) else ai

    if source == "max":
        values = [_to_int_or_none(v) for v in (citizen, ai)]
        values = [v for v in values if v in G_VALUES]
        return max(values) if values else citizen

    raise ValueError(f"Source de gravité inconnue : {source!r} ({', '.join(GRAVITY_SOURCES)})")


def score_dataframe(df, now=None, gravity_source=None):
    """
    Ajoute la colonne score_priorite au DataFrame (copie).

    Seuls les signalements ouverts (statut <> RESOLU) sont recalculés ;
    les signalements résolus gardent leur valeur existante.
    """
    if gravity_source is None:
        gravity_source = CONFIG["gravity_source"]
    if gravity_source not in GRAVITY_SOURCES:
        raise ValueError(f"gravity_source invalide : {gravity_source!r}")

    # Même instant de référence pour toutes les lignes
    now = pd.Timestamp.now(tz="UTC") if now is None else to_utc_timestamp(now)

    df = df.copy()
    col = FIELDS["score_priorite"]
    if col not in df.columns:
        df[col] = np.nan
    df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)

    mask = open_mask(df)
    if mask.any():
        df.loc[mask, col] = df.loc[mask].apply(
            lambda row: priority_score(
                pick_gravity(row, gravity_source),
                row.get(FIELDS["dist_ecole_m"]),
                row.get(FIELDS["dist_hopital_m"]),
                row.get(FIELDS["hotspot"]),  # absent -> H = 0 (v0 de la charte)
                row.get(FIELDS["date_signalement"]),
                now,
            ),
            axis=1,
        )
    return df
