"""
Score de priorité CityFix-AI (charte du projet), fonctions pures sans ArcGIS.

score = 100 × (0,40·G + 0,25·P + 0,20·H + 0,15·A)
- G : gravité 1/2/3 (champ unique gravite) -> 0,33 / 0,66 / 1
- P : proximité école ou hôpital (1 sous 200 m, 0 au-delà de 1000 m, linéaire entre)
- H : hotspot (0 ou 1)
- A : ancienneté, jours / 30, maximum 1
"""

import logging

import numpy as np
import pandas as pd

from src.config import COLUMNS, CREATION_DATE, FIELDS
from src.data.preprocessing import is_missing as _is_missing
from src.data.preprocessing import open_mask, report_dates, to_utc_timestamp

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


def effective_gravity(df, empty_gravity=None):
    """Gravité utilisée pour le score : gravite, ou empty_gravity là où elle est vide (jamais écrite)."""
    col = FIELDS["gravite"]
    values = pd.to_numeric(df[col], errors="coerce") if col in df.columns else pd.Series(np.nan, index=df.index)
    return values if empty_gravity is None else values.fillna(empty_gravity)


def score_dataframe(df, now=None, empty_gravity=None):
    """
    Ajoute la colonne score_priorite au DataFrame (copie), avec la gravité du champ gravite.

    Seuls les signalements ouverts (statut <> RESOLU) sont recalculés ;
    les signalements résolus gardent leur valeur existante.
    empty_gravity : gravité utilisée DANS LE CALCUL quand gravite est vide (le pipeline passe
    gravite_fallback pour les gravités en attente de l'IA) ; la colonne gravite n'est jamais
    modifiée. None : une gravité vide est traitée comme 1, avec un avertissement.
    Âge A : date_signalement, ou CreationDate si elle est vide (journalisé) ; date_signalement
    n'est jamais modifiée.
    """
    # Même instant de référence pour toutes les lignes
    now = pd.Timestamp.now(tz="UTC") if now is None else to_utc_timestamp(now)

    df = df.copy()
    col = FIELDS["score_priorite"]
    if col not in df.columns:
        df[col] = np.nan
    df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)

    mask = open_mask(df)
    if not mask.any():
        return df

    gravity = effective_gravity(df, empty_gravity)
    gravity = gravity.astype(object).where(gravity.notna(), None)    # vide -> None (traité comme 1)
    dates, fallback = report_dates(df)
    _log_creation_date_fallback(df, fallback & mask)

    df.loc[mask, col] = [
        priority_score(
            gravity[index],
            df.at[index, FIELDS["dist_ecole_m"]] if FIELDS["dist_ecole_m"] in df.columns else None,
            df.at[index, FIELDS["dist_hopital_m"]] if FIELDS["dist_hopital_m"] in df.columns else None,
            df.at[index, FIELDS["hotspot"]] if FIELDS["hotspot"] in df.columns else None,  # absent -> H = 0
            dates[index],
            now,
        )
        for index in df.index[mask]
    ]
    return df


def _log_creation_date_fallback(df, used):
    """Journalise les signalements dont l'âge vient de CreationDate (date_signalement vide)."""
    if not used.any():
        return
    oid = COLUMNS["objectid"]
    ids = df.loc[used, oid].tolist() if oid in df.columns else df.index[used].tolist()
    logger.info("Âge : date_signalement vide pour %d signalement(s) ouvert(s), %s utilisée "
                "(jamais écrite dans date_signalement) : objectid %s",
                len(ids), CREATION_DATE, ", ".join(str(i) for i in ids[:20]) + (" ..." if len(ids) > 20 else ""))


def sort_by_priority(df, empty_gravity=None):
    """
    Signalements triés par priorité (copie) : score décroissant ; égalité -> gravité décroissante
    (même gravité que le score), puis signalement le plus ancien (date_signalement, sinon
    CreationDate), puis plus petit objectid. Valeurs vides en dernier.
    Utilisé pour le top 10 du résumé et la sélection de la tournée.
    """
    dates, _ = report_dates(df)
    keys = pd.DataFrame({
        "_score": pd.to_numeric(df[FIELDS["score_priorite"]], errors="coerce"),
        "_gravite": effective_gravity(df, empty_gravity),
        "_date": dates,
        "_oid": df[COLUMNS["objectid"]] if COLUMNS["objectid"] in df.columns else pd.Series(df.index, index=df.index),
    }, index=df.index)
    order = keys.sort_values(["_score", "_gravite", "_date", "_oid"],
                             ascending=[False, False, True, True], na_position="last", kind="mergesort").index
    return df.loc[order]
