"""What the measures of Part II read of one explained fitted model, from its contributions."""

import numpy as np

from epf.shared.information_sets import information, series_column
from epf.shared.shared.saved_explanations.contributions import contributions
from epf.shared.shared.dependence_groups import present
from epf.shared.shared.saved_explanations.group_members import members
from epf.shared.groups.group_order import ordered

# El grup del preu del dia abans, i les seves hores 22 a 24, 21 a 23 comptades des de
# 0: el vespre que Uniejewski et al. (2016) troben més triat que l'hora mateixa.
_PRICE = series_column.column(information.PRICE, 1)
_LATE_HOURS = [21, 22, 23]


def _importances(values, groups):
    """Torna la importància de cada columna i la de cada grup, la seva part del total.

    És la mitjana del valor absolut de les contribucions, en part del total com la
    donen Pesenti i O'Sullivan (2026), de manera que la d'una columna i la d'un grup es
    llegeixen igual. La d'un grup suma les contribucions de les seves columnes abans de
    prendre-la, com Pesenti i O'Sullivan (2025). Es calcula en `float64`.
    """
    values = np.asarray(values, dtype=np.float64)
    by_column = np.abs(values).mean(axis=0)
    names = list(dict.fromkeys(groups))
    by_group = np.array(
        [np.abs(values[:, groups == name].sum(axis=1)).mean() for name in names]
    )
    return by_column / by_column.sum(), dict(
        zip(names, by_group / by_group.sum(), strict=True)
    )


def _slope(model, values, name):
    """Torna el pendent per GW de la contribució del grup `name` contra el seu valor."""
    from epf.shared.shared.saved_explanations.contribution_line import line

    return line(model, values, name)[0]


def _strengths(model):
    """Torna la força de cada grup amb cada sèrie amb panell a les interaccions.

    De cada sèrie, la mitjana del valor absolut de la suma de les interaccions de les
    columnes de cada altre grup amb la seva, el doble, com la dibuixa la figura: SHAP
    reparteix la d'un parell a parts iguals entre les seves dues columnes.
    """
    groups = model["groups"]
    interactions = np.asarray(model["interactions"], dtype=np.float64)
    found = {}
    for name in present(model):
        (j,) = members(model, name)
        found[name] = {
            other: float(
                np.abs(2 * interactions[:, j, groups == other].sum(axis=1)).mean()
            )
            for other in ordered(dict.fromkeys(groups))
            if other != name
        }
    return found


def summarised(model, selection=False):
    """Torna el que les mesures llegeixen d'un model ajustat obert.

    `None` si no té cap contribució. Si no, la part de cada grup en la importància,
    `shares`, en l'ordre d'`ordered`; el pendent per GW de cada grup amb panell,
    `slopes`; i la unitat de les contribucions, `unit`. Amb `selection`, les columnes,
    `columns`, i si les contribucions de cada una a cada hora prevista no són totes
    zero, `selected`, `(24, columnes)`. D'un fitxer amb interaccions, `strengths`,
    `partners`. La contribució absoluta mitjana de cada grup, `magnitudes`, i la de cada
    fila, `rows`, `(files, grups)`. Amb les 24 hores del preu del dia abans, la seva
    contribució absoluta mitjana a cada hora prevista, a la mateixa hora, `own_hour`, i
    de mitjana a les de `_LATE_HOURS`, `late_evening`.
    """
    from epf.shared.calendar.hours_per_day import HOURS_PER_DAY

    values = contributions(model)
    if not np.any(values):
        return None
    groups = model["groups"]
    _, shares = _importances(values, groups)
    names = ordered(shares)
    every = np.asarray(values, dtype=np.float64)
    rows = np.stack([every[:, groups == name].sum(axis=1) for name in names], axis=1)
    found = {
        "shares": {name: float(shares[name]) for name in names},
        "slopes": {name: _slope(model, values, name) for name in present(model)},
        "unit": str(model["unit"]),
        "magnitudes": dict(zip(names, np.abs(rows).mean(axis=0).tolist(), strict=True)),
        "rows": rows,
    }
    if np.sum(groups == _PRICE) == HOURS_PER_DAY:
        hours = np.arange(len(every)) % HOURS_PER_DAY
        # A cada hora prevista, de cada hora del preu.
        heat = np.array(
            [
                np.abs(every[hours == hour][:, members(model, _PRICE)]).mean(axis=0)
                for hour in range(HOURS_PER_DAY)
            ]
        )
        found["own_hour"] = np.diag(heat)
        found["late_evening"] = heat[:, _LATE_HOURS].mean(axis=1)
    if selection:
        hours = np.tile(np.arange(HOURS_PER_DAY), len(values) // HOURS_PER_DAY)
        found["columns"] = [str(column) for column in model["columns"]]
        found["selected"] = np.array(
            [
                np.any(values[hours == hour] != 0, axis=0)
                for hour in range(HOURS_PER_DAY)
            ]
        )
    if "interactions" in model:
        found["partners"] = _strengths(model)
    return found


def counter_share(model, counter):
    """Torna la part de la columna `counter` en la importància de les d'un model."""
    by_column, _ = _importances(contributions(model), model["groups"])
    return float(by_column[list(model["columns"]).index(counter)])
