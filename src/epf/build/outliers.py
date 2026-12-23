"""L'estudi d'outliers d'una sèrie: com s'allunya cada valor dels seus veïns.

L'informe no refusa res i no porta cap llindar.
"""

import numpy as np
import pandas as pd

from epf.shared.look import figure
from epf.shared import paths
from epf.shared.calendar.hours_per_day import HOURS_PER_DAY

# Veïns d'un valor, a cada costat: les hores adjacents de la sèrie cronològica, un dia
# centrat en l'hora, i la mateixa hora dels dies del voltant, cada dia de la setmana un
# cop a cada costat.
_HOUR_HALF_WIDTH = 12
_DAY_HALF_WIDTH = 7

# Les puntuacions més altes que es desen de cada neighbourhood; no és cap llindar.
_HIGHEST = 100

# On l'eix de les puntuacions passa de lineal a logarítmic: la majoria són inferiors a
# 10 i les més altes arriben als milers.
_LINEAR_UP_TO = 1

# La mida de les puntuacions marcades, la d'un punt d'una capa que no és densa.
_MARK_SIZE = figure.MARKER_SIZE

# L'alçada de la figura, en mm, i fins on arriba l'eix de les puntuacions de cada
# panell, en vegades la seva puntuació més alta.
_HEIGHT = 91
_AXIS_TOP = 1.5

# El nom de la taula i de la figura de l'estudi d'una sèrie, sense l'extensió.
_OUTLIERS = "outliers_{series}"


def _window_median_mad(values, half_width):
    """Torna la mediana i la MAD de la finestra centrada en cada valor.

    La finestra té `half_width` valors a cada costat, i els extrems, sense finestra
    completa, valen NaN.
    """
    from numpy.lib.stride_tricks import sliding_window_view

    values = np.asarray(values, dtype=float)
    windows = sliding_window_view(values, 2 * half_width + 1)
    median = np.median(windows, axis=-1)
    mad = np.median(np.abs(windows - median[:, None]), axis=-1)
    edge = np.full(half_width, np.nan)
    return np.concatenate([edge, median, edge]), np.concatenate([edge, mad, edge])


def _hampel_score(values, half_width):
    """Torna la distància de cada valor a la mediana de la seva finestra, en MADs.

    Una finestra de MAD zero puntua 0, i els extrems sense finestra completa, NaN.
    """
    values = np.asarray(values, dtype=float)
    median, mad = _window_median_mad(values, half_width)
    distance = np.abs(values - median)
    score = np.divide(distance, mad, out=np.zeros_like(distance), where=mad > 0)
    score[np.isnan(median)] = np.nan
    return score


def _highest(scores):
    """Torna les posicions de les `_HIGHEST` puntuacions més altes, sense les NaN.

    Són posicions de `scores` aplanat, de la puntuació més baixa a la més alta.
    """
    flat = np.nan_to_num(scores.ravel(), nan=-np.inf)
    return np.argsort(flat)[-_HIGHEST:]


def report(name, frame):
    """Puntua cada valor d'una sèrie contra els seus veïns i en desa les més altes.

    De cada neighbourhood, les hores adjacents de la sèrie cronològica, `hours`, i la
    mateixa hora dels dies del voltant, `days`, desa les `_HIGHEST` puntuacions més
    altes a `outliers_<sèrie>.csv`, a la carpeta de la sèrie, que ja hi ha de ser, cada
    una amb el valor i la mediana i la MAD de la seva finestra. Torna totes les
    puntuacions de cada neighbourhood, en dies per hores, per dibuixar-les.
    """
    values = frame.to_numpy().ravel()
    by_hours = _hampel_score(values, _HOUR_HALF_WIDTH).reshape(frame.shape)
    by_days = np.column_stack(
        [
            _hampel_score(frame[column].to_numpy(), _DAY_HALF_WIDTH)
            for column in frame.columns
        ]
    )
    hour_median, hour_mad = _window_median_mad(values, _HOUR_HALF_WIDTH)
    day_parts = [
        _window_median_mad(frame[column].to_numpy(), _DAY_HALF_WIDTH)
        for column in frame.columns
    ]
    views = (
        ("hours", by_hours, hour_median, hour_mad),
        (
            "days",
            by_days,
            np.column_stack([part[0] for part in day_parts]).ravel(),
            np.column_stack([part[1] for part in day_parts]).ravel(),
        ),
    )
    days = frame.index.repeat(HOURS_PER_DAY).strftime("%Y-%m-%d")
    hours = np.tile(np.arange(HOURS_PER_DAY), len(frame))
    rows = []
    for view, scores, median, mad in views:
        marks = _highest(scores)
        marks = marks[np.argsort(-scores.ravel()[marks], kind="stable")]
        rows.append(
            pd.DataFrame(
                {
                    "neighbourhood": view,
                    "day": days[marks],
                    "hour": hours[marks],
                    "value": values[marks],
                    "median": median[marks],
                    "mad": mad[marks],
                    "score": scores.ravel()[marks],
                }
            )
        )
    pd.concat(rows).to_csv(
        paths.DATA_FIGURES / name / f"{_OUTLIERS.format(series=name)}.csv",
        index=False,
        lineterminator="\n",
        encoding="utf-8",
    )
    return by_hours, by_days


def _style(panel, title):
    """Dona a un panell el títol i l'escala vertical."""
    panel.title(title)
    panel.logarithmic(_LINEAR_UP_TO)


def draw(name, title, frame, by_hours, by_days):
    """Dibuixa les puntuacions d'outliers d'una sèrie a `outliers_<sèrie>.svg`.

    `title` és el nom de la sèrie a les figures. A la carpeta de la sèrie: les de les
    hores adjacents, `by_hours`, un dia per línia, i les de la mateixa hora dels dies
    del voltant, `by_days`, en el temps, amb les `_HIGHEST` més altes de cada
    neighbourhood en vermell.
    """
    from epf.shared.look import figure_labels, unit_label
    from epf.shared.calendar.calendar_columns import HOUR

    drawing = figure.canvas(2, 1, _HEIGHT)
    top, bottom = drawing.panels

    hours = np.arange(HOURS_PER_DAY)
    top.strokes(
        [np.column_stack([hours, day]) for day in by_hours],
        figure.OTHER_COLOUR,
        **figure.line_style(by_hours.size, overlapping=True),
    )
    top_marks = _highest(by_hours)
    top.points(
        top_marks % HOURS_PER_DAY,
        by_hours.ravel()[top_marks],
        size=_MARK_SIZE,
        colour=figure.MARK_COLOUR,
        on_top=True,
    )
    top.xlimits(0, HOURS_PER_DAY - 1)
    top.ylimits(0, np.nanmax(by_hours) * _AXIS_TOP)
    # Les hores d'1 a 24, com les numera l'OMIE.
    top.xticks(hours, [str(hour + 1) for hour in hours])
    top.xlabel(figure_labels.CALENDAR_LABELS[HOUR])
    _style(
        top,
        f"Respecte de les hores adjacents (±{_HOUR_HALF_WIDTH} h), un dia per línia, "
        f"en vermell les {_HIGHEST} més altes",
    )

    instants = frame.index.repeat(HOURS_PER_DAY) + pd.to_timedelta(
        np.tile(hours, len(frame)), unit="h"
    )
    bottom.points(
        instants,
        by_days.ravel(),
        colour=figure.OTHER_COLOUR,
        **figure.point_style(by_days.size),
    )
    bottom_marks = _highest(by_days)
    bottom.points(
        instants[bottom_marks],
        by_days.ravel()[bottom_marks],
        size=_MARK_SIZE,
        colour=figure.MARK_COLOUR,
        on_top=True,
    )
    bottom.xlimits(instants[0], instants[-1])
    bottom.ylimits(0, np.nanmax(by_days) * _AXIS_TOP)
    _style(
        bottom,
        f"Respecte de la mateixa hora dels dies del voltant (±{_DAY_HALF_WIDTH} "
        f"dies), en vermell les {_HIGHEST} més altes",
    )

    drawing.title(
        f"{title}\ndistància de cada valor horari als seus veïns, de "
        f"{frame.index[0].year} a {frame.index[-1].year}"
    )
    drawing.ylabel(
        unit_label.unit_label("distància a la mediana", "MAD"), figure.AXIS_TEXT_SIZE
    )
    figure.save(drawing, paths.DATA_FIGURES / name, _OUTLIERS.format(series=name))
