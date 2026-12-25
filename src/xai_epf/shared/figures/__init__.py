"""The figures of a pass, adapted from Trebbien et al. (2023).

They are drawn from what the pass saved, without fitting anything again, and the
numbers that appear in them are those of its files.
"""

from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from xai_epf.door import Door
from xai_epf.shared import families
from xai_epf.shared.colour import Colour
from xai_epf.shared.figures import measure_rows
from xai_epf.shared.look import figure, figure_labels
from xai_epf.shared.units import PRICE_UNITS, UNITLESS

if TYPE_CHECKING:
    from xai_epf.outside.matplotlib import Drawing, Panel

# The panels per row of the rMAE by breakdown, and the height of each one over its
# width.
_BREAKDOWN_PER_ROW = 3
_BREAKDOWN_ASPECT = 0.8

# Each breakdown of the rMAE, by the name of its figure: the measure, the key the
# breakdown goes in and the axis's title, with its unit.
_BREAKDOWNS = {
    "rmae_by_hour": ("rmae", "hour", ("hora del dia", UNITLESS)),
    "rmae_by_year": ("rmae_year", "subject", ("any", UNITLESS)),
    "rmae_by_decile": (
        "rmae_decile",
        "subject",
        ("límit superior del decil del preu real", PRICE_UNITS),
    ),
}

# How many hours apart an hour is written on the axis.
_HOUR_STEP = 3

# The characters the digits of an axis of breakdowns can have in all to lie flat; with
# more, they stand upright.
_LEVEL_CHARACTERS = 20

# The panels per row of the density of the actual price against the forecast, and its
# bins on each axis.
_DENSITY_PER_ROW = 4
_DENSITY_BINS = 80

# The height of a panel of a family, as wide as the figure, over its width: the
# importance by groups and the evening against the hour itself.
_FAMILY_ASPECT = 0.32

# The beeswarm by groups: the height of a panel over its width, the dispersion of the
# points around a group's row, the diameter of a point in points, by eye, between those
# of 0.55 and 2 that were tried for it, and the quantiles of the group's value between
# which the colour scale goes.
_BEESWARM_ASPECT = 0.3
_BEESWARM_JITTER = 0.3
_BEESWARM_DOT = 1.4
_BEESWARM_RANGE = (0.05, 0.95)

# The height of the Spearman correlation, in mm.
_SPEARMAN_HEIGHT = 70

# The shade of the model's colour each contribution of the day before's price takes: at
# the same hour, and in the evening.
_EVENING_SHADES = {"own_hour": 0, "late_evening": 2}


def _labels(named: Iterable[str]) -> list[str]:
    """Return what each family of `named` is called."""
    return [figure_labels.FAMILY_LABELS[family] for family in named]


def _group_labels(names: Iterable[str]) -> list[str]:
    """Return what each group of `names` is called, without its unit."""
    return [label for label, _ in map(figure_labels.group, names)]


def _titled(panel: "Panel", family: str, unit: str | None) -> None:
    """Write over a panel what its family is called, and the unit it is in.

    `None` where every family is in the same one, or in none.
    """
    label = figure_labels.FAMILY_LABELS[family]
    panel.title(label if unit is None else f"{label}, en {unit}")


def _performance(
    main: pd.DataFrame, complete: list[str], colours: dict[str, Colour]
) -> "Drawing":
    """Return the R², the MAE and the rMAE of each family on the test, one per row.

    Of the complete families, `complete`, from the numbers of `part_i_main.csv`, `main`.
    The rMAE, with a line at 1, only if the pass has the copy that divides it. The first
    family, at the top.
    """
    from xai_epf.shared.look.unit_label import unit_label

    # Three long titles do not fit side by side.
    metrics = [("r2", "R²"), ("mae", unit_label("MAE", PRICE_UNITS))]
    if measure_rows.having(main, "rmae", complete):
        metrics.append(("rmae", "rMAE"))
    drawing = figure.canvas(
        1, len(metrics), figure.rows_height(len(complete)), shared_y=True
    )
    positions = range(len(complete))[::-1]
    placed = list(zip(positions, complete, strict=True))
    for panel, (metric, label) in zip(drawing.panels, metrics, strict=True):
        _scores(panel, main, metric, placed, colours)
        if metric == "rmae":
            panel.vertical(1, **figure.REFERENCE_LINE)
        panel.xlabel(label)
    drawing.panels[0].yticks(positions, _labels(complete))
    return drawing


def _scores(
    panel: "Panel",
    main: pd.DataFrame,
    metric: str,
    placed: list[tuple[int, str]],
    colours: dict[str, Colour],
) -> None:
    """Draw a metric of each family of `placed`, `(position, family)`, from `main`.

    The best configuration of each seed with a marker of the family's colour, and the
    others with a small and transparent one behind.
    """
    for position, family in placed:
        best = measure_rows.rows(main, metric, family, rank=0)
        found = measure_rows.rows(main, metric, family)
        others = found[found["rank"] > 0]
        panel.dots(
            others["value"],
            [position] * len(others),
            colour=colours[family],
            size=figure.MARKER_SIZE / 2,
            opacity=figure.POINT_OPACITY,
        )
        panel.dots(
            best["value"],
            [position] * len(best),
            colour=colours[family],
            size=figure.MARKER_SIZE,
            opacity=1,
        )


def _breakdown(
    name: str,
    secondary: pd.DataFrame,
    complete: list[str],
    colours: dict[str, Colour],
) -> "Drawing | None":
    """Return the rMAE of each family by hour, by year or by price decile.

    It is that of `name` in `_BREAKDOWNS`, from the numbers of `part_i_secondary.csv`,
    `secondary`, of the complete families, `complete`: a panel per family, each seed
    light and its mean solid, and a last one with the mean of each family; a line at 1,
    that of the copy that divides it. The hours, from 1 to 24, and the deciles, by their
    upper limit. `None` without the copy.
    """
    measure, key, xlabel = _BREAKDOWNS[name]
    found = {
        family: measure_rows.rows(secondary, measure, family).dropna(subset=[key])
        for family in complete
    }
    shown = {
        family: rows.assign(place=rows[key].astype(int) + (key == "hour"))
        for family, rows in found.items()
        if not rows.empty
    }
    if not shown:
        return None
    drawing = figure.panel_grid(
        len(shown) + 1,
        _BREAKDOWN_PER_ROW,
        _BREAKDOWN_ASPECT,
        shared_x=True,
        shared_y=False,
    )
    total = drawing.panels[len(shown)]
    for panel, (family, rows) in zip(drawing.panels, shown.items(), strict=False):
        _seeds(panel, total, rows, colours[family])
        _titled(panel, family, None)
    total.title("totes les famílies")
    ticks = sorted(set(next(iter(shown.values()))["place"]))
    if key == "hour":
        ticks = ticks[::_HOUR_STEP]
    labels = [str(tick) for tick in ticks]
    if measure == "rmae_decile":
        labels = [_decile_top(secondary, label) for label in labels]
    turned = 90 if sum(map(len, labels)) > _LEVEL_CHARACTERS else 0
    for panel in drawing.panels[: len(shown) + 1]:
        panel.horizontal(1, **figure.REFERENCE_LINE)
        panel.xticks(ticks, labels, turned=turned)
    figure.label_once(drawing, xlabel, ("rMAE", UNITLESS))
    return drawing


def _seeds(panel: "Panel", total: "Panel", found: pd.DataFrame, colour: Colour) -> None:
    """Draw the rMAE of a family at each `place` of `found`, of its `colour`.

    That of each seed, light, in `panel`, and their mean, solid, there and in `total`.
    """
    seeds = found[found["seed"].notna()].sort_values("place")
    for _, one in seeds.groupby("seed"):
        panel.line(
            one["place"],
            one["value"],
            colour=colour,
            opacity=figure.BAND_OPACITY,
            dots=figure.MARKER_SIZE,
        )
    mean = found[found["seed"].isna()].sort_values("place")
    for each in (panel, total):
        each.line(mean["place"], mean["value"], colour=colour, dots=figure.MARKER_SIZE)


def _decile_top(secondary: pd.DataFrame, decile: str) -> str:
    """Return the upper limit of a price decile, as the axis writes it."""
    top = measure_rows.number(secondary, "price_decile_top", None, subject=decile)
    return figure.catalan(f"{top:.0f}")


def _density(best: dict[str, dict[int, dict[str, Any]]]) -> "Drawing":
    """Return the actual price against the forecast of each family, as a density.

    All the test rows of the best configuration of each seed of the complete families,
    `best` as `tables.write` returns it, a panel per family with the same bins and the
    same colour scale, so that a single bar serves for all; the diagonal, where the
    forecast is right.
    """
    pairs = {
        family: [
            np.concatenate([fit[kind].ravel() for fit in fits.values()])
            for kind in ("actual", "predicted")
        ]
        for family, fits in best.items()
    }
    every = np.concatenate([np.concatenate(found) for found in pairs.values()])
    edges = np.linspace(every.min(), every.max(), _DENSITY_BINS + 1)
    top = max(np.histogram2d(*found, bins=edges)[0].max() for found in pairs.values())
    drawing = figure.panel_grid(
        len(pairs), _DENSITY_PER_ROW, 1, shared_x=True, shared_y=True
    )
    for panel, family in zip(drawing.panels, pairs, strict=False):
        panel.density(*pairs[family], edges=edges, least=1, most=top)
        panel.line(edges[[0, -1]], edges[[0, -1]], **figure.REFERENCE_LINE)
        _titled(panel, family, None)
    figure.label_once(drawing, ("preu real", PRICE_UNITS), ("previsió", PRICE_UNITS))
    figure.colorbar(drawing, panel, drawing.panels, "hores a la casella")
    return drawing


def _groups(
    main: pd.DataFrame,
    secondary: pd.DataFrame,
    interpreted: list[str],
    colours: dict[str, Colour],
) -> "Drawing":
    """Return the importance of each group, one interpreted family per panel.

    From the numbers of Part II, `main` and `secondary`: the mean of the seeds in a bar,
    of the family's colour, and each fitted model in a point.
    """
    drawing = figure.panel_grid(
        len(interpreted), 1, _FAMILY_ASPECT, shared_x=True, shared_y=True
    )
    for panel, family in zip(drawing.panels, interpreted, strict=True):
        means = measure_rows.rows(main, "share_mean", family, seed=None)
        names = list(means["subject"])
        positions = np.arange(len(names))
        panel.bars(
            positions, means["value"], colour=colours[family], width=figure.BAR_WIDTH
        )
        _models(panel, secondary, family, names)
        _titled(panel, family, None)
    panel.xticks(positions, _group_labels(names), turned=90)
    figure.label_once(drawing, xlabel=None, ylabel=("part de la importància", UNITLESS))
    return drawing


def _models(
    panel: "Panel", secondary: pd.DataFrame, family: str, names: list[str]
) -> None:
    """Draw the importance of each group of `names` in each fitted model of a family."""
    models = measure_rows.rows(secondary, "model_share", family)
    for _, one in models.groupby(["seed", "rank"]):
        panel.dots(
            np.arange(len(names)),
            one.set_index("subject").loc[names, "value"],
            colour=figure.TEXT_COLOUR,
            size=figure.MARKER_SIZE,
            opacity=figure.POINT_OPACITY,
        )


def _beeswarm(first: dict[str, dict[int, dict[str, np.ndarray]]]) -> "Drawing":
    """Return the contribution of each group to each row, one family per panel.

    From the first fitted model of each interpreted family with some contribution, the
    best configuration of the first seed, `first` as `tables.write` returns it.
    """
    from xai_epf.shared import seeded

    drawing = figure.panel_grid(
        len(first), 1, _BEESWARM_ASPECT, shared_x=False, shared_y=False
    )
    rng = np.random.default_rng(seeded.seeded("beeswarm"))
    for panel, (family, found) in zip(drawing.panels, first.items(), strict=True):
        (model,) = found.values()
        unit = _swarm(panel, model, rng)
        panel.vertical(0, **figure.REFERENCE_LINE)
        _titled(panel, family, unit)
    figure.label_once(drawing, xlabel=("contribució del grup", UNITLESS), ylabel=None)
    return drawing


def _swarm(
    panel: "Panel", model: dict[str, np.ndarray], rng: np.random.Generator
) -> str:
    """Draw the contribution of each group of a fitted model, and return their unit.

    A point per row, painted by the group's value at the row's hour between the
    quantiles of `_BEESWARM_RANGE`, and the group that weighs most, at the top, as the
    summary by groups of Pesenti and O'Sullivan (2026). `rng` disperses the points.
    """
    from xai_epf.shared.figures import group_values
    from xai_epf.shared.shared.saved_explanations import (
        contribution_unit,
        contributions,
        group_contributions,
    )

    values = contributions.contributions(model)
    names, by_group = group_contributions.by_group(values, model["groups"])
    coloured = group_values.group_values(model, len(values))
    order = np.argsort(np.abs(by_group).mean(axis=0), kind="stable")
    for place, number in enumerate(order):
        value = coloured[names[number]]
        low, high = np.nanquantile(value, _BEESWARM_RANGE)
        panel.points(
            by_group[:, number],
            place + rng.uniform(-_BEESWARM_JITTER, _BEESWARM_JITTER, len(value)),
            by_value=np.clip((value - low) / ((high - low) or 1), 0, 1),
            scale=figure.VALUE_SCALE,
            size=_BEESWARM_DOT,
            bordered=False,
            on_top=False,
            as_image=True,
        )
    labels = _group_labels(names[number] for number in order)
    panel.yticks(np.arange(len(order)), labels)
    return contribution_unit.unit(model)


def _spearman(
    secondary: pd.DataFrame, interpreted: list[str], colours: dict[str, Colour]
) -> "Drawing":
    """Return the Spearman correlation of each pair of models, in violins.

    From the numbers of Part II, `secondary`: a violin per interpreted family, of the
    groups' shares of each fitted model, and its mean in a line. Correlations all equal
    make no violin, only the line.
    """
    from xai_epf.shared.shared import spearman_pairs

    pairs = {}
    for family in interpreted:
        models = measure_rows.rows(secondary, "model_share", family)
        names = list(dict.fromkeys(models["subject"]))
        table = models.pivot(index=["seed", "rank"], columns="subject", values="value")[
            names
        ]
        pairs[family] = spearman_pairs.spearman_pairs(table.to_numpy(dtype=float))
    drawing = figure.canvas(1, 1, _SPEARMAN_HEIGHT, shared_y=False)
    (panel,) = drawing.panels
    spread = [
        number
        for number, family in enumerate(interpreted)
        if len(pairs[family]) > 1 and np.ptp(pairs[family]) > 0
    ]
    if spread:
        panel.violins(
            [pairs[interpreted[number]] for number in spread],
            spread,
            figure.BAR_WIDTH,
            [colours[interpreted[number]] for number in spread],
        )
    half = figure.BAR_WIDTH / 2
    for position, family in enumerate(interpreted):
        mean = measure_rows.number(secondary, "spearman_mean", family)
        panel.segment(mean, position - half, position + half, figure.TEXT_COLOUR)
    panel.xticks(range(len(interpreted)), _labels(interpreted))
    panel.ylabel("correlació de Spearman d'un parell de models")
    return drawing


def _late_against_own(
    secondary: pd.DataFrame, interpreted: list[str]
) -> "Drawing | None":
    """Return, per predicted hour, the evening of the day before against its same hour.

    From the numbers of Part II, `secondary`, of each interpreted family that reads the
    day before's price; the legend, in greys, because it crosses families. `None`
    without the day before's price.
    """
    shown = measure_rows.having(secondary, "own_hour", interpreted, seed=None)
    if not shown:
        return None
    drawing = figure.panel_grid(
        len(shown), 1, _FAMILY_ASPECT, shared_x=True, shared_y=False
    )
    for panel, family in zip(drawing.panels, shown, strict=True):
        unit = _evening(panel, secondary, family)
        _titled(panel, family, unit)
    figure.label_once(
        drawing, ("hora prevista", UNITLESS), ("contribució absoluta mitjana", UNITLESS)
    )
    drawing.legend(
        [
            (figure.grey(_EVENING_SHADES[kind]), label)
            for kind, label in (
                ("own_hour", "la mateixa hora del dia abans"),
                ("late_evening", "les hores 22 a 24 del dia abans, la mitjana"),
            )
        ],
        2,
    )
    return drawing


def _evening(panel: "Panel", secondary: pd.DataFrame, family: str) -> str:
    """Draw how much the day before's price contributes to each hour of a family.

    The mean absolute contribution of the price at the same hour and that of the hours
    22 to 24, the mean of the seeds, in two shades of the model's colour. It returns
    their unit.
    """
    from xai_epf.shared.calendar.hours_per_day import HOURS_PER_DAY

    for kind, number in _EVENING_SHADES.items():
        found = measure_rows.rows(secondary, kind, family, seed=None)
        found = found.sort_values("hour")
        panel.line(
            found["hour"].astype(int) + 1,
            found["value"],
            colour=figure.shade(families.MODEL_OF[family], number),
        )
    panel.xticks(np.arange(1, HOURS_PER_DAY + 1)[::_HOUR_STEP])
    return found["unit"].iloc[0]


def _model_figures(
    door: Door,
    folder: Path,
    first: dict[int, dict[str, np.ndarray]],
    main: pd.DataFrame,
    secondary: pd.DataFrame,
    colour: Colour,
) -> None:
    """Draw the dependence of an interpreted family in `folder`, and its interactions.

    Of `colour`, its colour, from the first of its fitted models with some contribution,
    `first`, by its seed, if there is any, and from the numbers of Part II of the pass,
    `main` and `secondary`. The elastic net's is in the transformed space, and not in
    EUR/MWh. The interactions, if the model it draws carries them, as the tree's.
    """
    from xai_epf.shared.figures import dependence, interaction_figures

    for seed, model in first.items():
        dependence.dependence(door, folder, seed, model, main, secondary, colour)
        if "interactions" in model:
            interaction_figures.interaction_figures(
                door, folder, seed, model, main, colour
            )


def _scored(
    main: pd.DataFrame,
    secondary: pd.DataFrame,
    records: dict[str, dict[str, Any]],
    best: dict[str, dict[int, dict[str, Any]]],
    colours: dict[str, Colour],
) -> "Iterator[tuple[str, Drawing | None]]":
    """Yield the name and the drawing of each figure of Part I, or `None` without data.

    From its numbers, `main` and `secondary`, the families' `records` and what `_best`
    of the tables says of each seed of the complete ones, `best`. Each one is made as it
    is asked for, because it holds all that is drawn in it until it is saved.
    """
    from xai_epf.shared.figures import ljung_box

    complete = list(best)
    yield "performance", _performance(main, complete, colours)
    for name in _BREAKDOWNS:
        yield name, _breakdown(name, secondary, complete, colours)
    yield "actual_against_forecast", _density(best)
    correlograms = ljung_box.correlograms(records, secondary, complete, colours)
    yield "autocorrelation", correlograms


def _explained(
    main: pd.DataFrame,
    secondary: pd.DataFrame,
    first: dict[str, dict[int, dict[str, np.ndarray]]],
    colours: dict[str, Colour],
) -> "Iterator[tuple[str, Drawing | None]]":
    """Yield each figure of Part II that crosses its families, as `_scored` does.

    The families are those of `first`, as `tables.write` returns it.
    """
    interpreted = list(first)
    yield "groups", _groups(main, secondary, interpreted, colours)
    yield "beeswarm", _beeswarm(first)
    yield "spearman", _spearman(secondary, interpreted, colours)
    yield "late_against_own", _late_against_own(secondary, interpreted)


def _drawn(
    door: Door,
    where: Path,
    numbers: dict[str, pd.DataFrame],
    best: dict[str, dict[int, dict[str, Any]]],
    first: dict[str, dict[int, dict[str, np.ndarray]]],
    records: dict[str, dict[str, Any]],
    colours: dict[str, Colour],
) -> None:
    """Draw the figures of a pass from what `tables.write` returns of it.

    Its `numbers`, and of its complete families, `best` and `first`; with the `records`
    of its families, and each one's colour from `colours`.
    """
    import itertools

    from xai_epf.shared.shared import number_files

    scored = numbers[number_files.PART_I_MAIN], numbers[number_files.PART_I_SECONDARY]
    explained = (
        numbers[number_files.PART_II_MAIN],
        numbers[number_files.PART_II_SECONDARY],
    )
    for family, found in first.items():
        _model_figures(door, where / family, found, *explained, colours[family])
    figures = _scored(*scored, records, best, colours)
    if first:
        figures = itertools.chain(figures, _explained(*explained, first, colours))
    for name, drawing in figures:
        if drawing is not None:
            figure.save(door, drawing, where, name)


def draw(
    door: Door,
    where: Path,
    records: dict[str, dict[str, Any]],
    files: dict[str, dict[tuple[int, int], Path]],
    complete: list[str],
) -> None:
    """Draw the figures of the complete families of a pass, `where`.

    A family is complete when each seed of its plan has its files; before, it writes the
    pass's numbers, as `tables.write` says. It refuses a pass with no complete family.
    `records`, `files` and `complete` are what `pass_files.read` returns of it.
    """
    from xai_epf import Refusal
    from xai_epf.shared import tables

    if not complete:
        raise Refusal(f"the pass {where.name} has no complete family")
    numbers, best, first = tables.write(door, where, records, files, complete)
    colours = figure.family_colours(families.MODEL_OF)
    _drawn(door, where, numbers, best, first, records, colours)
