"""The figures of a pass, adapted from Trebbien et al. (2023).

They are drawn from what the pass saved, without fitting anything again, and the
numbers that appear in them are those of its files.
"""

import numpy as np

from epf.shared import families
from epf.shared.figures import measure_number, measure_rows
from epf.shared.look import figure, figure_labels, unit_label
from epf.shared.units import PRICE_UNITS

# The panels per row of the rMAE by breakdown, and the height of each one over its
# width.
_BREAKDOWN_PER_ROW = 3
_BREAKDOWN_ASPECT = 0.8

# Each breakdown of the rMAE, by the name of its figure: the measure, the key the
# breakdown goes in and the axis's title.
_BREAKDOWNS = {
    "rmae_by_hour": ("rmae", "hour", "hora del dia"),
    "rmae_by_year": ("rmae_year", "subject", "any"),
    "rmae_by_decile": (
        "rmae_decile",
        "subject",
        unit_label.unit_label("límit superior del decil del preu real", PRICE_UNITS),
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


def _complete(where):
    """Return the complete families of a pass, in the families' order.

    The folder of a family the code no longer has, from a pass begun with different
    code, is left out.
    """
    from epf.shared.family_folders import completion

    return [
        family
        for family in families.EVERY
        if (where / family).is_dir() and completion.complete(where / family)
    ]


def _performance(where, main, complete, colours):
    """Draw the R², the MAE and the rMAE of each family on the test, one per row.

    Of the complete families, `complete`, from the numbers of `part_i_main.csv`, `main`.
    The best configuration of each seed with a marker of the family's colour, and the
    others with a small and transparent one behind; the rMAE, with a line at 1, only if
    the pass has the copy that divides it. The first family, at the top.
    """
    # Three long titles do not fit side by side.
    metrics = [("r2", "R²"), ("mae", unit_label.unit_label("MAE", PRICE_UNITS))]
    if (main["measure"] == "rmae").any():
        metrics.append(("rmae", "rMAE"))
    drawing = figure.canvas(
        1, len(metrics), figure.rows_height(len(complete)), shared_y=True
    )
    positions = np.arange(len(complete))[::-1]
    for panel, (metric, label) in zip(drawing.panels, metrics, strict=True):
        for position, family in zip(positions, complete, strict=True):
            found = measure_rows.rows(main, metric, family)
            for best, marker, opacity in (
                (False, figure.MARKER_SIZE / 2, figure.POINT_OPACITY),
                (True, figure.MARKER_SIZE, 1),
            ):
                values = found.loc[(found["rank"] == 0) == best, "value"].astype(float)
                panel.dots(
                    values,
                    [position] * len(values),
                    colour=colours[family],
                    size=marker,
                    opacity=opacity,
                )
        if metric == "rmae":
            panel.vertical(1, **figure.REFERENCE_LINE)
        panel.xlabel(label)
    drawing.panels[0].yticks(
        positions, [figure_labels.FAMILY_LABELS[family] for family in complete]
    )
    figure.save(drawing, where, "performance")


def _breakdowns(where, secondary, complete, colours):
    """Draw the rMAE of each family by hour, by year and by price decile.

    From the numbers of `part_i_secondary.csv`, `secondary`, of the complete families,
    `complete`: a panel per family, each seed light and its mean solid, and a last one
    with the mean of each family; a line at 1, that of the copy that divides it. The
    hours, from 1 to 24, and the deciles, by their upper limit. Without the copy, it
    draws none.
    """
    import pandas as pd

    for name, (measure, key, xlabel) in _BREAKDOWNS.items():
        found = {
            family: measure_rows.rows(secondary, measure, family).dropna(subset=[key])
            for family in complete
        }
        shown = [family for family in complete if not found[family].empty]
        if not shown:
            return
        drawing = figure.panel_grid(
            len(shown) + 1,
            _BREAKDOWN_PER_ROW,
            _BREAKDOWN_ASPECT,
            shared_x=True,
            shared_y=False,
        )
        total = drawing.panels[len(shown)]
        for panel, family in zip(drawing.panels, shown, strict=False):
            rows = found[family].assign(place=found[family][key].astype(int))
            for seed, one in rows.sort_values("place").groupby("seed", dropna=False):
                x = one["place"] + (key == "hour")
                values = one["value"].astype(float)
                if pd.isna(seed):
                    for each in (panel, total):
                        each.line(
                            x, values, colour=colours[family], dots=figure.MARKER_SIZE
                        )
                else:
                    panel.line(
                        x,
                        values,
                        colour=colours[family],
                        opacity=figure.BAND_OPACITY,
                        dots=figure.MARKER_SIZE,
                    )
            panel.title(figure_labels.FAMILY_LABELS[family])
        total.title("totes les famílies")
        places = sorted(set(found[shown[0]][key].astype(int)))
        if key == "hour":
            ticks = [place + 1 for place in places][::_HOUR_STEP]
            labels = [str(tick) for tick in ticks]
        elif measure == "rmae_decile":
            ticks = places
            tops = [
                measure_number.number(
                    secondary, "price_decile_top", None, subject=str(place)
                )
                for place in places
            ]
            labels = [figure.catalan(f"{top:.0f}") for top in tops]
        else:
            ticks, labels = places, [str(place) for place in places]
        turned = 90 if sum(map(len, labels)) > _LEVEL_CHARACTERS else 0
        for panel in drawing.panels[: len(shown) + 1]:
            panel.horizontal(1, **figure.REFERENCE_LINE)
            panel.xticks(ticks, labels, turned=turned)
        figure.label_once(drawing, xlabel, "rMAE")
        figure.save(drawing, where, name)


def _density(where, complete):
    """Draw the actual price against the forecast of each family, as a density.

    All the test rows of the best configuration of each seed of the complete families,
    `complete`, a panel per family with the same bins and the same colour scale, so that
    a single bar serves for all; the diagonal, where the forecast is right.
    """
    from epf.shared.family_folders import best_fits

    best = best_fits.best_fits(where, complete)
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
        len(complete), _DENSITY_PER_ROW, 1, shared_x=True, shared_y=True
    )
    for panel, family in zip(drawing.panels, complete, strict=False):
        panel.density(*pairs[family], edges=edges, least=1, most=top)
        panel.line(edges[[0, -1]], edges[[0, -1]], **figure.REFERENCE_LINE)
        panel.title(figure_labels.FAMILY_LABELS[family])
    figure.label_once(
        drawing,
        unit_label.unit_label("preu real", PRICE_UNITS),
        unit_label.unit_label("previsió", PRICE_UNITS),
    )
    figure.colorbar(drawing, panel, drawing.panels, "hores a la casella")
    figure.save(drawing, where, "actual_against_forecast")


def _groups(where, main, secondary, interpreted, colours):
    """Draw the importance of each group, one interpreted family per panel.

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
            positions,
            means["value"].astype(float),
            colour=colours[family],
            width=figure.BAR_WIDTH,
        )
        models = measure_rows.rows(secondary, "model_share", family)
        for _, one in models.groupby(["seed", "rank"]):
            panel.dots(
                positions,
                one.set_index("subject").loc[names, "value"].astype(float),
                colour=figure.TEXT_COLOUR,
                size=figure.MARKER_SIZE,
                opacity=figure.POINT_OPACITY,
            )
        panel.title(figure_labels.FAMILY_LABELS[family])
    drawing.panels[len(interpreted) - 1].xticks(
        positions, [figure_labels.GROUP_LABELS[name] for name in names], turned=90
    )
    figure.label_once(drawing, xlabel=None, ylabel="part de la importància")
    figure.save(drawing, where, "groups")


def _beeswarm(where, interpreted):
    """Draw the contribution of each group to each row, one family per panel.

    From the first fitted model of each family with some contribution, the best
    configuration of the first seed: a point per row, painted by the group's value at
    the row's hour between the quantiles of `_BEESWARM_RANGE`, and the group that weighs
    most, at the top, as the summary by groups of Pesenti and O'Sullivan (2026).
    """
    from epf.shared import seeded
    from epf.shared.figures import first_explained, group_values
    from epf.shared.groups import group_order
    from epf.shared.shared.saved_explanations import contributions

    drawing = figure.panel_grid(
        len(interpreted), 1, _BEESWARM_ASPECT, shared_x=False, shared_y=False
    )
    rng = np.random.default_rng(seeded.seeded("beeswarm"))
    for panel, family in zip(drawing.panels, interpreted, strict=True):
        _, path = first_explained.first_explained(where / family)
        with np.load(path) as model:
            values = np.asarray(contributions.contributions(model), dtype=np.float64)
            groups = np.array([str(group) for group in model["groups"]])
            names = group_order.ordered(dict.fromkeys(groups))
            by_group = np.stack(
                [values[:, groups == name].sum(axis=1) for name in names], axis=1
            )
            coloured = group_values.group_values(model, len(values))
            unit = str(model["unit"])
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
        panel.yticks(
            np.arange(len(order)), [figure_labels.GROUP_LABELS[names[j]] for j in order]
        )
        panel.vertical(0, **figure.REFERENCE_LINE)
        panel.title(f"{figure_labels.FAMILY_LABELS[family]}, en {unit}")
    figure.label_once(drawing, xlabel="contribució del grup", ylabel=None)
    figure.save(drawing, where, "beeswarm")


def _spearman(where, secondary, interpreted, colours):
    """Draw the Spearman correlation of each pair of models, in violins.

    From the numbers of Part II, `secondary`: a violin per interpreted family, of the
    groups' shares of each fitted model, and its mean in a line. Correlations all equal
    make no violin, only the line.
    """
    from epf.shared.shared import spearman_pairs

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
    positions = np.arange(len(interpreted))
    spread = [
        number
        for number, family in enumerate(interpreted)
        if len(pairs[family]) > 1 and np.ptp(pairs[family]) > 0
    ]
    if spread:
        panel.violins(
            [pairs[interpreted[number]] for number in spread],
            positions[spread],
            figure.BAR_WIDTH,
            [colours[interpreted[number]] for number in spread],
        )
    half = figure.BAR_WIDTH / 2
    for position, family in zip(positions, interpreted, strict=True):
        mean = measure_number.number(secondary, "spearman_mean", family)
        panel.segment(mean, position - half, position + half, figure.TEXT_COLOUR)
    panel.xticks(
        positions, [figure_labels.FAMILY_LABELS[family] for family in interpreted]
    )
    panel.ylabel("correlació de Spearman d'un parell de models")
    figure.save(drawing, where, "spearman")


def _late_against_own(where, secondary, interpreted):
    """Draw, per predicted hour, the evening of the day before against its same hour.

    From the numbers of Part II, `secondary`: of each interpreted family that reads the
    day before's price, the mean absolute contribution of the price at the same hour and
    that of the hours 22 to 24, the mean of the seeds, in two shades of the model's
    colour; the legend, in greys, because it crosses families. Without the day before's
    price, it does not draw it.
    """
    from epf.shared.calendar.hours_per_day import HOURS_PER_DAY

    shown = [
        family
        for family in interpreted
        if not measure_rows.rows(secondary, "own_hour", family, seed=None).empty
    ]
    if not shown:
        return
    shades = {"own_hour": 0, "late_evening": 2}
    drawing = figure.panel_grid(
        len(shown), 1, _FAMILY_ASPECT, shared_x=True, shared_y=False
    )
    for panel, family in zip(drawing.panels, shown, strict=True):
        model = families.MODEL_OF[family]
        for kind, number in shades.items():
            found = measure_rows.rows(secondary, kind, family, seed=None).sort_values(
                "hour"
            )
            panel.line(
                found["hour"].astype(int) + 1,
                found["value"].astype(float),
                colour=figure.shade(model, number),
            )
        unit = measure_rows.rows(secondary, "own_hour", family, seed=None)["unit"].iloc[
            0
        ]
        panel.title(f"{figure_labels.FAMILY_LABELS[family]}, en {unit}")
        panel.xticks(np.arange(1, HOURS_PER_DAY + 1)[::_HOUR_STEP])
    figure.label_once(drawing, "hora prevista", "contribució absoluta mitjana")
    drawing.legend(
        [
            (figure.grey(shades[kind]), label)
            for kind, label in (
                ("own_hour", "la mateixa hora del dia abans"),
                ("late_evening", "les hores 22 a 24 del dia abans, la mitjana"),
            )
        ],
        2,
    )
    figure.save(drawing, where, "late_against_own")


def _dependence(folder, main, secondary, colour):
    """Draw the dependence of a family in `folder`, of `colour`, its colour.

    `main` and `secondary` are the numbers of Part II of the pass. The elastic net's is
    in the transformed space, and not in EUR/MWh.
    """
    from epf.shared.figures import dependence, first_explained

    found = first_explained.first_explained(folder)
    if found is None:
        return
    seed, path = found
    with np.load(path) as model:
        dependence.dependence(folder, seed, model, main, secondary, colour)


def _model_figures(where, family, explained, colour):
    """Draw the figures of a family's model of run `where`, if its model has any.

    `explained` are the numbers of Part II of the run, and `colour` the family's.
    """
    if family in ("dnn", "elastic_net"):
        _dependence(where / family, *explained, colour)
    elif family == "lightgbm":
        from epf.shared.figures.lightgbm_figures import draw

        draw(where / family, *explained, colour)


def _drawn(where, numbers, complete, colours):
    """Draw the figures of a pass from its numbers, `numbers`, and from the files.

    Those of the complete families, `complete`, of each one's colour from `colours`.
    """
    from epf.outside import json
    from epf.shared.family_folders import family_files
    from epf.shared.figures import ljung_box
    from epf.shared.shared import number_files

    explained = (
        numbers[number_files.PART_II_MAIN],
        numbers[number_files.PART_II_SECONDARY],
    )
    interpreted = [
        family
        for family in complete
        if json.read(where / family / family_files.FAMILY_RECORD).get("interpreted")
    ]
    for family in complete:
        _model_figures(where, family, explained, colours[family])
    _performance(where, numbers[number_files.PART_I_MAIN], complete, colours)
    _breakdowns(where, numbers[number_files.PART_I_SECONDARY], complete, colours)
    _density(where, complete)
    ljung_box.report(where, numbers, colours)
    if interpreted:
        _groups(where, *explained, interpreted, colours)
        _beeswarm(where, interpreted)
        _spearman(where, explained[1], interpreted, colours)
        _late_against_own(where, explained[1], interpreted)


def draw(where):
    """Draw the figures of the complete families of a pass, `where`.

    A family is complete when each seed of its plan has its files; before, it writes the
    pass's numbers, as `tables.write` says. It refuses a pass with no complete family.
    """
    from epf import Refusal
    from epf.shared import tables

    complete = _complete(where)
    if not complete:
        raise Refusal(f"the pass {where.name} has no complete family")
    numbers = tables.write(where)
    _drawn(where, numbers, complete, figure.family_colours(families.MODEL_OF))
