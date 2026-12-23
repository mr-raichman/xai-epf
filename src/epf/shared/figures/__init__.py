"""Les figures d'una passada, adaptades de Trebbien et al. (2023).

Es dibuixen del que la passada va desar, sense tornar a ajustar res, i els números que
hi surten són els dels seus fitxers.
"""

import numpy as np

from epf.shared import families
from epf.shared.look import figure, figure_labels, unit_label
from epf.shared.figures import measure_number, measure_rows
from epf.shared.units import PRICE_UNITS

# Els panells per fila de l'rMAE per franges, i l'alçada de cada un entre la seva
# amplada.
_BREAKDOWN_PER_ROW = 3
_BREAKDOWN_ASPECT = 0.8

# Cada franja de l'rMAE, pel nom de la seva figura: la mesura, la clau on va la franja i
# el títol de l'eix.
_BREAKDOWNS = {
    "rmae_by_hour": ("rmae", "hour", "hora del dia"),
    "rmae_by_year": ("rmae_year", "subject", "any"),
    "rmae_by_decile": (
        "rmae_decile",
        "subject",
        unit_label.unit_label("límit superior del decil del preu real", PRICE_UNITS),
    ),
}

# Cada quantes hores s'escriu una hora a l'eix.
_HOUR_STEP = 3

# Els caràcters que poden tenir en total les xifres d'un eix de franges per anar
# planes; amb més, van dretes.
_LEVEL_CHARACTERS = 20

# Els panells per fila de la densitat del preu real contra la previsió, i les seves
# caselles a cada eix.
_DENSITY_PER_ROW = 4
_DENSITY_BINS = 80

# L'alçada d'un panell d'una família, de l'amplada de la figura, entre la seva amplada:
# la importància per grups i el vespre contra l'hora mateixa.
_FAMILY_ASPECT = 0.32

# El beeswarm per grups: l'alçada d'un panell entre la seva amplada, la dispersió dels
# punts al voltant de la fila d'un grup, el diàmetre d'un punt en punts, a ull, entre
# els de 0.55 i 2 que s'hi van provar, i els quantils del valor del grup entre els quals
# va l'escala de colors.
_BEESWARM_ASPECT = 0.3
_BEESWARM_JITTER = 0.3
_BEESWARM_DOT = 1.4
_BEESWARM_RANGE = (0.05, 0.95)

# L'alçada de la correlació de Spearman, en mm.
_SPEARMAN_HEIGHT = 70


def _complete(where):
    """Torna les famílies completes d'una passada, en l'ordre de les famílies.

    La carpeta d'una família que el codi ja no té, d'una passada començada amb un altre
    codi, en queda fora.
    """
    from epf.shared.family_folders import completion

    return [
        family
        for family in families.EVERY
        if (where / family).is_dir() and completion.complete(where / family)
    ]


def _performance(where, main, complete, colours):
    """Dibuixa l'R², el MAE i l'rMAE de cada família a la prova, una per fila.

    De les famílies completes, `complete`, dels números de `part_i_main.csv`, `main`.
    La millor configuració de cada seed amb una marca del color de la família, i les
    altres amb una de petita i transparent al darrere; l'rMAE, amb una línia a 1, només
    si la passada té la còpia que el divideix. La primera família, a dalt.
    """
    # Tres títols llargs no hi caben l'un al costat de l'altre.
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
                panel.line(
                    values,
                    [position] * len(values),
                    colour=colours[family],
                    opacity=opacity,
                    dots=marker,
                    joined=False,
                )
        if metric == "rmae":
            panel.vertical(1, **figure.REFERENCE_LINE)
        panel.xlabel(label)
    drawing.panels[0].yticks(
        positions, [figure_labels.FAMILY_LABELS[family] for family in complete]
    )
    figure.save(drawing, where, "performance")


def _breakdowns(where, secondary, complete, colours):
    """Dibuixa l'rMAE de cada família per hora, per any i per decil del preu.

    Dels números de `part_i_secondary.csv`, `secondary`, de les famílies completes,
    `complete`: un panell per família, cada seed clara i la seva mitjana sòlida, i un
    darrer amb la mitjana de cada família; una línia a 1, el de la còpia que el
    divideix. Les hores, d'1 a 24, i els decils, pel seu límit de dalt. Sense la còpia,
    no en dibuixa cap.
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
            len(shown) + 1, _BREAKDOWN_PER_ROW, _BREAKDOWN_ASPECT, shared_x=True
        )
        total = drawing.panels[len(shown)]
        for panel, family in zip(drawing.panels, shown, strict=False):
            rows = found[family].assign(place=found[family][key].astype(int))
            for seed, one in rows.groupby("seed", dropna=False):
                one = one.sort_values("place")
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
    """Dibuixa el preu real contra la previsió de cada família, en densitat.

    Totes les files de prova de la millor configuració de cada seed de les famílies
    completes, `complete`, un panell per família amb les mateixes caselles i la
    mateixa escala de colors, de manera que una sola barra val per a tots; la
    diagonal, on la previsió encerta.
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
    """Dibuixa la importància de cada grup, una família interpretada per panell.

    Dels números de la Part II, `main` i `secondary`: la mitjana de les seeds en una
    barra, del color de la família, i cada model ajustat en un punt.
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
            panel.line(
                positions,
                one.set_index("subject").loc[names, "value"].astype(float),
                colour=figure.TEXT_COLOUR,
                opacity=figure.POINT_OPACITY,
                dots=figure.MARKER_SIZE,
                joined=False,
            )
        panel.title(figure_labels.FAMILY_LABELS[family])
    drawing.panels[len(interpreted) - 1].xticks(
        positions, [figure_labels.GROUP_LABELS[name] for name in names], turned=90
    )
    figure.label_once(drawing, ylabel="part de la importància")
    figure.save(drawing, where, "groups")


def _beeswarm(where, interpreted):
    """Dibuixa la contribució de cada grup a cada fila, una família per panell.

    Del primer model ajustat de cada família amb alguna contribució, la millor
    configuració de la primera seed: un punt per fila, pintat pel valor del grup a
    l'hora de la fila entre els quantils de `_BEESWARM_RANGE`, i el grup que més pesa, a
    dalt, com el resum per grups de Pesenti i O'Sullivan (2026).
    """
    from epf.shared import seeded
    from epf.shared.shared.saved_explanations import contributions
    from epf.shared.groups import group_order
    from epf.shared.figures import first_explained, group_values

    drawing = figure.panel_grid(len(interpreted), 1, _BEESWARM_ASPECT)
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
                as_image=True,
            )
        panel.yticks(
            np.arange(len(order)), [figure_labels.GROUP_LABELS[names[j]] for j in order]
        )
        panel.vertical(0, **figure.REFERENCE_LINE)
        panel.title(f"{figure_labels.FAMILY_LABELS[family]}, en {unit}")
    figure.label_once(drawing, xlabel="contribució del grup")
    figure.save(drawing, where, "beeswarm")


def _spearman(where, secondary, interpreted, colours):
    """Dibuixa la correlació de Spearman de cada parell de models, en violins.

    Dels números de la Part II, `secondary`: un violí per família interpretada, de les
    parts dels grups de cada model ajustat, i la seva mitjana en una línia. Unes
    correlacions totes iguals no fan cap violí, només la línia.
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
    drawing = figure.canvas(1, 1, _SPEARMAN_HEIGHT)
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
    """Dibuixa, per hora prevista, el vespre del dia abans contra la seva mateixa hora.

    Dels números de la Part II, `secondary`: de cada família interpretada que llegeix el
    preu del dia abans, la contribució absoluta mitjana del preu a la mateixa hora i la
    de les hores 22 a 24, la mitjana de les seeds, en dos tons del color del model; la
    llegenda, en grisos, perquè travessa famílies. Sense el preu del dia abans, no la
    dibuixa.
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
    drawing = figure.panel_grid(len(shown), 1, _FAMILY_ASPECT, shared_x=True)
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
    """Dibuixa la dependència d'una família a `folder`, de `colour`, el seu color.

    `main` i `secondary` són els números de la Part II de la passada. La de l'elastic
    net és a l'espai transformat, i no en EUR/MWh.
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
    """Dibuixa les figures d'una passada dels seus números, `numbers`, i dels fitxers.

    Les de les famílies completes, `complete`, del color de cada una de `colours`.
    """
    from epf.shared.family_folders import family_files
    from epf.outside import json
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
    """Dibuixa les figures de les famílies completes d'una passada, `where`.

    Una família és completa quan cada seed del seu pla té els seus fitxers; abans,
    escriu els números de la passada, com diu `tables.write`. Refusa una passada sense
    cap família completa.
    """
    from epf import Refusal
    from epf.shared import tables

    complete = _complete(where)
    if not complete:
        raise Refusal(f"la passada {where.name} no té cap família completa")
    numbers = tables.write(where)
    _drawn(where, numbers, complete, figure.family_colours(families.MODELS))
