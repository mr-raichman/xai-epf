"""The dependence figure, which every explained model draws the same.

Drawn from a fitted model the pass saved.
"""

# Panells per fila de la dependència, i l'alçada de cada un entre la seva amplada.
_DEPENDENCE_PER_ROW = 2
_DEPENDENCE_ASPECT = 3.5 / 4.5


def dependence(folder, seed, model, main, secondary, colour):
    """Dibuixa la contribució de cada sèrie amb panell contra el seu valor.

    Els punts, de `colour`, el color de la família, i la recta ajustada són del model
    ajustat `model`, el primer de la família amb alguna contribució, de la seed
    `seed`, i el títol en dona el pendent i la mitjana i la desviació mostral dels de
    les seeds, dels números de la Part II, `main` i `secondary`, que són el que
    llegeixen Trebbien et al. (2023). Un panell per sèrie, `_DEPENDENCE_PER_ROW` per
    fila, a `dependence.svg`.
    """
    import numpy as np

    from epf.shared.shared.saved_explanations import (
        contribution_line,
        contribution_pairs,
        contributions,
    )
    from epf.shared.shared import dependence_groups
    from epf.shared.look.figure import (
        AXIS_TEXT_SIZE,
        REFERENCE_LINE,
        catalan,
        panel_grid,
        point_style,
        save,
    )
    from epf.shared.look.figure_labels import GROUP_LABELS
    from epf.shared.figures.measure_number import number
    from epf.shared.shared.per_gw import PER_GW
    from epf.shared.look.unit_label import unit_label

    family = folder.name
    present = dependence_groups.present(model)
    if not present:
        return
    values = contributions.contributions(model)
    drawing = panel_grid(len(present), _DEPENDENCE_PER_ROW, _DEPENDENCE_ASPECT)
    for panel, name in zip(drawing.panels, present, strict=False):
        x, y = contribution_pairs.pairs(model, values, name)
        slope, intercept = contribution_line.line(model, values, name)
        panel.points(x / PER_GW, y, colour=colour, **point_style(x.size))
        span = np.array([x.min(), x.max()]) / PER_GW
        panel.line(span, slope * span + intercept, **REFERENCE_LINE)
        panel.xlabel(unit_label(GROUP_LABELS[name], "GW"))
        found = number(
            secondary,
            "model_slope",
            family,
            seed=seed,
            rank=int(model["rank"]),
            subject=name,
        )
        mean, spread = (
            number(main, f"slope_{kind}", family, seed=None, subject=name)
            for kind in ("mean", "std")
        )
        panel.title(
            f"pendent {catalan(f'{found:.2g}')}\n"
            f"mitjana {catalan(f'{mean:.2g}')} ± {catalan(f'{spread:.2g}')}"
        )
    drawing.ylabel(unit_label("contribució", str(model["unit"])), AXIS_TEXT_SIZE)
    save(drawing, folder, "dependence")
