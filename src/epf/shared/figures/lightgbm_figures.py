"""Les figures de l'arbre, del que la passada va desar."""

import numpy as np

# Panells de les interaccions per fila, i l'alçada de cada un entre la seva amplada.
_INTERACTIONS_PER_ROW = 2
_INTERACTIONS_ASPECT = 3 / 4


def _interactions(folder, seed, model, main, colour):
    """Dibuixa les interaccions de cada sèrie amb panell d'un model ajustat, `model`.

    És el de la seed `seed`, a les seves files d'interaccions. Per sèrie, una figura,
    `interactions_<sèrie>.svg`: la dependència sencera i l'efecte sense interaccions,
    de `colour`, el color de la família, i la interacció amb cada un dels
    `PARTNERS` grups més forts amb ella al model, dels números de la Part II,
    `main`: la suma de les de les columnes del grup, el doble, amb el color del valor
    del grup a l'hora de la fila.
    """
    from epf.shared.shared.saved_explanations import contributions, group_members
    from epf.shared.shared import dependence_groups, interaction_partners, per_gw
    from epf.shared.look import figure, figure_labels, unit_label
    from epf.shared.figures import group_values, measure_rows

    family = folder.name
    groups = np.array([str(group) for group in model["groups"]])
    rows = model["interaction_rows"]
    values = np.asarray(contributions.contributions(model), dtype=np.float64)[rows]
    inputs = np.asarray(model["inputs"], dtype=np.float64)[rows]
    interactions = np.asarray(model["interactions"], dtype=np.float64)
    coloured = {
        name: value[rows]
        for name, value in group_values.group_values(
            model, len(model["inputs"])
        ).items()
    }
    for name in dependence_groups.present(model):
        (j,) = group_members.members(model, name)
        strengths = measure_rows.rows(
            main, "partner_strength", family, seed=seed, rank=0, subject=name
        )
        partners = list(
            strengths.sort_values("value", ascending=False, kind="stable")[
                "other_subject"
            ]
        )[: interaction_partners.PARTNERS]
        shown = [
            (values[:, j], None, "sencera"),
            (interactions[:, j, j], None, "sense interaccions"),
        ] + [
            (
                2 * interactions[:, j, groups == partner].sum(axis=1),
                partner,
                f"amb {figure_labels.GROUP_LABELS[partner]}",
            )
            for partner in partners
        ]
        x = inputs[:, j] / per_gw.PER_GW
        drawing = figure.panel_grid(
            len(shown), _INTERACTIONS_PER_ROW, _INTERACTIONS_ASPECT, shared_x=True
        )
        for panel, (y, partner, title) in zip(drawing.panels, shown, strict=False):
            if partner is None:
                panel.points(x, y, colour=colour, **figure.point_style(x.size))
            else:
                panel.points(
                    x,
                    y,
                    by_value=coloured[partner],
                    scale=figure.VALUE_SCALE,
                    **figure.point_style(x.size, coloured=True),
                )
                figure.colorbar(
                    drawing,
                    panel,
                    panel,
                    unit_label.unit_label(
                        "valor del grup", figure_labels.GROUP_UNITS[partner]
                    ),
                )
            panel.title(title)
        figure.label_once(
            drawing,
            unit_label.unit_label(figure_labels.GROUP_LABELS[name], "GW"),
            unit_label.unit_label("contribució", str(model["unit"])),
        )
        figure.save(drawing, folder, f"interactions_{name}")


def draw(folder, main, secondary, colour):
    """Dibuixa la dependència i les interaccions d'una família a `folder`.

    De `colour`, el seu color, i dels números de la Part II de la passada, `main` i
    `secondary`. Les interaccions, si el model que dibuixa les porta.
    """
    from epf.shared.figures import dependence, first_explained

    found = first_explained.first_explained(folder)
    if found is None:
        return
    seed, path = found
    with np.load(path) as model:
        dependence.dependence(folder, seed, model, main, secondary, colour)
        if "interactions" in model:
            _interactions(folder, seed, model, main, colour)
