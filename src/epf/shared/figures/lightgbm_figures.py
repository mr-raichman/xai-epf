"""The tree's figures, from what the pass saved."""

import numpy as np

# Panels of the interactions per row, and the height of each one over its width.
_INTERACTIONS_PER_ROW = 2
_INTERACTIONS_ASPECT = 3 / 4


def _interactions(folder, seed, model, main, colour):
    """Draw the interactions of each series with a panel of a fitted model, `model`.

    It is that of the seed `seed`, at its rows of interactions. Per series, a figure,
    `interactions_<series>.svg`: the whole dependence and the effect without
    interactions, of `colour`, the family's colour, and the interaction with each of the
    `PARTNERS` strongest groups with it in the model, from the numbers of Part II,
    `main`: the sum of those of the group's columns, doubled, with the colour of the
    group's value at the row's hour.
    """
    from epf.shared.figures import group_values, measure_rows
    from epf.shared.look import figure, figure_labels, unit_label
    from epf.shared.shared import dependence_groups, interaction_partners, per_gw
    from epf.shared.shared.saved_explanations import contributions, group_members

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
            len(shown),
            _INTERACTIONS_PER_ROW,
            _INTERACTIONS_ASPECT,
            shared_x=True,
            shared_y=False,
        )
        for panel, (y, partner, title) in zip(drawing.panels, shown, strict=False):
            if partner is None:
                panel.points(
                    x, y, colour=colour, **figure.point_style(x.size, coloured=False)
                )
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
    """Draw the dependence and the interactions of a family in `folder`.

    Of `colour`, its colour, and from the numbers of Part II of the pass, `main` and
    `secondary`. The interactions, if the model it draws carries them.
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
