"""El correlograma dels errors de cada família d'una passada, del test de Ljung-Box."""

# On cauen el 95 % de les autocorrelacions d'un soroll blanc: dins de ±1.96/√T, amb T la
# llargada de la sèrie, aquí els dies amb error (Hyndman i Athanasopoulos, 2021).
_WHITE_NOISE_Z = 1.96

# Columnes de la figura, una família per panell, i l'alçada de cada panell entre la seva
# amplada.
_AUTOCORRELATION_PER_ROW = 3
_AUTOCORRELATION_ASPECT = 3 / 4


def report(where, numbers, colours):
    """Dibuixa el correlograma dels errors de cada família que té el test, a `where`.

    Dels números de la passada, `numbers`, com els torna `tables.write`: de cada
    família, les autocorrelacions de la sèrie cosida de totes les seeds, el seu valor p
    i els seus dies. Va a `autocorrelation.svg`, del color de cada família de
    `colours`; marca la distància de la partició i la setmana, i on cauria el 95 % de
    les autocorrelacions si l'error fos soroll blanc.
    """
    import numpy as np

    from epf.shared import families
    from epf.shared.family_folders import family_files
    from epf.shared.look import figure, figure_labels, unit_label
    from epf.shared.calendar.days_per_week import DAYS_PER_WEEK
    from epf.outside import json
    from epf.shared.figures.ljung_box import p_value
    from epf.shared.shared.number_files import PART_I_SECONDARY

    found = numbers[PART_I_SECONDARY]
    stitched = found[found["seed"].isna()]
    tested = set(stitched.loc[stitched["measure"] == "ljung_box_q", "family"])
    checked = [family for family in families.EVERY if family in tested]
    if not checked:
        return
    # El mateix a cada família d'una passada, el del seu information set.
    record = where / checked[0] / family_files.FAMILY_RECORD
    gap = json.read(record)["gap"]
    drawing = figure.panel_grid(
        len(checked), _AUTOCORRELATION_PER_ROW, _AUTOCORRELATION_ASPECT, shared_y=True
    )
    for panel, family in zip(drawing.panels, checked, strict=False):
        rows = stitched[stitched["family"] == family]
        lags = rows[rows["measure"] == "autocorrelation"]
        value = rows.loc[rows["measure"] == "ljung_box_p", "value"].item()
        days = rows.loc[rows["measure"] == "ljung_box_days", "value"].item()
        panel.bars(
            lags["subject"].astype(int),
            lags["value"].astype(float),
            colour=colours[family],
            width=figure.BAR_WIDTH,
        )
        bound = _WHITE_NOISE_Z / np.sqrt(days)
        panel.band(
            -bound,
            bound,
            colour=figure.REFERENCE_COLOUR,
            opacity=figure.BAND_OPACITY,
            bordered=False,
        )
        for lag in (gap, DAYS_PER_WEEK):
            panel.vertical(lag, **figure.REFERENCE_LINE)
        panel.horizontal(0, **figure.REFERENCE_LINE)
        panel.title(f"{figure_labels.FAMILY_LABELS[family]}\n{p_value.p_value(value)}")
    figure.label_once(
        drawing, unit_label.unit_label("retard", "dies"), "autocorrelació"
    )
    figure.save(drawing, where, "autocorrelation")
