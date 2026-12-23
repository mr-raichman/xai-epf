"""The correlogram of the errors of each family of a pass, from the Ljung-Box test."""

# Where 95 % of the autocorrelations of a white noise fall: within ±1.96/√T, with T the
# length of the series, here the days with an error (Hyndman and Athanasopoulos, 2021).
_WHITE_NOISE_Z = 1.96

# Columns of the figure, one family per panel, and the height of each panel over its
# width.
_AUTOCORRELATION_PER_ROW = 3
_AUTOCORRELATION_ASPECT = 3 / 4


def report(where, numbers, colours):
    """Draw the correlogram of the errors of each family that has the test, in `where`.

    From the pass's numbers, `numbers`, as `tables.write` returns them: of each family,
    the autocorrelations of the series stitched from all the seeds, its p-value and its
    days. It goes to `autocorrelation.svg`, of each family's colour from `colours`; it
    marks the distance of the partition and the week, and where 95 % of the
    autocorrelations would fall if the error were white noise.
    """
    import numpy as np

    from epf.outside import json
    from epf.shared import families
    from epf.shared.calendar.days_per_week import DAYS_PER_WEEK
    from epf.shared.family_folders import family_files
    from epf.shared.figures.ljung_box import p_value
    from epf.shared.look import figure, figure_labels, unit_label
    from epf.shared.shared.number_files import PART_I_SECONDARY

    found = numbers[PART_I_SECONDARY]
    stitched = found[found["seed"].isna()]
    tested = set(stitched.loc[stitched["measure"] == "ljung_box_q", "family"])
    checked = [family for family in families.EVERY if family in tested]
    if not checked:
        return
    # The same for each family of a pass, that of its information set.
    record = where / checked[0] / family_files.FAMILY_RECORD
    gap = json.read(record)["gap"]
    drawing = figure.panel_grid(
        len(checked),
        _AUTOCORRELATION_PER_ROW,
        _AUTOCORRELATION_ASPECT,
        shared_x=False,
        shared_y=True,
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
