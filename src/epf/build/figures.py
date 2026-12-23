"""The histograms of a series of the dataset: its values of every hour, and of one."""

# The bins of each histogram; the hour, counted from 0, that has one of its own, the one
# that starts at 12:00; and the height of each panel divided by its width.
_HISTOGRAM_BINS = 80
_HISTOGRAM_HOUR = 12
_HISTOGRAM_ASPECT = 0.3


def histograms(name, frame):
    """Draw the histogram of the values of a series, of all the hours and of 12:00.

    `frame` is the series in days by hours, all its stretch. Two panels that share the
    axis of the values, in `histograms_<series>.svg`, in the folder of the series; an
    absent hour, like those of the blackout, does not count in it.
    """
    import numpy as np

    from epf.shared import paths
    from epf.shared.information_sets import information
    from epf.shared.look import figure, unit_label

    shown = (
        ("totes les hores", frame.to_numpy().ravel()),
        (f"hora {_HISTOGRAM_HOUR + 1}", frame.iloc[:, _HISTOGRAM_HOUR].to_numpy()),
    )
    drawing = figure.panel_grid(
        len(shown), 1, _HISTOGRAM_ASPECT, shared_x=True, shared_y=False
    )
    for panel, (heading, values) in zip(drawing.panels, shown, strict=True):
        panel.histogram(
            values[~np.isnan(values)], bins=_HISTOGRAM_BINS, colour=figure.OTHER_COLOUR
        )
        panel.title(heading)
    unit = information.KINDS[information.SERIES[name].kind].unit
    figure.label_once(drawing, unit_label.unit_label("valor horari", unit), "hores")
    figure.save(drawing, paths.DATA_FIGURES / name, f"histograms_{name}")
