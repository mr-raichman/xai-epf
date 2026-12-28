"""The dataset made from the downloaded files, checked, written and drawn."""

import datetime as dt

import pandas as pd

from xai_epf.dataset import contents
from xai_epf.door import Door


def build(door: Door) -> None:
    from xai_epf.dataset import consistency, indicators, stored

    span, summed, asked = contents.contents()
    frames, read = indicators.read(door, asked, span)
    found = _series(frames, summed, span)
    content = stored.content(found)
    # Checked as the models will read it, and before it is written, so that a refused
    # dataset leaves the previous one as it was.
    consistency.check(stored.table(content))
    stored.save(door, content, read)
    for name, frame in found.items():
        _describe(door, name, frame)


def _describe(door: Door, name: str, frame: pd.DataFrame) -> None:
    """Write what describes a series, in its folder: its figures and its outliers."""
    from xai_epf import paths
    from xai_epf.dataset.figures import histograms, outliers, series
    from xai_epf.dataset.outliers import report
    from xai_epf.look.figure import save

    where = paths.series_figures(name)
    save(door, series.drawing(name, frame), where, name)
    save(door, histograms.drawing(name, frame), where, f"histograms_{name}")
    scores = report(door, name, frame)
    marked = outliers.drawing(name, frame.index, *scores)
    save(door, marked, where, f"outliers_{name}")


def _series(
    frames: dict[str, pd.DataFrame],
    summed: dict[str, list[int]],
    span: tuple[dt.date, dt.date],
) -> dict[str, pd.DataFrame]:
    """Return each series in days by hours, within `span`.

    `frames` are the indicators, by the name of their folder, and `summed` the numbers
    of those each series sums.
    """
    return {
        name: _summed([frames[contents.folder(name, number)] for number in ids], span)
        for name, ids in summed.items()
    }


def _summed(parts: list[pd.DataFrame], span: tuple[dt.date, dt.date]) -> pd.DataFrame:
    """Return the sum of the indicators of a series, `parts`, in days by hours.

    It goes from its first day within `span` to the last without any day missing: a day
    that none of its indicators published, like that of the blackout, is left empty.
    """
    total = sum(parts[1:], parts[0])
    total = total.loc[pd.Timestamp(span[0]) : pd.Timestamp(span[1])]
    return total.reindex(
        pd.date_range(total.index[0], total.index[-1], freq="D", name="day")
    )
