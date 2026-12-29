"""The dataset made from the downloaded files, checked, written and drawn."""

import pandas as pd

from xai_epf.dataset import contents
from xai_epf.system import System


def build(system: System, *, downloaded: bool) -> None:
    """Look for no file where `downloaded`: a download has just left every one there."""
    from xai_epf.dataset import consistency, indicators, stored

    span, summed, asked = contents.contents()
    frames, read = indicators.read(system, asked, span, downloaded=downloaded)
    found = _series(frames, summed)
    content = stored.content(found)
    # Checked as the models will read it, and before writing: a refused dataset leaves
    # the previous one as it was.
    consistency.check(stored.table(content))
    stored.save(system, content, read)
    for name, frame in found.items():
        _describe(system, name, frame)


def _describe(system: System, name: str, frame: pd.DataFrame) -> None:
    from xai_epf.dataset.outliers import report
    from xai_epf.figures.dataset import histograms, outliers, series
    from xai_epf.figures.look.figure import save
    from xai_epf.files import paths

    where = paths.series_figures(name)
    save(system, series.drawing(name, frame), where, name)
    save(system, histograms.drawing(name, frame), where, f"histograms_{name}")
    scores = report(system, name, frame)
    marked = outliers.drawing(name, frame.index, *scores)
    save(system, marked, where, f"outliers_{name}")


def _series(
    frames: dict[str, pd.DataFrame], summed: dict[str, list[int]]
) -> dict[str, pd.DataFrame]:
    return {
        name: _summed([frames[contents.folder(name, number)] for number in ids])
        for name, ids in summed.items()
    }


def _summed(parts: list[pd.DataFrame]) -> pd.DataFrame:
    """Leave empty a day that no indicator published, like the blackout's."""
    total = sum(parts[1:], parts[0])
    return total.reindex(
        pd.date_range(total.index[0], total.index[-1], freq="D", name="day")
    )
