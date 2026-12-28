"""The matrices a task makes again, refused where they are no longer its pass's.

An edit, a new dataset or another library halfway through a pass would enter it while
its records say those it began with.
"""

from collections.abc import Mapping

from xai_epf.door import Door
from xai_epf.passes.protocol.matrices import Matrices


def rebuilt(door: Door, set_name: str, started: Mapping[str, str]) -> Matrices:
    """Return the matrices of an information set, as the dataset has them now.

    `started` are the fingerprints the pass began, or went on, with: code and libraries
    that are no longer those are refused too.
    """
    from xai_epf import Refusal
    from xai_epf.dataset import stored
    from xai_epf.information_sets import resolved
    from xai_epf.passes.protocol import fingerprints, matrices

    series, dataset = stored.series(door)
    built = matrices.matrices(series, resolved(set_name))
    now = fingerprints.fingerprints(door, built.tables(), built.deleted, dataset)
    otherwise = fingerprints.told_apart([started], now, but=())
    if otherwise:
        raise Refusal(f"the pass {otherwise}")
    return built
