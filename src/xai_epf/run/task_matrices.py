"""The matrices a task makes, which must be the ones its pass began with.

A task whose code, matrices or libraries are no longer those of the pass is refused.
"""

from xai_epf.door import Door
from xai_epf.run.matrix import Matrices


def _refuse_changed(started: dict[str, str], now: dict[str, str]) -> None:
    """Refuse a task if the code, the matrices or the libraries are not those of before.

    `started` are the fingerprints the pass or its continuation began with, and `now`
    those of what the task has. An edit or other matrices halfway through a pass would
    enter it while the records say those of before.
    """
    from xai_epf import Refusal
    from xai_epf.run.pass_fingerprints import DIFFERENT

    then = [other for name, other in DIFFERENT.items() if now[name] != started[name]]
    if then:
        raise Refusal(f"the pass was begun with {' and '.join(then)}")


def built_for(door: Door, set_name: str, started: dict[str, str]) -> Matrices:
    """Return the matrices of the information set `set_name` a task makes.

    It makes them from the dataset, and refuses the task as `_refuse_changed` does with
    the fingerprints `started`.
    """
    from xai_epf.run import day_files, matrix, pass_fingerprints
    from xai_epf.shared.information_sets import resolved_set

    series, dataset = day_files.series(door)
    built = matrix.matrices(series, resolved_set.resolved(set_name))
    now = pass_fingerprints.fingerprints(door, built.tables(), built.deleted, dataset)
    _refuse_changed(started, now)
    return built
