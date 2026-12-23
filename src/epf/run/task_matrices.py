"""The matrices a task makes, which must be the ones its pass began with.

A task whose code, matrices or libraries are no longer those of the pass is refused.
"""


def _refuse_changed(started, built):
    """Refuse a task if the code, the matrices or the libraries are not those of before.

    `started` are the fingerprints the pass or its continuation began with, and `built`
    the matrices the task has made. An edit or other matrices halfway through a pass
    would enter it while the records say those of before.
    """
    from epf import Refusal
    from epf.run.pass_fingerprints import DIFFERENT, fingerprints

    now = fingerprints(built)
    then = [other for name, other in DIFFERENT.items() if now[name] != started[name]]
    if then:
        raise Refusal(f"la passada es va començar amb {' i '.join(then)}")


def built_for(set_name, started):
    """Return the matrices of the information set `set_name` a task makes.

    It makes them from the dataset, and refuses the task as `_refuse_changed` does with
    the fingerprints `started`.
    """
    from epf.shared.information_sets import resolved_set
    from epf.run import day_files, matrix

    built = matrix.matrices(day_files.series(), resolved_set.resolved(set_name))
    _refuse_changed(started, built)
    return built
