"""The matrices a task makes, which must be the ones its pass began with.

A task whose code, matrices or libraries are no longer those of the pass is refused.
"""


def _refuse_changed(started, built):
    """Refusa una tasca si el codi, les matrius o les biblioteques no són els d'abans.

    `started` són les empremtes amb què va començar la passada o la seva continuació, i
    `built` les matrius que la tasca ha fet. Una edició o unes altres matrius a mitja
    passada hi entrarien mentre els registres diuen les d'abans.
    """
    from epf import Refusal
    from epf.run.pass_fingerprints import DIFFERENT, fingerprints

    now = fingerprints(built)
    then = [other for name, other in DIFFERENT.items() if now[name] != started[name]]
    if then:
        raise Refusal(f"la passada es va començar amb {' i '.join(then)}")


def built_for(set_name, started):
    """Torna les matrius de l'information set `set_name` que fa una tasca.

    Les fa del dataset, i refusa la tasca com `_refuse_changed` amb les empremtes
    `started`.
    """
    from epf.shared.information_sets import resolved_set
    from epf.run import day_files, matrix

    built = matrix.matrices(day_files.series(), resolved_set.resolved(set_name))
    _refuse_changed(started, built)
    return built
