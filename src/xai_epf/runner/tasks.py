"""What a process of a pass does: a trial or a fit, on the matrices it makes again.

They are refused where they are no longer the pass's: an edit, a new dataset or another
library halfway through a pass would enter it while its records say those it began with.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from xai_epf.models.family import Stop, Tried
from xai_epf.system import System

if TYPE_CHECKING:
    from xai_epf.passes.fitted_model import FittedModel
    from xai_epf.protocol.matrices import Matrices


class Saved(NamedTuple):
    """A fit whose file its process wrote.

    `stopped` is `None` of a family that does not stop.
    """

    seconds: float
    stopped: Stop | None
    started: str


def do_trial(
    family: str,
    seed: int,
    drawn: dict[str, Any],
    fingerprints: dict[str, str],
    set_name: str,
) -> Tried:
    from xai_epf.protocol.search.trial import trial

    # The process of the task has one of its own: the pass's is in the parent.
    return trial(family, seed, drawn, _rebuilt(System(), set_name, fingerprints))


def do_fit(
    family: str,
    where: Path,
    seed: int,
    rank: int,
    numbers: dict[str, Any] | None,
    explained_days: int | None,
    fingerprints: dict[str, str],
    set_name: str,
) -> Saved:
    """`numbers` is `None` of a family that is not searched."""
    import datetime as dt
    import time

    from xai_epf.passes import folder
    from xai_epf.protocol.fit import fit

    # The process of the task has one of its own: the pass's is in the parent.
    system = System()
    matrices = _rebuilt(system, set_name, fingerprints)
    # With the difference from UTC, because local time alone repeats when the clock goes
    # back in October.
    started = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    # After the matrices are made and before the fit loads its libraries, to count that.
    clock = time.time()
    model, stopped = fit(family, seed, rank, numbers, explained_days, matrices)
    system.write(folder.fitted_model(where, family, seed, rank), _content(model))
    return Saved(time.time() - clock, stopped, started)


def _rebuilt(system: System, set_name: str, started: Mapping[str, str]) -> "Matrices":
    """Refuse where `started`, what the pass began or went on with, no longer holds."""
    from xai_epf import Refusal
    from xai_epf.dataset import stored
    from xai_epf.inputs.information_sets import resolved
    from xai_epf.protocol import matrices
    from xai_epf.runner import fingerprints

    series, dataset = stored.series(system)
    built = matrices.matrices(series, resolved(set_name))
    now = fingerprints.fingerprints(system, built.tables(), built.deleted, dataset)
    otherwise = fingerprints.told_apart([started], now, but=())
    if otherwise:
        raise Refusal(f"the pass {otherwise}")
    return built


def _content(model: "FittedModel") -> bytes:
    """Check the explanation again as the file gives it back, in `float32`."""
    from xai_epf.models.family import Interactions
    from xai_epf.passes import fitted_model
    from xai_epf.protocol import additivity

    content = fitted_model.packed(model)
    written = fitted_model.unpacked(content)
    forecast, explanation = written.forecast, written.explanation
    if explanation is None:
        return content
    rows, interactions = explanation.interaction_rows, explanation.interactions
    distance, margin = additivity.read_back(
        explanation.base,
        explanation.values,
        explanation.prediction(forecast.days, forecast.predicted, written.reference),
        None
        if rows is None or interactions is None
        else Interactions(rows, interactions),
        explanation.unit,
    )
    additivity.refuse_past("saved explanation", model.rank, distance, margin)
    return content
