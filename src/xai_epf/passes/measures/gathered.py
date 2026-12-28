"""What the measures and the figures read of a family's fitted models, each read once.

A file after another, so that the arrays of one are not there while the next is read.
"""

import functools
from collections.abc import Collection
from pathlib import Path
from typing import NamedTuple

import numpy as np

from xai_epf.door import Door
from xai_epf.passes.family_record import FamilyRecord
from xai_epf.passes.fitted_model import Explanation, Forecast
from xai_epf.passes.measures.part_ii.model import Summary


class First(NamedTuple):
    """The first fitted model of a family with some contribution."""

    seed: int
    rank: int
    explanation: Explanation
    contributions: np.ndarray


class Gathered(NamedTuple):
    """What is read of the fitted models of a family, or of some of them.

    By seed and rank: `scores`; of an interpreted family, `summaries`, None of a model
    with no contribution; and of one with a day counter, the counter's share,
    `counters`. By seed: the forecast of its best configuration, `forecasts`; and, of
    one with some contribution, the deviation and the magnitude of each group among its
    models, `stabilities`.
    """

    scores: dict[tuple[int, int], dict[str, float]]
    summaries: dict[tuple[int, int], Summary | None]
    counters: dict[tuple[int, int], float]
    forecasts: dict[int, Forecast]
    stabilities: dict[int, dict[str, tuple[float, float]]]
    first: First | None


def gathered(
    door: Door,
    files: dict[tuple[int, int], Path],
    record: FamilyRecord,
    at_the_hour: Collection[str],
) -> Gathered:
    """Return what is read of a family, `files` by seed and rank, in their order.

    `at_the_hour` are the groups read at the row's hour.
    """
    import itertools

    return functools.reduce(
        _joined,
        (
            _of_seed(door, seed, dict(fits), record, at_the_hour)
            for seed, fits in itertools.groupby(
                files.items(), key=lambda fit: fit[0][0]
            )
        ),
    )


def _joined(one: Gathered, other: Gathered) -> Gathered:
    return Gathered(
        one.scores | other.scores,
        one.summaries | other.summaries,
        one.counters | other.counters,
        one.forecasts | other.forecasts,
        one.stabilities | other.stabilities,
        one.first or other.first,
    )


def _of_seed(
    door: Door,
    seed: int,
    files: dict[tuple[int, int], Path],
    record: FamilyRecord,
    at_the_hour: Collection[str],
) -> Gathered:
    from xai_epf.passes.measures.part_ii.stability import stability

    found = functools.reduce(
        _joined,
        (
            _of_model(door, seed, rank, path, record, at_the_hour)
            for (_, rank), path in files.items()
        ),
    )
    explained = [summary for summary in found.summaries.values() if summary]
    # The rows of each model serve this alone, and weigh too much for all the seeds.
    return found._replace(
        summaries={
            key: summary and summary._replace(rows=None)
            for key, summary in found.summaries.items()
        },
        stabilities={seed: stability(explained)} if explained else {},
    )


def _of_model(
    door: Door,
    seed: int,
    rank: int,
    path: Path,
    record: FamilyRecord,
    at_the_hour: Collection[str],
) -> Gathered:
    from xai_epf import paths
    from xai_epf.passes import fitted_model
    from xai_epf.passes.explanation import contributions
    from xai_epf.passes.measures.part_ii.model import counter_share, summary

    model = fitted_model.read(door, path)
    found = Gathered(
        scores={(seed, rank): model.scores},
        summaries={},
        counters={},
        forecasts={} if rank else {seed: model.forecast},
        stabilities={},
        first=None,
    )
    if not record.interpreted and record.counter is None:
        return found
    explanation = model.explanation
    if explanation is None:
        raise ValueError(f"{paths.relative(path)}: it holds no explanation")
    values = contributions(explanation.values)
    if record.counter is not None:
        share = counter_share(explanation.columns, values, record.counter)
        found = found._replace(counters={(seed, rank): share})
    if record.interpreted:
        told = summary(
            explanation.inputs,
            explanation.columns,
            explanation.groups,
            explanation.interactions,
            explanation.unit,
            values,
            at_the_hour,
            selection=record.selection,
        )
        found = found._replace(
            summaries={(seed, rank): told},
            first=First(seed, rank, explanation, values) if told else None,
        )
    return found
