"""One trial: its numbers fitted on the training rows, scored on the validation ones.

It is given no other row.
"""

from typing import Any

from xai_epf.passes.models.family import Tried


def trial(
    family: str,
    seed: int,
    drawn: dict[str, Any],
    fingerprints: dict[str, str],
    set_name: str,
) -> Tried:
    """Try the numbers `drawn` of a family at a seed.

    The `fingerprints` are those the pass began, or went on, with.
    """
    from xai_epf.door import Door
    from xai_epf.passes import split
    from xai_epf.passes.models.families import FAMILIES, SEARCHERS
    from xai_epf.passes.protocol.rebuilt import rebuilt

    # The process of the task has a door of its own: the pass's is in the parent.
    matrices = rebuilt(Door(), set_name, fingerprints)
    parts = split.split(seed, matrices.deleted, matrices.information.gap)
    rows = matrices.rows(FAMILIES[family].matrix, in_price=False)
    return SEARCHERS[family].tried(
        rows.on(parts.training), rows.on(parts.validation), drawn, seed
    )
