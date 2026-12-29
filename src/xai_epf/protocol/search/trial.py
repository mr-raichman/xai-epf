"""One trial: its numbers fitted on the training rows, scored on the validation ones.

It is given no other row.
"""

from typing import Any

from xai_epf.models.family import Tried
from xai_epf.protocol.matrices import Matrices


def trial(family: str, seed: int, drawn: dict[str, Any], matrices: Matrices) -> Tried:
    from xai_epf.models.families import FAMILIES, SEARCHERS
    from xai_epf.protocol import split

    parts = split.split(seed, matrices.deleted, matrices.information.gap)
    rows = matrices.rows(FAMILIES[family].matrix, in_price=False)
    return SEARCHERS[family].tried(
        rows.on(parts.training), rows.on(parts.validation), drawn, seed
    )
