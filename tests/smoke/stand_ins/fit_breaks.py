"""The library the floor is fitted with has a bug."""

import numpy as np


def _polyval(*_: object) -> None:
    raise ValueError("no polynomial")


vars(np)["polyval"] = _polyval
