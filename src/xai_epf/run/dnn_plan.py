"""The network's family, as a pass plans it."""

from typing import Any

from xai_epf.run.fixed import FIXED

# Name of the model and of its family.
_NAME = "dnn"

# The family, as a pass plans it: all the fixed numbers its trials and its fits read,
# and the `BEST` best different ones of each seed of its own search.
FAMILIES: dict[str, dict[str, Any]] = {
    _NAME: {
        "fixed": FIXED,
        "kept": "BEST",
        "searched_as": _NAME,
        "ljung_box_tested": True,
        "interpreted": True,
        "benchmark": False,
    }
}
