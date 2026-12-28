"""The floor's family."""

from xai_epf.passes.models.family import Family
from xai_epf.passes.models.floor.cubic import DEGREE, READS, fitted

FAMILIES = (
    Family(
        name="floor",
        model="floor",
        matrix="hourly",
        fixed={"degree": DEGREE},
        fitted=fitted,
        benchmark=True,
        interpreted=False,
        ljung_box_tested=True,
        reads=READS,
    ),
)
