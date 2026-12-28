"""The families of the copies, one a forecast.

The Ljung-Box test of their errors is not made, because they fit nothing. The rMAE of
each family is over the copy of the week before, as in Lago et al. (2021), and the other
two give a secondary one.
"""

from xai_epf.passes.models.family import Family
from xai_epf.passes.models.naive.copies import (
    DAY_LAG,
    WEEK_LAG,
    WEEKDAYS_FROM_YESTERDAY,
    previous_day,
    previous_week,
    similar_day,
)

# The `fixed` of each is the days it copies.
FAMILIES = (
    Family(
        name="naive_similar_day",
        model="naive",
        meaning="the previous day's price, and from Saturday to Monday that of the "
        "week before",
        matrix="daily",
        fixed={
            "lag": DAY_LAG,
            "weekdays_from_yesterday": WEEKDAYS_FROM_YESTERDAY,
            "lag_otherwise": WEEK_LAG,
        },
        fitted=similar_day,
        benchmark=True,
        interpreted=False,
        ljung_box_tested=False,
        denominator="secondary",
    ),
    Family(
        name="naive_previous_week",
        model="naive",
        meaning="the price of the same hour a week before",
        matrix="daily",
        fixed={"lag": WEEK_LAG},
        fitted=previous_week,
        benchmark=True,
        interpreted=False,
        ljung_box_tested=False,
        denominator="main",
    ),
    Family(
        name="naive_previous_day",
        model="naive",
        meaning="the price of the same hour the day before",
        matrix="daily",
        fixed={"lag": DAY_LAG},
        fitted=previous_day,
        benchmark=True,
        interpreted=False,
        ljung_box_tested=False,
        denominator="secondary",
    ),
)
