"""The columns a matrix carries of the calendar, by name: the hour and the weekday."""

from xai_epf.shared.calendar.days_per_week import DAYS_PER_WEEK

HOUR = "hour"

# The day of the week, in seven dummies, as the tree and the elastic net read them; the
# network makes a single column of it, `DAY_OF_WEEK`, in `run/shared/dnn/inputs.py`.
DAY_OF_WEEK = "day_of_week"
DAY_OF_WEEK_COLUMNS = [f"{DAY_OF_WEEK}_{number}" for number in range(DAYS_PER_WEEK)]
