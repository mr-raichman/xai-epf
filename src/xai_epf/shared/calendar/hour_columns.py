"""The column of each hour of a local day, by its name: `h00` to `h23`."""

from xai_epf.shared.calendar.hours_per_day import HOURS_PER_DAY

HOUR_COLUMNS = [f"h{hour:02d}" for hour in range(HOURS_PER_DAY)]
