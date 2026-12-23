"""The columns a matrix carries of the calendar, by name: the hour and the weekday."""

from epf.shared.calendar.days_per_week import DAYS_PER_WEEK

HOUR = "hour"

# El dia de la setmana, en set dummies, com les llegeixen l'arbre i l'elastic net; la
# xarxa neuronal en fa una sola columna, `DAY_OF_WEEK`, a `run/shared/dnn/inputs.py`.
DAY_OF_WEEK = "day_of_week"
DAY_OF_WEEK_COLUMNS = [f"{DAY_OF_WEEK}_{number}" for number in range(DAYS_PER_WEEK)]
