"""The neighbours an outlier is scored against, and how many scores are kept."""

# Neighbours of a value, on each side: the adjacent hours of the chronological series, a
# day centred on the hour, and the same hour of the surrounding days, each day of the
# week once on each side.
HOUR_HALF_WIDTH = 12
DAY_HALF_WIDTH = 7

# The highest scores that are saved of each neighbourhood; it is no threshold.
HIGHEST = 100
