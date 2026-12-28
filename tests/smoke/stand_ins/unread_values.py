"""The lean variant changes the threads and the processes."""

from xai_epf.parameters import LEAN

LEAN.update(THREADS=1, WORKERS=1)
