"""The machine has no memory for what a JSON holds."""

from unittest import mock

mock.patch("json.loads", side_effect=MemoryError).start()
