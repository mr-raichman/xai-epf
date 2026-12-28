"""The disk has no space for a file."""

import errno
import os
from unittest import mock

_FULL = OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

mock.patch("pathlib.Path.write_bytes", side_effect=_FULL).start()
