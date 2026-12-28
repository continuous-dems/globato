"""Backward-compatible import path for the ICESat-2 reader.

The implementation has moved to globato.elevation.streams.readers.icesat2.

This forwarding module is temporarily retained for compatibility with
existing downstream applications, including IVERT.
"""

import warnings

from globato.elevation.streams.readers.icesat2 import *  # noqa: F401,F403

warnings.warn(
    "globato.streams.readers.icesat2 is deprecated; "
    "use globato.elevation.streams.readers.icesat2 instead.",
    DeprecationWarning,
    stacklevel=2,
)
