#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
globato.elevation.hooks.binds.bind_value
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Bind a constant value to a point-stream field

:copyright: (c) 2026 Regents of the University of Colorado
:license: MIT, see LICENSE for more details.
"""

import logging
import numpy as np

from fetchez.hooks import FetchHook
from fetchez import utils

from globato.utils import add_field_to_recarray

logger = logging.getLogger(__name__)


class BindValue(FetchHook):
    """Injects a constant flat value into a specific column for all points in a stream.
    Useful for overriding classifications or setting baseline confidences.
    """

    name = "bind-value"
    meta_stage = "stream"
    meta_category = "stream-transform"
    meta_consumes = "point-stream"
    meta_produces = "point-stream"
    meta_aliases = ["bind_value"]
    meta_desc = "Injects a flat value into a specific point-stream column."

    DTYPE_MAP = {
        "w": np.float32,
        "u": np.float32,
        "classification": np.uint8,
        "confidence": np.int16,
    }

    def __init__(self, column="classification", value=0, overwrite=True, **kwargs):
        """
        Args:
            column (str): Target array column (e.g., 'classification', 'confidence').
            value (int/float): The flat value to assign.
            overwrite (bool): If True, overwrites existing values. If False, only
                              assigns the value if the column didn't exist yet.
        """

        super().__init__(**kwargs)
        self.column = column.lower()
        self.overwrite = utils.str2bool(overwrite)

        target_dtype = self.DTYPE_MAP.get(self.column, np.float32)
        self.value = target_dtype(value)

    def _process(self, stream):
        for chunk in stream:
            if self.column not in chunk.dtype.names:
                chunk = add_field_to_recarray(
                    chunk, self.column, type(self.value), self.value
                )

            else:
                if self.overwrite:
                    chunk[self.column][:] = self.value

            yield chunk

    def run(self, entries):
        for mod, entry in entries:
            if self.is_point_stream(entry):
                entry["stream"] = self._process(entry["stream"])
        return entries
