#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
globato.elevation.hooks.writers.nc_writer
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Writes the stream to netcdf

:copyright: (c) 2016 - 2026 Regents of the University of Colorado
:license: MIT, see LICENSE for more details.
"""

import os
import logging

import numpy as np

from fetchez.hooks import FetchHook

logger = logging.getLogger(__name__)


class WriteNC(FetchHook):
    """Saves a stream of NumPy structured arrays to a flat NetCDF4 file.
    Dynamically adapts to whatever columns are present in the stream.

    Usage:
      --hook write_nc
    """

    name = "write_nc"
    meta_stage = "stream"
    meta_desc = "Write a point stream to netcdf."
    meta_category = "stream-sink"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def run(self, entries):
        try:
            import netCDF4 as nc
        except ImportError:
            logger.error(f"[{self.name}] netCDF4 library is required. Skipping hook.")
            return entries

        for mod, entry in entries:
            if not self.has_stream(entry):
                continue

            stream = entry.get("stream")
            dst_fn = entry.get("dst_fn", "output")
            base_name = os.path.splitext(dst_fn)[0]
            nc_out = f"{base_name}_classified.nc"

            outdir = getattr(mod, "_outdir", os.path.dirname(dst_fn))
            nc_out = os.path.join(outdir, os.path.basename(nc_out))

            logger.info(
                f"[{self.name}] Attaching NetCDF sink: {os.path.basename(nc_out)}"
            )

            entry["stream"] = self._intercept_and_write(stream, nc_out, nc)

            entry.setdefault("artifacts", {})[self.name] = nc_out

        return entries

    def _intercept_and_write(self, stream, out_path, nc_lib):
        """Creates the NetCDF and appends to it chunk-by-chunk."""

        with nc_lib.Dataset(out_path, "w", format="NETCDF4") as rootgrp:
            rootgrp.createDimension("photon", None)

            variables = {}
            current_idx = 0

            for chunk in stream:
                n_pts = len(chunk)
                if n_pts == 0:
                    yield chunk
                    continue

                if current_idx == 0:
                    for field in chunk.dtype.names:
                        dt = chunk[field].dtype

                        if dt.kind in ["S", "U", "O"]:
                            var = rootgrp.createVariable(
                                field, str, ("photon",), zlib=True
                            )

                        else:
                            var = rootgrp.createVariable(
                                field, dt, ("photon",), zlib=True
                            )

                        variables[field] = var

                    rootgrp.description = "Globato Streamed ICESat-2 Point Cloud"
                    rootgrp.history = (
                        "Generated via Globato Pipe-and-Filter Architecture"
                    )

                for field in chunk.dtype.names:
                    data = chunk[field]

                    if data.dtype.kind in ["S", "O"]:
                        data = np.char.decode(data.astype("S"), "utf-8")

                    variables[field][current_idx : current_idx + n_pts] = data

                current_idx += n_pts

                yield chunk

            if current_idx > 0:
                logger.info(
                    f"[{self.name}] Successfully wrote {current_idx} points to {os.path.basename(out_path)}"
                )
