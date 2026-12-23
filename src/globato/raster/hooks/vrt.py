import os
import logging
import subprocess

from fetchez.hooks import FetchHook

logger = logging.getLogger(__name__)


class BuildVRTHook(FetchHook):
    """Builds a GDAL Virtual Raster (VRT) from the current pipeline entries.

    Can be used to mosaic continuous DEMs or stack overlapping masks into bands.

    Usage:
      --hook build_vrt:output=mosaic.vrt,separate=False
    """

    name = "build_vrt"
    meta_desc = "Build a VRT from the current raster entries."
    meta_stage = "collection"
    meta_category = "raster-op"

    def __init__(self, output="mosaic.vrt", separate=False, **kwargs):
        super().__init__(**kwargs)
        self.output = os.path.abspath(output)
        self.separate = str(separate).lower() in ["true", "1", "t", "yes"]

    def run(self, entries):
        # Collect all valid files currently in the pipeline
        tifs = []
        for mod, entry in entries:
            path = entry.get("dst_fn") or entry.get("src_fn")
            if (
                path
                and os.path.exists(path)
                and path.endswith((".tif", ".tiff", ".img", ".nc"))
            ):
                tifs.append(os.path.abspath(path))

        if not tifs:
            logger.warning(
                f"[{self.name}] No valid rasters found in pipeline to build VRT."
            )
            return entries

        # Build the VRT
        logger.info(
            f"[{self.name}] Building VRT from {len(tifs)} files -> {self.output}"
        )

        try:
            from osgeo import gdal

            options = gdal.BuildVRTOptions(separate=self.separate)
            gdal.BuildVRT(self.output, tifs, options=options)
        except ImportError:
            logger.debug(
                "osgeo Python bindings not found. Falling back to gdalbuildvrt CLI."
            )
            cmd = ["gdalbuildvrt"]
            if self.separate:
                cmd.append("-separate")
            cmd.append(self.output)
            cmd.extend(tifs)

            try:
                subprocess.run(
                    cmd,
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except subprocess.CalledProcessError as e:
                logger.error(f"[{self.name}] Failed to build VRT via CLI: {e}")
                return entries

        # Register the VRT as an artifact on the FIRST entry
        # so `focus_sink` can cleanly pivot the pipeline to it!
        if entries:
            entries[0][1].setdefault("artifacts", {})[self.name] = self.output

        return entries
