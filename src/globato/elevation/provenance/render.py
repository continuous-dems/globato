"""
globato.elevation.provenance.render
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Render persisted masks as raster and vector indexes.
"""

from __future__ import annotations

import os
import logging
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
from rasterio.features import shapes

logger = logging.getLogger(__name__)


class MaskRenderer:
    def _valid_masks(self):
        valid = []

        for dataset_id, path in sorted(self.masks.items()):
            if not os.path.exists(path):
                continue

            with rasterio.open(path) as src:
                occupied = any(
                    np.any(src.read(1, window=window))
                    for _, window in src.block_windows(1)
                )

            if not occupied:
                # Empty accepted masks are common and harmless.
                continue

            valid.append((dataset_id, path))

        return valid

    def build_vrt(self):
        if not self.output:
            return

        valid = self._valid_masks()

        if not valid:
            return

        with rasterio.open(valid[0][1]) as src:
            width = src.width
            height = src.height
            transform = src.transform
            crs = src.crs.to_wkt() if src.crs else ""

        gt = (
            f"{transform.c}, {transform.a}, {transform.b}, "
            f"{transform.f}, {transform.d}, {transform.e}"
        )

        import xml.sax.saxutils as saxutils

        xml = [
            f'<VRTDataset rasterXSize="{width}" rasterYSize="{height}">',
            f"  <SRS>{saxutils.escape(crs)}</SRS>",
            f"  <GeoTransform>{gt}</GeoTransform>",
        ]

        import xml.sax.saxutils as saxutils

        for band, (_, path) in enumerate(valid, start=1):
            with rasterio.open(path) as src:
                tags = src.tags()
                description = src.descriptions[0] or os.path.basename(path)

            rel_path = os.path.relpath(path, os.path.dirname(self.output) or ".")

            xml.extend(
                [
                    f'  <VRTRasterBand dataType="Byte" band="{band}">',
                    f"    <Description>{saxutils.escape(description)}</Description>",
                    "    <Metadata>",
                ]
            )

            for key, value in tags.items():
                xml.append(
                    f"      <MDI key={saxutils.quoteattr(key)}>"
                    f"{saxutils.escape(str(value))}</MDI>"
                )

            xml.extend(
                [
                    "    </Metadata>",
                    "    <SimpleSource>",
                    f'      <SourceFilename relativeToVRT="1">'
                    f"{saxutils.escape(rel_path)}</SourceFilename>",
                    "      <SourceBand>1</SourceBand>",
                    f'      <SrcRect xOff="0" yOff="0" '
                    f'xSize="{width}" ySize="{height}"/>',
                    f'      <DstRect xOff="0" yOff="0" '
                    f'xSize="{width}" ySize="{height}"/>',
                    "    </SimpleSource>",
                    "  </VRTRasterBand>",
                ]
            )

        xml.append("</VRTDataset>")

        output_dir = os.path.dirname(os.path.abspath(self.output))
        os.makedirs(output_dir, exist_ok=True)

        fd, tmp = tempfile.mkstemp(
            suffix=".vrt.tmp",
            dir=output_dir,
        )
        os.close(fd)

        try:
            with open(tmp, "w") as dst:
                dst.write("\n".join(xml))
            os.replace(tmp, self.output)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)

    def _footprint(self, path):
        from shapely.geometry import shape
        from shapely.ops import unary_union

        with rasterio.open(path) as src:
            scale = min(
                1.0,
                self.vector_max_size / max(src.width, src.height),
            )

            width = max(1, int(round(src.width * scale)))
            height = max(1, int(round(src.height * scale)))

            dst_transform = src.transform * src.transform.scale(
                (src.width / width), (src.height / height)
            )

            data = np.zeros((height, width), dtype=src.dtypes[0])
            reproject(
                source=rasterio.band(src, 1),
                destination=data,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=dst_transform,
                dst_crs=src.crs,
                resampling=Resampling.max,
            )
            # transform = src.transform * Affine.scale(
            #     src.width / width,
            #     src.height / height,
            # )

        occupied = data > 0
        if not np.any(occupied):
            return None

        geometries = [
            shape(geom)
            for geom, value in shapes(
                occupied.astype("uint8"),
                mask=occupied,
                transform=dst_transform,
            )
            if value
        ]

        if not geometries:
            return None

        geom = unary_union(geometries)

        # Preserve the overview-cell geometry by default and only
        # simplify when explicitly requested.
        if self.vector_simplify > 0:
            tolerance = (
                max(abs(dst_transform.a), abs(dst_transform.e)) * self.vector_simplify
            )
            geom = geom.simplify(tolerance, preserve_topology=True)

        return geom

    @staticmethod
    def _parse_group_by(group_by):
        """Normalize a grouping specification to a list of field names."""
        if group_by in (None, "", False):
            return []

        if isinstance(group_by, str):
            # Recipe arguments conventionally use slash-separated values.
            values = [value.strip() for value in group_by.split("/") if value.strip()]
        else:
            values = [str(value).strip() for value in group_by if str(value).strip()]

        return [value.upper() for value in values]

    @staticmethod
    def _aggregate_values(series, field):
        """Aggregate metadata conservatively for a dissolved vector group."""
        values = [
            value
            for value in series.dropna().tolist()
            if str(value) not in ("", "None", "Unknown")
        ]
        if not values:
            return None

        unique = sorted({str(value) for value in values})
        if len(unique) == 1:
            return unique[0]

        upper = field.upper()

        if "DATE" in upper or "YEAR" in upper:
            ordered = sorted(unique)
            return f"{ordered[0]} - {ordered[-1]}"

        if "URL" in upper:
            domains = sorted(
                {
                    urlparse(value).netloc
                    if urlparse(value).scheme and urlparse(value).netloc
                    else value
                    for value in unique
                }
            )
            return ", ".join(domains)

        return ", ".join(unique)

    def _group_vector_records(self, gdf):
        """Optionally dissolve vector records while preserving source identity semantics."""
        # Always provide one stable visualization key.
        if not self.group_by:
            gdf["GROUP_ID"] = gdf["SOURCE_ID"].astype(str)
            gdf["SOURCE_COUNT"] = 1
            return gdf

        work = gdf.copy()
        group_fields = []

        for field in self.group_by:
            if field not in work.columns:
                logger.warning(
                    "Vector group_by field %r is unavailable; falling back to SOURCE_ID",
                    field,
                )
                work[field] = None

            # Missing grouping metadata must remain source-specific rather than all
            # dissolving together into a single NULL group.
            fallback = work["SOURCE_ID"].astype(str)
            values = work[field].astype("object")
            missing = values.isna() | values.astype(str).isin(["", "None", "Unknown"])
            work[field] = values.where(~missing, fallback)
            group_fields.append(field)

        work["GROUP_ID"] = work[group_fields].astype(str).agg(" | ".join, axis=1)

        rows = []
        for group_id, frame in work.groupby("GROUP_ID", sort=True, dropna=False):
            geometry = frame.geometry.union_all()
            record = {
                "GROUP_ID": str(group_id),
                "SOURCE_COUNT": int(len(frame)),
                "geometry": geometry,
            }

            # Preserve explicit grouping fields as first-class metadata.
            for field in group_fields:
                record[field] = self._aggregate_values(frame[field], field)

            # Aggregate all remaining metadata. SOURCE_ID is intentionally not
            # expanded into a potentially enormous comma-separated list.
            for field in frame.columns:
                if field in {"geometry", "GROUP_ID", "SOURCE_ID", *group_fields}:
                    continue
                record[field] = self._aggregate_values(frame[field], field)

            rows.append(record)

        import geopandas as gpd

        return gpd.GeoDataFrame(rows, geometry="geometry", crs=gdf.crs)

    def _write_qml_style(self, gdf):
        """Write a sibling QGIS categorized style for the vector output."""
        if not self.vector_output or not self.qgis_style:
            return

        field = self.qgis_style_field
        if self.group_by and field == "SOURCE_ID":
            field = "GROUP_ID"

        if field not in gdf.columns:
            logger.warning(
                "Cannot build QGIS style for %s: field %r is missing",
                self.vector_output,
                field,
            )
            return

        import xml.sax.saxutils as saxutils

        palette = [
            "228,26,28,150",
            "55,126,184,150",
            "77,175,74,150",
            "152,78,163,150",
            "255,127,0,150",
            "255,255,51,150",
            "166,86,40,150",
            "247,129,191,150",
            "153,153,153,150",
            "102,194,165,150",
            "252,141,98,150",
            "141,160,203,150",
        ]

        values = sorted(
            {str(value) for value in gdf[field].dropna().tolist() if str(value)}
        )

        categories = []
        symbols = []

        for index, value in enumerate(values):
            escaped = saxutils.escape(value, {'"': "&quot;"})
            color = palette[index % len(palette)]
            categories.append(
                f'    <category value="{escaped}" symbol="{index}" '
                f'label="{escaped}" render="true"/>'
            )
            symbols.append(
                f"""      <symbol type="fill" name="{index}" alpha="1">
        <layer pass="0" class="SimpleFill" locked="0">
          <prop k="color" v="{color}"/>
          <prop k="outline_color" v="40,40,40,190"/>
          <prop k="outline_width" v="0.2"/>
          <prop k="style" v="solid"/>
        </layer>
      </symbol>"""
            )

        escaped_field = saxutils.escape(field, {'"': "&quot;"})
        qml = f"""<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.34.0" styleCategories="Symbology">
  <previewExpression>"{escaped_field}"</previewExpression>
  <renderer-v2 type="categorizedSymbol" attr="{escaped_field}">
    <categories>
{chr(10).join(categories)}
    </categories>
    <symbols>
{chr(10).join(symbols)}
    </symbols>
  </renderer-v2>
</qgis>
"""

        qml_path = os.path.splitext(self.vector_output)[0] + ".qml"
        try:
            with open(qml_path, "w") as dst:
                dst.write(qml)
            logger.info(
                "QGIS categorized style saved to %s (field=%s)",
                qml_path,
                field,
            )
        except Exception as exc:
            logger.warning("Failed to write QGIS style %s: %s", qml_path, exc)

    def build_vector(self):
        if not self.vector_output:
            return

        import geopandas as gpd

        records = []

        logger.info(f"building vector output: {self.vector_output}")
        for dataset_id, path in self._valid_masks():
            geom = self._footprint(path)
            if geom is None or geom.is_empty:
                continue

            with rasterio.open(path) as src:
                tags = src.tags()

            record = {
                "SOURCE_ID": dataset_id,
                "geometry": geom,
            }
            record.update(tags)
            records.append(record)

        if not records:
            return

        crs = self.profile["crs"]
        gdf = gpd.GeoDataFrame(records, geometry="geometry", crs=crs)
        gdf = self._group_vector_records(gdf)

        # Keep the canonical identifiers first for convenient GIS inspection.
        ordered = [
            name
            for name in ("GROUP_ID", "SOURCE_ID", "SOURCE_COUNT")
            if name in gdf.columns
        ]
        ordered += [
            name for name in gdf.columns if name not in ordered and name != "geometry"
        ]
        if "geometry" in gdf.columns:
            ordered.append("geometry")

        gdf = gdf[ordered]
        gdf = gdf.sort_values("GROUP_ID", kind="stable").reset_index(drop=True)

        Path(self.vector_output).parent.mkdir(parents=True, exist_ok=True)
        gdf.to_file(
            self.vector_output,
            driver="GPKG",
            engine="pyogrio",
        )

        self._write_qml_style(gdf)

    def finalize(self):
        self.build_vrt()
        self.build_vector()
