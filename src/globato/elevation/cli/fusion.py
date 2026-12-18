"""
globato.elevation.cli.fusion
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Command-line interface for persisted elevation fusion states.
"""

import json
from functools import wraps
from pathlib import Path

import click
from rasterio.errors import RasterioError

from fetchez.cli.utils import FetchezMainGroup, FetchezMainCommand

from globato.elevation import fusion


INPUT = click.Path(exists=True, dir_okay=False, path_type=Path)
OUTPUT = click.Path(dir_okay=False, path_type=Path)


def command_errors(func):
    @wraps(func)
    def wrapped(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except (ValueError, OSError, RasterioError) as exc:
            raise click.ClickException(str(exc)) from exc

    return wrapped


FUSION_COMMANDS = [
    "combine",
    "compare",
    "finalize",
    "info",
    "init",
    "validate",
    "dump",
    "accumulate",
    "reduce",
]


@click.group(name="fusion", cls=FetchezMainGroup, fetchez_commands=FUSION_COMMANDS)
def fusion_group():
    """Inspect and manipulate elevation fusion states."""


@fusion_group.command("info", cls=FetchezMainCommand)
@click.argument("path", type=INPUT)
@click.option("--stats", is_flag=True, help="Scan observations and elevations.")
@click.option("--json", "as_json", is_flag=True)
@command_errors
def info_fusion(path, stats, as_json):
    """Inspect a raster's fusion metadata without reading pixels by default."""
    info = fusion.inspect(path, stats=stats)
    if as_json:
        click.echo(json.dumps(info, indent=2))
    else:
        click.echo(f"Datatype: {info['datatype']}")
        click.echo(f"Dimensions: {info['grid']['width']} x {info['grid']['height']}")
        click.echo(f"CRS: {info['grid']['crs']}")
        for key in (
            "bounds",
            "resolution",
            "dtypes",
            "nodata",
            "bands",
            "tags",
            "schema_errors",
            "statistics",
        ):
            if key in info:
                click.echo(f"{key}: {info[key]}")


@fusion_group.command("validate", cls=FetchezMainCommand)
@click.argument("paths", nargs=-1, required=True, type=INPUT)
@click.option("--deep", is_flag=True)
@command_errors
def validate_cmd(paths, deep):
    """Validate states and require exact grid compatibility."""
    fusion.validate(paths, deep=deep)
    click.echo(f"Valid: {len(paths)} fusion artifact(s)")


@fusion_group.command("init", cls=FetchezMainCommand)
@click.option("--like", type=INPUT, help="Use an existing raster's grid.")
@click.option("-R", "--region", help="West/east/south/north bounds.")
@click.option("--res", help="Grid increment, e.g. 1s.")
@click.option("--y-res", help="Optional independent Y increment.")
@click.option("--crs", default=None)
@click.option("-o", "--output", required=True, type=OUTPUT)
@click.option("--sparse/--dense", default=True)
@click.option("--overwrite", is_flag=True)
@command_errors
def init_cmd(like, region, res, y_res, crs, output, sparse, overwrite):
    """Initialize an empty FusionState."""
    if like:
        if any(v is not None for v in (region, res, y_res, crs)):
            raise ValueError("--like cannot be combined with region, resolution or CRS")

        if output.resolve() == like.resolve() or (
            output.exists() and output.samefile(like)
        ):
            raise ValueError("Output must differ from template")

        grid = fusion.FusionGrid.from_dataset(like)
    else:
        if region is None or res is None:
            raise ValueError("Specify --like or both --region and --res")

        from fetchez.spatial import Region

        bounds = Region.from_list(
            [float(v) for v in region.split("/")], srs=crs or "EPSG:4326"
        )
        grid = fusion.FusionGrid.from_region(bounds, res, y_res)

    click.echo(fusion.initialize(output, grid, sparse=sparse, overwrite=overwrite))


@fusion_group.command("combine", cls=FetchezMainCommand)
@click.argument("inputs", nargs=-1, required=True, type=INPUT)
@click.option("-o", "--output", required=True, type=OUTPUT)
@click.option("--overwrite", is_flag=True)
@click.option(
    "--max-open",
    type=click.IntRange(min=1),
    default=None,
    help="Upper bound on active input datasets (automatic by default).",
)
@command_errors
def combine_cmd(inputs, output, overwrite, max_open):
    """Add compatible states. Inputs must represent disjoint observations."""
    click.echo(fusion.combine(inputs, output, overwrite=overwrite, max_open=max_open))


@fusion_group.command("finalize", cls=FetchezMainCommand)
@click.argument("source", type=INPUT)
@click.option("-o", "--output", required=True, type=OUTPUT)
@click.option("--ndv", type=float, default=-9999)
@click.option("--overwrite", is_flag=True)
@command_errors
def finalize_cmd(source, output, ndv, overwrite):
    """Derive a finalized MultiStack without modifying the input."""
    click.echo(fusion.finalize(source, output, ndv=ndv, overwrite=overwrite))


@fusion_group.command("compare", cls=FetchezMainCommand)
@click.argument("left", type=INPUT)
@click.argument("right", type=INPUT)
@click.option("--rtol", type=float, default=0.0)
@click.option("--atol", type=float, default=0.0)
@command_errors
def compare_cmd(left, right, rtol, atol):
    """Compare states; exit nonzero if outside tolerance."""
    result = fusion.compare(left, right, rtol=rtol, atol=atol)
    click.echo(json.dumps(result, indent=2))
    if not result["equal"]:
        raise click.exceptions.Exit(1)


@fusion_group.command("dump", cls=FetchezMainCommand)
@click.argument("source", type=click.Path(dir_okay=False, allow_dash=True))
@click.option(
    "--format",
    "input_format",
    type=click.Choice(["xyz", "xyzw", "xyzwu", "fusion"]),
    default="xyz",
    show_default=True,
)
@click.option(
    "--like",
    type=INPUT,
    help="Accumulate text points on this raster grid before dumping.",
)
@click.option("-R", "--region", help="West/east/south/north grid bounds.")
@click.option("-E", "--res", help="Grid increment for accumulation.")
@click.option("--crs", help="Region CRS (default EPSG:4326). No reprojection.")
@click.option("--chunk-size", type=click.IntRange(min=1), default=100000)
@click.option(
    "--weight",
    type=click.Choice(["mean", "sum"]),
    default="mean",
    help="Representative weight for finalized points.",
)
@click.option("-o", "--output", type=OUTPUT)
@click.option("--overwrite", is_flag=True)
@command_errors
def dump_cmd(
    source, input_format, like, region, res, crs, chunk_size, weight, output, overwrite
):
    """Dump local text points or finalized fusion cells as XYZWU.

    With a grid, accumulate ALL text chunks before finalizing. Without a grid,
    pass through original observations. Use '-' for text stdin.
    """
    from contextlib import ExitStack
    from tempfile import TemporaryDirectory
    import numpy as np
    import rasterio
    from globato.elevation.fusion.storage import staged_output

    if source != "-" and not Path(source).is_file():
        raise ValueError(f"Input does not exist: {source}")
    if output is not None:
        for path in (source if source != "-" else None, like):
            if path is not None and (
                output.resolve() == Path(path).resolve()
                or (output.exists() and output.samefile(path))
            ):
                raise ValueError("Output must differ from inputs")
    if input_format == "fusion" and (
        source == "-" or any(v is not None for v in (like, region, res, crs))
    ):
        raise ValueError("Fusion raster input requires a path and no grid options")
    if like and any(v is not None for v in (region, res, crs)):
        raise ValueError("--like cannot be combined with region, resolution or CRS")
    if (
        not like
        and any(v is not None for v in (region, res, crs))
        and not (region and res)
    ):
        raise ValueError("Specify both --region and --res")

    def raster_chunks(dataset):
        datatype = fusion.detect_fusion_datatype(dataset)
        if datatype == fusion.FUSION_STATE_DATATYPE:
            fusion.validate_fusion_state(dataset)
        elif datatype == fusion.FINALIZED_FUSION_DATATYPE:
            fusion.validate_finalized_fusion(dataset)
        else:
            raise ValueError("Expected a FusionState or FinalizedFusion raster")
        for _, window in dataset.block_windows(1):
            if datatype == fusion.FUSION_STATE_DATATYPE:
                final = fusion.FusionState.from_dataset(dataset, window).finalize()
            else:
                final = fusion.FinalizedFusion.from_dataset(dataset, window)
            yield from final.dump(weight=weight)

    def records(stack):
        if input_format == "fusion":
            yield from raster_chunks(stack.enter_context(rasterio.open(source)))
            return
        stream = (
            click.get_text_stream("stdin")
            if source == "-"
            else stack.enter_context(open(source, encoding="utf-8"))
        )
        chunks = text_chunks(stream, input_format, chunk_size)
        if not like and not region:
            yield from chunks
            return
        if like:
            grid = fusion.FusionGrid.from_dataset(like)
        else:
            from fetchez.spatial import Region

            bounds = Region.from_list(
                [float(v) for v in region.split("/")], srs=crs or "EPSG:4326"
            )
            grid = fusion.FusionGrid.from_region(bounds, res)
        temp = stack.enter_context(TemporaryDirectory())
        with fusion.FusionAccumulator(grid, Path(temp) / "working.tif") as accumulator:
            for points in chunks:
                accumulator.add_points(points)
            for window in accumulator.store.windows():
                yield from accumulator.store.read(window).finalize().dump(weight=weight)

    with ExitStack() as stack:
        if output is None:
            stream = click.get_text_stream("stdout")
        else:
            tmp = stack.enter_context(staged_output(output, overwrite=overwrite))
            stream = stack.enter_context(open(tmp, "w", encoding="utf-8"))
        for points in records(stack):
            fields = points.dtype.names or ()
            data = np.column_stack(
                [
                    points[n]
                    if n in fields
                    else np.full(len(points), 1.0 if n == "w" else 0.0)
                    for n in "xyzwu"
                ]
            )
            np.savetxt(stream, data, fmt="%.17g")


def text_chunks(stream, input_format, chunk_size):
    import numpy as np

    names = list(input_format)
    rows = []
    for line_no, line in enumerate(stream, 1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        try:
            row = tuple(float(v) for v in line.split())
            if len(row) != len(names):
                raise ValueError("wrong column count")
        except ValueError as exc:
            raise ValueError(
                f"Invalid {input_format} record on line {line_no}: {exc}"
            ) from exc
        rows.append(row)
        if len(rows) == chunk_size:
            yield np.array(rows, dtype=[(n, "f8") for n in names])
            rows = []
    if rows:
        yield np.array(rows, dtype=[(n, "f8") for n in names])


@fusion_group.command("accumulate", cls=FetchezMainCommand)
@click.argument("source", type=click.Path(dir_okay=False, allow_dash=True))
@click.option(
    "--format",
    "input_format",
    type=click.Choice(["xyz", "xyzw", "xyzwu"]),
    default="xyz",
)
@click.option("--like", type=INPUT)
@click.option("-R", "--region")
@click.option("-E", "--res")
@click.option("--crs")
@click.option("--chunk-size", type=click.IntRange(min=1), default=100000)
@click.option("--source-weight", type=float, default=1.0)
@click.option("--source-uncertainty", type=float, default=0.0)
@click.option("-o", "--output", required=True, type=OUTPUT)
@click.option("--overwrite", is_flag=True)
@command_errors
def accumulate_cmd(
    source,
    input_format,
    like,
    region,
    res,
    crs,
    chunk_size,
    source_weight,
    source_uncertainty,
    output,
    overwrite,
):
    """Persist all observations as additive sufficient statistics (no reprojection)."""
    from contextlib import ExitStack
    from globato.elevation.fusion.operations import _distinct_output

    inputs = [p for p in (source if source != "-" else None, like) if p is not None]
    _distinct_output(output, inputs)
    if like:
        if any(v is not None for v in (region, res, crs)):
            raise ValueError("--like cannot be combined with region, resolution or CRS")
        grid = fusion.FusionGrid.from_dataset(like)
    else:
        if not region or not res:
            raise ValueError("Specify --like or both --region and --res")
        from fetchez.spatial import Region

        bounds = Region.from_list(
            [float(v) for v in region.split("/")], srs=crs or "EPSG:4326"
        )
        grid = fusion.FusionGrid.from_region(bounds, res)
    with ExitStack() as stack:
        stream = (
            click.get_text_stream("stdin")
            if source == "-"
            else stack.enter_context(open(source, encoding="utf-8"))
        )
        result = fusion.accumulate(
            text_chunks(stream, input_format, chunk_size),
            output,
            grid,
            overwrite=overwrite,
            source_weight=source_weight,
            source_uncertainty=source_uncertainty,
        )
    click.echo(result)


@fusion_group.command("reduce", cls=FetchezMainCommand)
@click.argument("inputs", nargs=-1, required=True, type=INPUT)
@click.option(
    "--strategy",
    type=click.Choice(sorted(fusion.VALID_STRATEGIES)),
    default="mixed",
    show_default=True,
)
@click.option("--weight-threshold", default="1", show_default=True)
@click.option("--max-open", type=click.IntRange(min=1))
@click.option("-o", "--output", required=True, type=OUTPUT)
@click.option("--overwrite", is_flag=True)
@command_errors
def reduce_cmd(inputs, strategy, weight_threshold, max_open, output, overwrite):
    """Reduce whole FusionState contributions in supplied order."""
    click.echo(
        fusion.reduce(
            inputs,
            output,
            strategy=strategy,
            weight_threshold=weight_threshold,
            max_open=max_open,
            overwrite=overwrite,
        )
    )


if __name__ == "__main__":
    fusion_group()
