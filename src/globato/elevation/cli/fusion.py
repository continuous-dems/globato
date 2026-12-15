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


if __name__ == "__main__":
    fusion_group()
