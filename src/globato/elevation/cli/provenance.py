"""
globato.elevation.cli.provenance
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Command-line interface for elevation provenance.
"""

import json
from functools import wraps
from pathlib import Path

import click
from rasterio.errors import RasterioError

from fetchez.cli.utils import FetchezMainGroup, FetchezMainCommand

from globato.elevation.provenance import (
    read_manifest,
    build_provenance,
    render_manifest,
)
from .fusion import _collection_from_cli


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


PROVENANCE_COMMANDS = [
    "build",
    "info",
    "render",
]


@click.group("provenance", cls=FetchezMainGroup, fetchez_commands=PROVENANCE_COMMANDS)
def provenance_group():
    """Build, inspect and render spatial observation provenance."""


@provenance_group.command("build", cls=FetchezMainCommand)
@click.argument("inputs", nargs=-1, type=INPUT)
@click.option("--manifest", type=INPUT)
@click.option("--group-by", default="GLOBATO_SURVEY_ID")
@click.option("--stage", type=click.Choice(["source", "stack"]), default="source")
@click.option("--target", type=INPUT, help="Completed FusionState for ordered replay.")
@click.option("--max-open", type=click.IntRange(min=1))
@click.option("--storage", type=click.Choice(["disk", "memory"]), default="disk")
@click.option(
    "-o",
    "--output-dir",
    required=True,
    type=click.Path(file_okay=False, path_type=Path),
)
@command_errors
def provenance_build(
    inputs, manifest, group_by, stage, target, max_open, storage, output_dir
):
    """Create a fresh provenance mask bundle."""
    collection = _collection_from_cli(inputs, manifest, group_by)
    click.echo(
        json.dumps(
            build_provenance(
                collection,
                output_dir,
                stage=stage,
                target=target,
                max_open=max_open,
                storage=storage,
            ),
            indent=2,
        )
    )


@provenance_group.command("info", cls=FetchezMainCommand)
@click.argument(
    "directory", type=click.Path(exists=True, file_okay=False, path_type=Path)
)
@command_errors
def provenance_info(directory):
    """Inspect the spatial provenance manifest."""
    click.echo(json.dumps(read_manifest(directory), indent=2))


@provenance_group.command("render", cls=FetchezMainCommand)
@click.argument(
    "directory", type=click.Path(exists=True, file_okay=False, path_type=Path)
)
@click.option("-o", "--output", type=OUTPUT)
@click.option("--vector-output", type=OUTPUT)
@click.option("--group-by")
@click.option("--vector-max-size", type=click.IntRange(min=1), default=2048)
@click.option("--vector-simplify", type=click.FloatRange(min=0), default=0.0)
@click.option("--qgis-style/--no-qgis-style", default=True)
@command_errors
def provenance_render(
    directory,
    output,
    vector_output,
    group_by,
    vector_max_size,
    vector_simplify,
    qgis_style,
):
    """Render completed masks without rereading source FusionStates."""
    if output is None and vector_output is None:
        raise ValueError("Specify a VRT or vector output")

    render_manifest(
        directory,
        output=output,
        vector_output=vector_output,
        group_by=group_by,
        vector_max_size=vector_max_size,
        vector_simplify=vector_simplify,
        qgis_style=qgis_style,
    )
