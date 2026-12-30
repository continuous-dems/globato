"""CLI for generating River bed elevations from local prepared data."""

from pathlib import Path

import click


@click.command("river-source")
@click.argument("inputs", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--out-dir", required=True, type=click.Path(file_okay=False, path_type=Path)
)
@click.option(
    "--cache-root", required=True, type=click.Path(file_okay=False, path_type=Path)
)
@click.option("--resume", is_flag=True, help="Reuse a verified completed run.")
def river_source_cmd(inputs, out_dir, cache_root, resume):
    """Generate bed elevations and a support mask from prepared River inputs."""
    from globato.bathy.science.shared.prepared import run_prepared

    try:
        report = run_prepared(
            inputs_file=inputs, out_dir=out_dir, cache_root=cache_root, resume=resume
        )
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        raise click.ClickException(str(exc)) from exc

    if report["accepted_source"]:
        click.echo(report["accepted_source"]["record"])
    else:
        click.echo(f"River not applicable: {report['details']['reason']}", err=True)
        click.echo(out_dir.resolve() / "prepared_run.json")
