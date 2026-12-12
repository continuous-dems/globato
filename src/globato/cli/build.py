#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
globato.cli.build
~~~~~~~~~~~~~~~~~~

The globato build command to build a fetchez recipe and execute it.

:copyright: (c) 2025 - 2026 Regents of the University of Colorado
:license: MIT, see LICENSE for more details.
"""

import yaml
import click
import logging

from fetchez.utils import (
    parse_hook_string,
)
from fetchez.recipe import Recipe
from fetchez.spatial import parse_region
from fetchez.registry import PresetRegistry, HookRegistry
from fetchez.cli.utils import FetchezMainCommand
from fetchez.cli.pipeline import (
    PipelineExecutor,
    organize_pipeline_commands,
    make_pipeline_config,
    _parse_component_overrides,
    _parse_bundle_selectors,
    _PRESET_OVERRIDE_HELP,
)

from globato.utils import is_globato_source, is_globato_build_preset
from globato.build_config import build_dem_overrides


logger = logging.getLogger(__name__)


# --- Build command ---
CONTEXT_SETTINGS = dict(max_content_width=220)


def make_globato_preset_command(name, preset):
    """DEM preset selection with the same --set/--select syntax as Fetchez."""

    @click.command(
        name=name,
        help=preset.get("description", ""),
        epilog=_PRESET_OVERRIDE_HELP,
        cls=FetchezMainCommand,
    )
    @click.option(
        "--select",
        multiple=True,
        metavar="KEY=VALUE",
        help="Select preset hooks by configuration value (repeatable).",
    )
    @click.option(
        "--set",
        "set_values",
        multiple=True,
        metavar="PATH=VALUE",
        help="Override a hook: hooks[id=NAME].args.KEY=VALUE (repeatable).",
    )
    def command(select, set_values):
        result = {"type": "build_preset", "preset": name}
        selectors = _parse_bundle_selectors(select)
        overrides = _parse_component_overrides(set_values)
        if selectors:
            result["select"] = selectors
        if overrides:
            result["overrides"] = overrides
        return result

    return command


class GlobatoPipelineExecutor(PipelineExecutor):
    def module_allowed(self, name, meta):
        return is_globato_source(meta)

    def bundle_allowed(self, name, bundle):
        return is_globato_source(bundle)

    def preset_allowed(self, name, preset):
        return not is_globato_build_preset(preset)

    def hook_allowed(self, name, meta):
        return True

    def get_command(self, ctx, name):
        PresetRegistry.load_all()
        preset = PresetRegistry.get_yaml(name)

        if preset and is_globato_build_preset(preset):
            return make_globato_preset_command(name, preset)

        return super().get_command(ctx, name)

    def list_commands(self, ctx):
        """Include the DEM presets excluded from regular preset commands."""
        names = set(super().list_commands(ctx))
        PresetRegistry.load_all()
        names.update(
            name
            for name, preset in PresetRegistry.get_registry().items()
            if is_globato_build_preset(preset)
        )
        return sorted(names)

    def format_commands(self, ctx, formatter):
        PresetRegistry.load_all()

        presets = []

        for name, preset in PresetRegistry.get_registry().items():
            if not is_globato_build_preset(preset):
                continue

            cmd = self.get_command(ctx, name)
            if cmd is not None:
                presets.append((name, cmd))

        if presets:
            with formatter.section("DEM Build Methods"):
                formatter.write_dl(
                    [
                        (name, cmd.get_short_help_str(limit=80))
                        for name, cmd in sorted(presets)
                    ]
                )


@click.command("build", cls=GlobatoPipelineExecutor, chain=True)
@click.option("-R", "--region", help="Bounding box: W/E/S/N.")
@click.option(
    "-E",
    "--increment",
    help="Target DEM increment (e.g. 1s, 30m).",
)
@click.option(
    "-O", "--outname", default="globato_dem", show_default=True, help="Output basename."
)
@click.option(
    "-D",
    "--outdir",
    type=click.Path(),
    default=None,
    help="Base output directory.",
)
# @click.option(
#     "-F", "--format", default="GTiff", show_default=True, help="Output format."
# )
@click.option(
    "-P",
    "--t-srs",
    # default="EPSG:4326",
    # show_default=True,
    help="Target CRS.",
)
@click.option(
    "-N",
    "--nodata",
    type=float,
    default=-9999.0,
    show_default=True,
    help="NoData value.",
)
# @click.option("-T", "--filter", "filters", multiple=True, help="Apply a Grits filter.")
# @click.option("-C", "--clip", help="Clip output to polygon file.")
@click.option(
    "-X",
    "--extend",
    type=str,
    default="0:0",
    show_default=True,
    help="Extend region (cells[:percent]).",
)
# @click.option("-L", "--limits", type=str, default=None, help="Set global DEM limits.")
@click.option(
    "--region-srs",
    default="EPSG:4326",
    help="Set the SRS of the input bounding box (default: EPSG:4326).",
)
@click.option(
    "--modifier",
    multiple=True,
    help="Apply a recipe modifier at runtime (e.g. exclude_module:modules=csb/tnm).",
)
@click.option(
    "--schema",
    multiple=True,
    help="Apply a domain schema validation to the recipe.",
)
@click.option(
    "--threads", default=1, help="Number of parallel download threads (default: 1)."
)
@click.option(
    "--shared-cache",
    type=click.Path(),
    help="Centralized cache directory.",
)
# @click.option("--metadata", help="Global tags to inject.")
@click.option(
    "--export", type=click.Path(), help="Export to YAML instead of executing."
)
@click.option(
    "--refresh",
    is_flag=True,
    help="Force fresh API fetch, bypassing local cache.",
)
@click.option(
    "--ignore-failures",
    is_flag=True,
    default=False,
    help="Continue processing after recoverable failures. "
    "Failed entries are reported instead of aborting the pipeline.",
)
@click.option(
    "--fail-fast",
    is_flag=True,
    default=False,
    hidden=True,
    help="Deprecated: strict failure handling is now the default.",
)
@click.pass_context
def build_cmd(
    ctx,
    region,
    increment,
    outname,
    outdir,
    t_srs,
    nodata,
    extend,
    region_srs,
    modifier,
    schema,
    threads,
    shared_cache,
    export,
    refresh,
    ignore_failures,
    fail_fast,
):
    """Build and optionally execute a reproducible coastal DEM workflow.

    Components are chained from left to right.

    \b
    A Globato DEM build consists of:
      * A DEM build method, such as `mr-globato`, which defines the global
        stacking, interpolation, provenance, and output workflow.
      * One or more elevation modules or bundles. Only sources registered as
        Globato-compatible elevation streams are available through this command.
      * Optional Fetchez hooks or presets placed after a source. These are
        attached only to the preceding module or bundle and can be used to
        customize how that source is processed before it enters the DEM workflow.

    Use `globato build <DEM-method> --help` for --set/--select syntax.
    DEM settings from --increment are defaults; explicit --set takes priority.

    Use the Fetchez module, bundle, hook, and preset discovery commands to inspect
    the components that can be composed into a workflow.

    Use `--export` to write the generated recipe to YAML instead of executing it.
    The exported recipe can later be reproduced with `fetchez run`.
    """

    ctx.ensure_object(dict)
    src_region = parse_region(region) if region else None
    ctx.obj["region"] = src_region
    ctx.obj["export"] = export


@build_cmd.result_callback()
def process_build(
    commands,
    region,
    increment,
    outname,
    outdir,
    t_srs,
    nodata,
    extend,
    region_srs,
    modifier,
    schema,
    threads,
    shared_cache,
    export,
    refresh,
    ignore_failures,
    fail_fast,
):

    if fail_fast and ignore_failures:
        raise click.UsageError(
            "--fail-fast and --ignore-failures cannot be used together."
        )

    if fail_fast:
        click.secho(
            "Warning: --fail-fast is deprecated; "
            "strict failure handling is now the default.",
            fg="yellow",
            err=True,
        )

    HookRegistry.load_all()
    PresetRegistry.load_all()

    build_presets = [cmd for cmd in commands if cmd.get("type") == "build_preset"]

    pipeline_commands = [cmd for cmd in commands if cmd.get("type") != "build_preset"]

    modules, command_global_hooks = organize_pipeline_commands(pipeline_commands)

    if command_global_hooks:
        names = [
            hook.get("name") or hook.get("preset") for hook in command_global_hooks
        ]
        raise click.UsageError(
            "Globato processing hooks and presets must follow a source "
            f"module or bundle. Global components are provided by the DEM "
            f"build preset: {', '.join(str(name) for name in names)}"
        )

    if len(build_presets) > 1:
        raise click.UsageError("Only one Globato DEM build preset may be selected.")

    if build_presets:
        build_preset = build_presets[0]
    else:
        build_preset = {
            "type": "build_preset",
            "preset": "mr-globato",
        }

    preset_name = build_preset["preset"]
    preset_def = PresetRegistry.resolve(preset_name)
    if not is_globato_build_preset(preset_def):
        raise click.UsageError(f"'{preset_name}' is not a Globato DEM build preset.")

    # Fetchez applies preset-level --select before expanding nested hooks.
    # Resolve the same chain here so the generated overrides address exactly
    # the hooks that Recipe.compile() will see.
    preset_reference = {"preset": preset_name}
    if build_preset.get("select"):
        preset_reference["select"] = build_preset["select"]
    expanded_hooks = PresetRegistry.expand_hooks([preset_reference])

    try:
        preset_overrides = build_dem_overrides(
            expanded_hooks,
            increment=increment,
            target_srs=t_srs,
            nodata=nodata,
            overrides=build_preset.get("overrides"),
        )
    except (ValueError, TypeError) as exc:
        raise click.UsageError(str(exc)) from exc

    global_preset = dict(preset_reference)
    if preset_overrides:
        global_preset["overrides"] = preset_overrides
    global_hooks = [global_preset]

    parsed_modifiers = [
        {
            "name": "ensure-spatial-claim",
            "args": {
                "res": increment,
            },
        },
        {
            "name": "globatize_sources",
            "args": {
                "dst_srs": t_srs,
                "res": increment,
            },
        },
        {
            "name": "ensure-hook",
            "args": {
                "when": {
                    "hook": "stack_qc",
                    "args": {
                        "viz": True,
                    },
                },
                "ensure": {
                    "name": "stack_qc_review",
                    "scope": "global",
                    "position": "append",
                },
            },
        },
    ]

    parsed_modifiers.extend(parse_hook_string(m) for m in modifier)
    parsed_schemas = [{"name": "globato-dem"}]
    parsed_schemas.extend({"name": name} for name in schema if name != "globato-dem")

    config = make_pipeline_config(
        modules,
        name=outname,
        region=region,
        region_srs=region_srs,
        global_hooks=global_hooks,
        modifiers=parsed_modifiers,
        schemas=parsed_schemas,
        threads=threads,
    )

    batch_outname = "%name%_%batch_name%"

    ext_parts = str(extend).split(":")
    ext_cells = int(ext_parts[0]) if len(ext_parts) > 0 and ext_parts[0] else 0
    ext_pct = float(ext_parts[1]) if len(ext_parts) > 1 and ext_parts[1] else 0.0

    if ext_cells > 0 or ext_pct > 0:
        config.setdefault("modifiers", []).append(
            {
                "name": "buffer_and_cut",
                "args": {
                    "cells": ext_cells,
                    "pct": ext_pct,
                    "inc": increment,
                    "outname": batch_outname,
                },
            }
        )

    if export:
        with open(export, "w", encoding="utf-8") as f:
            yaml.dump(config, f, sort_keys=False)
        click.secho(f"Pipeline recipe exported to {export}", fg="green", bold=True)
    else:
        click.secho("Executing dynamic pipeline...", fg="cyan", bold=True, err=True)
        [
            r
            for r in Recipe.from_dict(config).run(
                shared_cache=shared_cache,
                outdir=outdir,
                refresh=refresh,
                ignore_failures=ignore_failures,
            )
        ]
