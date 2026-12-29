#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
globato.dem.recipes.schemas.globato_dem
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Validate resolved Globato DEM recipes before components are initialized.

This schema checks the expanded recipe from fetchez.recipe.Recipe.compile().
It is a guardrail for DEM build presets and user overrides, not a complete
workflow specification. Known components are checked when present; custom
producers and alternative artifact names are allowed. Consumers remain
responsible for validating actual artifact availability and numerical schemas.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping

from fetchez.recipes.schemas import BaseSchema
from fetchez.utils import str2inc


class GlobatoDEMSchema(BaseSchema):
    """Check DEM stage, artifact, and interpolation configuration integrity."""

    name = "globato-dem"
    meta_desc = "Validate Globato DEM accumulation and interpolation pipelines."
    default_strict = True

    def run(self, config):
        errors: list[str] = []
        # -- Expanded recipe structure -----------------------------------
        # Validate the input shape before inspecting individual hooks.
        hooks = config.get("global_hooks", [])
        if not isinstance(hooks, list):
            return False, ["global_hooks must be a list of expanded hooks"]

        if any(not isinstance(hook, Mapping) for hook in hooks):
            return False, ["global_hooks must contain expanded hook mappings"]

        modules = config.get("modules", [])
        if not isinstance(modules, list) or not modules:
            errors.append("DEM recipe must contain at least one source module")

        # -- Hook instance identity --------------------------------------
        # Explicit IDs must be unique so overrides identify one component.
        ids = [hook["id"] for hook in hooks if "id" in hook]
        for identifier, count in Counter(ids).items():
            if count > 1:
                errors.append(f"Duplicate global hook id: {identifier!r}")

        # -- Known native stages -----------------------------------------
        # These checks currently model a single native assembly workflow.
        # No specific producer or interpolator is mandatory. Revisit the
        # cardinality constraints when supporting multiple independent builds.
        def stages(name):
            return [
                (index, hook)
                for index, hook in enumerate(hooks)
                if hook.get("name") == name
            ]

        def single(name):
            matches = stages(name)
            if len(matches) > 1:
                errors.append(
                    f"Expected at most one {name!r} stage; got {len(matches)}"
                )
                return None
            return matches[0] if matches else None

        direct = single("multi_stack")
        side = single("side_stack")
        combine = single("stack_combine")
        binary = single("ms_binary_cudem")
        stream = single("raster_stream")
        single("stack_qc")
        single("fusion_consistency")

        fusion_provenance = single("fusion_provenance")

        # -- Native accumulation and processing order --------------------
        # Guard the known direct and side-stack pathways against accidental
        # mixing or reversed ordering. Other producers need not be declared.
        accumulator = direct if direct is not None else combine
        if direct is not None and (side is not None or combine is not None):
            errors.append(
                "Cannot mix direct multi_stack and side_stack/stack_combine accumulation"
            )
        if side is not None and combine is not None and side[0] >= combine[0]:
            errors.append("side_stack must precede stack_combine")

        if (
            accumulator is not None
            and stream is not None
            and not accumulator[0] < stream[0]
        ):
            errors.append("raster_stream must follow the final accumulation stage")

        if stream is not None and binary is not None and not stream[0] < binary[0]:
            errors.append("ms_binary_cudem must follow raster_stream")

        # -- Active elevation product selection ---------------------------
        # Native assembly leaves source entries available. Select a product
        # before raster streaming, without requiring a particular producer
        # or target name (measured, modeled, filtered, etc.).
        if accumulator is not None and stream is not None:
            selections = [
                (index, hook)
                for index, hook in stages("focus_sink")
                if accumulator[0] < index < stream[0]
            ]

            if not selections:
                errors.append(
                    "Missing focus_sink between elevation accumulation "
                    "and raster_stream"
                )

        for _, hook in stages("focus_sink"):
            target = _args(hook).get("target")

            if not _artifact_name(target):
                errors.append("focus_sink.target must be a nonempty artifact name")

        # -- Raster stream configuration ---------------------------------
        # The native DEM raster-stream adapter operates at collection time.
        if stream is not None:
            stream_args = _args(stream[1])
            if stream_args.get("stream_type") != "raster":
                errors.append("raster_stream.stream_type must be 'raster'")
            if stream_args.get("stage") != "collection":
                errors.append("raster_stream.stage must be 'collection'")

        # -- QC artifact configuration -----------------------------------
        # Validate names and preserve the original evidence. Do not require
        # a linear QC chain or infer which custom hook produces an artifact;
        # actual source availability is checked by the runtime consumer.

        for name in ("fusion_consistency", "stack_qc"):
            for _, hook in stages(name):
                label = hook.get("id") or name
                args = _args(hook)

                source = args.get("source_artifact", "side-stack")
                output = args.get("output_artifact", "qc-side-stack")

                if not _artifact_name(source):
                    errors.append(f"{label}: source_artifact must be a nonempty name")

                if not _artifact_name(output):
                    errors.append(f"{label}: output_artifact must be a nonempty name")

                if source == output:
                    errors.append(
                        f"{label}: output_artifact must differ from source_artifact"
                    )

        # -- Native grid configuration -----------------------------------
        # Explicit resolutions must be positive. The standard side-stack
        # and assembly stages must agree on their configured grid settings.
        # Actual grid compatibility is checked by the elevation library.
        for stage in (direct, side, combine):
            if stage is not None:
                resolution = _args(stage[1]).get("res")
                if resolution is not None and _positive_resolution(resolution) is None:
                    errors.append(
                        f"{stage[1]['name']}.res must be a positive resolution"
                    )

        if side is not None and combine is not None:
            for key in ("res", "crs"):
                lhs = _args(side[1]).get(key)
                rhs = _args(combine[1]).get(key)
                if lhs is not None and rhs is not None:
                    if key == "res":
                        lnum, rnum = (
                            _positive_resolution(lhs),
                            _positive_resolution(rhs),
                        )
                        mismatch = (
                            lnum is not None
                            and rnum is not None
                            and not math.isclose(lnum, rnum, rel_tol=1e-9)
                        )
                    else:
                        mismatch = (
                            str(lhs).strip().casefold() != str(rhs).strip().casefold()
                        )
                    if mismatch:
                        errors.append(
                            f"side_stack and stack_combine must use the same {key}"
                        )

        # -- Assembly and provenance consistency -------------------------
        # In the single-assembly workflow, provenance must follow assembly
        # and describe the same selected source artifact, not necessarily
        # the latest QC output. Revisit pairing for multi-assembly recipes.
        if combine is not None and fusion_provenance is not None:
            combine_source = _args(combine[1]).get("source_artifact", "side-stack")

            provenance_source = _args(fusion_provenance[1]).get(
                "source_artifact", "side-stack"
            )

            if fusion_provenance[0] < combine[0]:
                errors.append("fusion_provenance must follow stack_combine")

            if provenance_source != combine_source:
                errors.append(
                    "fusion_provenance.source_artifact must match "
                    "stack_combine.source_artifact"
                )

        # -- Interpolation parameters ------------------------------------
        # Validate the Binary CUDEM ladder only when that method is present.
        if binary is not None:
            errors.extend(_validate_interpolation(_args(binary[1])))

        return not errors, errors


def _artifact_name(value):
    """A nonempty artifact selector; existence is a runtime concern."""
    return isinstance(value, str) and bool(value.strip())


def _args(hook):
    """Read optional expanded hook arguments."""
    args = hook.get("args", {})
    return args if isinstance(args, Mapping) else {}


def _positive_resolution(value):
    """Check a configured increment using the existing increment parser."""
    try:
        resolution = float(str2inc(value))
        return resolution if math.isfinite(resolution) and resolution > 0 else None
    except (TypeError, ValueError, OverflowError, AttributeError):
        return None


def _sequence(value):
    """Accept slash-delimited settings or explicit sequences."""
    if isinstance(value, str):
        return [item.strip() for item in value.split("/")]
    if isinstance(value, (list, tuple)):
        return list(value)
    return None


def _validate_interpolation(args):
    """Check tier ordering and the associated step, weight and blend counts."""
    errors = []
    # Resolutions define the finest-to-coarsest interpolation ladder.
    res_values = _sequence(args.get("resolutions"))
    if not res_values or any(_positive_resolution(item) is None for item in res_values):
        return ["ms_binary_cudem.resolutions must contain positive resolutions"]
    resolutions = [_positive_resolution(item) for item in res_values]
    if any(
        a >= b or math.isclose(a, b, rel_tol=1e-9)
        for a, b in zip(resolutions, resolutions[1:])
    ):
        errors.append("ms_binary_cudem.resolutions must be strictly finest-to-coarsest")

    # Each transition between adjacent tiers needs one step.
    steps = args.get("steps")
    if type(steps) is not int or steps < 0 or steps != len(resolutions) - 1:
        errors.append(
            f"ms_binary_cudem.steps must equal len(resolutions) - 1 ({len(resolutions) - 1})"
        )

    # One finite, nonnegative weight per transition.
    weights = _sequence(args.get("weights"))
    if weights is None or len(weights) != len(resolutions) - 1:
        errors.append(
            f"ms_binary_cudem.weights must contain {len(resolutions) - 1} values"
        )
    else:
        for weight in weights:
            try:
                number = float(weight)
                if not math.isfinite(number) or number < 0:
                    raise ValueError
            except (TypeError, ValueError, OverflowError):
                errors.append(
                    "ms_binary_cudem.weights must be finite non-negative numbers"
                )
                break

    # One nonnegative integer blend distance per resolution tier.
    blends = _sequence(args.get("blend_dists"))
    if blends is None or len(blends) != len(resolutions):
        errors.append(
            f"ms_binary_cudem.blend_dists must contain {len(resolutions)} values"
        )
    else:
        for blend in blends:
            try:
                number = float(blend)
                if not math.isfinite(number) or number < 0 or not number.is_integer():
                    raise ValueError
            except (ValueError, TypeError, OverflowError):
                errors.append(
                    "ms_binary_cudem.blend_dists must be non-negative integer distances"
                )
                break
    return errors
