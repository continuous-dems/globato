#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
globato.recipes.schemas.globato_build
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Validate resolved Globato DEM recipes before components are initialized.

Works with direct MultiStack (mr-globato) and SideStack fusion (mrs-globato)
without depending on the name of either preset. This schema receives the
*expanded* recipe from fetchez.recipe.Recipe.compile().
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
        hooks = config.get("global_hooks", [])
        if not isinstance(hooks, list):
            return False, ["global_hooks must be a list of expanded hooks"]
        if any(not isinstance(hook, Mapping) for hook in hooks):
            return False, ["global_hooks must contain expanded hook mappings"]

        modules = config.get("modules", [])
        if not isinstance(modules, list) or not modules:
            errors.append("DEM recipe must contain at least one source module")

        ids = [hook["id"] for hook in hooks if "id" in hook]
        for identifier, count in Counter(ids).items():
            if count > 1:
                errors.append(f"Duplicate global hook id: {identifier!r}")

        def stages(name):
            return [
                (index, hook)
                for index, hook in enumerate(hooks)
                if hook.get("name") == name
            ]

        def single(name, *, required=False):
            matches = stages(name)
            if len(matches) > 1:
                errors.append(
                    f"Expected at most one {name!r} stage; got {len(matches)}"
                )
                return None
            if required and not matches:
                errors.append(f"Missing required {name!r} stage")
            return matches[0] if matches else None

        direct = single("multi_stack")
        side = single("side_stack")
        combine = single("stack_combine")
        binary = single("ms_binary_cudem", required=True)
        stream = single("raster_stream", required=True)
        stack_qc = single("stack_qc")
        qc = single("fusion_consistency")
        qc_stages = stages("fusion_consistency")

        fusion_provenance = single("fusion_provenance")

        if direct is not None:
            if side is not None or combine is not None:
                errors.append(
                    "Cannot mix direct multi_stack and side_stack/stack_combine accumulation"
                )
            accumulator = direct
        elif side is not None and combine is not None:
            if not side[0] < combine[0]:
                errors.append("side_stack must precede stack_combine")
            accumulator = combine
        else:
            errors.append(
                "DEM must use multi_stack or side_stack followed by stack_combine"
            )
            accumulator = None

        if side is None and (
            qc is not None
            or stack_qc is not None
            or (qc_stages or fusion_provenance is not None)
        ):
            errors.append(
                "fusion_consistency/stack_qc/fusion_provenance requires side_stack"
            )
        if (
            accumulator is not None
            and stream is not None
            and not accumulator[0] < stream[0]
        ):
            errors.append("raster_stream must follow the final accumulation stage")
        if stream is not None and binary is not None and not stream[0] < binary[0]:
            errors.append("ms_binary_cudem must follow raster_stream")

        # The first focus switches the active product to the combined multi-stack;
        # the second makes the interpolated DEM available to downstream output hooks.
        for target, start, stop in (
            ("multi_stack", accumulator, stream),
            ("ms_binary_cudem", binary, None),
        ):
            if start is None:
                continue
            matched_focus = [
                index
                for index, hook in stages("focus_sink")
                if _args(hook).get("target") == target
                and index > start[0]
                and (stop is None or index < stop[0])
            ]
            if not matched_focus:
                errors.append(
                    f"Missing focus_sink targeting {target!r} after its producer"
                )

        if stream is not None:
            stream_args = _args(stream[1])
            if stream_args.get("stream_type") != "raster":
                errors.append("raster_stream.stream_type must be 'raster'")
            if stream_args.get("stage") != "collection":
                errors.append("raster_stream.stage must be 'collection'")

        # Validate side-stack artifact edges, without requiring optional QC.
        # A QC stage (fusion_consistency, stack_qc) reads the side-stack artifact
        # and writes the one stack_combine reads; with both, they chain in order.

        if side is not None and combine is not None:
            expected_artifact = _args(side[1]).get("output_artifact", "side-stack")
            previous_index = side[0]

            if not isinstance(expected_artifact, str) or not expected_artifact:
                errors.append("side_stack.output_artifact must be a nonempty name")

            qc_stages = sorted(
                (stage[0], name, stage[1], defaults)
                for name, stage, defaults in (
                    (
                        "fusion_consistency",
                        qc,
                        {
                            "source_artifact": "side-stack",
                            "output_artifact": "qc-side-stack",
                        },
                    ),
                    (
                        "stack_qc",
                        stack_qc,
                        {
                            "source_artifact": "side-stack",
                            "output_artifact": "qc-side-stack",
                        },
                    ),
                )
                if stage is not None
            )

            for index, name, hook, defaults in qc_stages:
                label = hook.get("id") or name
                args = {**defaults, **_args(hook)}

                source_artifact = args["source_artifact"]
                output_artifact = args["output_artifact"]

                if not previous_index < index < combine[0]:
                    errors.append(
                        f"{label}: QC must occur between side_stack "
                        "and stack_combine in processing order"
                    )

                if source_artifact != expected_artifact:
                    errors.append(
                        f"{label}: source_artifact {source_artifact!r} "
                        f"does not match upstream artifact {expected_artifact!r}"
                    )

                if not isinstance(output_artifact, str) or not output_artifact:
                    errors.append(f"{label}: output_artifact must be a nonempty name")
                elif output_artifact == source_artifact:
                    errors.append(
                        f"{label}: output_artifact must differ from source_artifact"
                    )

                expected_artifact = output_artifact
                previous_index = index

            # Validate the FINAL artifact, after all QC stages.
            combine_args = _args(combine[1])
            if combine_args.get("source_artifact", "side-stack") != expected_artifact:
                errors.append(
                    "stack_combine.source_artifact must match "
                    f"the final upstream artifact {expected_artifact!r}"
                )

            if fusion_provenance is not None:
                provenance_args = _args(fusion_provenance[1])

                if fusion_provenance[0] < combine[0]:
                    errors.append("fusion_provenance must follow stack_combine")

                if (
                    provenance_args.get("source_artifact", "side-stack")
                    != expected_artifact
                ):
                    errors.append(
                        "fusion_provenance.source_artifact must match "
                        f"the final fusion artifact {expected_artifact!r}"
                    )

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

        if binary is not None:
            errors.extend(_validate_interpolation(_args(binary[1])))

        return not errors, errors


def _args(hook):
    args = hook.get("args", {})
    return args if isinstance(args, Mapping) else {}


def _positive_resolution(value):
    try:
        resolution = float(str2inc(value))
        return resolution if math.isfinite(resolution) and resolution > 0 else None
    except (TypeError, ValueError, OverflowError, AttributeError):
        return None


def _sequence(value):
    if isinstance(value, str):
        return [item.strip() for item in value.split("/")]
    if isinstance(value, (list, tuple)):
        return list(value)
    return None


def _validate_interpolation(args):
    errors = []
    res_values = _sequence(args.get("resolutions"))
    if not res_values or any(_positive_resolution(item) is None for item in res_values):
        return ["ms_binary_cudem.resolutions must contain positive resolutions"]
    resolutions = [_positive_resolution(item) for item in res_values]
    if any(
        a >= b or math.isclose(a, b, rel_tol=1e-9)
        for a, b in zip(resolutions, resolutions[1:])
    ):
        errors.append("ms_binary_cudem.resolutions must be strictly finest-to-coarsest")

    steps = args.get("steps")
    if type(steps) is not int or steps < 0 or steps != len(resolutions) - 1:
        errors.append(
            f"ms_binary_cudem.steps must equal len(resolutions) - 1 ({len(resolutions) - 1})"
        )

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
