#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Resolution-dependent configuration for Globato DEM presets."""

from __future__ import annotations

from collections.abc import Mapping

from fetchez.registry import apply_overrides
from fetchez.utils import str2inc


DEFAULT_STACK_WEIGHTS = (4.0, 3.0, 2.0, 1.0, 0.75, 0.5, 0.4, 0.3, 0.25, 0.2, 0.1)
DEM_WEIGHT_SCALE = (2.0, 1.0, 0.5, 0.25, 0.1)
DEFAULT_BATHY_MAX_Z = "ocean:-0.01,river:0,lake:None,wetland:0,estuary:0"


def _parse_weights(value):
    if isinstance(value, str):
        values = [item.strip() for item in value.split("/") if item.strip()]
    else:
        values = list(value)
    return sorted((float(item) for item in values), reverse=True)


def _format_inc(value, template):
    value = float(value)
    units = template.strip().lower()[-1:] if isinstance(template, str) else ""
    if units == "s":
        arcseconds = value * 3600.0
        rounded = round(arcseconds)
        if abs(arcseconds - rounded) < 1e-6:
            arcseconds = float(rounded)
        return f"{arcseconds:.12g}s"
    if units == "t":
        return f"{value * 111320.0:.12g}t"
    return f"{value:.12g}"


def _auto_resolutions(increment, max_tiers=6):
    base_res = str2inc(increment)
    if base_res is None or base_res <= 0:
        raise ValueError("DEM increment must be a positive resolution")
    is_arcseconds = isinstance(increment, str) and increment.lower().endswith("s")
    target_max_res = str2inc("15s") if is_arcseconds or base_res < 1 else 500.0
    resolutions = [base_res]
    while resolutions[-1] < target_max_res and len(resolutions) < max_tiers:
        next_res = resolutions[-1] * 3.0
        if next_res >= target_max_res:
            if abs(resolutions[-1] - target_max_res) > 1e-12:
                resolutions.append(target_max_res)
            break
        resolutions.append(next_res)
    return resolutions


def _auto_dem_weights(resolutions):
    steps = max(0, len(resolutions) - 1)
    if not steps:
        return []
    if steps <= len(DEM_WEIGHT_SCALE):
        return list(DEM_WEIGHT_SCALE[-steps:])
    result = list(DEM_WEIGHT_SCALE)
    next_weight = result[0] * 2.0
    while len(result) < steps:
        result.insert(0, next_weight)
        next_weight *= 2.0
    return result


def _normalized_blend_dists(value, tier_count):
    parts = value.split("/") if isinstance(value, str) else list(value)
    if len(parts) == 1:
        parts *= tier_count
    if len(parts) != tier_count:
        raise ValueError(
            f"Expected 1 or {tier_count} blend distances, got {len(parts)}"
        )
    distances = [int(part) for part in parts]
    if any(distance < 0 for distance in distances):
        raise ValueError("Blend distances must not be negative")
    return "/".join(map(str, distances))


def _selector(hook, hooks):
    """Choose the same selector semantics as fetchez.apply_overrides()."""
    if "id" in hook:
        return {"id": hook["id"]}
    name = hook.get("name")
    if name is None or sum(item.get("name") == name for item in hooks) != 1:
        raise ValueError(
            f"Hook {name!r} cannot be overridden unambiguously; give it an explicit id"
        )
    return {"name": name}


def _apply_named_overrides(hooks, updates):
    patch = []
    for name, args in updates.items():
        matches = [hook for hook in hooks if hook.get("name") == name]
        if len(matches) > 1:
            raise ValueError(
                f"Multiple {name!r} hooks: assign IDs before configuring DEM defaults"
            )
        if matches:
            patch.append({**_selector(matches[0], hooks), "args": args})
    return (
        apply_overrides({"hooks": hooks}, {"hooks": patch})["hooks"] if patch else hooks
    )


def build_dem_overrides(
    hooks,
    *,
    increment,
    target_srs=None,
    nodata=None,
    overrides=None,
):
    """Derive a strict preset patch from an *expanded* list of hook definitions.

    ``overrides`` is the result of Fetchez's --set parser and wins over
    generated settings.  The output can be used directly as the ``overrides``
    field of a ``{"preset": ...}`` reference.

    Only hooks present in the selected preset are updated. Missing hook names
    are never inserted. Repeated hooks must have IDs when targeted by --set.
    """
    if increment is None:
        raise ValueError("globato build requires --increment/-E")
    if not isinstance(hooks, list) or any(not isinstance(h, Mapping) for h in hooks):
        raise TypeError("hooks must be an expanded list of hook mappings")

    # apply_overrides() does the copying and validation; a no-op patch produces
    # an independent copy while preserving runtime objects if present.
    original = apply_overrides({"hooks": hooks}, {})["hooks"]
    names = {hook.get("name") for hook in original}
    if "ms_binary_cudem" not in names:
        raise ValueError(
            "DEM preset must contain an ms_binary_cudem interpolation hook"
        )

    updates = {}

    def update(name, **args):
        if name in names:
            updates.setdefault(name, {}).update(args)

    for name in (
        "provenance",
        "source_masks",
        "multi_stack",
        "side_stack_check",
        "side_stack",
        "stack_combine",
        "stack_qc",
        "stack_qc_grid",
    ):
        update(name, res=increment)
    if target_srs is not None:
        for name in (
            "multi_stack",
            "side_stack_check",
            "stack_qc",
            "stack_qc_grid",
            "side_stack",
            "stack_combine",
        ):
            update(name, crs=target_srs)
    if nodata is not None:
        update("multi_stack", nodata=nodata)

    stack_weights = "/".join(map(str, DEFAULT_STACK_WEIGHTS))
    for name in ("multi_stack", "stack_combine"):
        update(name, strategy="mixed", weight_threshold=stack_weights)

    tiers = _auto_resolutions(increment)
    steps = len(tiers) - 1
    update(
        "ms_binary_cudem",
        resolutions="/".join(
            _format_inc(resolution, increment) for resolution in tiers
        ),
        steps=steps,
        weights=_auto_dem_weights(tiers),
        blend_dists=_normalized_blend_dists("0", len(tiers)),
    )

    configured = _apply_named_overrides(original, updates)
    if overrides:
        if set(overrides) != {"hooks"}:
            raise ValueError("DEM --set overrides must target hooks[...]")
        configured = apply_overrides({"hooks": configured}, overrides)["hooks"]
        for before, after in zip(original, configured, strict=True):
            if before.get("name") != after.get("name") or before.get("id") != after.get(
                "id"
            ):
                raise ValueError("--set may not change hook name/id")

    # Preserve the exact selected preset structure; emit only changed hooks.
    # IDs disambiguate repeated hook names such as focus_sink.
    changed = []
    for before, after in zip(original, configured, strict=True):
        if before != after:
            changed.append(
                {**_selector(before, original), "args": after.get("args", {})}
            )
            # Also support non-args fields selected via --set.
            changed[-1].update(
                {
                    key: value
                    for key, value in after.items()
                    if key not in {"name", "id", "args"} and before.get(key) != value
                }
            )
    return {"hooks": changed} if changed else {}
