"""
globato.elevation.fusion.operations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Bounded-memory operations on persisted FusionStates.
"""

from contextlib import ExitStack
from pathlib import Path
from numbers import Integral
import os

import numpy as np
import rasterio
from rasterio.enums import ColorInterp

from .grid import FusionGrid
from .lineage import (
    input_reference,
    make_lineage,
    write_lineage,
    read_lineage,
    lineage_path,
    IDENTITY_TAGS,
)
from .schema import FUSION_STATE_BANDS, FINALIZED_FUSION_BANDS, FUSION_STATE_VERSION
from .storage import FusionStore, staged_output
from .recovery import checkpoint_status, require_completed_state
from .state import FusionState, FinalizedFusion, finalize_block
from .validation import (
    fusion_schema_errors,
    numerical_errors,
    detect_fusion_datatype,
    finalized_numerical_errors,
)
from .schema import FUSION_STATE_DATATYPE, FINALIZED_FUSION_STORAGE_TAG


def _distinct_output(output, inputs):
    target = Path(output).resolve()
    if any(
        target == Path(p).resolve() or (target.exists() and target.samefile(p))
        for p in inputs
    ):
        raise ValueError("Output must differ from all inputs")


def initialize(path, grid, *, sparse=True, overwrite=False):
    with staged_output(path, overwrite=overwrite) as tmp:
        with FusionStore.create(tmp, grid, sparse=sparse, overwrite=True):
            pass

        write_lineage(tmp, make_lineage(grid, "initialize", opaque=True))

    return Path(path)


def _input_budget(max_open):
    if max_open is not None:
        if (
            not isinstance(max_open, Integral)
            or isinstance(max_open, bool)
            or max_open < 1
        ):
            raise ValueError("max_open must be a positive integer")

    # Cap active handles, not total inputs. Reserve room for GDAL sidecars,
    # output, other process activity and multiple descriptors per dataset.
    budget = 32
    try:
        import resource

        soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
        if soft != resource.RLIM_INFINITY:
            try:
                used = len(os.listdir("/proc/self/fd"))
            except OSError:
                used = 16
            budget = max(1, min(budget, (soft - used - 8) // 3))

    except (ImportError, OSError, ValueError):
        pass

    return min(budget, max_open) if max_open is not None else budget


def _ordered_inputs(inputs, output, max_open):
    """Resolve disjoint file references and determine a common reader budget."""
    paths = [Path(p).resolve() for p in inputs]
    if not paths:
        raise ValueError("At least one input is required")

    seen = set()
    for path in paths:
        require_completed_state(path)
        info = path.stat()
        key = (info.st_dev, info.st_ino)
        if key in seen:
            raise ValueError("Duplicate input artifact")

        seen.add(key)

    _distinct_output(output, paths)
    budget = _input_budget(max_open)
    with FusionStore.open(paths[0]) as first:
        grid = first.grid

    return paths, grid, budget


def combine(inputs, output, *, overwrite=False, max_open=None):
    """Add disjoint inputs in order using a bounded FIFO batch of readers."""
    paths, grid, budget = _ordered_inputs(inputs, output, max_open)
    references = [input_reference(p) for p in paths]
    for key in ("artifact_id", "contribution_id"):
        known = [ref[key] for ref in references if ref.get(key)]
        if len(set(known)) != len(known):
            raise ValueError(f"Repeated declared {key}; explicit resolution required")

    with staged_output(output, overwrite=overwrite) as tmp:
        with FusionStore.create(
            tmp,
            grid,
            overwrite=True,
            tags={"GLOBATO_STACK_STRATEGY": "mean", "GLOBATO_FUSION_ROLE": "combined"},
        ) as dst:
            for offset in range(0, len(paths), budget):
                with ExitStack() as stack:
                    sources = [
                        stack.enter_context(FusionStore.open(p, grid=grid))
                        for p in paths[offset : offset + budget]
                    ]
                    for window in dst.windows():
                        if offset == 0:
                            state = sources[0].read(window)
                            remaining = sources[1:]
                        else:
                            state = dst.read(window)
                            remaining = sources

                        for src in remaining:
                            state.data += src.read(window).data

                        # Always write later batches, including cancellations to zero.
                        if offset or np.any(state.data):
                            dst.write(state, window)

        write_lineage(tmp, make_lineage(grid, "combine", references))

    return Path(output)


def accumulate(
    chunks,
    output,
    grid,
    *,
    overwrite=False,
    source_weight=1.0,
    source_uncertainty=0.0,
    lineage_inputs=None,
    lineage_settings=None,
):
    """Persist additive observations from a stream of structured point chunks."""
    from .accumulator import FusionAccumulator

    with staged_output(output, overwrite=overwrite) as tmp:
        with FusionAccumulator(grid, tmp, overwrite=True) as accumulator:
            for points in chunks:
                accumulator.add_points(
                    points,
                    source_weight=source_weight,
                    source_uncertainty=source_uncertainty,
                )

        write_lineage(
            tmp,
            make_lineage(
                grid,
                "accumulate",
                lineage_inputs or (),
                settings={
                    **(lineage_settings or {}),
                    "source_weight": float(source_weight),
                    "source_uncertainty": float(source_uncertainty),
                },
                opaque=lineage_inputs is None,
            ),
        )

    return Path(output)


def reduce(
    inputs,
    output,
    *,
    strategy="mixed",
    weight_threshold="1",
    overwrite=False,
    max_open=None,
):
    """Reduce ordered whole artifacts. Each input is one contribution."""
    from .collection import FusionCollection

    paths, grid, budget = _ordered_inputs(inputs, output, max_open)
    return FusionCollection(paths, grid=grid).reduce(
        output,
        strategy=strategy,
        weight_threshold=weight_threshold,
        overwrite=overwrite,
        max_open=budget,
    )


def finalize(
    source,
    output,
    *,
    ndv=-9999,
    overwrite=False,
    preserve_tags=False,
    statistics=False,
    tags=None,
    source_hint=None,
    allow_working=False,
):
    """Write the existing seven-band float32 MultiStack representation."""
    _distinct_output(output, [source])
    if not allow_working:
        require_completed_state(source)

    with (
        FusionStore.open(source) as src,
        staged_output(output, overwrite=overwrite) as tmp,
    ):
        profile = src.dataset.profile.copy()
        profile.update(
            driver="GTiff",
            dtype="float32",
            nodata=ndv,
            count=len(FINALIZED_FUSION_BANDS),
            compress="lzw",
            predictor=2,
        )
        with rasterio.open(tmp, "w", **profile) as dst:
            dst.colorinterp = [ColorInterp.undefined] * dst.count
            for i, name in enumerate(FINALIZED_FUSION_BANDS, 1):
                dst.set_band_description(i, name)

            for window in src.windows():
                state = src.read(window)
                dst.write(
                    finalize_block(state, ndv=ndv),
                    window=window,
                )

            # Preserve descriptive and reduction metadata, not cache receipts.
            output_tags = {
                k: v
                for k, v in src.tags.items()
                if preserve_tags
                or not k.startswith(("GLOBATO_SIDESTACK", "GLOBATO_QC", "STATISTICS_"))
            }
            output_tags.update(tags or {})
            for key in IDENTITY_TAGS:
                output_tags.pop(key, None)

            dst.update_tags(**output_tags)
            dst.update_tags(
                GLOBATO_DATATYPE=FINALIZED_FUSION_STORAGE_TAG,
                GLOBATO_FUSION_VERSION=str(FUSION_STATE_VERSION),
            )
        if statistics:
            with rasterio.open(tmp, "r+") as dst:
                all_stats = dst.stats(approx=False)
                for index, stats in enumerate(all_stats, 1):
                    band_tags = {
                        k: v
                        for k, v in dst.tags().items()
                        if k
                        in (
                            "GLOBATO_DATATYPE",
                            "GLOBATO_FUSION_VERSION",
                            "GLOBATO_STACK_STRATEGY",
                            "GLOBATO_WEIGHT_TIERS",
                            "VERSION",
                        )
                    }
                    dst.update_tags(
                        bidx=index,
                        STATISTICS_MINIMUM=str(stats.min),
                        STATISTICS_MAXIMUM=str(stats.max),
                        STATISTICS_MEAN=str(stats.mean),
                        STATISTICS_STDDEV=str(stats.std),
                        DESCRIPTION=FINALIZED_FUSION_BANDS[index - 1],
                        **band_tags,
                    )
        reference = input_reference(source)
        if source_hint is not None:
            reference["path"] = str(Path(source_hint).resolve())

        write_lineage(
            tmp,
            make_lineage(
                src.grid,
                "finalize",
                [reference],
                settings={
                    "nodata": "nan" if np.isnan(ndv) else float(ndv),
                    "dtype": "float32",
                },
                representation=FINALIZED_FUSION_STORAGE_TAG,
                contribution=reference.get("contribution_id"),
            ),
        )

    return Path(output)


def inspect(path, *, stats=False):
    """Inspect either numerical representation, using bounded windows for stats."""
    with rasterio.open(path) as src:
        grid = FusionGrid.from_dataset(src)
        datatype = detect_fusion_datatype(src)
        result = dict(
            path=str(path),
            grid=grid.to_dict(),
            bounds=list(grid.bounds),
            resolution=list(grid.resolution),
            bands=list(src.descriptions),
            dtypes=list(src.dtypes),
            nodata=src.nodata,
            tags=src.tags(),
            schema_errors=fusion_schema_errors(src),
            datatype=datatype or "unknown",
            storage_datatype=src.tags().get("GLOBATO_DATATYPE"),
        )
        result["checkpoint_status"] = checkpoint_status(path)
        result["identity"] = {
            key: src.tags().get(key) for key in IDENTITY_TAGS if src.tags().get(key)
        }
        if lineage_path(Path(path).resolve()).exists():
            try:
                read_lineage(path)
                result["identity_status"] = "manifest_bound"
            except (ValueError, OSError, rasterio.errors.RasterioError) as exc:
                result["identity_status"] = "invalid"
                result["lineage_error"] = str(exc)
        else:
            result["identity_status"] = "unbound" if result["identity"] else "legacy"

        if stats:
            if result["schema_errors"]:
                raise ValueError("; ".join(result["schema_errors"]))
            occupied = valid = 0
            count = 0.0
            zmin, zmax = np.inf, -np.inf
            accumulated = datatype == FUSION_STATE_DATATYPE
            for _, window in src.block_windows(1):
                if accumulated:
                    state = FusionState.from_dataset(src, window)
                    final = state.finalize()
                    occupied += int(np.count_nonzero(state.observation_mask()))
                    count += float(np.sum(state["count"]))
                else:
                    final = FinalizedFusion.from_dataset(src, window)
                    count += float(np.sum(final.count[final.valid]))
                valid += int(np.count_nonzero(final.valid))
                z = final.z[final.valid & np.isfinite(final.z)]
                if z.size:
                    zmin, zmax = min(zmin, float(z.min())), max(zmax, float(z.max()))

            result["statistics"] = dict(
                occupied_cells=occupied if accumulated else None,
                valid_cells=valid,
                observation_count=count,
                observation_count_scope="all" if accumulated else "valid_cells",
                z_min=zmin if np.isfinite(zmin) else None,
                z_max=zmax if np.isfinite(zmax) else None,
            )
    return result


def validate(paths, *, deep=False, lineage=False):
    paths = list(paths)
    if not paths:
        raise ValueError("At least one input is required")

    grid = None
    for path in paths:
        if lineage:
            read_lineage(path)
        with rasterio.open(path) as src:
            errors = fusion_schema_errors(src)
            actual = FusionGrid.from_dataset(src)
            if grid is not None:
                errors.extend(grid.compatibility_errors(actual))

            if errors:
                raise ValueError(f"{path}: " + "; ".join(errors))

            grid = actual
            if deep:
                for _, window in src.block_windows(1):
                    if detect_fusion_datatype(src) == FUSION_STATE_DATATYPE:
                        errors = numerical_errors(FusionState.from_dataset(src, window))
                    else:
                        final = FinalizedFusion.from_dataset(src, window)
                        errors = finalized_numerical_errors(final)

                    if errors:
                        raise ValueError(f"{path}, {window}: " + "; ".join(errors))


def compare(left, right, *, rtol=0.0, atol=0.0):
    """Compare all seven statistics, plus observed and valid coverage."""
    if not all(np.isfinite(v) and v >= 0 for v in (rtol, atol)):
        raise ValueError("Tolerances must be finite and nonnegative")

    n = len(FUSION_STATE_BANDS)
    maxima = np.zeros(n)
    squared = np.zeros(n)
    mismatches = np.zeros(n, dtype=np.int64)
    observed_diff = valid_diff = cells = 0
    with FusionStore.open(left) as a, FusionStore.open(right, grid=a.grid) as b:
        for window in a.windows():
            x, y = a.read(window), b.read(window)
            finite = np.isfinite(x.data) & np.isfinite(y.data)
            with np.errstate(invalid="ignore", over="ignore"):
                diff = np.where(finite, x.data - y.data, np.inf)

            maxima = np.maximum(maxima, np.max(np.abs(diff), axis=(1, 2)))
            squared += np.sum(np.square(diff), axis=(1, 2))
            mismatches += np.count_nonzero(
                ~(finite & np.isclose(x.data, y.data, rtol=rtol, atol=atol)),
                axis=(1, 2),
            )
            observed_diff += int(
                np.count_nonzero(x.observation_mask() != y.observation_mask())
            )
            valid_diff += int(np.count_nonzero(x.valid_mask() != y.valid_mask()))
            cells += x.shape[0] * x.shape[1]

    def number(v):
        return float(v) if np.isfinite(v) else None

    return dict(
        equal=not bool(np.any(mismatches) or observed_diff or valid_diff),
        observed_coverage_differences=observed_diff,
        valid_coverage_differences=valid_diff,
        bands={
            name: dict(
                max_abs=number(maxima[i]),
                rmse=number(np.sqrt(squared[i] / cells)),
                mismatches=int(mismatches[i]),
            )
            for i, name in enumerate(FUSION_STATE_BANDS)
        },
    )
