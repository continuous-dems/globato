"""
globato.elevation.fusion.operations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Bounded-memory operations on persisted FusionStates.
"""

from contextlib import ExitStack
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import ColorInterp

from .grid import FusionGrid
from .schema import FUSION_BANDS, MULTISTACK_BANDS, FUSION_STATE_VERSION
from .storage import FusionStore, staged_output
from .validation import fusion_state_schema_errors, numerical_errors
from .state import finalize_block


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

    return Path(path)


def combine(inputs, output, *, overwrite=False):
    """Add selected states in input order; caller establishes disjoint membership."""
    paths = [Path(p).resolve() for p in inputs]
    if not paths:
        raise ValueError("At least one input is required")

    for i, path in enumerate(paths):
        if any(path.samefile(other) for other in paths[:i]):
            raise ValueError("Duplicate input artifact")

    _distinct_output(output, paths)
    with ExitStack() as stack:
        first = stack.enter_context(FusionStore.open(paths[0]))
        sources = [first] + [
            stack.enter_context(FusionStore.open(p, grid=first.grid)) for p in paths[1:]
        ]
        with staged_output(output, overwrite=overwrite) as tmp:
            with FusionStore.create(
                tmp,
                first.grid,
                overwrite=True,
                tags={
                    "GLOBATO_STACK_STRATEGY": "mean",
                    "GLOBATO_FUSION_ROLE": "combined",
                },
            ) as dst:
                for window in dst.windows():
                    state = sources[0].read(window)
                    for src in sources[1:]:
                        state.data += src.read(window).data

                    if np.any(state.data):
                        dst.write(state, window)
    return Path(output)


def finalize(source, output, *, ndv=-9999, overwrite=False):
    """Write the existing seven-band float32 MultiStack representation."""
    _distinct_output(output, [source])
    with (
        FusionStore.open(source) as src,
        staged_output(output, overwrite=overwrite) as tmp,
    ):
        profile = src.dataset.profile.copy()
        profile.update(
            driver="GTiff",
            dtype="float32",
            nodata=ndv,
            count=len(MULTISTACK_BANDS),
            compress="lzw",
            predictor=2,
        )
        with rasterio.open(tmp, "w", **profile) as dst:
            dst.colorinterp = [ColorInterp.undefined] * dst.count
            for i, name in enumerate(MULTISTACK_BANDS, 1):
                dst.set_band_description(i, name)

            for window in src.windows():
                state = src.read(window)
                dst.write(
                    finalize_block(state, ndv=ndv),
                    window=window,
                )

            # for window in src.windows():
            #     stats = src.read(window).finalize()
            #     out = np.full((len(MULTISTACK_BANDS), *stats.z.shape), ndv, dtype=np.float32)
            #     for i, name in enumerate(MULTISTACK_BANDS):
            #         values = getattr(stats, "mean_weight" if name == "weight" else name)
            #         out[i, stats.valid] = values[stats.valid]
            #     dst.write(out, window=window)
            # Preserve descriptive and reduction metadata, not cache receipts.
            tags = {
                k: v
                for k, v in src.tags.items()
                if not k.startswith(("GLOBATO_SIDESTACK", "GLOBATO_QC", "STATISTICS_"))
            }
            dst.update_tags(**tags)
            dst.update_tags(
                GLOBATO_DATATYPE="MULTI_STACK",
                GLOBATO_FUSION_VERSION=str(FUSION_STATE_VERSION),
            )
    return Path(output)


def inspect(path, *, stats=False):
    """Metadata-only inspection by default, including finalized MultiStacks."""
    with rasterio.open(path) as src:
        grid = FusionGrid.from_dataset(src)
        result = dict(
            path=str(path),
            grid=grid.to_dict(),
            bounds=list(grid.bounds),
            resolution=list(grid.resolution),
            bands=list(src.descriptions),
            dtypes=list(src.dtypes),
            nodata=src.nodata,
            tags=src.tags(),
        )
        result["schema_errors"] = fusion_state_schema_errors(src)
        result["datatype"] = src.tags().get("GLOBATO_DATATYPE", "unknown")

    if stats:
        with FusionStore.open(path) as store:
            occupied = valid = 0
            count = 0.0
            zmin, zmax = np.inf, -np.inf
            for window in store.windows():
                state = store.read(window)
                final = state.finalize()
                occupied += int(np.count_nonzero(state.observation_mask()))
                valid += int(np.count_nonzero(final.valid))
                count += float(np.sum(state["count"]))
                z = final.z[final.valid & np.isfinite(final.z)]
                if z.size:
                    zmin, zmax = min(zmin, float(z.min())), max(zmax, float(z.max()))

            result["statistics"] = dict(
                occupied_cells=occupied,
                valid_cells=valid,
                observation_count=count,
                z_min=zmin if np.isfinite(zmin) else None,
                z_max=zmax if np.isfinite(zmax) else None,
            )
    return result


def validate(paths, *, deep=False):
    paths = list(paths)
    if not paths:
        raise ValueError("At least one input is required")

    grid = None
    for path in paths:
        with FusionStore.open(path, grid=grid) as src:
            grid = src.grid
            if deep:
                for window in src.windows():
                    errors = numerical_errors(src.read(window))
                    if errors:
                        raise ValueError(f"{path}, {window}: " + "; ".join(errors))


def compare(left, right, *, rtol=0.0, atol=0.0):
    """Compare all seven statistics, plus observed and valid coverage."""
    if not all(np.isfinite(v) and v >= 0 for v in (rtol, atol)):
        raise ValueError("Tolerances must be finite and nonnegative")

    n = len(FUSION_BANDS)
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
            for i, name in enumerate(FUSION_BANDS)
        },
    )
