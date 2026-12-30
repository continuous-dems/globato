"""
globato.elevation.fusion.state
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Window-local sufficient statistics; operations return new states.
"""

from __future__ import annotations

from dataclasses import dataclass
from os import PathLike

import rasterio
import numpy as np

from .schema import FUSION_STATE_BANDS, FUSION_STATE_BAND_INDEX, FINALIZED_FUSION_BANDS


@dataclass(slots=True)
class FusionState:
    data: np.ndarray

    def __post_init__(self):
        self.data = np.asarray(self.data, dtype=np.float64)
        if self.data.ndim != 3 or self.data.shape[0] != len(FUSION_STATE_BANDS):
            raise ValueError("Invalid FusionState shape")

    @classmethod
    def zeros(cls, shape):
        return cls(np.zeros((len(FUSION_STATE_BANDS), *shape), dtype=np.float64))

    @classmethod
    def from_mapping(cls, state):
        return cls(np.stack([state[name] for name in FUSION_STATE_BANDS]))

    @classmethod
    def from_dataset(cls, dataset, window=None):
        from .storage import FusionStore
        from .validation import validate_fusion_state

        if isinstance(dataset, (str, PathLike)):
            with FusionStore.open(dataset) as store:
                return store.read(window)

        validate_fusion_state(dataset)
        from .grid import FusionGrid
        from .storage import checked_window

        window = checked_window(FusionGrid.from_dataset(dataset), window)
        return cls(dataset.read(window=window))

    def __getitem__(self, name):
        return self.data[FUSION_STATE_BAND_INDEX[name]]

    @property
    def shape(self):
        return self.data.shape[1:]

    def to_mapping(self):
        """Return named views, not copies."""
        return {name: self[name] for name in FUSION_STATE_BANDS}

    def to_multistack(self, ndv=-9999.0):
        """Return the finalized MultiStack representation."""
        return finalize_block(self, ndv=ndv)

    def copy(self):
        return FusionState(self.data.copy())

    def _check_shape(self, other):
        if self.shape != other.shape:
            raise ValueError("FusionState shape mismatch")

    def add(self, other):
        self._check_shape(other)
        return FusionState(self.data + other.data)

    def subtract(self, other):
        """Subtract a known additive subset; caller must establish membership."""
        self._check_shape(other)
        result = FusionState(self.data - other.data)
        if np.any(result["count"] < 0):
            raise ValueError("Subset exceeds observation count")

        return result

    def reweight(self, factor):
        factor = np.asarray(factor, dtype=np.float64)
        if factor.ndim and factor.shape != self.shape:
            raise ValueError("Weight factor shape mismatch")

        if np.any(~np.isfinite(factor)) or np.any(factor < 0):
            raise ValueError("Weight factors must be finite and nonnegative")

        result = self.copy()
        for name in FUSION_STATE_BANDS:
            if name != "count":
                result.data[FUSION_STATE_BAND_INDEX[name]] *= (
                    np.square(factor) if name == "weighted_uncertainty_sq" else factor
                )
        return result

    def reject(self, mask):
        mask = np.asarray(mask)
        if mask.dtype != bool or mask.shape != self.shape:
            raise ValueError("Expected a boolean mask matching state shape")

        result = self.copy()
        result.data[:, mask] = 0
        return result

    def observation_mask(self):
        return self["count"] > 0

    def has_observations(self):
        return bool(np.any(self.observation_mask()))

    def valid_mask(self):
        weight = self["weight_sum"]
        return self.observation_mask() & np.isfinite(weight) & (weight != 0)

    def finalize(self):
        return finalize_fusion_state(self)


def finalize_block(
    state: FusionState | np.ndarray,
    ndv: float = -9999.0,
) -> np.ndarray:
    """Render a FusionState in the finalized MultiStack schema.

    Returns a band-first float32 array containing the
    derived MultiStack statistics. Invalid cells are
    assigned the requested NoData value.

    The input FusionState is not modified.
    """
    if not isinstance(state, FusionState):
        state = FusionState(state)

    return state.finalize().to_array(dtype="float32", nodata=ndv)


def merge_fusion_states(*states):
    """Add nonempty states or mappings; at least one is required."""
    result = None
    for state in states:
        if state is None:
            continue

        if not isinstance(state, FusionState):
            state = FusionState.from_mapping(state)

        result = state.copy() if result is None else result.add(state)

    if result is None:
        raise ValueError("At least one shaped FusionState is required")

    return result


@dataclass(frozen=True)
class FinalizedFusion:
    """Derived values from an additive fusion state.

    ``uncertainty`` is the propagated uncertainty of the weighted mean from
    input point uncertainties. ``stddev`` describes observed elevation spread
    within the cell. They remain distinct on purpose.

    Only values where ``valid`` is true are part of the finalized contract.
    In-memory finalization retains original counts and weight sums; a raster
    read cannot recover those for invalid cells and reconstructs weight_sum
    from the stored count and mean weight (subject to storage precision).
    """

    z: np.ndarray
    x: np.ndarray
    y: np.ndarray
    count: np.ndarray
    weight_sum: np.ndarray
    mean_weight: np.ndarray
    uncertainty: np.ndarray
    stddev: np.ndarray
    valid: np.ndarray

    def __post_init__(self):
        valid = np.asarray(self.valid, dtype=bool)
        if valid.ndim != 2:
            raise ValueError("FinalizedFusion validity must be two-dimensional")

        object.__setattr__(self, "valid", valid)
        for name in (
            "z",
            "x",
            "y",
            "count",
            "weight_sum",
            "mean_weight",
            "uncertainty",
            "stddev",
        ):
            array = np.asarray(getattr(self, name), dtype=np.float64)
            if array.shape != valid.shape:
                raise ValueError(
                    "FinalizedFusion arrays and validity must share a 2D shape"
                )

            object.__setattr__(self, name, array)

    @property
    def shape(self):
        return self.z.shape

    @property
    def weight(self):
        return self.mean_weight

    def __getitem__(self, name):
        if name not in FINALIZED_FUSION_BANDS:
            raise KeyError(name)
        return getattr(self, name)

    def to_mapping(self):
        return {name: self[name] for name in FINALIZED_FUSION_BANDS}

    def valid_mask(self):
        return self.valid

    def copy(self):
        return FinalizedFusion(
            **{name: value.copy() for name, value in vars(self).items()}
        )

    @classmethod
    def from_mapping(cls, values, *, valid):
        arrays = {
            name: np.asarray(values[name], dtype=np.float64)
            for name in FINALIZED_FUSION_BANDS
        }
        valid = np.asarray(valid, dtype=bool)
        if valid.ndim != 2 or any(a.shape != valid.shape for a in arrays.values()):
            raise ValueError(
                "FinalizedFusion arrays and validity must share a 2D shape"
            )

        # Unavailable values are not equivalent to zero-weight observations.
        arrays = {name: np.where(valid, a, np.nan) for name, a in arrays.items()}
        mean_weight = arrays.pop("weight")
        return cls(
            **arrays,
            mean_weight=mean_weight,
            weight_sum=arrays["count"] * mean_weight,
            valid=valid,
        )

    @classmethod
    def from_dataset(cls, dataset, window=None):
        from .validation import validate_finalized_fusion
        from .storage import checked_window
        from .grid import FusionGrid

        if isinstance(dataset, (str, PathLike)):
            with rasterio.open(dataset) as src:
                return cls.from_dataset(src, window=window)

        validate_finalized_fusion(dataset)
        window = checked_window(FusionGrid.from_dataset(dataset), window)
        data = dataset.read(window=window)
        # Published stacks assign NoData to all bands at invalid cells.
        # The elevation mask is authoritative for cell coverage.
        valid = dataset.read_masks(1, window=window) != 0
        return cls.from_mapping(dict(zip(FINALIZED_FUSION_BANDS, data)), valid=valid)

    def to_array(self, *, dtype="float32", nodata=-9999.0):
        dtype = np.dtype(dtype)
        if dtype not in (np.dtype("float32"), np.dtype("float64")):
            raise ValueError("Finalized fusion requires float32 or float64")

        out = np.full((len(FINALIZED_FUSION_BANDS), *self.shape), nodata, dtype=dtype)
        for i, name in enumerate(FINALIZED_FUSION_BANDS):
            out[i, self.valid] = self[name][self.valid]

        return out

    def dump(self, *, weight="mean"):
        """Yield XYZWU representative records, not recoverable raw observations.

        Weight is mean by default; use sum for legacy pixels2points parity.
        """
        if weight not in ("mean", "sum"):
            raise ValueError("Weight must be mean or sum")
        weights = self.mean_weight if weight == "mean" else self.weight_sum
        valid = self.valid
        if np.any(valid):
            chunk = np.rec.fromarrays(
                [
                    self.x[valid],
                    self.y[valid],
                    self.z[valid],
                    weights[valid],
                    self.uncertainty[valid],
                ],
                names=["x", "y", "z", "w", "u"],
            )
            yield chunk


def _finalized_elevation_fields(state, *, min_abs_weight=0.0):
    """Shared elevation/dispersion math without allocating unused fields.

    QC can require a positive minimum absolute weight for its evidence mask;
    ordinary finalization continues accepting every finite nonzero weight.
    """
    count = np.asarray(state["count"], dtype=np.float64)
    weight_sum = np.asarray(state["weight_sum"], dtype=np.float64)
    z_sum = np.asarray(state["z_weighted_sum"], dtype=np.float64)
    z2_sum = np.asarray(state["z2_weighted_sum"], dtype=np.float64)
    valid = (
        (count > 0) & np.isfinite(weight_sum) & (np.abs(weight_sum) > min_abs_weight)
    )
    z = np.full(count.shape, np.nan, dtype=np.float64)
    stddev = np.zeros(count.shape, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        z[valid] = z_sum[valid] / weight_sum[valid]
        second_moment = z2_sum[valid] / weight_sum[valid]
        variance = second_moment - np.square(z[valid])
        stddev[valid] = np.sqrt(np.clip(variance, 0.0, None))
    return z, stddev, count, valid


def finalize_fusion_state(state) -> FinalizedFusion:
    """Derive weighted values from additive FusionState arrays.

    This function does not choose a policy for combining measurement
    uncertainty with observed cell dispersion. Both are returned separately.
    """

    z, stddev, count, valid = _finalized_elevation_fields(state)
    weight_sum = np.asarray(state["weight_sum"], dtype=np.float64)
    wu2_sum = np.asarray(state["weighted_uncertainty_sq"], dtype=np.float64)
    x_sum = np.asarray(state["x_weighted_sum"], dtype=np.float64)
    y_sum = np.asarray(state["y_weighted_sum"], dtype=np.float64)

    shape = count.shape

    x = np.full(shape, np.nan, dtype=np.float64)
    y = np.full(shape, np.nan, dtype=np.float64)
    mean_weight = np.zeros(shape, dtype=np.float64)
    uncertainty = np.zeros(shape, dtype=np.float64)

    with np.errstate(divide="ignore", invalid="ignore"):
        x[valid] = x_sum[valid] / weight_sum[valid]
        y[valid] = y_sum[valid] / weight_sum[valid]
        mean_weight[valid] = weight_sum[valid] / count[valid]

        uncertainty[valid] = np.sqrt(np.clip(wu2_sum[valid], 0.0, None)) / np.abs(
            weight_sum[valid]
        )

    return FinalizedFusion(
        z=z,
        x=x,
        y=y,
        count=count,
        weight_sum=weight_sum,
        mean_weight=mean_weight,
        uncertainty=uncertainty,
        stddev=stddev,
        valid=valid,
    )
