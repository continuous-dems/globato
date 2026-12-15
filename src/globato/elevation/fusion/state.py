"""
globato.elevation.fusion.state
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Window-local sufficient statistics; operations return new states.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .schema import FUSION_BANDS, FUSION_BAND_INDEX, MULTISTACK_BANDS


@dataclass(slots=True)
class FusionState:
    data: np.ndarray

    def __post_init__(self):
        self.data = np.asarray(self.data, dtype=np.float64)
        if self.data.ndim != 3 or self.data.shape[0] != len(FUSION_BANDS):
            raise ValueError("Invalid FusionState shape")

    @classmethod
    def zeros(cls, shape):
        return cls(np.zeros((len(FUSION_BANDS), *shape), dtype=np.float64))

    @classmethod
    def from_mapping(cls, state):
        return cls(np.stack([state[name] for name in FUSION_BANDS]))

    @classmethod
    def from_dataset(cls, dataset, window=None):
        from .storage import FusionStore

        with FusionStore.open(dataset) as store:
            return store.read(window)

    def __getitem__(self, name):
        return self.data[FUSION_BAND_INDEX[name]]

    @property
    def shape(self):
        return self.data.shape[1:]

    def to_mapping(self):
        """Return named views, not copies."""
        return {name: self[name] for name in FUSION_BANDS}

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
        for name in FUSION_BANDS:
            if name != "count":
                result.data[FUSION_BAND_INDEX[name]] *= (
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

    final = state.finalize()

    out = np.full(
        (len(MULTISTACK_BANDS), *state.shape),
        ndv,
        dtype=np.float32,
    )

    for i, name in enumerate(MULTISTACK_BANDS):
        values = getattr(
            final,
            "mean_weight" if name == "weight" else name,
        )
        out[i, final.valid] = values[final.valid]

    return out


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


def finalize_fusion_state(state) -> FinalizedFusion:
    """Derive weighted values from additive FusionState arrays.

    This function does not choose a policy for combining measurement
    uncertainty with observed cell dispersion. Both are returned separately.
    """

    count = np.asarray(state["count"], dtype=np.float64)
    weight_sum = np.asarray(state["weight_sum"], dtype=np.float64)
    z_sum = np.asarray(state["z_weighted_sum"], dtype=np.float64)
    z2_sum = np.asarray(state["z2_weighted_sum"], dtype=np.float64)
    wu2_sum = np.asarray(state["weighted_uncertainty_sq"], dtype=np.float64)
    x_sum = np.asarray(state["x_weighted_sum"], dtype=np.float64)
    y_sum = np.asarray(state["y_weighted_sum"], dtype=np.float64)

    valid = (count > 0) & np.isfinite(weight_sum) & (weight_sum != 0)
    shape = count.shape

    z = np.full(shape, np.nan, dtype=np.float64)
    x = np.full(shape, np.nan, dtype=np.float64)
    y = np.full(shape, np.nan, dtype=np.float64)
    mean_weight = np.zeros(shape, dtype=np.float64)
    uncertainty = np.zeros(shape, dtype=np.float64)
    stddev = np.zeros(shape, dtype=np.float64)

    with np.errstate(divide="ignore", invalid="ignore"):
        z[valid] = z_sum[valid] / weight_sum[valid]
        x[valid] = x_sum[valid] / weight_sum[valid]
        y[valid] = y_sum[valid] / weight_sum[valid]
        mean_weight[valid] = weight_sum[valid] / count[valid]

        second_moment = z2_sum[valid] / weight_sum[valid]
        variance = second_moment - np.square(z[valid])
        stddev[valid] = np.sqrt(np.clip(variance, 0.0, None))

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
