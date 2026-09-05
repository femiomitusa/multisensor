"""Self-contained domain types shared with cell_selection.

Forked from cell_selection/core/rules.py so that multisensor has no import
dependency on the cell_selection package. Keep this module in sync by hand
if the upstream dataclasses or helpers change.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter, minimum_filter


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in km between two points (decimal degrees)."""
    r = math.pi / 180.0
    dlat = (lat2 - lat1) * r
    dlon = (lon2 - lon1) * r
    a = (
        math.sin(dlat / 2.0) ** 2
        + math.cos(lat1 * r) * math.cos(lat2 * r) * math.sin(dlon / 2.0) ** 2
    )
    return 6371.0 * 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(1.0 - a, 0.0)))


def _smooth_cold_dome_min(
    bt_2d: np.ndarray, cell_mask: np.ndarray, sigma_pixels: int = 3
) -> float:
    """Mean of local cold-dome minima on the Gaussian-smoothed BT surface.

    Each updraft core produces a cold dome whose apex is a local minimum of the
    smoothed field. Averaging across all apices gives a structure-weighted
    cold-top temperature that is robust against single-pixel noise and
    multi-core jumps between frames.
    """
    mask_f = cell_mask.astype(float)
    numerator = gaussian_filter(np.where(cell_mask, bt_2d, 0.0), sigma=sigma_pixels)
    denominator = gaussian_filter(mask_f, sigma=sigma_pixels)
    with np.errstate(invalid="ignore", divide="ignore"):
        bt_sm = np.where(
            cell_mask & (denominator > 1e-6), numerator / denominator, np.nan
        )

    local_min = bt_sm == minimum_filter(bt_sm, size=5, mode="constant", cval=np.inf)
    cold_domes = local_min & cell_mask & np.isfinite(bt_sm)

    if not cold_domes.any():
        return float(np.nanmin(bt_sm))
    return float(np.mean(bt_sm[cold_domes]))


@dataclass
class FrameData:
    """All 2D fields needed by the rules (MAAS grid, shape y×x)."""

    bt: np.ndarray  # brightness temperature [K]
    tropdiff: np.ndarray  # BT − tropopause_temp [K]; from ot/fields/
    ot_probability: np.ndarray  # ML OT probability [0, 1]
    ot_mask: np.ndarray  # ML OT object labels (int32)
    aacp_probability: np.ndarray  # ML AACP probability [0, 1]
    aacp_mask: np.ndarray  # ML AACP object labels (int32)
    lat: np.ndarray  # latitude [°]
    lon: np.ndarray  # longitude [°]
    ref_max: np.ndarray | None = None
    vil_kg_m2: np.ndarray | None = None
    cth_m: np.ndarray | None = None
    depth_m: np.ndarray | None = None
    dirtyirdiff: np.ndarray | None = None
    goes_cth: np.ndarray | None = None
    cape_max: np.ndarray | None = None
    glm_fed: np.ndarray | None = None
    zdr_max: np.ndarray | None = None
    kdp_max: np.ndarray | None = None
    kdp_min: np.ndarray | None = None
    unavailable_rules: frozenset[str] = field(default_factory=frozenset)
    available_sensors: frozenset[str] | None = None


@dataclass
class _ProbabilityObject:
    """Fields shared by OTObject/AACPObject: a probability-thresholded object
    linked to a broad cell track."""

    parent_track_id: int
    area_km2: float
    max_probability: float
    min_bt: float | None = None


@dataclass
class OTObject(_ProbabilityObject):
    """A single OT object from ot/objects/, linked to a broad cell track."""


@dataclass
class AACPObject(_ProbabilityObject):
    """A single AACP object from aacp/objects/, linked to a broad cell track."""


@dataclass
class FusedCellStats:
    """Per-object statistics for one multisensor fused object.

    Exposes the same field names as cell_selection's CellStats where rules
    read them (centroid_lat/lon, track_id, broad_area_km2, min_bt,
    smooth_min_bt, smooth_min_bt_prev, ot_objects, aacp_objects, bbox_*) so
    that the shared G1-G7 rule classes work unchanged in multisensor mode.
    """

    fused_track_id: int
    goes_track_id: int | None  # None or -1 = no GOES match
    centroid_lat: float
    centroid_lon: float
    fused_area_km2: float
    nexrad_ref_max_dbz: float | None  # None = NEXRAD sensor absent
    nexrad_vil_max_kg_m2: float | None
    nexrad_cth_m: float | None = (
        None  # NEXRAD cloud-top height (m); used by write_maas_nc
    )
    goes_bt_min_k: float | None = None  # None = no GOES match
    goes_cth_m: float | None = None  # GOES cloud-top height (m); used by write_maas_nc
    nexrad_track_id: int | None = None
    mcit_local_id: int | None = None
    glm_fed_max: float | None = None  # max flash extent density sampled through mask
    ot_objects: list[OTObject] = field(default_factory=list)
    aacp_objects: list[AACPObject] = field(default_factory=list)
    # Temporal state fields — injected by SelectorState each frame.
    min_bt_prev: float | None = None
    smooth_min_bt: float | None = None
    smooth_min_bt_prev: float | None = None
    smooth_vil: float | None = None
    smooth_vil_prev: float | None = None
    smooth_ref: float | None = None
    smooth_ref_prev: float | None = None
    smooth_cth: float | None = None
    smooth_cth_prev: float | None = None
    smooth_depth: float | None = None
    smooth_depth_prev: float | None = None
    # Bounding box for GLM spatial linkage (same as CellStats)
    bbox_lat_min: float | None = None
    bbox_lat_max: float | None = None
    bbox_lon_min: float | None = None
    bbox_lon_max: float | None = None
    forecast_min_poi_distance_km: float | None = None
    nexrad_convective_core_stats: dict[str, object] | None = None
    footprint_distance_km: float | None = None
    convective_core_distance_km: float | None = None

    # --- shared selector/rule interface ---

    @property
    def track_id(self) -> int:
        """Stable object identity — always the fused_track_id."""
        return self.fused_track_id

    @property
    def goes_link_id(self) -> int | None:
        """GOES track ID used for 2D mask lookups (broad_mask, nowcast_mask)."""
        if self.goes_track_id is not None and self.goes_track_id != -1:
            return self.goes_track_id
        return None

    @property
    def broad_area_km2(self) -> float:
        return self.fused_area_km2

    @property
    def min_bt(self) -> float:
        return self.goes_bt_min_k if self.goes_bt_min_k is not None else float("inf")

    # --- NexradCell scalar-name aliases so N3/N4/N10/N11 fallbacks resolve ---

    @property
    def cth_max_m(self) -> float | None:
        return self.nexrad_cth_m

    @property
    def vil_max_kg_m2(self) -> float | None:
        return self.nexrad_vil_max_kg_m2

    @property
    def ref_max_dbz(self) -> float | None:
        return self.nexrad_ref_max_dbz
