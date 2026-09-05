"""Link a NEXRAD storm's radar genesis to its GOES-only precursor stage.

GOES tracks cold-cloud objects independently of NEXRAD, often well before a
storm is radar-detectable. For each NEXRAD track's first radar detection,
this finds the co-located persistent GOES track_id and looks up when that
track -- and any lightning under it -- first appeared: a satellite genesis
that can precede radar genesis by tens of minutes.

Matching uses ``cell_mask_track`` (persistent GOES track IDs), never
``broad_mask`` (frame-local, resets every frame) -- and never GOES/NEXRAD ID
equality, since the two are unrelated numbering spaces (see mcit_anchor.py).
"""

from __future__ import annotations

import glob
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.ndimage import binary_dilation

from multisensor.core.models import FusedCellStats
from multisensor.io._common import _parse_filename_timestamp, list_frames
from multisensor.io.mcit_anchor import _nearest_fixed_cadence_file, _read_2d_field

_MAX_DELTA_S = 240.0
_MIN_OVERLAP_PX = 2
_FALLBACK_DILATION_PX = 3  # ~1.5km at 500m grid -- parallax/timing slack, tried only after a direct miss


@dataclass(frozen=True)
class Precursor:
    track_id: int
    genesis_time: datetime
    lead_minutes: float
    lightning_time: datetime | None = None
    fed_max: float | None = None
    ot_area_max: float | None = None
    ot_min_bt: float | None = None
    aacp_area_max: float | None = None
    tropdiff_min: float | None = None
    dirtyirdiff_max: float | None = None
    bt_series: tuple[tuple[datetime, float], ...] = ()  # (time, cell_min_bt) per precursor-window frame -- difference yourself for cooling rate, same as goes_smooth_min_bt today


def track_first_seen(ot_output_root: Path, date_str: str) -> dict[int, datetime]:
    """Earliest timestamp each persistent GOES track_id appears on one date."""
    pattern = str(Path(ot_output_root) / "goes" / "cells" / date_str / "goes_cells_*.nc")
    first: dict[int, datetime] = {}
    for path in sorted(glob.glob(pattern)):
        try:
            t = _parse_filename_timestamp(path)
        except (ValueError, IndexError):
            continue
        with xr.open_dataset(path) as ds:
            ids = np.asarray(ds["cell"].values, dtype=np.int64) if "cell" in ds.coords else np.array([], dtype=np.int64)
        for tid in ids.tolist():
            if tid not in first or t < first[tid]:
                first[tid] = t
    return first


def _overlap_id(footprint: np.ndarray, track_mask: np.ndarray) -> int | None:
    ids, counts = np.unique(track_mask[footprint & (track_mask > 0)], return_counts=True)
    if ids.size == 0 or counts.max() < _MIN_OVERLAP_PX:
        return None
    return int(ids[np.argmax(counts)])


def _goes_field_path(ot_output_root: Path, date_str: str, t: datetime) -> Path:
    return Path(ot_output_root) / "goes" / "fields" / date_str / f"goes_{t.strftime('%Y%m%d_%H%M%S')}.nc"


def _match_track(
    footprint: np.ndarray, ot_output_root: Path, date_str: str, genesis_time: datetime, *, max_delta_s: float
) -> int | None:
    """Persistent GOES track_id overlapping a NEXRAD footprint, nearest at-or-before genesis_time.

    Tries direct overlap first (GOES cold-cloud footprints are typically far
    larger than a young radar core, so a real match usually overlaps
    directly); only falls back to a small buffer on a miss, to avoid
    grabbing an adjacent, unrelated GOES track in a busy scene.
    """
    candidates = [t for t in list_frames(ot_output_root, date_str, source="goes") if t <= genesis_time]
    if not candidates:
        return None
    frame_time = max(candidates)
    if (genesis_time - frame_time).total_seconds() > max_delta_s:
        return None
    field_path = _goes_field_path(ot_output_root, date_str, frame_time)
    if not field_path.exists():
        return None
    with xr.open_dataset(field_path) as ds:
        if "cell_mask_track" not in ds:
            return None
        track_mask = np.asarray(ds["cell_mask_track"].isel(time=0).values, dtype=np.int32)
    if track_mask.shape != footprint.shape:
        return None
    direct = _overlap_id(footprint, track_mask)
    if direct is not None:
        return direct
    return _overlap_id(binary_dilation(footprint, iterations=_FALLBACK_DILATION_PX), track_mask)


def _masked_extreme(arr: np.ndarray | None, mask: np.ndarray, *, want_min: bool, positive_only: bool = False) -> float | None:
    if arr is None:
        return None
    values = arr[mask]
    values = values[np.isfinite(values) & (values > 0)] if positive_only else values[np.isfinite(values)]
    if values.size == 0:
        return None
    return float(values.min()) if want_min else float(values.max())


def _accumulate(current: float | None, new: float | None, *, want_min: bool) -> float | None:
    """Fold ``new`` into a running None-safe minimum/maximum."""
    if new is None:
        return current
    return new if current is None else (min(current, new) if want_min else max(current, new))


def _cell_min_bt(path: Path, track_id: int) -> float | None:
    """This GOES track's cell_min_bt in one goes_cells_*.nc frame, or None if absent."""
    if not path.exists():
        return None
    with xr.open_dataset(path) as ds:
        if "cell" not in ds.coords or "cell_min_bt" not in ds:
            return None
        ids = np.asarray(ds["cell"].values, dtype=np.int64)
        matched = np.asarray(ds["cell_min_bt"].values, dtype=np.float32)[ids == track_id]
    return float(matched[0]) if matched.size else None

def _matched_object_values(
    path: Path, dim: str, parent_var: str, track_id: int, *var_names: str
) -> tuple[np.ndarray, ...] | None:
    """Read ``var_names`` for the objects in one frame's objects file parented to ``track_id``.

    Returns None if the file is absent or has no objects along ``dim``.
    """
    if not path.exists():
        return None
    with xr.open_dataset(path) as ds:
        if ds.sizes.get(dim, 0) == 0:
            return None
        matched = np.asarray(ds[parent_var].values, dtype=np.int32) == track_id
        return tuple(
            np.asarray(ds[name].values, dtype=np.float32)[matched] if name in ds else np.array([])
            for name in var_names
        )


def _object_area_max(path: Path, dim: str, parent_var: str, area_var: str, track_id: int) -> float | None:
    """Peak area (km2) among OT/AACP objects parented to track_id in one frame's objects file."""
    result = _matched_object_values(path, dim, parent_var, track_id, area_var)
    if result is None:
        return None
    (areas,) = result
    return float(areas.max()) if areas.size else None


def _ot_area_and_min_bt(path: Path, track_id: int) -> tuple[float | None, float | None]:
    """(peak area km2, coldest min_bt) among OT objects parented to track_id -- one read for both."""
    result = _matched_object_values(
        path, "ot", "ot_parent_cell_track_id", track_id, "ot_area_km2", "ot_min_bt"
    )
    if result is None:
        return None, None
    areas, bts = result
    area = float(areas.max()) if areas.size else None
    min_bt = float(bts.min()) if bts.size else None
    return area, min_bt


@dataclass(frozen=True)
class _WindowStats:
    """Aggregated satellite-precursor stats over one track's genesis..radar_time window."""

    lightning_time: datetime | None
    fed_max: float | None
    ot_area_max: float | None
    ot_min_bt: float | None
    aacp_area_max: float | None
    tropdiff_min: float | None
    dirtyirdiff_max: float | None
    bt_series: tuple[tuple[datetime, float], ...]


def _precursor_window(
    track_id: int, genesis_time: datetime, radar_time: datetime, ot_output_root: Path, date_str: str
) -> _WindowStats:
    """Aggregate lightning/OT/AACP/BT-diff/min-BT stats under the matched GOES footprint, genesis..radar_time.

    One pass over the window's frames -- each quantity lives in a different
    product's files, but all are sampled through the same GOES footprint at
    the same frame times, so scanning once avoids re-reading each frame
    per-quantity.
    """
    root = Path(ot_output_root)
    lightning_time: datetime | None = None
    fed_max = ot_area_max = ot_min_bt_overall = aacp_area_max = tropdiff_min = dirtyirdiff_max = None
    bt_series: list[tuple[datetime, float]] = []
    frames = sorted(t for t in list_frames(root, date_str, source="goes") if genesis_time <= t <= radar_time)
    for t in frames:
        field_path = _goes_field_path(root, date_str, t)
        if not field_path.exists():
            continue
        with xr.open_dataset(field_path) as ds:
            if "cell_mask_track" not in ds:
                continue
            mask = np.asarray(ds["cell_mask_track"].isel(time=0).values, dtype=np.int32) == track_id
        if not mask.any():
            continue
        ts = t.strftime("%Y%m%d_%H%M%S")

        bt = _cell_min_bt(root / "goes" / "cells" / date_str / f"goes_cells_{ts}.nc", track_id)
        if bt is not None:
            bt_series.append((t, bt))

        glm_path = _nearest_fixed_cadence_file(
            root / "glm" / "fields" / "fixed_5min" / date_str, "glm_l3", t.replace(tzinfo=None), max_delta_s=_MAX_DELTA_S
        )
        fed = _read_2d_field(glm_path, "flash_extent_density", expected_shape=mask.shape) if glm_path else None
        frame_fed = _masked_extreme(fed, mask, want_min=False, positive_only=True)
        if frame_fed is not None:
            lightning_time = lightning_time or t
        fed_max = _accumulate(fed_max, frame_fed, want_min=False)

        tropdiff = _read_2d_field(root / "ot" / "fields" / date_str / f"ot_{ts}.nc", "tropdiff", expected_shape=mask.shape)
        frame_tropdiff = _masked_extreme(tropdiff, mask, want_min=True)
        tropdiff_min = _accumulate(tropdiff_min, frame_tropdiff, want_min=True)

        dirtyirdiff = _read_2d_field(root / "aacp" / "fields" / date_str / f"aacp_{ts}.nc", "dirtyirdiff", expected_shape=mask.shape)
        frame_dirtyirdiff = _masked_extreme(dirtyirdiff, mask, want_min=False)
        dirtyirdiff_max = _accumulate(dirtyirdiff_max, frame_dirtyirdiff, want_min=False)

        ot_area, ot_min_bt = _ot_area_and_min_bt(
            root / "ot" / "objects" / date_str / f"ot_objects_{ts}.nc", track_id
        )
        ot_area_max = _accumulate(ot_area_max, ot_area, want_min=False)
        ot_min_bt_overall = _accumulate(ot_min_bt_overall, ot_min_bt, want_min=True)

        aacp_area = _object_area_max(
            root / "aacp" / "objects" / date_str / f"aacp_objects_{ts}.nc",
            "aacp", "aacp_parent_cell_track_id", "aacp_area_km2", track_id,
        )
        aacp_area_max = _accumulate(aacp_area_max, aacp_area, want_min=False)

    return _WindowStats(
        lightning_time=lightning_time,
        fed_max=fed_max,
        ot_area_max=ot_area_max,
        ot_min_bt=ot_min_bt_overall,
        aacp_area_max=aacp_area_max,
        tropdiff_min=tropdiff_min,
        dirtyirdiff_max=dirtyirdiff_max,
        bt_series=tuple(bt_series),
    )


def compute_precursor(
    *,
    footprint: np.ndarray,
    radar_time: datetime,
    ot_output_root: Path,
    date_str: str,
    first_seen: dict[int, datetime],
    max_delta_s: float = _MAX_DELTA_S,
) -> Precursor | None:
    """One NEXRAD track's satellite precursor, or None if unmatched."""
    track_id = _match_track(footprint, ot_output_root, date_str, radar_time, max_delta_s=max_delta_s)
    if track_id is None:
        return None
    genesis_time = first_seen.get(track_id)
    if genesis_time is None:
        return None
    lead_minutes = (radar_time - genesis_time).total_seconds() / 60.0
    if lead_minutes <= 0:
        return None
    window = _precursor_window(track_id, genesis_time, radar_time, ot_output_root, date_str)
    return Precursor(
        track_id, genesis_time, lead_minutes,
        window.lightning_time, window.fed_max, window.ot_area_max, window.ot_min_bt,
        window.aacp_area_max, window.tropdiff_min, window.dirtyirdiff_max, window.bt_series,
    )


def attach_precursors(
    cells: list[FusedCellStats],
    anchor_mask: np.ndarray,
    frame_time: datetime,
    *,
    ot_output_root: Path,
    date_str: str,
    first_seen: dict[int, datetime],
    cache: dict[int, Precursor | None],
) -> dict[int, Precursor | None]:
    """Compute (and cache) each new cell's precursor, keyed by track_id.

    A track's precursor is computed once, at the first frame it's observed
    (frame_time/anchor_mask define its radar genesis); later frames of the
    same track reuse the cached result.
    """
    for cell in cells:
        tid = cell.fused_track_id
        if tid in cache:
            continue
        cache[tid] = compute_precursor(
            footprint=anchor_mask == tid,
            radar_time=frame_time,
            ot_output_root=ot_output_root,
            date_str=date_str,
            first_seen=first_seen,
        )
    return {c.fused_track_id: cache[c.fused_track_id] for c in cells}
