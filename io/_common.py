"""Self-contained loader utilities shared with cell_selection.

Forked from cell_selection/loaders/_common.py so that multisensor has no
import dependency on the cell_selection package. Keep this module in sync by
hand if the upstream utilities change.
"""

from __future__ import annotations

import glob
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import xarray as xr


def _parse_filename_timestamp(path: str) -> datetime:
    """Parse YYYYMMDD_HHMMSS from the last two underscore-separated segments of a filename stem.

    Works for any file whose stem ends in *_YYYYMMDD_HHMMSS (goes_*, nexrad_*, fused_*, ...).
    """
    stem = Path(path).stem
    parts = stem.rsplit("_", 2)
    return datetime.strptime(parts[-2] + parts[-1], "%Y%m%d%H%M%S").replace(
        tzinfo=timezone.utc
    )


_FRAME_SOURCES: dict[str, tuple[str, str]] = {
    "goes": ("goes/fields", "goes"),
    "nexrad": ("nexrad/fields", "nexrad"),
    "multisensor": ("frames", "multisensor"),
}


def list_frames(root: Path, date_str: str, source: str = "goes") -> list[datetime]:
    """Return sorted frame timestamps for GOES, NEXRAD, or multisensor files.

    ``source`` may be ``"goes"``, ``"nexrad"`` or ``"multisensor"``.
    """
    try:
        relative_dir, prefix = _FRAME_SOURCES[source]
    except KeyError as exc:
        valid = ", ".join(sorted(_FRAME_SOURCES))
        raise ValueError(
            f"unknown frame source {source!r}; expected one of: {valid}"
        ) from exc

    pattern = str(Path(root) / relative_dir / date_str / f"{prefix}_*.nc")
    timestamps: list[datetime] = []
    for path in sorted(glob.glob(pattern)):
        try:
            timestamps.append(_parse_filename_timestamp(path))
        except (ValueError, IndexError):
            continue
    return timestamps


def _vil_db_to_linear(vil_db: np.ndarray) -> np.ndarray:
    """Convert CAPPI VIL from dB to linear kg/m^2, preserving NaN."""
    return np.where(np.isfinite(vil_db), 10.0 ** (vil_db / 10.0), np.nan).astype(
        np.float32
    )


@dataclass
class CappiFields:
    ref: np.ndarray
    vil: np.ndarray
    cth: np.ndarray
    depth: np.ndarray
    zdr: np.ndarray
    kdp_max: np.ndarray
    kdp_min: np.ndarray
    kdp_gate_count: np.ndarray


def read_cappi_fields(path: Path, shape: tuple[int, int]) -> CappiFields:
    """Read REF_MAX/VIL/CTH/DEPTH/ZDR_MAX/KDP_MAX/KDP_MIN and the KDP gate-support
    count from a CAPPI NetCDF, in a single file open.

    COV-masked, VIL in linear kg/m^2. Every field must match ``shape`` exactly
    or ``ValueError`` is raised -- refuses to silently reshape/misalign radar
    data with its true lat/lon location.
    """
    with xr.open_dataset(path) as ds:
        cov = _cappi_array(ds, "COV", shape, is_cov=True).astype(bool)
        ref = _cappi_array(ds, "REF_MAX", shape, cov=cov)
        vil = _vil_db_to_linear(_cappi_array(ds, "VIL", shape, cov=cov))
        cth = _cappi_array(ds, "CTH", shape, cov=cov)
        depth = _cappi_array(ds, "DEPTH", shape, cov=cov)
        zdr = _cappi_array(ds, "ZDR_MAX", shape, cov=cov)
        kdp_max = _cappi_array(ds, "KDP_MAX", shape, cov=cov)
        kdp_min = _cappi_array(ds, "KDP_MIN", shape, cov=cov)
        kdp_gate_count = _cappi_gate_count(ds, "KDP_PNT_CLASS", shape, cov=cov)
    return CappiFields(
        ref=ref, vil=vil, cth=cth, depth=depth, zdr=zdr,
        kdp_max=kdp_max, kdp_min=kdp_min, kdp_gate_count=kdp_gate_count,
    )


def _cappi_gate_count(
    ds: xr.Dataset, name: str, shape: tuple[int, int], *, cov: np.ndarray
) -> np.ndarray:
    """One CAPPI QC gate-support count ('ZDR_PNT_CLASS'/'KDP_PNT_CLASS'/'REF_PNT_CLASS').

    Uses the loosest (first) threshold level, the most inclusive support
    count. Returns zeros (no support) where the variable is absent or COV is
    false, never NaN, so callers can compare directly with >=.
    """
    if name not in ds:
        return np.zeros(shape, dtype=np.float32)
    arr = np.asarray(ds[name].values[0], dtype=np.float32)
    if arr.shape != shape:
        raise ValueError(f"CAPPI field {name!r} has shape {arr.shape}, expected {shape}")
    arr = np.where(cov, arr, 0.0).astype(np.float32)
    return np.nan_to_num(arr, nan=0.0)


def _cappi_array(
    ds: xr.Dataset,
    name: str,
    shape: tuple[int, int],
    *,
    cov: np.ndarray | None = None,
    is_cov: bool = False,
) -> np.ndarray:
    if name not in ds:
        return (
            np.ones(shape, dtype=np.float32)
            if is_cov
            else np.full(shape, np.nan, dtype=np.float32)
        )
    arr = np.asarray(ds[name].values, dtype=np.float32).squeeze()
    if arr.shape != shape:
        raise ValueError(
            f"CAPPI field {name!r} has shape {arr.shape}, expected {shape}"
        )
    if is_cov:
        return arr
    arr = arr.astype(np.float32, copy=True)
    if cov is not None:
        arr[~cov] = np.nan
    return arr


def _grid_pixel_area_km2(lat: np.ndarray, lon: np.ndarray) -> float:
    """Approximate per-pixel area in km^2 from the median lat/lon grid spacing."""
    dy = np.nanmedian(np.abs(np.diff(lat, axis=0))) * 111.0 if lat.shape[0] > 1 else 1.0
    dx = (
        np.nanmedian(np.abs(np.diff(lon, axis=1)))
        * 111.0
        * np.cos(np.deg2rad(np.nanmean(lat)))
        if lat.shape[1] > 1
        else 1.0
    )
    return float(abs(dx * dy)) if np.isfinite(dx * dy) and dx * dy != 0 else 1.0
