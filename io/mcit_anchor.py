"""Load NEXRAD-native persistent cells as multisensor anchors."""

from __future__ import annotations

import glob
import re
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import TypeVar, cast

import numpy as np
import xarray as xr
from scipy import ndimage

from multisensor.core.models import (
    AACPObject,
    FrameData,
    FusedCellStats,
    OTObject,
    _smooth_cold_dome_min,
)
from multisensor.io._common import (
    _grid_pixel_area_km2,
    _parse_filename_timestamp,
    list_frames,
    read_cappi_fields,
)


@lru_cache(maxsize=32)
def _cached_goes_frames(output_root_str: str, date_str: str) -> tuple[datetime, ...]:
    return tuple(list_frames(Path(output_root_str), date_str, source="goes"))


# Matches object_tracking/nexrad/product.py's own scan discovery exactly
# (_SCAN_RE + scan_dir.glob("KHTX*.nc")): scan times come from CAPPI, the
# primary per-scan radar product -- not the MAAS track file, whose real
# purpose is recording MAAS's own winner/runner picks for comparison
# (only multisensor_validation/mcit_multisensor_calibration.py needs those).
# MCIT MAP instead of cappi_root, so the same filename locates both.
_CAPPI_SCAN_RE = re.compile(r"KHTX(\d{8})_(\d{6})_V06\.nc$")


def list_cappi_scans(cappi_root: Path, date_str: str) -> list[tuple[datetime, str]]:
    """Return (scan_time, scan_filename) pairs for one day's CAPPI scans."""
    scan_dir = Path(cappi_root) / date_str / "KHTX"
    if not scan_dir.exists():
        return []
    scans: list[tuple[datetime, str]] = []
    for path in sorted(scan_dir.glob("KHTX*.nc")):
        match = _CAPPI_SCAN_RE.search(path.name)
        if not match:
            continue
        scan_time = datetime.strptime(
            match.group(1) + match.group(2), "%Y%m%d%H%M%S"
        ).replace(tzinfo=timezone.utc)
        scans.append((scan_time, path.name))
    return scans


_DEFAULT_ABI_L2_ROOT = Path("/mnt/data0/data/maas/goes16/huntsville/grid")

# FrameData attr name -> NEXRAD field variable, for extra 2D fields sampled
# straight through (no regridding -- same grid as the NEXRAD local map).
_NEXRAD_EXTRA_FIELDS = {
    "ctr": "nexrad_ctr",
    "ctf": "nexrad_ctf",
    "ref_max_hgt": "nexrad_ref_max_hgt_m",
    "zdr_max_hgt": "nexrad_zdr_max_hgt_m",
    "kdp_max_hgt": "nexrad_kdp_max_hgt_m",
    "kdp_min_hgt": "nexrad_kdp_min_hgt_m",
    "kdp_negative_above_5km_count": "nexrad_kdp_negative_above_5km_count",
}
_PARALLAX_RADIUS_M = 2500.0


@contextmanager
def _optional_sensor(allow_partial_context: bool):
    """Swallow (KeyError, OSError, ValueError) from an optional-sensor read.

    Re-raises when ``allow_partial_context`` is False, since a missing
    optional sensor is only tolerated in partial-context mode.
    """
    try:
        yield
    except (KeyError, OSError, ValueError):
        if not allow_partial_context:
            raise


def _resample_to_true_grid(
    values: np.ndarray,
    source_lat: np.ndarray,
    source_lon: np.ndarray,
    target_lat: np.ndarray,
    target_lon: np.ndarray,
) -> np.ndarray:
    """Nearest-neighbor resample a parallax-corrected GOES field onto the fixed domain grid.

    ``source_lat``/``source_lon`` are each pixel's true ground position
    (already parallax-corrected by object_tracking's GOES loader); ``values``
    itself is still indexed by the pre-correction grid position. Same tool
    (pyresample, satpy's own resampling backend) as the correction step.
    """
    from pyresample.geometry import SwathDefinition
    from pyresample.kd_tree import resample_nearest

    source_def = SwathDefinition(lons=source_lon, lats=source_lat)
    target_def = SwathDefinition(lons=target_lon, lats=target_lat)
    resampled = resample_nearest(
        source_def, values, target_def,
        radius_of_influence=_PARALLAX_RADIUS_M, fill_value=np.nan,
    )
    return np.asarray(resampled, dtype=np.float32)


def load_nexrad_anchor_frame(
    *,
    scan_filename: str,
    cappi_root: Path,
    ot_output_root: Path,
    date_str: str,
    frame_time: datetime,
    max_delta_s: float = 240.0,
    abi_l2_root: Path = _DEFAULT_ABI_L2_ROOT,
    allow_partial_context: bool = False,
) -> tuple[FrameData, np.ndarray, list[FusedCellStats], datetime, str] | None:
    """Load one MCIT-native NEXRAD multisensor frame.

    Object-tracking NEXRAD outputs define persistent candidate masks. The nearest GOES/OT/AACP
    object_tracking frame supplies satellite context sampled through those MCIT
    masks. CAPPI fields supply radar REF/VIL/CTH/depth statistics. GLM flash
    extent density is sampled through the same masks from the nearest fixed
    5-minute GLM field (GLM runs on its own independent wall-clock cadence,
    not GOES-aligned) -- optional, like AACP: absent file means no lightning
    signal for this frame rather than a skipped frame.

    Two additional fields are optional the same way -- present when the
    upstream product covers this date/time, None otherwise: AACP's own
    dirty-window BT difference (``dirtyirdiff``), and GOES's real cloud-top height
    from the ACHA retrieval (``goes_cth_m``, read directly off the MAAS-gridded
    raw ABI-L2-ACHAC product since object_tracking discards it after using it
    only for parallax correction).

    When ``allow_partial_context`` is true, MCIT/CAPPI remain required but a
    missing GOES or OT file is represented by unavailable-rule metadata so
    radar and other available sensors can still drive selection.
    """
    frame_time_naive = frame_time.replace(tzinfo=None)
    ot_root = Path(ot_output_root)
    nexrad_ts = frame_time_naive.strftime("%Y%m%d_%H%M%S")
    nexrad_field = ot_root / "nexrad" / "fields" / date_str / f"nexrad_{nexrad_ts}.nc"

    lat: np.ndarray | None = None
    lon: np.ndarray | None = None
    local_by_track: dict[int, int] = {}
    lineage: dict[str, np.ndarray] = {}
    object_metrics: dict[int, dict[str, float]] = {}
    object_path = (
        ot_root / "nexrad" / "objects" / date_str / f"nexrad_objects_{nexrad_ts}.nc"
    )
    if not nexrad_field.exists() or not object_path.exists():
        return None
    with (
        xr.open_dataset(nexrad_field) as field_ds,
        xr.open_dataset(object_path) as object_ds,
    ):
        local_map = np.asarray(
            field_ds["nexrad_cell_map"].values, dtype=np.int32
        ).squeeze()
        local_ids = np.ravel(
            np.asarray(object_ds["cell_local_id"].values, dtype=np.int32)
        )
        track_ids = np.ravel(
            np.asarray(object_ds["cell_track_id"].values, dtype=np.int32)
        )
        if local_ids.shape != track_ids.shape:
            raise ValueError(f"inconsistent MCIT object IDs in {object_path}")
        mapping: dict[int, int] = {
            int(local_id): int(track_id)
            for local_id, track_id in zip(local_ids, track_ids)
        }
        labels = {int(label) for label in np.unique(local_map)} - {0}
        if labels != set(mapping):
            raise ValueError(f"NEXRAD local-map/object labels disagree in {nexrad_field}")
        # Vectorized label -> track_id remap (single indexing pass over the
        # grid) instead of rescanning the full grid once per label.
        max_local_id = int(local_ids.max()) if local_ids.size else 0
        lookup = np.zeros(max_local_id + 1, dtype=np.int32)
        lookup[local_ids] = track_ids
        anchor_mask = lookup[local_map]
        local_by_track = {track_id: local_id for local_id, track_id in mapping.items()}
        for name in (
            "mcit_event_time",
            "mcit_event_type",
            "mcit_from_local_id",
            "mcit_from_persistent_id",
            "mcit_to_local_id",
            "mcit_to_persistent_id",
        ):
            if name in object_ds:
                lineage[name] = np.asarray(object_ds[name].values)
        _OBJECT_METRIC_NAMES = (
            "perimeter_km",
            "equivalent_diameter_km",
            "major_axis_length_km",
            "minor_axis_length_km",
            "eccentricity",
            "orientation_deg",
            "solidity",
            "extent",
            "elongation",
            "circularity",
        )
        metric_arrays = {
            name: np.asarray(object_ds[name].values, dtype=np.float64)
            for name in _OBJECT_METRIC_NAMES
        }
        for index, track_id in enumerate(track_ids):
            object_metrics[int(track_id)] = {
                name: float(metric_arrays[name][index]) for name in _OBJECT_METRIC_NAMES
            }
        lat = np.asarray(field_ds["lat"].values, dtype=np.float32)
        lon = np.asarray(field_ds["lon"].values, dtype=np.float32)
        nexrad_extra = {
            attr: np.asarray(field_ds[var].values, dtype=np.float32).squeeze()
            for attr, var in _NEXRAD_EXTRA_FIELDS.items()
            if var in field_ds
        }
    if anchor_mask.ndim != 2 or not np.any(anchor_mask > 0):
        return None
    grid_shape = cast(
        tuple[int, int], (int(anchor_mask.shape[0]), int(anchor_mask.shape[1]))
    )

    resolved_goes_time = resolve_mcit_anchor_goes_frame_time(
        ot_output_root, date_str, frame_time_naive, max_delta_s=max_delta_s
    )
    if resolved_goes_time is None and not allow_partial_context:
        return None
    goes_frame_time = resolved_goes_time or frame_time_naive
    goes_ts = goes_frame_time.strftime("%Y%m%d_%H%M%S")

    goes_field = ot_root / "goes" / "fields" / date_str / f"goes_{goes_ts}.nc"
    ot_field = ot_root / "ot" / "fields" / date_str / f"ot_{goes_ts}.nc"
    aacp_field = ot_root / "aacp" / "fields" / date_str / f"aacp_{goes_ts}.nc"
    cappi_file = Path(cappi_root) / date_str / "KHTX" / scan_filename
    if not cappi_file.exists():
        return None

    goes_available = False
    goes_lat: np.ndarray | None = None
    goes_lon: np.ndarray | None = None
    bt = np.full(grid_shape, np.nan, dtype=np.float32)
    if goes_field.exists():
        with _optional_sensor(allow_partial_context):
            with xr.open_dataset(goes_field) as ds:
                bt_native = np.asarray(
                    ds["brightness_temperature"].isel(time=0).values,
                    dtype=np.float32,
                )
                goes_lat = np.asarray(ds["lat"].values, dtype=np.float32)
                goes_lon = np.asarray(ds["lon"].values, dtype=np.float32)
            # object_tracking's parallax correction relabels goes_lat/goes_lon
            # (each pixel's true ground position) but never resamples
            # brightness_temperature itself, so bt_native[y,x] still sits at
            # its pre-correction index -- resample onto the true fixed grid
            # before sampling it against NEXRAD's anchor_mask.
            if bt_native.shape == grid_shape:
                bt = _resample_to_true_grid(bt_native, goes_lat, goes_lon, lat, lon)
            goes_available = bt.shape == grid_shape
    if not goes_available and not allow_partial_context:
        return None

    if lat is None or lon is None or lat.shape != grid_shape or lon.shape != grid_shape:
        return None

    ot_available = False
    tropdiff = np.full(grid_shape, np.nan, dtype=np.float32)
    ot_probability = np.zeros(grid_shape, dtype=np.float32)
    ot_mask = np.zeros(grid_shape, dtype=np.int32)
    if ot_field.exists():
        with _optional_sensor(allow_partial_context):
            with xr.open_dataset(ot_field) as ds:
                tropdiff = np.asarray(
                    ds["tropdiff"].isel(time=0).values, dtype=np.float32
                )
                ot_probability = np.asarray(
                    ds["ot_probability"].isel(time=0).values, dtype=np.float32
                )
                ot_mask = np.asarray(ds["ot_mask"].isel(time=0).values, dtype=np.int32)
            ot_available = all(
                arr.shape == grid_shape for arr in (tropdiff, ot_probability, ot_mask)
            )
    if not ot_available and not allow_partial_context:
        return None

    aacp_available = False
    aacp_probability = np.zeros(grid_shape, dtype=np.float32)
    aacp_mask = np.zeros(grid_shape, dtype=np.int32)
    dirtyirdiff: np.ndarray | None = None
    if aacp_field.exists():
        with _optional_sensor(allow_partial_context):
            aacp_probability, aacp_mask, dirtyirdiff = _read_aacp_fields(
                aacp_field, expected_shape=grid_shape
            )
            aacp_available = all(
                arr.shape == grid_shape for arr in (aacp_probability, aacp_mask)
            )

    glm_field = _nearest_fixed_cadence_file(
        ot_root / "glm" / "fields" / "fixed_5min" / date_str,
        "glm_l3",
        frame_time_naive,
        max_delta_s=max_delta_s,
    )
    glm_fed = glm_energy = glm_min_flash_area = None
    if glm_field is not None:
        with _optional_sensor(allow_partial_context):
            glm_fed, glm_energy, glm_min_flash_area = (
                _read_2d_field(glm_field, name, expected_shape=grid_shape)
                for name in (
                    "flash_extent_density",
                    "total_optical_energy",
                    "minimum_flash_area",
                )
            )

    goes_cth = None
    with _optional_sensor(allow_partial_context):
        goes_cth = _read_acha_cth(
            abi_l2_root,
            date_str,
            goes_frame_time,
            max_delta_s=max_delta_s,
            expected_shape=grid_shape,
        )

    try:
        cappi = read_cappi_fields(cappi_file, grid_shape)
    except ValueError:
        # CAPPI grid didn't match the NEXRAD local-map grid — skip rather than risk
        # silently misaligning radar data (see loaders/_common.py's
        # read_cappi_fields).
        return None
    ref, vil, cth, depth = cappi.ref, cappi.vil, cappi.cth, cappi.depth

    # Raw ZDR_MAX/KDP_MAX carry frequent single-gate noise spikes (up to
    # hundreds of deg/km for KDP, clipped at a 20 dB ceiling for ZDR) with no
    # genuine meteorological signal. ZDR is only trustworthy where there's
    # real reflectivity; KDP needs multi-gate support (see NEXRAD Rules.md-
    # adjacent QC investigation).
    zdr_qc = np.where(np.isfinite(cappi.zdr) & (ref > 20.0), cappi.zdr, np.nan).astype(np.float32)
    kdp_max_qc = np.where(
        np.isfinite(cappi.kdp_max) & (cappi.kdp_gate_count >= 2), cappi.kdp_max, np.nan
    ).astype(np.float32)

    unavailable_rules: set[str] = set()
    if not goes_available:
        unavailable_rules.add("cooling_rate")
    if not goes_available or not ot_available:
        unavailable_rules.update({"tropdiff", "ot_anvil_btd"})
    if not aacp_available:
        unavailable_rules.add("aacp_probability")
    if glm_fed is None:
        unavailable_rules.add("lightning_fed")
    if not np.isfinite(ref).any():
        unavailable_rules.update({"nexrad_ref_core_area", "nexrad_ref_growth"})
    if not np.isfinite(vil).any():
        unavailable_rules.update({"nexrad_vil_core_area", "nexrad_vil_growth"})
    if not np.isfinite(cth).any():
        unavailable_rules.update({"nexrad_cth", "nexrad_cth_growth"})

    available_sensors = {"radar"}
    if goes_available or goes_cth is not None:
        available_sensors.add("goes")
    if ot_available:
        available_sensors.add("ot")
    if aacp_available:
        available_sensors.add("aacp")
    if glm_fed is not None:
        available_sensors.add("glm")

    frame = FrameData(
        bt=bt,
        tropdiff=tropdiff,
        ot_probability=ot_probability,
        ot_mask=ot_mask,
        aacp_probability=aacp_probability,
        aacp_mask=aacp_mask,
        lat=lat,
        lon=lon,
        ref_max=ref,
        vil_kg_m2=vil,
        cth_m=cth,
        depth_m=depth,
        dirtyirdiff=dirtyirdiff,
        goes_cth=goes_cth,
        glm_fed=glm_fed,
        zdr_max=zdr_qc,
        kdp_max=kdp_max_qc,
        kdp_min=cappi.kdp_min,
        unavailable_rules=frozenset(unavailable_rules),
        available_sensors=frozenset(available_sensors),
    )
    # Not declared FrameData fields -- genuinely dynamic attributes.
    frame.glm_energy = glm_energy  # type: ignore[attr-defined]
    frame.glm_min_flash_area = glm_min_flash_area  # type: ignore[attr-defined]
    for attr in _NEXRAD_EXTRA_FIELDS:
        setattr(frame, attr, nexrad_extra.get(attr))

    # Direct field-sampled objects are the only valid MCIT satellite linkage.
    # MCIT cell IDs and GOES track IDs are unrelated numbering spaces, so ID
    # equality would be a coincidental collision rather than a physical match.
    pixel_area_km2 = _grid_pixel_area_km2(lat, lon)
    cells = _build_cells(
        anchor_mask,
        lat,
        lon,
        bt,
        cth,
        ref,
        vil,
        ot_probability,
        ot_mask,
        aacp_probability,
        aacp_mask,
        glm_fed,
        goes_cth,
        pixel_area_km2,
    )
    for cell in cells:
        cell.mcit_local_id = local_by_track.get(
            cell.fused_track_id, cell.fused_track_id
        )
        cell.available_sensors = frozenset(available_sensors)  # type: ignore[attr-defined]
    frame.mcit_lineage = lineage  # type: ignore[attr-defined]
    frame.nexrad_object_metrics = object_metrics  # type: ignore[attr-defined]

    return frame, anchor_mask, cells, goes_frame_time, scan_filename


def _nearest_within_tolerance(candidates, time_of, target, max_delta_s):
    """Return the candidate whose ``time_of(candidate)`` is closest to ``target``.

    ``time_of`` returning None skips that candidate (e.g. an unparseable
    filename). Returns None if no candidate is within ``max_delta_s``.
    Shared by every "nearest timestamped file/frame within tolerance" lookup
    below -- only how a candidate's timestamp and identity are extracted
    differs between them.
    """
    best = None
    best_delta = float("inf")
    for candidate in candidates:
        ts = time_of(candidate)
        if ts is None:
            continue
        delta = abs((ts - target).total_seconds())
        if delta < best_delta:
            best_delta = delta
            best = candidate
    return best if best is not None and best_delta <= max_delta_s else None


def _nearest_fixed_cadence_file(
    directory: Path, filename_prefix: str, frame_time: datetime, *, max_delta_s: float
) -> Path | None:
    """Find the file in ``directory`` (named ``{prefix}_*_YYYYMMDD_HHMMSS.nc``) nearest ``frame_time``.

    Shared by any product that runs on its own fixed wall-clock cadence
    independent of GOES (GLM's batch product, GFS) -- their filenames don't
    line up with the GOES timestamp used for goes/ot/aacp lookups above, so
    each needs its own nearest-time match against the actual scan time.
    """
    def _ts(path_str):
        try:
            return _parse_filename_timestamp(path_str).replace(tzinfo=None)
        except (ValueError, IndexError):
            return None

    pattern = str(directory / f"{filename_prefix}_*.nc")
    best_path = _nearest_within_tolerance(glob.glob(pattern), _ts, frame_time, max_delta_s)
    return Path(best_path) if best_path is not None else None


_GOES_SCAN_START_RE = re.compile(r"_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})\d?_")


def _parse_goes_scan_start(filename: str) -> datetime | None:
    """Parse the ``_s{YYYYDDDHHMMSS}`` scan-start time embedded in a raw ABI filename."""
    match = _GOES_SCAN_START_RE.search(filename)
    if not match:
        return None
    year, jday, hour, minute, second = (int(g) for g in match.groups())
    return datetime(year, 1, 1) + timedelta(
        days=jday - 1, hours=hour, minutes=minute, seconds=second
    )


@lru_cache(maxsize=32)
def _cached_acha_frames(
    abi_l2_root_str: str, date_str: str
) -> tuple[tuple[datetime, str], ...]:
    """List and timestamp-parse one date's ABI-L2-ACHAC files once per (root, date).

    Same rationale as ``_cached_goes_frames``: re-globbing a ~300-file day
    directory on every one of a day's MCIT frames is wasteful I/O over a
    network mount.
    """
    field_dir = Path(abi_l2_root_str) / date_str / "ABI-L2-ACHAC"
    if not field_dir.exists():
        return ()
    entries: list[tuple[datetime, str]] = []
    for path in field_dir.glob("*.nc"):
        ts = _parse_goes_scan_start(path.name)
        if ts is not None:
            entries.append((ts, str(path)))
    return tuple(entries)


def _nearest_acha_path(
    abi_l2_root: Path, date_str: str, goes_frame_time: datetime, *, max_delta_s: float
) -> Path | None:
    """Find the ABI-L2-ACHAC file nearest the GOES scan time, within tolerance."""
    frames = _cached_acha_frames(str(Path(abi_l2_root).resolve()), date_str)
    best = _nearest_within_tolerance(
        frames, lambda entry: entry[0], goes_frame_time, max_delta_s
    )
    return Path(best[1]) if best is not None else None


def _read_acha_cth(
    abi_l2_root: Path,
    date_str: str,
    goes_frame_time: datetime,
    *,
    max_delta_s: float,
    expected_shape: tuple[int, int],
) -> np.ndarray | None:
    """Read cloud-top height from the raw ABI-L2-ACHAC product nearest the GOES scan.

    Optional like AACP/GLM: ACHA isn't retained for every date, and object_tracking
    doesn't persist it anywhere itself (it's used once for parallax correction, then
    discarded), so this reads the raw MAAS-gridded product directly.
    """
    best_path = _nearest_acha_path(
        abi_l2_root, date_str, goes_frame_time, max_delta_s=max_delta_s
    )
    if best_path is None:
        return None
    with xr.open_dataset(best_path) as ds:
        ht = np.asarray(ds["HT"].values, dtype=np.float32).squeeze()
    return ht if ht.shape == expected_shape else None


def _read_2d_field(
    path: Path, var_name: str, *, expected_shape: tuple[int, int]
) -> np.ndarray | None:
    """Read one time-indexed 2D variable from a NetCDF file.

    Shared by GLM and GFS, whose fields both carry a singleton ``time`` dim
    (unlike MCIT/ACHA, which don't). Optional-sensor semantics: returns None
    -- not an exception -- when the file/variable is absent or its grid
    doesn't match the shared MCIT/GOES domain, rather than aborting the whole
    frame over a supplementary sensor.
    """
    if not path.exists():
        return None
    with xr.open_dataset(path) as ds:
        if var_name not in ds:
            return None
        arr = np.asarray(ds[var_name].isel(time=0).values, dtype=np.float32)
    return arr if arr.shape == expected_shape else None


def _read_aacp_fields(
    aacp_field: Path, *, expected_shape: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Read AACP probability/mask (zeros when absent) plus optional dirtyirdiff."""
    if not aacp_field.exists():
        return (
            np.zeros(expected_shape, dtype=np.float32),
            np.zeros(expected_shape, dtype=np.int32),
            None,
        )
    with xr.open_dataset(aacp_field) as ds:
        aacp_probability = np.asarray(
            ds["aacp_probability"].isel(time=0).values, dtype=np.float32
        )
        aacp_mask = np.asarray(ds["aacp_mask"].isel(time=0).values, dtype=np.int32)
        dirtyirdiff: np.ndarray | None = None
        if "dirtyirdiff" in ds:
            diff = np.asarray(ds["dirtyirdiff"].isel(time=0).values, dtype=np.float32)
            dirtyirdiff = diff if diff.shape == expected_shape else None
    return aacp_probability, aacp_mask, dirtyirdiff


def _build_cells(
    anchor_mask: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    bt: np.ndarray,
    cth: np.ndarray,
    ref: np.ndarray,
    vil: np.ndarray,
    ot_probability: np.ndarray,
    ot_mask: np.ndarray,
    aacp_probability: np.ndarray,
    aacp_mask: np.ndarray,
    glm_fed: np.ndarray | None,
    goes_cth: np.ndarray | None,
    pixel_area_km2: float,
) -> list[FusedCellStats]:
    """Compute per-MCIT-cell statistics for every labeled ID in one vectorized pass.

    Anchor mask labels are guaranteed non-negative by the caller (0 =
    background). Reduces each field once across all cell IDs via
    scipy.ndimage instead of rescanning the whole grid per cell.
    """
    # bincount requires non-negative labels; treat anything <= 0 as background
    # (matches the old per-cell loop, where a negative pixel could never equal
    # a cell_id drawn from anchor_mask[anchor_mask > 0] and so behaved as
    # background implicitly).
    safe_mask = np.where(anchor_mask > 0, anchor_mask, 0)
    ids = np.unique(anchor_mask[anchor_mask > 0]).astype(np.int64)
    max_id = int(ids.max())
    pixel_counts = np.bincount(safe_mask.ravel(), minlength=max_id + 1)[ids]
    areas_km2 = pixel_counts * pixel_area_km2

    centroid_lats = _labeled_reduce(lat, safe_mask, ids, "mean")
    centroid_lons = _labeled_reduce(lon, safe_mask, ids, "mean")
    goes_min_bts = _labeled_reduce(bt, safe_mask, ids, "min")
    cth_maxs = _labeled_reduce(cth, safe_mask, ids, "max")
    ref_maxs = _labeled_reduce(ref, safe_mask, ids, "max")
    vil_maxs = _labeled_reduce(vil, safe_mask, ids, "max")
    ot_max_probs = _labeled_reduce(ot_probability, safe_mask, ids, "max")
    aacp_max_probs = _labeled_reduce(aacp_probability, safe_mask, ids, "max")
    glm_fed_maxs = (
        _labeled_reduce(glm_fed, safe_mask, ids, "max")
        if glm_fed is not None
        else np.full(ids.shape, np.nan, dtype=np.float64)
    )
    goes_cth_maxs = (
        _labeled_reduce(goes_cth, safe_mask, ids, "max")
        if goes_cth is not None
        else np.full(ids.shape, np.nan, dtype=np.float64)
    )
    ot_pos_counts = np.bincount(
        np.where(ot_mask > 0, safe_mask, 0).ravel(), minlength=max_id + 1
    )[ids]
    aacp_pos_counts = np.bincount(
        np.where(aacp_mask > 0, safe_mask, 0).ravel(), minlength=max_id + 1
    )[ids]

    cells: list[FusedCellStats] = []
    for i, raw_id in enumerate(ids):
        cell_id = int(raw_id)
        centroid_lat = _float_or(centroid_lats[i], 0.0)
        centroid_lon = _float_or(centroid_lons[i], 0.0)
        radar_cth = _none_if_nan(cth_maxs[i])
        cell_mask = safe_mask == cell_id
        smooth_min_bt = (
            _smooth_cold_dome_min(bt, cell_mask) if cell_mask.any() else np.nan
        )

        cells.append(
            FusedCellStats(
                fused_track_id=cell_id,
                goes_track_id=cell_id,
                centroid_lat=centroid_lat,
                centroid_lon=centroid_lon,
                fused_area_km2=float(areas_km2[i]),
                nexrad_track_id=cell_id,
                nexrad_ref_max_dbz=_none_if_nan(ref_maxs[i]),
                nexrad_vil_max_kg_m2=_none_if_nan(vil_maxs[i]),
                nexrad_cth_m=radar_cth,
                goes_bt_min_k=_none_if_nan(goes_min_bts[i]),
                goes_cth_m=_none_if_nan(goes_cth_maxs[i]),
                smooth_min_bt=_none_if_nan(smooth_min_bt),
                glm_fed_max=_none_if_nan(glm_fed_maxs[i]),
                ot_objects=_probability_objects(
                    cell_id, ot_max_probs[i], ot_pos_counts[i], pixel_area_km2, OTObject
                ),
                aacp_objects=_probability_objects(
                    cell_id,
                    aacp_max_probs[i],
                    aacp_pos_counts[i],
                    pixel_area_km2,
                    AACPObject,
                ),
            )
        )
    return cells


def resolve_mcit_anchor_goes_frame_time(
    ot_output_root: Path,
    date_str: str,
    frame_time: datetime,
    max_delta_s: float = 180.0,
) -> datetime | None:
    # Route through the same lru_cache as loaders.multisensor.resolve_goes_frame_time
    # (invalidated once per poll/frame via clear_goes_frame_cache()) instead
    # of re-globbing the GOES fields directory on every call.
    frames = _cached_goes_frames(str(Path(ot_output_root).resolve()), date_str)
    frame_naive = frame_time.replace(tzinfo=None)
    best = _nearest_within_tolerance(
        frames, lambda ts: ts.replace(tzinfo=None), frame_naive, max_delta_s
    )
    return best.replace(tzinfo=None) if best is not None else None


def _labeled_reduce(
    values: np.ndarray, labels: np.ndarray, ids: np.ndarray, op: str
) -> np.ndarray:
    """Per-label nan-aware min/max/mean over ``values``, one result per id in ``ids``.

    Vectorized equivalent of calling ``values[labels == id]`` + ``np.nanmin``/
    ``np.nanmax``/``np.nanmean`` once per id: computes every id's reduction in
    a single pass instead of rescanning the whole grid per id. Returns NaN for
    any id whose labeled region has no finite values (mirrors the old
    per-cell ``if finite.size: ... else: None`` behavior).
    """
    finite = np.isfinite(values)
    if op == "min":
        filled = np.where(finite, values, np.inf)
        result = np.asarray(
            ndimage.minimum(filled, labels=labels, index=ids), dtype=np.float64
        )
    elif op == "max":
        filled = np.where(finite, values, -np.inf)
        result = np.asarray(
            ndimage.maximum(filled, labels=labels, index=ids), dtype=np.float64
        )
    elif op == "mean":
        zeroed = np.where(finite, values, 0.0)
        sums = np.asarray(
            ndimage.sum(zeroed, labels=labels, index=ids), dtype=np.float64
        )
        counts = np.asarray(
            ndimage.sum(finite.astype(np.float64), labels=labels, index=ids),
            dtype=np.float64,
        )
        with np.errstate(invalid="ignore", divide="ignore"):
            result = sums / counts
    else:
        raise ValueError(f"unknown op {op!r}")
    result = np.atleast_1d(result)
    result[~np.isfinite(result)] = np.nan
    return result


def _none_if_nan(value: float) -> float | None:
    return None if not np.isfinite(value) else float(value)


def _float_or(value: float, default: float) -> float:
    return float(value) if np.isfinite(value) else default


_ProbObjT = TypeVar("_ProbObjT", OTObject, AACPObject)


def _probability_objects(
    track_id: int,
    max_prob: float,
    positive_pixel_count: int,
    pixel_area_km2: float,
    cls: type[_ProbObjT],
) -> list[_ProbObjT]:
    area = float(positive_pixel_count) * pixel_area_km2
    if not np.isfinite(max_prob) or max_prob <= 0.0 or area <= 0.0:
        return []
    return [cls(track_id, area, float(max_prob))]
