"""Read/write PyMOSAIC multisensor frame products."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr
from skimage.measure import label

from cell_selection.core.rules import AACPObject, FusedCellStats, FrameData, OTObject
from cell_selection.loaders._common import _grid_pixel_area_km2

_TIME_FMT = "%Y/%m/%d %H:%M:%S"

# (variable name -> (long_name, units)) applied to every saved variable so the
# file is self-describing without needing long/complex variable names.
# Grouped by what they describe, matching the section order in
# write_multisensor_frame's data_vars: geometry/identity, GOES, OT/AACP,
# radar, lightning.
_VARIABLE_METADATA: dict[str, tuple[str, str]] = {
    # --- Geometry / identity ---
    "anchor_mask": (
        "Radar-cell label mask (0 = background); label values match track_id",
        "1",
    ),
    "lat": ("Latitude", "degrees_north"),
    "lon": ("Longitude", "degrees_east"),
    "track_id": (
        "Native persistent NEXRAD storm cell identifier",
        "1",
    ),
    "cell_local_id": ("Native MCIT local cell label for this frame", "1"),
    "centroid": ("Storm cell centroid [lat, lon]", "degrees"),
    "area": ("Storm cell area", "km2"),
    "perimeter": ("Storm cell boundary perimeter", "km"),
    "equivalent_diameter": ("Equivalent circle diameter", "km"),
    "major_axis_length": ("Major-axis length", "km"),
    "minor_axis_length": ("Minor-axis length", "km"),
    "eccentricity": ("Object eccentricity", "1"),
    "orientation": ("Major-axis orientation", "degrees"),
    "solidity": ("Object solidity", "1"),
    "extent": ("Object extent", "1"),
    "elongation": ("Major/minor axis ratio", "1"),
    "circularity": ("4*pi*area / perimeter^2", "1"),
    # --- GOES / satellite ---
    "bt": ("GOES ABI infrared brightness temperature", "K"),
    "tropdiff": ("Brightness temperature minus tropopause temperature", "K"),
    "dirtyirdiff": ("AACP dirty-window brightness temperature difference", "K"),
    "goes_cth": ("GOES ABI cloud-top height (ACHA retrieval)", "m"),
    "goes_bt_min": ("Storm cell minimum GOES brightness temperature", "K"),
    "goes_cth_max": ("Storm cell maximum GOES cloud-top height", "m"),
    # --- OT / AACP detection ---
    "ot_probability": ("Overshooting-top detection probability", "1"),
    "ot_mask": ("Overshooting-top binary detection mask", "1"),
    "aacp_probability": ("Above-anvil cirrus plume (AACP) detection probability", "1"),
    "aacp_mask": ("Above-anvil cirrus plume (AACP) binary detection mask", "1"),
    "ot_max_probability": ("Storm cell maximum overshooting-top probability", "1"),
    "ot_area": ("Storm cell overshooting-top area", "km2"),
    "aacp_max_probability": ("Storm cell maximum AACP probability", "1"),
    "aacp_area": ("Storm cell AACP area", "km2"),
    # --- Radar (CAPPI / NEXRAD) ---
    "ref_max": ("Column-maximum radar reflectivity", "dBZ"),
    "vil": ("Vertically integrated liquid water", "kg m-2"),
    "cth": ("Radar-derived cloud/echo top height", "m"),
    "depth": ("Radar echo depth", "m"),
    "zdr_max": ("Column-maximum differential reflectivity", "dB"),
    "kdp_max": ("Column-maximum specific differential phase", "deg km-1"),
    "kdp_min": ("Column-minimum specific differential phase", "deg km-1"),
    "nexrad_ref_max": ("Storm cell maximum column reflectivity", "dBZ"),
    "nexrad_vil_max": ("Storm cell maximum vertically integrated liquid water", "kg m-2"),
    "nexrad_cth_max": ("Storm cell maximum radar cloud/echo top height", "m"),
    "core_area_40dbz": ("Storm cell area with column-maximum reflectivity at or above 40 dBZ", "km2"),
    # --- Lightning (GLM) ---
    "flash_extent_density": ("GLM flash extent density, aggregated over 5 minutes", "flashes km-2"),
    "total_optical_energy": ("Total GLM optical energy, summed over the 5-minute aggregation window", "J"),
    "minimum_flash_area": ("Mean GLM flash area over the 5-minute aggregation window", "km2"),
    "glm_fed_max": ("Storm cell maximum GLM flash extent density", "flashes km-2"),
}


def multisensor_frame_path(root: Path, date_str: str, frame_time: datetime) -> Path:
    """Return the canonical multisensor NetCDF path for one frame."""
    ts = frame_time.strftime("%Y%m%d_%H%M%S")
    return Path(root) / "frames" / date_str / f"multisensor_{ts}.nc"


def _f32_2d(
    frame: FrameData, name: str, shape: tuple[int, int], default: float = np.nan
) -> np.ndarray:
    arr = getattr(frame, name, None)
    return (
        np.full(shape, default, dtype=np.float32)
        if arr is None
        else np.asarray(arr, dtype=np.float32)
    )


def _i32_2d(frame: FrameData, name: str, shape: tuple[int, int]) -> np.ndarray:
    arr = getattr(frame, name, None)
    return (
        np.zeros(shape, dtype=np.int32)
        if arr is None
        else np.asarray(arr, dtype=np.int32)
    )


def _opt_f32(values: list[float | None]) -> np.ndarray:
    return np.asarray(
        [np.nan if v is None else float(v) for v in values], dtype=np.float32
    )


def _object_summary(objects: list[OTObject] | list[AACPObject]) -> tuple[float, float]:
    """Return (max_probability, total_area_km2) for one cell's OT or AACP objects."""
    max_prob = max((o.max_probability for o in objects), default=np.nan)
    total_area = sum((o.area_km2 for o in objects), 0.0)
    return max_prob, total_area


def _core_area_km2(
    anchor_mask: np.ndarray, ref: np.ndarray, pixel_area_km2: float, threshold: float
) -> dict[int, float]:
    """Area of 8-connected >=threshold components with at least five pixels."""
    result: dict[int, float] = {}
    for track_id in np.unique(anchor_mask[anchor_mask > 0]):
        components = label((anchor_mask == track_id) & (ref >= threshold), connectivity=2, return_num=False)
        sizes = np.bincount(components.ravel())[1:]
        if sizes.size:
            result[int(track_id)] = float(sizes[sizes >= 5].sum()) * pixel_area_km2
    return result


def write_multisensor_frame(
    path: Path,
    *,
    frame: FrameData,
    anchor_mask: np.ndarray,
    cells: list[FusedCellStats],
    frame_time: datetime,
    goes_frame_time: datetime,
    source_scan_filename: str | None = None,
) -> None:
    """Write one MCIT-anchored multisensor frame product.

    The product stores the radar-cell mask, GOES/OT/AACP fields, CAPPI radar
    fields attached to ``frame`` (when present), and per-cell fused statistics.
    2D fields carry a singleton ``time`` dimension (matching every upstream
    GOES/OT/AACP/GFS/GLM product) so many frame files can be concatenated
    along ``time`` with ``xr.open_mfdataset`` without any custom stitching.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    anchor_mask = np.asarray(anchor_mask, dtype=np.int32)
    shape = anchor_mask.shape

    def f2d(arr2d: np.ndarray) -> tuple[tuple[str, ...], np.ndarray]:
        return ("time", "y", "x"), arr2d[np.newaxis, :, :]

    def f32(name: str, default: float = np.nan) -> np.ndarray:
        return _f32_2d(frame, name, shape, default)

    def i32(name: str) -> np.ndarray:
        return _i32_2d(frame, name, shape)

    ot_summaries = [_object_summary(c.ot_objects) for c in cells]
    aacp_summaries = [_object_summary(c.aacp_objects) for c in cells]

    lat_arr = f32("lat")
    lon_arr = f32("lon")
    ref_arr = f32("ref_max")
    pixel_area_km2 = _grid_pixel_area_km2(lat_arr, lon_arr)
    core_area_by_id = _core_area_km2(anchor_mask, ref_arr, pixel_area_km2, threshold=40.0)
    object_metrics = getattr(frame, "nexrad_object_metrics", {})

    def metric(name: str) -> np.ndarray:
        return _opt_f32([object_metrics.get(c.fused_track_id, {}).get(name) for c in cells])

    time_value = np.array(
        [np.datetime64(frame_time.astimezone(timezone.utc).replace(tzinfo=None))]
    )
    centroid = np.stack(
        [
            _opt_f32([c.centroid_lat for c in cells]),
            _opt_f32([c.centroid_lon for c in cells]),
        ],
        axis=1,
    )

    ds = xr.Dataset(
        data_vars={
            # --- Geometry / identity ---
            "anchor_mask": f2d(anchor_mask),
            "lat": f2d(lat_arr),
            "lon": f2d(lon_arr),
            "track_id": (("obj",), np.asarray([c.fused_track_id for c in cells], dtype=np.int32)),
            "cell_local_id": (("obj",), np.asarray([c.mcit_local_id if c.mcit_local_id is not None else -1 for c in cells], dtype=np.int32)),
            "centroid": (("obj", "latlon"), centroid),
            "area": (("obj",), _opt_f32([c.fused_area_km2 for c in cells])),
            "perimeter": (("obj",), metric("perimeter_km")),
            "equivalent_diameter": (("obj",), metric("equivalent_diameter_km")),
            "major_axis_length": (("obj",), metric("major_axis_length_km")),
            "minor_axis_length": (("obj",), metric("minor_axis_length_km")),
            "eccentricity": (("obj",), metric("eccentricity")),
            "orientation": (("obj",), metric("orientation_deg")),
            "solidity": (("obj",), metric("solidity")),
            "extent": (("obj",), metric("extent")),
            "elongation": (("obj",), metric("elongation")),
            "circularity": (("obj",), metric("circularity")),
            # --- GOES / satellite ---
            "bt": f2d(f32("bt")),
            "tropdiff": f2d(f32("tropdiff")),
            "dirtyirdiff": f2d(f32("dirtyirdiff")),
            "goes_cth": f2d(f32("goes_cth")),
            "goes_bt_min": (("obj",), _opt_f32([c.goes_bt_min_k for c in cells])),
            "goes_cth_max": (("obj",), _opt_f32([c.goes_cth_m for c in cells])),
            # --- OT / AACP detection ---
            "ot_probability": f2d(f32("ot_probability", 0.0)),
            "ot_mask": f2d(i32("ot_mask")),
            "aacp_probability": f2d(f32("aacp_probability", 0.0)),
            "aacp_mask": f2d(i32("aacp_mask")),
            "ot_max_probability": (("obj",), _opt_f32([s[0] for s in ot_summaries])),
            "ot_area": (("obj",), _opt_f32([s[1] for s in ot_summaries])),
            "aacp_max_probability": (("obj",), _opt_f32([s[0] for s in aacp_summaries])),
            "aacp_area": (("obj",), _opt_f32([s[1] for s in aacp_summaries])),
            # --- Radar (CAPPI / NEXRAD) ---
            "ref_max": f2d(ref_arr),
            "vil": f2d(f32("vil_kg_m2")),
            "cth": f2d(f32("cth_m")),
            "depth": f2d(f32("depth_m")),
            "zdr_max": f2d(f32("zdr_max")),
            "kdp_max": f2d(f32("kdp_max")),
            "kdp_min": f2d(f32("kdp_min")),
            "nexrad_ref_max": (("obj",), _opt_f32([c.nexrad_ref_max_dbz for c in cells])),
            "nexrad_vil_max": (("obj",), _opt_f32([c.nexrad_vil_max_kg_m2 for c in cells])),
            "nexrad_cth_max": (("obj",), _opt_f32([c.nexrad_cth_m for c in cells])),
            "core_area_40dbz": (
                ("obj",),
                _opt_f32([core_area_by_id.get(c.fused_track_id) for c in cells]),
            ),
            # --- Lightning (GLM) ---
            "flash_extent_density": f2d(f32("glm_fed")),
            "total_optical_energy": f2d(f32("glm_energy")),
            "minimum_flash_area": f2d(f32("glm_min_flash_area")),
            "glm_fed_max": (("obj",), _opt_f32([c.glm_fed_max for c in cells])),
        },
        coords={"time": time_value},
        attrs={
            "product": "multisensor",
            "frame_time": frame_time.strftime(_TIME_FMT),
            "goes_frame_time": goes_frame_time.strftime(_TIME_FMT),
            "source_scan_filename": source_scan_filename or "",
            "unavailable_rules": ",".join(
                sorted(getattr(frame, "unavailable_rules", ()))
            ),
            "available_sensors": ",".join(
                sorted(getattr(frame, "available_sensors", ()) or ())
            ),
            "anchor_identity_source": "mcit_native" if hasattr(frame, "mcit_lineage") else "mcit_local",
        },
    )
    lineage = getattr(frame, "mcit_lineage", {})
    for name, values in lineage.items():
        ds[name] = (("mcit_event",), values)
    if "mcit_event_type" in ds:
        ds["mcit_event_type"].attrs.update({
            "flag_values": np.array([1, 2, 3, 4, 5], dtype=np.int8),
            "flag_meanings": "birth continue split merge death",
        })
    for var_name, (long_name, units) in _VARIABLE_METADATA.items():
        if var_name in ds:
            ds[var_name].attrs.update({"long_name": long_name, "units": units})
    ds["centroid"].attrs["comment"] = "component 0 = latitude, component 1 = longitude"

    # Publish atomically so the realtime cell-selection poller never observes
    # a partially written HDF5/NetCDF file.
    temporary_path = path.with_name(f".{path.stem}.tmp.nc")
    try:
        ds.to_netcdf(temporary_path)
        temporary_path.replace(path)
    finally:
        ds.close()
        temporary_path.unlink(missing_ok=True)


# (netCDF variable name, FrameData attribute name) for fields that aren't
# always present in older products -- attach only when the variable exists,
# so absence still means "sensor unavailable" (None via getattr) downstream.
_OPTIONAL_2D_FIELDS = (
    ("dirtyirdiff", "dirtyirdiff"),
    ("goes_cth", "goes_cth"),
    ("flash_extent_density", "glm_fed"),
    ("total_optical_energy", "glm_energy"),
    ("minimum_flash_area", "glm_min_flash_area"),
)


def _attach_optional_2d_fields(frame: FrameData, ds: xr.Dataset) -> None:
    for var_name, attr_name in _OPTIONAL_2D_FIELDS:
        if var_name in ds:
            setattr(
                frame,
                attr_name,
                np.asarray(ds[var_name].isel(time=0).values, dtype=np.float32),
            )


def load_multisensor_frame(
    path: Path,
) -> tuple[FrameData, np.ndarray, list[FusedCellStats], datetime, str | None] | None:
    """Load one multisensor product for cell selection.

    Returns ``(frame, anchor_mask, cells, goes_frame_time, scan_filename)`` or
    ``None`` if the product is missing.
    """
    path = Path(path)
    if not path.exists():
        return None

    with xr.open_dataset(path) as ds:
        def field2d(name: str, dtype: Any = np.float32) -> np.ndarray:
            return np.asarray(ds[name].isel(time=0).values, dtype=dtype)

        # --- Geometry / identity ---
        anchor_mask = field2d("anchor_mask", np.int32)
        frame = FrameData(
            bt=field2d("bt"),
            tropdiff=field2d("tropdiff"),
            ot_probability=field2d("ot_probability"),
            ot_mask=field2d("ot_mask", np.int32),
            aacp_probability=field2d("aacp_probability"),
            aacp_mask=field2d("aacp_mask", np.int32),
            lat=field2d("lat"),
            lon=field2d("lon"),
        )
        # --- Radar (CAPPI / NEXRAD) ---
        frame.ref_max = field2d("ref_max")  # type: ignore[attr-defined]
        frame.vil_kg_m2 = field2d("vil")  # type: ignore[attr-defined]
        frame.cth_m = field2d("cth")  # type: ignore[attr-defined]
        frame.depth_m = field2d("depth")  # type: ignore[attr-defined]
        frame.zdr_max = field2d("zdr_max")  # type: ignore[attr-defined]
        frame.kdp_max = field2d("kdp_max")  # type: ignore[attr-defined]
        frame.kdp_min = field2d("kdp_min")  # type: ignore[attr-defined]
        # --- GOES / lightning optional fields ---
        _attach_optional_2d_fields(frame, ds)
        unavailable_rules = frozenset(
            value
            for value in str(ds.attrs.get("unavailable_rules", "")).split(",")
            if value
        )
        has_availability_metadata = "available_sensors" in ds.attrs
        available_sensors = frozenset(
            value
            for value in str(ds.attrs.get("available_sensors", "")).split(",")
            if value
        )
        frame.unavailable_rules = unavailable_rules  # type: ignore[attr-defined]
        if has_availability_metadata:
            frame.available_sensors = available_sensors  # type: ignore[attr-defined]

        def arr(name: str, dtype: Any = np.float32) -> np.ndarray:
            return np.asarray(ds[name].values, dtype=dtype)

        def none_f(v: float) -> float | None:
            v = float(v)
            return None if np.isnan(v) else v

        ids = arr("track_id", np.int32)
        local_ids = arr("cell_local_id", np.int32) if "cell_local_id" in ds else None
        centroid = arr("centroid")
        cells: list[FusedCellStats] = []
        for i in range(int(ds.sizes.get("obj", 0))):
            ot_prob = none_f(arr("ot_max_probability")[i])
            ot_area = none_f(arr("ot_area")[i]) or 0.0
            aacp_prob = none_f(arr("aacp_max_probability")[i])
            aacp_area = none_f(arr("aacp_area")[i]) or 0.0
            tid = int(ids[i])
            local_value = int(local_ids[i]) if local_ids is not None else -1
            local_id = local_value if local_value > 0 else None
            cells.append(
                FusedCellStats(
                    fused_track_id=tid,
                    goes_track_id=tid,
                    centroid_lat=float(centroid[i, 0]),
                    centroid_lon=float(centroid[i, 1]),
                    fused_area_km2=float(arr("area")[i]),
                    nexrad_track_id=tid,
                    mcit_local_id=local_id,
                    nexrad_ref_max_dbz=none_f(arr("nexrad_ref_max")[i]),
                    nexrad_vil_max_kg_m2=none_f(arr("nexrad_vil_max")[i]),
                    nexrad_cth_m=none_f(arr("nexrad_cth_max")[i]),
                    goes_bt_min_k=none_f(arr("goes_bt_min")[i]),
                    goes_cth_m=none_f(arr("goes_cth_max")[i]),
                    glm_fed_max=none_f(arr("glm_fed_max")[i]) if "glm_fed_max" in ds else None,
                    ot_objects=[] if ot_prob is None else [OTObject(tid, ot_area, ot_prob)],
                    aacp_objects=[] if aacp_prob is None else [AACPObject(tid, aacp_area, aacp_prob)],
                )
            )
            if has_availability_metadata:
                cells[-1].available_sensors = available_sensors  # type: ignore[attr-defined]

        goes_frame_time = datetime.strptime(str(ds.attrs["goes_frame_time"]), _TIME_FMT)
        scan_filename = str(ds.attrs.get("source_scan_filename", "")) or None
    return frame, anchor_mask, cells, goes_frame_time, scan_filename
