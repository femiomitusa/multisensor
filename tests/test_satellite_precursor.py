"""Tests for multisensor/io/satellite_precursor.py."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import xarray as xr

from multisensor.core.models import FusedCellStats
from multisensor.io.satellite_precursor import (
    Precursor,
    attach_precursors,
    compute_precursor,
    track_first_seen,
)

_DATE = "20250618"


def _write_goes_field(root, t: datetime, track_mask: np.ndarray) -> None:
    d = root / "goes" / "fields" / _DATE
    d.mkdir(parents=True, exist_ok=True)
    ds = xr.Dataset(
        {"cell_mask_track": (("time", "y", "x"), track_mask[np.newaxis, :, :].astype(np.int32))},
        coords={"time": [np.datetime64(t.replace(tzinfo=None))]},
    )
    ds.to_netcdf(d / f"goes_{t.strftime('%Y%m%d_%H%M%S')}.nc")


def _write_goes_cells(root, t: datetime, track_ids: list[int], min_bt: list[float] | None = None) -> None:
    d = root / "goes" / "cells" / _DATE
    d.mkdir(parents=True, exist_ok=True)
    data_vars = {}
    if min_bt is not None:
        data_vars["cell_min_bt"] = ("cell", np.asarray(min_bt, dtype=np.float32))
    ds = xr.Dataset(data_vars, coords={"cell": ("cell", np.asarray(track_ids, dtype=np.int32))})
    ds.to_netcdf(d / f"goes_cells_{t.strftime('%Y%m%d_%H%M%S')}.nc")


def _write_glm(root, t: datetime, fed: np.ndarray) -> None:
    d = root / "glm" / "fields" / "fixed_5min" / _DATE
    d.mkdir(parents=True, exist_ok=True)
    ds = xr.Dataset(
        {"flash_extent_density": (("time", "y", "x"), fed[np.newaxis, :, :].astype(np.float32))},
        coords={"time": [np.datetime64(t.replace(tzinfo=None))]},
    )
    ds.to_netcdf(d / f"glm_l3_{t.strftime('%Y%m%d_%H%M%S')}.nc")


def _write_2d_field(root, product: str, var: str, t: datetime, arr: np.ndarray) -> None:
    d = root / product / "fields" / _DATE
    d.mkdir(parents=True, exist_ok=True)
    ds = xr.Dataset(
        {var: (("time", "y", "x"), arr[np.newaxis, :, :].astype(np.float32))},
        coords={"time": [np.datetime64(t.replace(tzinfo=None))]},
    )
    ds.to_netcdf(d / f"{product}_{t.strftime('%Y%m%d_%H%M%S')}.nc")


def _write_objects(root, product: str, dim: str, t: datetime, parent_ids: list[int], areas: list[float], min_bts: list[float] | None = None) -> None:
    d = root / product / "objects" / _DATE
    d.mkdir(parents=True, exist_ok=True)
    data = {
        f"{product}_parent_cell_track_id": (dim, np.asarray(parent_ids, dtype=np.int32)),
        f"{product}_area_km2": (dim, np.asarray(areas, dtype=np.float32)),
    }
    if min_bts is not None:
        data[f"{product}_min_bt"] = (dim, np.asarray(min_bts, dtype=np.float32))
    ds = xr.Dataset(data)
    prefix = "ot_objects" if product == "ot" else "aacp_objects"
    ds.to_netcdf(d / f"{prefix}_{t.strftime('%Y%m%d_%H%M%S')}.nc")


def _t(hh, mm, ss=0):
    return datetime(2025, 6, 18, hh, mm, ss, tzinfo=timezone.utc)


def test_track_first_seen_takes_earliest_time_per_track(tmp_path):
    _write_goes_cells(tmp_path, _t(10, 0), [5, 7])
    _write_goes_cells(tmp_path, _t(10, 5), [5, 7, 9])
    result = track_first_seen(tmp_path, _DATE)
    assert result[5] == _t(10, 0)
    assert result[7] == _t(10, 0)
    assert result[9] == _t(10, 5)


def test_compute_precursor_matches_direct_overlap(tmp_path):
    track_mask = np.zeros((10, 10), dtype=np.int32)
    track_mask[2:5, 2:5] = 42
    # Matching frame must be near radar_time; genesis (first-seen) is separate and earlier.
    _write_goes_field(tmp_path, _t(10, 20), track_mask)
    _write_goes_cells(tmp_path, _t(10, 0), [42])

    footprint = np.zeros((10, 10), dtype=bool)
    footprint[3:5, 3:5] = True  # overlaps track 42's footprint

    result = compute_precursor(
        footprint=footprint,
        radar_time=_t(10, 20),
        ot_output_root=tmp_path,
        date_str=_DATE,
        first_seen=track_first_seen(tmp_path, _DATE),
    )
    assert result is not None
    assert result.track_id == 42
    assert result.genesis_time == _t(10, 0)
    assert result.lead_minutes == 20.0


def test_compute_precursor_falls_back_to_dilation_on_near_miss(tmp_path):
    track_mask = np.zeros((10, 10), dtype=np.int32)
    track_mask[2:5, 2:5] = 42
    _write_goes_field(tmp_path, _t(10, 20), track_mask)
    _write_goes_cells(tmp_path, _t(10, 0), [42])

    # One pixel away from the GOES footprint -- no direct overlap.
    footprint = np.zeros((10, 10), dtype=bool)
    footprint[5, 5] = True

    result = compute_precursor(
        footprint=footprint,
        radar_time=_t(10, 20),
        ot_output_root=tmp_path,
        date_str=_DATE,
        first_seen=track_first_seen(tmp_path, _DATE),
    )
    assert result is not None
    assert result.track_id == 42


def test_compute_precursor_none_when_no_goes_track_nearby(tmp_path):
    track_mask = np.zeros((10, 10), dtype=np.int32)
    track_mask[0, 0] = 42
    _write_goes_field(tmp_path, _t(10, 20), track_mask)
    _write_goes_cells(tmp_path, _t(10, 0), [42])

    footprint = np.zeros((10, 10), dtype=bool)
    footprint[9, 9] = True  # far from track 42, even after fallback dilation

    result = compute_precursor(
        footprint=footprint,
        radar_time=_t(10, 20),
        ot_output_root=tmp_path,
        date_str=_DATE,
        first_seen=track_first_seen(tmp_path, _DATE),
    )
    assert result is None


def test_compute_precursor_none_when_lead_time_not_positive(tmp_path):
    track_mask = np.zeros((10, 10), dtype=np.int32)
    track_mask[2:5, 2:5] = 42
    # Matching frame and first-seen record both at radar_time -- no real lead.
    _write_goes_field(tmp_path, _t(10, 0), track_mask)
    _write_goes_cells(tmp_path, _t(10, 0), [42])

    footprint = np.zeros((10, 10), dtype=bool)
    footprint[3:5, 3:5] = True

    result = compute_precursor(
        footprint=footprint,
        radar_time=_t(10, 0),
        ot_output_root=tmp_path,
        date_str=_DATE,
        first_seen=track_first_seen(tmp_path, _DATE),
    )
    assert result is None


def test_compute_precursor_finds_lightning_in_window(tmp_path):
    track_mask = np.zeros((10, 10), dtype=np.int32)
    track_mask[2:5, 2:5] = 42
    _write_goes_field(tmp_path, _t(10, 0), track_mask)
    _write_goes_field(tmp_path, _t(10, 5), track_mask)
    _write_goes_field(tmp_path, _t(10, 20), track_mask)  # near radar_time, for the match step
    _write_goes_cells(tmp_path, _t(10, 0), [42])

    fed_none = np.zeros((10, 10), dtype=np.float32)
    fed_hit = np.zeros((10, 10), dtype=np.float32)
    fed_hit[3, 3] = 7.5
    _write_glm(tmp_path, _t(10, 0), fed_none)
    _write_glm(tmp_path, _t(10, 5), fed_hit)

    footprint = np.zeros((10, 10), dtype=bool)
    footprint[3:5, 3:5] = True

    result = compute_precursor(
        footprint=footprint,
        radar_time=_t(10, 20),
        ot_output_root=tmp_path,
        date_str=_DATE,
        first_seen=track_first_seen(tmp_path, _DATE),
    )
    assert result is not None
    assert result.lightning_time == _t(10, 5)
    assert result.fed_max == 7.5


def test_compute_precursor_collects_ot_aacp_bt_diff_and_bt_series(tmp_path):
    track_mask = np.zeros((10, 10), dtype=np.int32)
    track_mask[2:5, 2:5] = 42
    _write_goes_field(tmp_path, _t(10, 0), track_mask)
    _write_goes_field(tmp_path, _t(10, 5), track_mask)
    _write_goes_cells(tmp_path, _t(10, 0), [42], min_bt=[230.0])
    _write_goes_cells(tmp_path, _t(10, 5), [42], min_bt=[222.0])

    tropdiff = np.full((10, 10), np.nan, dtype=np.float32)
    tropdiff[3, 3] = -8.0
    _write_2d_field(tmp_path, "ot", "tropdiff", _t(10, 5), tropdiff)

    dirtyirdiff = np.full((10, 10), np.nan, dtype=np.float32)
    dirtyirdiff[3, 3] = 5.0
    _write_2d_field(tmp_path, "aacp", "dirtyirdiff", _t(10, 5), dirtyirdiff)

    _write_objects(tmp_path, "ot", "ot", _t(10, 5), parent_ids=[42, 99], areas=[12.0, 999.0], min_bts=[210.0, 190.0])
    _write_objects(tmp_path, "aacp", "aacp", _t(10, 5), parent_ids=[42], areas=[6.5])

    footprint = np.zeros((10, 10), dtype=bool)
    footprint[3:5, 3:5] = True

    result = compute_precursor(
        footprint=footprint,
        radar_time=_t(10, 5),
        ot_output_root=tmp_path,
        date_str=_DATE,
        first_seen=track_first_seen(tmp_path, _DATE),
    )
    assert result is not None
    assert result.tropdiff_min == -8.0
    assert result.dirtyirdiff_max == 5.0
    assert result.ot_area_max == 12.0  # not 999.0 -- that one belongs to a different track
    assert result.ot_min_bt == 210.0  # not 190.0 -- that one belongs to a different track
    assert result.aacp_area_max == 6.5
    assert result.bt_series == ((_t(10, 0), 230.0), (_t(10, 5), 222.0))


def _cell(track_id: int) -> FusedCellStats:
    return FusedCellStats(
        fused_track_id=track_id,
        goes_track_id=None,
        centroid_lat=0.0,
        centroid_lon=0.0,
        fused_area_km2=1.0,
        nexrad_ref_max_dbz=None,
        nexrad_vil_max_kg_m2=None,
    )


def test_attach_precursors_computes_once_and_caches(tmp_path):
    track_mask = np.zeros((10, 10), dtype=np.int32)
    track_mask[2:5, 2:5] = 42
    _write_goes_field(tmp_path, _t(10, 20), track_mask)
    _write_goes_cells(tmp_path, _t(10, 0), [42])

    anchor_mask = np.zeros((10, 10), dtype=np.int32)
    anchor_mask[3:5, 3:5] = 100
    first_seen = track_first_seen(tmp_path, _DATE)
    cache: dict[int, Precursor | None] = {}

    result = attach_precursors(
        [_cell(100)], anchor_mask, _t(10, 20),
        ot_output_root=tmp_path, date_str=_DATE, first_seen=first_seen, cache=cache,
    )
    assert result[100] is not None
    assert result[100].track_id == 42
    assert 100 in cache

    # Second frame, same track: cached result reused (no recompute needed).
    result2 = attach_precursors(
        [_cell(100)], anchor_mask, _t(10, 25),
        ot_output_root=tmp_path, date_str=_DATE, first_seen=first_seen, cache=cache,
    )
    assert result2[100] is result[100]
