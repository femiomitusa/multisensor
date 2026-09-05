"""Backfill nexrad_ctr/ctf/*_hgt_m/kdp_negative_above_5km_count into already-written
multisensor frames, without rerunning the full build. Resumable: skips files that
already have the fields.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import xarray as xr

NEXRAD_ROOT = Path("/home/femi/PyMOSAIC/hermes/object_tracking/output/nexrad/fields")
MULTISENSOR_ROOT = Path("/home/femi/PyMOSAIC/hermes/multisensor/frames")

_FIELDS = (
    "nexrad_ctr", "nexrad_ctf", "nexrad_ref_max_hgt_m", "nexrad_zdr_max_hgt_m",
    "nexrad_kdp_max_hgt_m", "nexrad_kdp_min_hgt_m", "nexrad_kdp_negative_above_5km_count",
)

_ATTRS = {
    "nexrad_ctr": ("Fraction of radar beams filled with data at cloud top (CTR)", "1"),
    "nexrad_ctf": ("Cloud-top flag: height estimated from highest data-filled elevation (CTF)", "1"),
    "nexrad_ref_max_hgt_m": ("Height of column-maximum reflectivity", "m"),
    "nexrad_zdr_max_hgt_m": ("Height of column-maximum differential reflectivity", "m"),
    "nexrad_kdp_max_hgt_m": ("Height of column-maximum specific differential phase", "m"),
    "nexrad_kdp_min_hgt_m": ("Height of column-minimum specific differential phase", "m"),
    "nexrad_kdp_negative_above_5km_count": ("Count of negative KDP samples above 5 km", "count"),
}


def patch_one(ms_path: Path) -> str:
    date_str = ms_path.parent.name
    stamp = ms_path.stem.removeprefix("multisensor_")
    nexrad_path = NEXRAD_ROOT / date_str / f"nexrad_{stamp}.nc"

    with xr.open_dataset(ms_path, decode_times=False, mask_and_scale=False) as ds:
        if "nexrad_ctr" in ds.data_vars:
            return "skipped_exists"
        ds = ds.load()
        shape = ds["anchor_mask"].isel(time=0).shape

    if not nexrad_path.exists():
        return "skipped_no_nexrad"

    with xr.open_dataset(nexrad_path, engine="h5netcdf") as nds:
        for name in _FIELDS:
            if name not in nds:
                arr = np.full(shape, np.nan, dtype=np.float32)
            else:
                arr = np.asarray(nds[name].values, dtype=np.float32).squeeze()
                if arr.shape != shape:
                    return "skipped_shape_mismatch"
            ds[name] = (("time", "y", "x"), arr[np.newaxis, :, :])
            long_name, units = _ATTRS[name]
            ds[name].attrs.update({"long_name": long_name, "units": units})

    tmp_path = ms_path.with_name(f".{ms_path.stem}.tmp.nc")
    try:
        ds.to_netcdf(tmp_path)
        tmp_path.replace(ms_path)
    finally:
        ds.close()
        tmp_path.unlink(missing_ok=True)
    return "patched"


def main() -> None:
    files = sorted(MULTISENSOR_ROOT.glob("*/*.nc"))
    print(f"=== patching {len(files)} multisensor files ===", flush=True)
    counts: Counter[str] = Counter()
    for i, p in enumerate(files, 1):
        try:
            status = patch_one(p)
        except Exception as exc:
            status = f"error: {exc!r}"
        counts[status] += 1
        if i % 50 == 0 or i == len(files):
            print(f"{i}/{len(files)} {p} -> {status}  totals={counts}", flush=True)
    print(f"=== done: {counts} ===", flush=True)


if __name__ == "__main__":
    main()
