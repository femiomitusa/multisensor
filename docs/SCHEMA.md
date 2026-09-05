# Multisensor frame schema

One NetCDF file per radar scan: `frames/{date}/multisensor_{date}_{time}.nc`.
2-D fields use `(time, y, x)`; per-cell fields use `(obj,)`.

Native-persistent frames reconstruct `anchor_mask` and `track_id` from NEXRAD
`nexrad_cell_map`, `cell_local_id`, and `cell_track_id`. `cell_local_id`
retains the reusable native MCIT label.

## Identity and geometry

- `anchor_mask`, `lat`, `lon`
- `track_id`, `cell_local_id`, `centroid`, `area`
- NEXRAD-copied shape metrics: `perimeter`, `equivalent_diameter`,
  `major_axis_length`, `minor_axis_length`, `eccentricity`, `orientation`,
  `solidity`, `extent`, `elongation`, `circularity`

Native event arrays are copied unchanged: `mcit_event_time`,
`mcit_event_type`, `mcit_from_local_id`, `mcit_from_persistent_id`,
`mcit_to_local_id`, and `mcit_to_persistent_id`. Codes: `1=birth`,
`2=continue`, `3=split`, `4=merge`, `5=death`.

## Sensor fields

- GOES: `bt`, `tropdiff`, `dirtyirdiff`, `goes_cth`, `goes_bt_min`,
  `goes_cth_max`
- OT/AACP: `ot_probability`, `ot_mask`, `aacp_probability`, `aacp_mask`,
  `ot_max_probability`, `ot_area`, `ot_min_bt`, `aacp_max_probability`,
  `aacp_area`, `aacp_min_bt`
- Radar: `ref_max`, `vil`, `cth`, `depth`, `zdr_max`, `kdp_max`, `kdp_min`,
  `nexrad_ctr`, `nexrad_ctf`, `nexrad_ref_max_hgt_m`, `nexrad_zdr_max_hgt_m`,
  `nexrad_kdp_max_hgt_m`, `nexrad_kdp_min_hgt_m`,
  `nexrad_kdp_negative_above_5km_count`, `nexrad_ref_max`, `nexrad_vil_max`,
  `nexrad_cth_max`, `core_area_40dbz`
- GLM: `flash_extent_density`, `total_optical_energy`, `minimum_flash_area`,
  `glm_fed_max`

`core_area_40dbz` includes only 8-connected reflectivity components with at
least five pixels at or above 40 dBZ.

## Satellite precursor

The GOES-only stage before a storm was radar-detectable. Matched by spatial
overlap between the NEXRAD footprint at first radar detection and GOES's
persistent `cell_mask_track` (never `broad_mask`, which is frame-local; never
GOES/NEXRAD ID equality, which is coincidental).

- `precursor_track_id` -- matched persistent GOES track ID, `-1` = no match
- `precursor_genesis_time`, `precursor_lead_minutes` -- when the matched GOES
  track first appeared, and how many minutes that preceded radar genesis
- `precursor_lightning_time`, `precursor_fed_max` -- first GLM flash time and
  peak flash extent density under the matched GOES footprint
- `precursor_ot_area_max`, `precursor_aacp_area_max` -- peak overshooting-top
  / AACP area parented to the matched GOES track
- `precursor_ot_min_bt` -- coldest brightness temperature among OT objects
  parented to the matched GOES track
- `precursor_tropdiff_min`, `precursor_dirtyirdiff_max` -- coldest BT-minus-
  tropopause difference and peak AACP dirty-window BT difference
- `precursor_bt_track_id`, `precursor_bt_time`, `precursor_bt_min` (dim
  `precursor_bt`, flattened one row per (cell, precursor-window frame), same
  pattern as the merge/split dims) -- the matched GOES track's minimum
  brightness temperature at each frame in the window; difference consecutive
  rows yourself for cooling rate, same as `goes_smooth_min_bt` today

All of the above are unset (`-1`/`NaT`/`NaN`/no rows) when no GOES precursor
was found or the relevant sensor had nothing in that window.

GOES doesn't persist merge/split lineage the way NEXRAD does, so a track that
formed from an earlier GOES-side merge only reflects its own post-merge first
appearance -- a conservative (possibly late) genesis time, not a wrong one.

Frame attributes record product time, linked GOES time, source scan filename,
sensor availability, and anchor identity source.
