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
  `ot_max_probability`, `ot_area`, `aacp_max_probability`, `aacp_area`
- Radar: `ref_max`, `vil`, `cth`, `depth`, `zdr_max`, `kdp_max`, `kdp_min`,
  `nexrad_ref_max`, `nexrad_vil_max`, `nexrad_cth_max`, `core_area_40dbz`
- GLM: `flash_extent_density`, `total_optical_energy`, `minimum_flash_area`,
  `glm_fed_max`

`core_area_40dbz` includes only 8-connected reflectivity components with at
least five pixels at or above 40 dBZ.

Frame attributes record product time, linked GOES time, source scan filename,
sensor availability, and anchor identity source.
