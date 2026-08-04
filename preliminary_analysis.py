"""Preliminary exploratory plots over multisensor/track_history.py's daily outputs.

Reads whatever ``track_history_*.nc`` daily files are on disk and produces a
handful of summary plots plus printed headline stats. Meant for a first look
at the data while the full-period batch build is still running -- not part
of the core pipeline, safe to rerun at any time as more days finish.

Figure/font conventions match hou_data_20220807_1800_2000UTC/plot_drafts.py:
font.size=14, constrained_layout, a bold fig.suptitle() headline with a plain
ax.set_title() underneath, and alpha-blended (not edge-outlined) histogram bars.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from cell_selection.core.rules import _haversine_km

plt.rcParams.update({"font.size": 14})

_ISOLATION_THRESHOLD_KM = 1.0
_LONG_LIVED_THRESHOLD_MIN = 30.0
_NEIGHBOR_DISTANCE_MAX_KM = 100.0
_AREA_MAX_KM2 = 500.0
_SPEED_PERCENTILE_CLIP = 99.0
_AREA_INTENSITY_PERCENTILE_CLIP = 99.0
_FED_PERCENTILE_CLIP = 99.0
_BLUE = "#3B7DD8"
_RED = "#D64545"
_AMBER = "#E8A33D"
_GREEN = "#2E9E6B"
_CELL_AREA_COLOR = "royalblue"
_CORE_AREA_COLOR = "firebrick"
_ELECTRIFIED_COLOR = "#5B4E9E"
_NON_ELECTRIFIED_COLOR = "#E8A33D"
_MERGE_COLOR = "#D64545"
_SPLIT_COLOR = "#E8A33D"


def _csv_value(value: object) -> object:
    array = np.asarray(value)
    if array.dtype.kind == "M":
        return np.datetime_as_string(array, unit="s")
    return array.item() if array.ndim == 0 else str(array.tolist())


def export_analysis_csv(frame_root: Path, output_dir: Path, start_date: str, end_date: str) -> None:
    """Export frame metadata, per-cell variables, and native lineage events."""
    files = [path for day in sorted(Path(frame_root).glob("20??????"))
             if start_date <= day.name <= end_date for path in sorted(day.glob("multisensor_*.nc"))]
    cells: list[dict[str, object]] = []
    events: list[dict[str, object]] = []
    frames: list[dict[str, object]] = []
    for index, path in enumerate(files, 1):
        with xr.open_dataset(path) as ds:
            common: dict[str, object] = {
                "source_file": path.name, "date": path.parent.name,
                "frame_time": str(ds.attrs.get("frame_time", "")),
            }
            frames.append(common | {key: _csv_value(value) for key, value in ds.attrs.items()})
            object_vars = {name: var for name, var in ds.data_vars.items() if "obj" in var.dims}
            for row_index in range(ds.sizes.get("obj", 0)):
                row = common | {"object_index": row_index}
                for name, var in object_vars.items():
                    row[name] = _csv_value(np.take(var.values, row_index, axis=var.dims.index("obj")))
                cells.append(row)
            event_vars = {name: var for name, var in ds.data_vars.items() if "mcit_event" in var.dims}
            for row_index in range(ds.sizes.get("mcit_event", 0)):
                row = common | {"event_index": row_index}
                for name, var in event_vars.items():
                    row[name] = _csv_value(np.take(var.values, row_index, axis=var.dims.index("mcit_event")))
                events.append(row)
        print(f"[preliminary_analysis] exported {index}/{len(files)} {path.name}", flush=True)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cells).to_csv(output_dir / f"cell_observations_{start_date}_{end_date}.csv", index=False)
    pd.DataFrame(events).to_csv(output_dir / f"lineage_events_{start_date}_{end_date}.csv", index=False)
    pd.DataFrame(frames).to_csv(output_dir / f"frame_metadata_{start_date}_{end_date}.csv", index=False)


def plot_area_lifetime_sensitivity(csv_path: Path, output_dir: Path,
                                   thresholds: tuple[float, ...] = (4, 5, 10)) -> dict[float, int]:
    """Plot saved area/core maxima and qualifying-observation lifetimes by area threshold."""
    columns = ["frame_time", "track_id", "area", "core_area_40dbz"]
    data = pd.read_csv(csv_path)[columns]
    data["frame_time"] = pd.to_datetime(data["frame_time"], format="%Y/%m/%d %H:%M:%S")
    counts: dict[float, int] = {}
    for threshold in thresholds:
        qualifying = data[data["area"] >= threshold]
        qualifying_counts = qualifying.groupby("track_id").size()
        qualifying = qualifying[qualifying["track_id"].isin(qualifying_counts[qualifying_counts >= 2].index)]
        tracks = qualifying.groupby("track_id", sort=False)
        maxima = tracks[["area", "core_area_40dbz"]].max()
        lifetimes = (tracks["frame_time"].max() - tracks["frame_time"].min()).dt.total_seconds().to_numpy() / 60
        if ((maxima["core_area_40dbz"] > maxima["area"]) & maxima["core_area_40dbz"].notna()).any():
            raise ValueError(f"core area exceeds cell area for the {threshold:g} km2 threshold")
        if np.any(lifetimes <= 0):
            raise ValueError(f"non-positive multi-frame lifetime for the {threshold:g} km2 threshold")
        destination = Path(output_dir) / f"min_area_{threshold:g}km2"
        destination.mkdir(parents=True, exist_ok=True)
        plot_areas(maxima["area"].to_numpy(), maxima["core_area_40dbz"].to_numpy(),
                   destination / "area_histograms.png", threshold)
        plot_lifetimes(lifetimes, destination / "lifetime_histogram.png", threshold)
        counts[threshold] = len(maxima)
    return counts


def _nearest_neighbor_distances(lat: np.ndarray, lon: np.ndarray) -> list[float]:
    """Distance (km) from each storm to its nearest other storm at the same instant.

    A storm with no other storm present at that instant contributes nothing --
    there's no neighbor to measure.
    """
    n = len(lat)
    if n < 2:
        return []
    out = []
    for i in range(n):
        dists = [_haversine_km(lat[i], lon[i], lat[j], lon[j]) for j in range(n) if j != i]
        out.append(min(dists))
    return out


def _frame_dataset(paths: list[Path]) -> xr.Dataset:
    rows: list[tuple[np.datetime64, int, float, float, float, float, float, float]] = []
    events: set[tuple[np.datetime64, int, int, int]] = set()
    for path in paths:
        with xr.open_dataset(path) as ds:
            time = np.datetime64(str(ds.attrs["frame_time"]).replace("/", "-").replace(" ", "T"))
            fields = [np.asarray(ds[name].values) for name in
                      ("track_id", "centroid", "area", "nexrad_ref_max", "glm_fed_max", "core_area_40dbz")]
            for track_id, centroid, area, ref, fed, core in zip(*fields):
                rows.append((time, int(track_id), float(centroid[0]), float(centroid[1]),
                             float(area), float(ref), float(fed), float(core)))
            names = ("mcit_event_time", "mcit_event_type",
                     "mcit_from_persistent_id", "mcit_to_persistent_id")
            if all(name in ds for name in names):
                for event in zip(*(np.asarray(ds[name].values) for name in names)):
                    events.add((np.datetime64(event[0]), int(event[1]), int(event[2]), int(event[3])))

    by_track: dict[int, list[tuple[np.datetime64, int, float, float, float, float, float, float]]] = {}
    for row in rows:
        by_track.setdefault(row[1], []).append(row)
    topology: dict[int, list[np.datetime64]] = {}
    for time, kind, source, target in events:
        if kind == 2:
            continue
        for track_id in (source, target):
            if track_id > 0:
                topology.setdefault(track_id, []).append(time)

    speed = np.full(len(rows), np.nan); direction = np.full(len(rows), np.nan)
    area_growth = np.full(len(rows), np.nan); ref_growth = np.full(len(rows), np.nan)
    row_index = {id(row): index for index, row in enumerate(rows)}
    track_ids = sorted(by_track)
    summaries = []
    for track_id in track_ids:
        points = sorted(by_track[track_id])
        for previous, current in zip(points, points[1:]):
            minutes = float((current[0] - previous[0]) / np.timedelta64(1, "m"))
            if minutes <= 0 or any(previous[0] <= t <= current[0] for t in topology.get(track_id, ())):
                continue
            index = row_index[id(current)]
            distance = _haversine_km(previous[2], previous[3], current[2], current[3])
            speed[index] = distance / (minutes / 60)
            lat1, lat2 = np.deg2rad([previous[2], current[2]])
            dlon = np.deg2rad(current[3] - previous[3])
            direction[index] = (np.degrees(np.arctan2(np.sin(dlon) * np.cos(lat2),
                np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon))) + 360) % 360
            area_growth[index] = (current[4] - previous[4]) / minutes
            ref_growth[index] = (current[5] - previous[5]) / minutes
        refs = np.asarray([point[5] for point in points])
        peak = int(np.nanargmax(refs))
        lifetime = float((points[-1][0] - points[0][0]) / np.timedelta64(1, "m"))
        summaries.append((points[0][0], lifetime,
                          float(np.nanmax(refs)), float(np.mean(np.isfinite([p[6] for p in points]))),
                          float((points[peak][0] - points[0][0]) / np.timedelta64(1, "m"))))

    merge = sorted(event for event in events if event[1] == 4)
    split = sorted(event for event in events if event[1] == 3)
    return xr.Dataset({
        "frame_time": ("point", [row[0] for row in rows]),
        "point_track_id": ("point", [row[1] for row in rows]),
        "centroid_lat": ("point", [row[2] for row in rows]), "centroid_lon": ("point", [row[3] for row in rows]),
        "area_km2": ("point", [row[4] for row in rows]), "nexrad_ref_max_dbz": ("point", [row[5] for row in rows]),
        "glm_fed_max": ("point", [row[6] for row in rows]), "core_area_40dbz_km2": ("point", [row[7] for row in rows]),
        "speed_kmh": ("point", speed), "direction_deg": ("point", direction),
        "area_growth_rate_km2_min": ("point", area_growth), "nexrad_ref_max_growth_rate_dbz_min": ("point", ref_growth),
        "initiation_time": ("track", [item[0] for item in summaries]), "lifetime_minutes": ("track", [item[1] for item in summaries]),
        "nexrad_ref_max_max_dbz": ("track", [item[2] for item in summaries]),
        "fraction_frames_electrified": ("track", [item[3] for item in summaries]),
        "time_to_max_intensity_minutes": ("track", [item[4] for item in summaries]),
        "terminated_track_id": ("merge", [event[2] for event in merge]), "surviving_track_id": ("merge", [event[3] for event in merge]),
        "parent_track_id": ("split", [event[2] for event in split]), "child_track_id": ("split", [event[3] for event in split]),
        "merge_distance_km": ("merge", np.full(len(merge), np.nan)),
        "split_distance_km": ("split", np.full(len(split), np.nan)),
    }, coords={"track": np.asarray(track_ids, dtype=np.int32)})


def load_daily_files(frame_root: Path, start_date: str, end_date: str) -> list[xr.Dataset]:
    paths = [path for day in sorted(Path(frame_root).glob("20??????"))
             if start_date <= day.name <= end_date for path in sorted(day.glob("multisensor_*.nc"))]
    return [_frame_dataset(paths)] if paths else []


def compute_nearest_neighbor_distances(datasets: list[xr.Dataset]) -> np.ndarray:
    """Nearest-neighbor distance (km) for every storm-frame observation, across all days."""
    all_dists: list[float] = []
    for ds in datasets:
        frame_time = ds["frame_time"].values
        lat = ds["centroid_lat"].values
        lon = ds["centroid_lon"].values
        for t in np.unique(frame_time):
            mask = frame_time == t
            all_dists.extend(_nearest_neighbor_distances(lat[mask], lon[mask]))
    return np.asarray(all_dists)


def compute_lifetimes(datasets: list[xr.Dataset]) -> np.ndarray:
    return np.concatenate([ds["lifetime_minutes"].values for ds in datasets])


def load_track_max_areas(frame_root: Path, start_date: str, end_date: str) -> tuple[np.ndarray, np.ndarray]:
    """Read only the three per-object variables needed by the area plot."""
    maxima: dict[int, list[float]] = {}
    days = (day for day in sorted(Path(frame_root).glob("20??????")) if start_date <= day.name <= end_date)
    for day in days:
        for path in sorted(day.glob("multisensor_*.nc")):
            with xr.open_dataset(path) as ds:
                for track_id, area, core in zip(ds["track_id"].values, ds["area"].values,
                                                ds["core_area_40dbz"].values):
                    current = maxima.setdefault(int(track_id), [float("nan"), float("nan")])
                    if np.isfinite(area) and (not np.isfinite(current[0]) or area > current[0]):
                        current[0] = float(area)
                    if np.isfinite(core) and (not np.isfinite(current[1]) or core > current[1]):
                        current[1] = float(core)
    values = np.asarray(list(maxima.values()), dtype=float)
    return values[:, 0], values[:, 1]


def compute_areas(datasets: list[xr.Dataset]) -> tuple[np.ndarray, np.ndarray]:
    """Maximum observed cell and qualified-core area for each persistent track."""
    maxima: dict[int, list[float]] = {}
    for ds in datasets:
        for track_id, area, core in zip(ds["point_track_id"].values, ds["area_km2"].values,
                                        ds["core_area_40dbz_km2"].values):
            values = maxima.setdefault(int(track_id), [np.nan, np.nan])
            values[0] = np.nanmax([values[0], area])
            values[1] = np.nanmax([values[1], core])
    area, core = np.asarray(list(maxima.values()), dtype=float).T
    return area[np.isfinite(area)], core[np.isfinite(core)]


def compute_merge_split_counts(datasets: list[xr.Dataset]) -> dict[str, int]:
    """Raw merge/split event counts, plus the number of *distinct* tracks touched.

    A single surviving track can absorb more than one merge in a day (and a
    parent can spawn more than one split child), so counting raw events would
    overstate how many tracks were actually involved. The touched-track count
    is deduplicated with a per-day set and summed across days -- never a set
    union across days, since track_id resets daily (see track_history.py's
    module docstring) and the same small ID on two different days is not the
    same track.
    """
    n_tracks = n_merges = n_splits = n_touched = 0
    for ds in datasets:
        n_tracks += ds.sizes["track"]
        n_merges += ds.sizes["merge"]
        n_splits += ds.sizes["split"]
        touched: set[int] = set()
        touched.update(int(x) for x in ds["terminated_track_id"].values)
        touched.update(int(x) for x in ds["surviving_track_id"].values)
        touched.update(int(x) for x in ds["parent_track_id"].values)
        touched.update(int(x) for x in ds["child_track_id"].values)
        n_touched += len(touched)
    return {"n_tracks": n_tracks, "n_merges": n_merges, "n_splits": n_splits, "n_touched": n_touched}


def compute_speeds(datasets: list[xr.Dataset]) -> np.ndarray:
    """Frame-to-frame storm motion speed (km/h), across all days."""
    speed = np.concatenate([ds["speed_kmh"].values for ds in datasets])
    return speed[~np.isnan(speed)]


def compute_directions(datasets: list[xr.Dataset]) -> np.ndarray:
    """Frame-to-frame storm motion bearing (degrees, 0 = north, clockwise)."""
    direction = np.concatenate([ds["direction_deg"].values for ds in datasets])
    return direction[~np.isnan(direction)]


def compute_intensity_by_electrification(datasets: list[xr.Dataset]) -> tuple[np.ndarray, np.ndarray]:
    """Per-track peak reflectivity, split by whether the track ever electrified.

    Returns (electrified_max_dbz, non_electrified_max_dbz).
    """
    electrified, non_electrified = [], []
    for ds in datasets:
        max_dbz = ds["nexrad_ref_max_max_dbz"].values
        is_electrified = ds["fraction_frames_electrified"].values > 0
        electrified.append(max_dbz[is_electrified])
        non_electrified.append(max_dbz[~is_electrified])
    electrified_max = np.concatenate(electrified)
    non_electrified_max = np.concatenate(non_electrified)
    return electrified_max[~np.isnan(electrified_max)], non_electrified_max[~np.isnan(non_electrified_max)]


def compute_electrification_vs_lifetime(datasets: list[xr.Dataset]) -> tuple[np.ndarray, np.ndarray]:
    """Per-track (fraction of frames electrified, lifetime in minutes) pairs."""
    fraction = np.concatenate([ds["fraction_frames_electrified"].values for ds in datasets])
    lifetime = np.concatenate([ds["lifetime_minutes"].values for ds in datasets])
    mask = ~np.isnan(fraction) & ~np.isnan(lifetime)
    return fraction[mask], lifetime[mask]


def compute_growth_rates(datasets: list[xr.Dataset]) -> tuple[np.ndarray, np.ndarray]:
    """Frame-to-frame area and peak-reflectivity growth rates (per minute), across all days."""
    area_growth = np.concatenate([ds["area_growth_rate_km2_min"].values for ds in datasets])
    ref_growth = np.concatenate([ds["nexrad_ref_max_growth_rate_dbz_min"].values for ds in datasets])
    return area_growth[~np.isnan(area_growth)], ref_growth[~np.isnan(ref_growth)]


def compute_time_to_peak_fraction(datasets: list[xr.Dataset]) -> np.ndarray:
    """Per-track (time to peak intensity) / lifetime -- 0 = peaks at birth, 1 = peaks at death."""
    time_to_peak = np.concatenate([ds["time_to_max_intensity_minutes"].values for ds in datasets])
    lifetime = np.concatenate([ds["lifetime_minutes"].values for ds in datasets])
    mask = ~np.isnan(time_to_peak) & ~np.isnan(lifetime) & (lifetime > 0)
    return time_to_peak[mask] / lifetime[mask]


def compute_area_intensity_pairs(datasets: list[xr.Dataset]) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame (area, peak reflectivity) pairs, across all days."""
    area = np.concatenate([ds["area_km2"].values for ds in datasets])
    dbz = np.concatenate([ds["nexrad_ref_max_dbz"].values for ds in datasets])
    mask = ~np.isnan(area) & ~np.isnan(dbz)
    return area[mask], dbz[mask]


def compute_radar_lightning_pairs(datasets: list[xr.Dataset]) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame (GLM flash extent density, peak reflectivity) pairs, electrified frames only."""
    fed = np.concatenate([ds["glm_fed_max"].values for ds in datasets])
    dbz = np.concatenate([ds["nexrad_ref_max_dbz"].values for ds in datasets])
    mask = ~np.isnan(fed) & ~np.isnan(dbz)
    return fed[mask], dbz[mask]


def compute_initiation_hours(datasets: list[xr.Dataset]) -> np.ndarray:
    """Hour of day (UTC, 0-23) each track first appears."""
    hours = []
    for ds in datasets:
        initiation_time = ds["initiation_time"].values.astype("datetime64[h]")
        hours.append(initiation_time.astype(int) % 24)
    return np.concatenate(hours)


def compute_merge_split_distances(datasets: list[xr.Dataset]) -> tuple[np.ndarray, np.ndarray]:
    """Separation distance (km) at the moment of each merge/split event, across all days."""
    merge_dist = np.concatenate([ds["merge_distance_km"].values for ds in datasets])
    split_dist = np.concatenate([ds["split_distance_km"].values for ds in datasets])
    return merge_dist[~np.isnan(merge_dist)], split_dist[~np.isnan(split_dist)]


def _style(ax: plt.Axes) -> None:
    # Full bounding box on all four sides, matching plot_drafts.py's reference
    # figure -- no spines hidden.
    ax.set_axisbelow(True)
    ax.grid(alpha=0.3, linestyle="--")


def plot_daily_cell_observations(datasets: list[xr.Dataset], out_path: Path) -> None:
    """Daily cell-frame counts and their percentage distribution."""
    times = np.concatenate([ds["frame_time"].values.astype("datetime64[D]") for ds in datasets])
    dates, counts = np.unique(times, return_counts=True)
    labels = [f"June {int(np.datetime_as_string(date, unit='D')[-2:])}" for date in dates]
    fractions = 100 * counts / counts.sum()
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    bars = ax.bar(labels, counts, color=_BLUE)
    ax.bar_label(bars, labels=[f"{fraction:.1f}%" for fraction in fractions], padding=3)
    ax.set(ylabel="Cell observations", title=f"Total: {counts.sum():,}")
    _style(ax)
    fig.suptitle("Daily multisensor cell observations", weight="bold")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_nearest_neighbor_distances(distances: np.ndarray, out_path: Path) -> float:
    """Histogram of storm-to-nearest-storm distance, marking the isolation threshold.

    Returns the fraction of observations within that threshold (item 1).
    """
    frac_close = float(np.mean(distances < _ISOLATION_THRESHOLD_KM)) if len(distances) else float("nan")
    frac_beyond_xmax = float(np.mean(distances > _NEIGHBOR_DISTANCE_MAX_KM)) if len(distances) else float("nan")
    edges = np.linspace(0, _NEIGHBOR_DISTANCE_MAX_KM, 41)

    fig, ax = plt.subplots(figsize=(7.5, 5), constrained_layout=True)
    ax.hist(distances, bins=edges, color=_BLUE, alpha=0.7)
    ax.axvline(
        _ISOLATION_THRESHOLD_KM, color=_RED, linestyle="--", linewidth=1.5,
        label=f"{_ISOLATION_THRESHOLD_KM:g} km threshold",
    )
    ax.set(xlabel="Distance to nearest other storm (km)", ylabel="Number of cells")
    ax.set_title(f"{frac_close:.1%} of observations within {_ISOLATION_THRESHOLD_KM:g} km of another storm")
    ax.legend()
    _style(ax)
    fig.suptitle("Nearest-neighbor distance between storms", weight="bold")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[preliminary_analysis] neighbor_distance_histogram: {frac_beyond_xmax:.1%} of observations "
          f"fall beyond the {_NEIGHBOR_DISTANCE_MAX_KM:g} km x-axis clip", flush=True)
    return frac_close


def plot_lifetimes(lifetimes: np.ndarray, out_path: Path,
                   minimum_area_km2: float | None = None) -> float:
    """Histogram of track lifetimes, marking the long-lived threshold (item 3)."""
    frac_long = float(np.mean(lifetimes >= _LONG_LIVED_THRESHOLD_MIN)) if len(lifetimes) else float("nan")
    fig, ax = plt.subplots(figsize=(7.5, 5), constrained_layout=True)
    ax.hist(lifetimes, bins=40, color=_BLUE, alpha=0.7)
    ax.axvline(
        _LONG_LIVED_THRESHOLD_MIN, color=_RED, linestyle="--", linewidth=1.5,
        label=f"{_LONG_LIVED_THRESHOLD_MIN:g} min threshold",
    )
    ax.set(xlabel="Track lifetime (minutes)", ylabel="Number of cell tracks")
    ax.set_title(f"{frac_long:.1%} of tracks lived {_LONG_LIVED_THRESHOLD_MIN:g}+ minutes")
    ax.legend()
    _style(ax)
    title = (f"Track lifetime | minimum cell area >= {minimum_area_km2:g} km2"
             if minimum_area_km2 is not None else "Storm track lifetime distribution")
    fig.suptitle(title, weight="bold")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return frac_long


def plot_areas(area: np.ndarray, core_area: np.ndarray, out_path: Path,
               minimum_area_km2: float | None = None) -> float:
    """Per-track maximum cell and 40 dBZ core areas on one linear axis.

    Core area is a genuine subset of cell area for every storm (the part of
    its footprint reaching 40 dBZ can never exceed the footprint itself), so
    the two are overlaid with shared bins the same way a broader and a
    stricter threshold of the same quantity would be. Linear scale, per
    request -- the x-axis is clipped to a fixed 500 km2 so the bulk of the
    distribution stays readable; the printed summary reports what fraction
    that excludes.

    Returns the fraction of tracks without a finite, positive qualified core area.
    """
    has_core = np.isfinite(core_area) & (core_area > 0)
    frac_no_core = float(np.mean(~has_core)) if len(core_area) else float("nan")
    positive_core_area = core_area[has_core]
    frac_beyond_xmax = float(np.mean(area > _AREA_MAX_KM2)) if len(area) else float("nan")
    edges = np.linspace(0, _AREA_MAX_KM2, 41)

    fig, ax = plt.subplots(figsize=(7.5, 5), constrained_layout=True)
    ax.hist(area, bins=edges, color=_CELL_AREA_COLOR, alpha=0.65,
            label=f"Cell area (n={len(area):,})")
    ax.hist(positive_core_area, bins=edges, color=_CORE_AREA_COLOR, alpha=0.65,
            label=f"40 dBZ core area (n={len(positive_core_area):,})")
    ax.set(xlabel="Maximum area (km2)", ylabel="Number of cell tracks")
    ax.set_title(f"{frac_no_core:.1%} without a qualified core (excluded)")
    ax.legend()
    _style(ax)
    title = (f"Track maximum areas | minimum cell area >= {minimum_area_km2:g} km2"
             if minimum_area_km2 is not None else "Track maximum cell and core areas")
    fig.suptitle(title, weight="bold")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[preliminary_analysis] area_histogram: {frac_beyond_xmax:.1%} of track maximum areas "
          f"fall beyond the {_AREA_MAX_KM2:g} km2 x-axis clip", flush=True)
    return frac_no_core


def plot_merge_split_counts(counts: dict[str, int], out_path: Path) -> tuple[float, float]:
    """Bar chart of track/merge/split counts (item 2).

    Returns (fraction of tracks touched by a merge or split, raw event-to-track ratio)
    -- the former is the number to trust; the latter is included on the chart for
    context since one track can be touched by more than one event.
    """
    n_tracks, n_merges, n_splits, n_touched = (
        counts["n_tracks"], counts["n_merges"], counts["n_splits"], counts["n_touched"],
    )
    frac_touched = n_touched / n_tracks if n_tracks else float("nan")
    event_to_track_ratio = (n_merges + n_splits) / n_tracks if n_tracks else float("nan")
    fig, ax = plt.subplots(figsize=(5, 4.2), constrained_layout=True)
    ax.bar(
        ["Tracks", "Touched by\nmerge/split", "Merge\nevents", "Split\nevents"],
        [n_tracks, n_touched, n_merges, n_splits],
        color=[_BLUE, _GREEN, _RED, _AMBER],
    )
    ax.set_ylabel("Count")
    ax.set_title(f"{frac_touched:.1%} touched by merge/split")
    _style(ax)
    fig.suptitle("Merge/split events relative to tracks", weight="bold")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return frac_touched, event_to_track_ratio


def plot_speed_histogram(speed: np.ndarray, out_path: Path) -> float:
    """Histogram of frame-to-frame storm motion speed, clipped at a fixed percentile.

    Returns the median speed (km/h).
    """
    median_speed = float(np.median(speed)) if len(speed) else float("nan")
    xmax = float(np.percentile(speed, _SPEED_PERCENTILE_CLIP)) if len(speed) else 1.0
    frac_beyond_xmax = float(np.mean(speed > xmax)) if len(speed) else float("nan")
    edges = np.linspace(0, xmax, 41)

    fig, ax = plt.subplots(figsize=(7.5, 5), constrained_layout=True)
    ax.hist(speed, bins=edges, color=_BLUE, alpha=0.7)
    ax.set(xlabel="Storm motion speed (km/h)", ylabel="Number of cells")
    ax.set_title(f"Median speed {median_speed:.1f} km/h")
    _style(ax)
    fig.suptitle("Storm motion speed distribution", weight="bold")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[preliminary_analysis] speed_histogram: {frac_beyond_xmax:.1%} of observations "
          f"fall beyond the {xmax:.0f} km/h x-axis clip", flush=True)
    return median_speed


def plot_direction_windrose(direction: np.ndarray, out_path: Path) -> None:
    """Polar histogram of storm motion bearing (compass convention: 0 = north, clockwise)."""
    n_bins = 16
    edges_deg = np.linspace(0, 360, n_bins + 1)
    counts, _ = np.histogram(direction, bins=edges_deg)
    centers_rad = np.deg2rad((edges_deg[:-1] + edges_deg[1:]) / 2)
    width = np.deg2rad(360 / n_bins) * 0.9

    fig = plt.figure(figsize=(6, 6), constrained_layout=True)
    ax = fig.add_subplot(111, projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.bar(centers_rad, counts, width=width, color=_BLUE, alpha=0.7, edgecolor="white", linewidth=0.5)
    ax.grid(alpha=0.3, linestyle="--")
    fig.suptitle("Storm motion direction", weight="bold")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_intensity_by_electrification(
    electrified_dbz: np.ndarray, non_electrified_dbz: np.ndarray, out_path: Path
) -> float:
    """Per-track peak reflectivity, electrified vs. non-electrified tracks.

    Returns the fraction of tracks that ever electrified.
    """
    n_electrified, n_non_electrified = len(electrified_dbz), len(non_electrified_dbz)
    frac_electrified = n_electrified / (n_electrified + n_non_electrified) if (n_electrified + n_non_electrified) else float("nan")
    combined = np.concatenate([electrified_dbz, non_electrified_dbz])
    edges = np.linspace(np.min(combined), np.max(combined), 41) if len(combined) else np.linspace(0, 1, 2)

    fig, ax = plt.subplots(figsize=(7.5, 5), constrained_layout=True)
    ax.hist(non_electrified_dbz, bins=edges, color=_NON_ELECTRIFIED_COLOR, alpha=0.6, label="Never electrified")
    ax.hist(electrified_dbz, bins=edges, color=_ELECTRIFIED_COLOR, alpha=0.6, label="Ever electrified")
    ax.set(xlabel="Peak reflectivity per track (dBZ)", ylabel="Number of cell tracks")
    ax.set_title(f"{frac_electrified:.1%} of tracks ever electrified")
    ax.legend()
    _style(ax)
    fig.suptitle("Peak reflectivity by electrification", weight="bold")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return frac_electrified


def plot_electrification_vs_lifetime(fraction: np.ndarray, lifetime: np.ndarray, out_path: Path) -> float:
    """Scatter of per-track electrified-frame fraction against track lifetime.

    Returns the Pearson correlation coefficient between the two.
    """
    corr = float(np.corrcoef(lifetime, fraction)[0, 1]) if len(lifetime) > 1 else float("nan")
    fig, ax = plt.subplots(figsize=(7.5, 5), constrained_layout=True)
    ax.scatter(lifetime, fraction, color=_BLUE, alpha=0.3, s=20, edgecolor="none")
    ax.set(xlabel="Track lifetime (minutes)", ylabel="Fraction of frames electrified")
    ax.set_title(f"Pearson r = {corr:.2f}")
    _style(ax)
    fig.suptitle("Electrification vs. track lifetime", weight="bold")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return corr


def plot_growth_decay_rates(area_growth: np.ndarray, ref_growth: np.ndarray, out_path: Path) -> tuple[float, float]:
    """Side-by-side histograms of frame-to-frame area and reflectivity growth rates.

    Each panel is clipped symmetrically to its own 1st/99th percentile -- a handful
    of merge/split-driven area jumps otherwise stretch the axis by 10x and crush
    the rest of the distribution into a single bin.

    Returns (fraction of frames growing in area, fraction of frames intensifying).
    """
    frac_area_growing = float(np.mean(area_growth > 0)) if len(area_growth) else float("nan")
    frac_ref_growing = float(np.mean(ref_growth > 0)) if len(ref_growth) else float("nan")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)

    area_xmax = float(np.percentile(np.abs(area_growth), 99)) if len(area_growth) else 1.0
    ax1.hist(area_growth, bins=np.linspace(-area_xmax, area_xmax, 41), color=_BLUE, alpha=0.7)
    ax1.axvline(0, color=_RED, linestyle="--", linewidth=1.5)
    ax1.set(xlabel="Area growth rate (km2/min)", ylabel="Number of cells")
    ax1.set_title(f"{frac_area_growing:.1%} growing")
    _style(ax1)

    ref_xmax = float(np.percentile(np.abs(ref_growth), 99)) if len(ref_growth) else 1.0
    ax2.hist(ref_growth, bins=np.linspace(-ref_xmax, ref_xmax, 41), color=_BLUE, alpha=0.7)
    ax2.axvline(0, color=_RED, linestyle="--", linewidth=1.5)
    ax2.set(xlabel="Reflectivity growth rate (dBZ/min)", ylabel="Number of cells")
    ax2.set_title(f"{frac_ref_growing:.1%} intensifying")
    _style(ax2)

    fig.suptitle("Growth vs. decay rate", weight="bold")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return frac_area_growing, frac_ref_growing


def plot_time_to_peak_fraction(fraction: np.ndarray, out_path: Path) -> float:
    """Histogram of (time to peak intensity) / lifetime -- 0 = peaks at birth, 1 = peaks at death.

    Returns the median fraction.
    """
    median_fraction = float(np.median(fraction)) if len(fraction) else float("nan")
    fig, ax = plt.subplots(figsize=(7.5, 5), constrained_layout=True)
    ax.hist(fraction, bins=np.linspace(0, 1, 41), color=_BLUE, alpha=0.7)
    ax.axvline(0.5, color=_RED, linestyle="--", linewidth=1.5, label="Midlife")
    ax.set(xlabel="Time to peak intensity / lifetime", ylabel="Number of cell tracks")
    ax.set_title(f"Median {median_fraction:.2f}")
    ax.legend()
    _style(ax)
    fig.suptitle("When in a track's life does it peak?", weight="bold")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return median_fraction


def plot_area_vs_intensity(area: np.ndarray, dbz: np.ndarray, out_path: Path) -> float:
    """Hexbin density plot of area vs. peak reflectivity, area clipped at a fixed 500 km2.

    Returns the Pearson correlation coefficient between the two.
    """
    corr = float(np.corrcoef(area, dbz)[0, 1]) if len(area) > 1 else float("nan")
    mask = area <= _AREA_MAX_KM2
    frac_beyond_xmax = float(np.mean(~mask)) if len(area) else float("nan")

    fig, ax = plt.subplots(figsize=(7.5, 5), constrained_layout=True)
    hb = ax.hexbin(area[mask], dbz[mask], gridsize=40, cmap="Blues", mincnt=1)
    fig.colorbar(hb, ax=ax, label="Number of cells")
    ax.set(xlabel="Area (km2)", ylabel="Peak reflectivity (dBZ)")
    ax.set_title(f"Pearson r = {corr:.2f}")
    _style(ax)
    fig.suptitle("Cell area vs. peak reflectivity", weight="bold")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[preliminary_analysis] area_vs_intensity: {frac_beyond_xmax:.1%} of observations "
          f"fall beyond the {_AREA_MAX_KM2:g} km2 x-axis clip", flush=True)
    return corr


def plot_radar_lightning_coupling(fed: np.ndarray, dbz: np.ndarray, out_path: Path) -> float:
    """Hexbin density plot of GLM flash extent density vs. peak reflectivity, electrified frames only.

    Returns the Pearson correlation coefficient between the two.
    """
    corr = float(np.corrcoef(fed, dbz)[0, 1]) if len(fed) > 1 else float("nan")
    xmax = float(np.percentile(fed, _FED_PERCENTILE_CLIP)) if len(fed) else 1.0
    mask = fed <= xmax
    frac_beyond_xmax = float(np.mean(~mask)) if len(fed) else float("nan")

    fig, ax = plt.subplots(figsize=(7.5, 5), constrained_layout=True)
    hb = ax.hexbin(fed[mask], dbz[mask], gridsize=40, cmap="Blues", mincnt=1)
    fig.colorbar(hb, ax=ax, label="Number of cells")
    ax.set(xlabel="GLM flash extent density (flashes/km2)", ylabel="Peak reflectivity (dBZ)")
    ax.set_title(f"Pearson r = {corr:.2f}")
    _style(ax)
    fig.suptitle("Radar intensity vs. lightning (electrified frames only)", weight="bold")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[preliminary_analysis] radar_lightning_coupling: {frac_beyond_xmax:.1%} of electrified observations "
          f"fall beyond the {xmax:.1f} flashes/km2 x-axis clip", flush=True)
    return corr


def plot_diurnal_initiation(hours: np.ndarray, out_path: Path) -> int:
    """Bar chart of track initiation counts by hour of day (UTC).

    Returns the peak hour.
    """
    counts = np.bincount(hours, minlength=24)
    peak_hour = int(np.argmax(counts))
    fig, ax = plt.subplots(figsize=(7.5, 5), constrained_layout=True)
    ax.bar(np.arange(24), counts, color=_BLUE, alpha=0.7)
    ax.set(xlabel="Hour of day (UTC)", ylabel="Number of track initiations")
    ax.set_xticks(np.arange(0, 24, 3))
    ax.set_title(f"Peak initiation hour: {peak_hour:02d}:00 UTC")
    _style(ax)
    fig.suptitle("Diurnal cycle of storm initiation", weight="bold")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return peak_hour


def plot_merge_split_distances(merge_dist: np.ndarray, split_dist: np.ndarray, out_path: Path) -> tuple[float, float]:
    """Separation distance at the moment of merge/split events, overlaid on one axis.

    Returns (median merge distance, median split distance), km.
    """
    median_merge = float(np.median(merge_dist)) if len(merge_dist) else float("nan")
    median_split = float(np.median(split_dist)) if len(split_dist) else float("nan")
    combined = np.concatenate([merge_dist, split_dist])
    edges = np.linspace(0, np.max(combined), 41) if len(combined) else np.linspace(0, 1, 2)

    fig, ax = plt.subplots(figsize=(7.5, 5), constrained_layout=True)
    ax.hist(merge_dist, bins=edges, color=_MERGE_COLOR, alpha=0.6, label="Merge events")
    ax.hist(split_dist, bins=edges, color=_SPLIT_COLOR, alpha=0.6, label="Split events")
    ax.set(xlabel="Separation distance at event (km)", ylabel="Number of events")
    ax.set_title(f"Median merge {median_merge:.1f} km, median split {median_split:.1f} km")
    ax.legend()
    _style(ax)
    fig.suptitle("Merge/split event separation distance", weight="bold")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return median_merge, median_split


def run(frame_root: Path, output_dir: Path, start_date: str, end_date: str) -> dict[str, float]:
    """Load multisensor frames, compute all preliminary analyses, and save plots."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    datasets = load_daily_files(frame_root, start_date, end_date)
    if not datasets:
        raise ValueError(f"No multisensor frames found for {start_date}--{end_date}")
    print(f"[preliminary_analysis] loaded {len(datasets)} daily files", flush=True)

    try:
        plot_daily_cell_observations(datasets, output_dir / "daily_cell_observations.png")
        distances = compute_nearest_neighbor_distances(datasets)
        frac_within_1km = plot_nearest_neighbor_distances(
            distances, output_dir / "nearest_neighbor_distance.png"
        )

        lifetimes = compute_lifetimes(datasets)
        frac_long_lived = plot_lifetimes(lifetimes, output_dir / "lifetime_histogram.png")

        area, core_area = compute_areas(datasets)
        frac_no_core = plot_areas(area, core_area, output_dir / "area_histograms.png")

        counts = compute_merge_split_counts(datasets)
        frac_touched, event_to_track_ratio = plot_merge_split_counts(
            counts, output_dir / "merge_split_counts.png"
        )

        speed = compute_speeds(datasets)
        median_speed = plot_speed_histogram(speed, output_dir / "speed_histogram.png")

        direction = compute_directions(datasets)
        plot_direction_windrose(direction, output_dir / "direction_windrose.png")

        electrified_dbz, non_electrified_dbz = compute_intensity_by_electrification(datasets)
        frac_electrified = plot_intensity_by_electrification(
            electrified_dbz, non_electrified_dbz, output_dir / "intensity_by_electrification.png"
        )

        elec_fraction, elec_lifetime = compute_electrification_vs_lifetime(datasets)
        elec_lifetime_corr = plot_electrification_vs_lifetime(
            elec_fraction, elec_lifetime, output_dir / "electrification_vs_lifetime.png"
        )

        area_growth, ref_growth = compute_growth_rates(datasets)
        frac_area_growing, frac_ref_growing = plot_growth_decay_rates(
            area_growth, ref_growth, output_dir / "growth_decay_rates.png"
        )

        time_to_peak_fraction = compute_time_to_peak_fraction(datasets)
        median_time_to_peak_fraction = plot_time_to_peak_fraction(
            time_to_peak_fraction, output_dir / "time_to_peak_fraction.png"
        )

        pair_area, pair_dbz = compute_area_intensity_pairs(datasets)
        area_intensity_corr = plot_area_vs_intensity(
            pair_area, pair_dbz, output_dir / "area_vs_intensity.png"
        )

        fed, fed_dbz = compute_radar_lightning_pairs(datasets)
        radar_lightning_corr = plot_radar_lightning_coupling(
            fed, fed_dbz, output_dir / "radar_lightning_coupling.png"
        )

        initiation_hours = compute_initiation_hours(datasets)
        peak_initiation_hour = plot_diurnal_initiation(
            initiation_hours, output_dir / "diurnal_initiation.png"
        )

        merge_dist, split_dist = compute_merge_split_distances(datasets)
        median_merge_dist, median_split_dist = plot_merge_split_distances(
            merge_dist, split_dist, output_dir / "merge_split_distances.png"
        )
    finally:
        for ds in datasets:
            ds.close()

    summary = {
        "n_days": len(datasets),
        "n_storm_frame_observations": len(distances),
        "n_tracks": counts["n_tracks"],
        "fraction_within_1km": frac_within_1km,
        "fraction_lifetime_ge_30min": frac_long_lived,
        "fraction_no_40dbz_core": frac_no_core,
        "n_merges": counts["n_merges"],
        "n_splits": counts["n_splits"],
        "n_tracks_touched_by_merge_or_split": counts["n_touched"],
        "fraction_tracks_touched_by_merge_or_split": frac_touched,
        "raw_event_to_track_ratio": event_to_track_ratio,
        "median_speed_kmh": median_speed,
        "fraction_tracks_ever_electrified": frac_electrified,
        "electrification_vs_lifetime_corr": elec_lifetime_corr,
        "fraction_frames_growing_in_area": frac_area_growing,
        "fraction_frames_intensifying": frac_ref_growing,
        "median_time_to_peak_fraction": median_time_to_peak_fraction,
        "area_vs_intensity_corr": area_intensity_corr,
        "radar_vs_lightning_corr": radar_lightning_corr,
        "peak_initiation_hour_utc": peak_initiation_hour,
        "median_merge_distance_km": median_merge_dist,
        "median_split_distance_km": median_split_dist,
    }
    for key, value in summary.items():
        print(f"[preliminary_analysis] {key}: {value}", flush=True)
    return summary


if __name__ == "__main__":
    run(
        Path("/home/femi/PyMOSAIC/hermes/multisensor/frames"),
        Path("/home/femi/PyMOSAIC/hermes/multisensor/preliminary_plots/20250601_20250605"),
        "20250601", "20250605",
    )
