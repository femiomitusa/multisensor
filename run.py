"""Build multisensor frame products in batch or realtime polling mode.

Usage:
    python -m multisensor.run
    PYMO_MULTISENSOR_CONFIG=/path/to/config.yaml python -m multisensor.run

Batch mode iterates CAPPI radar scans and writes (or reuses) one cached
multisensor frame product per scan. Realtime mode polls for newly arriving
scans and retries them until object_tracking context is available. Downstream
cell_selection reads each atomically published product as it arrives.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import signal
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import time

import yaml

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cell_selection.loaders.mcit_anchor import list_cappi_scans, load_nexrad_anchor_frame
from cell_selection.nexrad_mode import iter_date_strings
from multisensor.product import multisensor_frame_path, write_multisensor_frame

_CFG_PATH = Path(
    os.environ.get("PYMO_MULTISENSOR_CONFIG", Path(__file__).parent / "config.yaml")
)


_DEFAULT_ABI_L2_ROOT = Path("/mnt/data0/data/maas/goes16/huntsville/grid")
_N_WORKERS = min(8, os.cpu_count() or 4)


@dataclass(frozen=True)
class MultisensorBuildConfig:
    cappi_root: Path
    ot_output_root: Path
    output_root: Path
    date_start: str
    date_end: str
    max_delta_s: float = 240.0
    abi_l2_root: Path = _DEFAULT_ABI_L2_ROOT
    runtime_mode: str = "batch"
    poll_interval_s: float = 30.0
    late_file_timeout_s: float = 120.0
    batch_workers: int = 1


def load_build_config(config_path: str | Path) -> MultisensorBuildConfig:
    """Load a MultisensorBuildConfig from a standalone multisensor config.yaml."""
    data = yaml.safe_load(Path(config_path).read_text())
    paths = data["paths"]
    dates = data["dates"]
    runtime = data.get("runtime", {})
    return MultisensorBuildConfig(
        cappi_root=Path(paths["cappi_root"]),
        ot_output_root=Path(paths["ot_output_root"]),
        output_root=Path(paths["output_root"]),
        date_start=str(dates["start_date"]),
        date_end=str(dates["end_date"]),
        max_delta_s=float(data.get("max_delta_s", 240.0)),
        abi_l2_root=Path(paths.get("abi_l2_root", _DEFAULT_ABI_L2_ROOT)),
        runtime_mode=str(runtime.get("mode", "batch")).strip().lower(),
        poll_interval_s=float(runtime.get("poll_interval_s", 30.0)),
        late_file_timeout_s=float(runtime.get("late_file_timeout_s", 120.0)),
        batch_workers=int(runtime.get("workers", 1)),
    )


def build_mcit_multisensor_frame(
    *,
    scan_filename: str,
    cappi_root: Path,
    ot_output_root: Path,
    output_root: Path,
    date_str: str,
    frame_time: datetime,
    max_delta_s: float = 240.0,
    abi_l2_root: Path = _DEFAULT_ABI_L2_ROOT,
    allow_partial_context: bool = False,
) -> Path | None:
    """Build and write one MCIT-anchored multisensor frame.

    Returns the written product path, or ``None`` when minimum MCIT/CAPPI/grid
    context is unavailable. GOES/OT remain required unless partial context is
    explicitly allowed after the realtime deadline.
    """
    loaded = load_nexrad_anchor_frame(
        scan_filename=scan_filename,
        cappi_root=cappi_root,
        ot_output_root=ot_output_root,
        date_str=date_str,
        frame_time=frame_time,
        max_delta_s=max_delta_s,
        abi_l2_root=abi_l2_root,
        allow_partial_context=allow_partial_context,
    )
    if loaded is None:
        return None

    frame, anchor_mask, cells, goes_frame_time, resolved_scan_filename = loaded
    out_path = multisensor_frame_path(output_root, date_str, frame_time)
    write_multisensor_frame(
        out_path,
        frame=frame,
        anchor_mask=anchor_mask,
        cells=cells,
        frame_time=frame_time,
        goes_frame_time=goes_frame_time,
        source_scan_filename=resolved_scan_filename,
    )
    return out_path


def ensure_mcit_multisensor_frame(
    *,
    scan_filename: str,
    cappi_root: Path,
    ot_output_root: Path,
    output_root: Path,
    date_str: str,
    frame_time: datetime,
    max_delta_s: float = 240.0,
    abi_l2_root: Path = _DEFAULT_ABI_L2_ROOT,
    rebuild: bool = False,
    allow_partial_context: bool = False,
) -> Path | None:
    """Return an existing multisensor product or build it if needed."""
    out_path = multisensor_frame_path(output_root, date_str, frame_time)
    if out_path.exists() and not rebuild:
        return out_path
    return build_mcit_multisensor_frame(
        scan_filename=scan_filename,
        cappi_root=cappi_root,
        ot_output_root=ot_output_root,
        output_root=output_root,
        date_str=date_str,
        frame_time=frame_time,
        max_delta_s=max_delta_s,
        abi_l2_root=abi_l2_root,
        allow_partial_context=allow_partial_context,
    )


def _build_one_scan(
    args: tuple[MultisensorBuildConfig, str, datetime, str],
) -> tuple[datetime, Path | None]:
    """Picklable worker entry point: build one scan, for use with a process Pool.

    A transient read failure on one input file (flaky network mount, a
    concurrent writer elsewhere) must not kill the whole batch -- same
    tolerance the realtime path already has around build_mcit_multisensor_frame.
    """
    config, date_str, frame_time, scan_filename = args
    try:
        product_path = ensure_mcit_multisensor_frame(
            scan_filename=scan_filename,
            cappi_root=config.cappi_root,
            ot_output_root=config.ot_output_root,
            output_root=config.output_root,
            date_str=date_str,
            frame_time=frame_time,
            max_delta_s=config.max_delta_s,
            abi_l2_root=config.abi_l2_root,
        )
    except (KeyError, OSError, ValueError) as exc:
        print(
            f"[multisensor] error building {date_str} {frame_time.strftime('%H:%M:%S')} "
            f"{scan_filename}: {exc!r}",
            flush=True,
        )
        product_path = None
    return frame_time, product_path


def build_multisensor_day(config: MultisensorBuildConfig, date_str: str) -> tuple[int, int]:
    """Build one day sequentially; avoids concurrent scan-level NetCDF I/O."""
    built = skipped = 0
    scans = list_cappi_scans(config.cappi_root, date_str)
    for index, (frame_time, scan_filename) in enumerate(scans, 1):
        _, path = _build_one_scan((config, date_str, frame_time, scan_filename))
        if path is None:
            skipped += 1
            print(f"[multisensor] {date_str} {index}/{len(scans)} skipped {frame_time:%H:%M:%S}: missing required context", flush=True)
        else:
            built += 1
            print(f"[multisensor] {date_str} {index}/{len(scans)} wrote {path}", flush=True)
    return built, skipped


def _build_one_day(args: tuple[MultisensorBuildConfig, str]) -> tuple[str, int, int]:
    config, date_str = args
    built, skipped = build_multisensor_day(config, date_str)
    return date_str, built, skipped


def build_multisensor_batch(config: MultisensorBuildConfig, n_workers: int = 8) -> None:
    """Schedule independent dates across workers; scans stay serial per day."""
    tasks = [(config, date) for date in iter_date_strings(config.date_start, config.date_end)]
    if n_workers == 1:
        for task in tasks:
            print(f"[multisensor] {task[1]}: starting", flush=True)
            date, built, skipped = _build_one_day(task)
            print(f"[multisensor] {date}: {built} frames, {skipped} skipped", flush=True)
        return
    with mp.Pool(n_workers, maxtasksperchild=1) as pool:
        for date, built, skipped in pool.imap_unordered(_build_one_day, tasks):
            print(f"[multisensor] {date}: {built} frames, {skipped} skipped", flush=True)

def build_multisensor_realtime(config: MultisensorBuildConfig) -> None:
    """Continuously build newly available products, one radar scan at a time.

    CAPPI/MCIT can arrive before object_tracking has written the matching
    GOES/OT/AACP context. Missing-context scans are retried until the deadline;
    then a degraded product is written with only available-sensor rules.
    """
    print(
        "[realtime:multisensor-builder] polling "
        f"{config.date_start}-{config.date_end} every {config.poll_interval_s:g}s",
        flush=True,
    )
    previous_status: tuple[int, int] | None = None
    first_pending: dict[tuple[str, datetime], float] = {}
    # A timeout is not permanent: MCIT can be published minutes after CAPPI.
    # Remember when a scan last timed out and periodically retry it so late
    # minimum context can replace an animation's unselected frame.
    timed_out: dict[tuple[str, datetime], float] = {}
    while True:
        today = datetime.now(timezone.utc).strftime("%Y%m%d")
        scans = [
            (date_str, frame_time, scan_filename)
            for date_str in iter_date_strings(config.date_start, config.date_end)
            if date_str <= today
            for frame_time, scan_filename in list_cappi_scans(
                config.cappi_root, date_str
            )
        ]
        discovered = len(scans)
        available = 0
        for date_str, frame_time, scan_filename in scans:
            key = (date_str, frame_time)
            out_path = multisensor_frame_path(config.output_root, date_str, frame_time)
            if out_path.exists():
                available += 1
                first_pending.pop(key, None)
                continue
            last_timeout = timed_out.get(key)
            retry_interval_s = max(
                config.poll_interval_s,
                min(max(config.late_file_timeout_s, 0.0), 300.0),
                0.1,
            )
            if (
                last_timeout is not None
                and time.monotonic() - last_timeout < retry_interval_s
            ):
                continue
            timed_out.pop(key, None)

            first_seen = first_pending.setdefault(key, time.monotonic())
            try:
                product_path = build_mcit_multisensor_frame(
                    scan_filename=scan_filename,
                            cappi_root=config.cappi_root,
                    ot_output_root=config.ot_output_root,
                    output_root=config.output_root,
                    date_str=date_str,
                    frame_time=frame_time,
                    max_delta_s=config.max_delta_s,
                    abi_l2_root=config.abi_l2_root,
                        )
            except (KeyError, OSError, ValueError):
                product_path = None

            if product_path is not None:
                available += 1
                first_pending.pop(key, None)
                print(
                    f"[realtime:multisensor-builder] wrote {product_path}",
                    flush=True,
                )
                continue

            observed_wait_s = time.monotonic() - first_seen
            frame_time_utc = (
                frame_time
                if frame_time.tzinfo is not None
                else frame_time.replace(tzinfo=timezone.utc)
            )
            frame_age_s = max(
                (datetime.now(timezone.utc) - frame_time_utc).total_seconds(),
                0.0,
            )
            wait_s = max(observed_wait_s, frame_age_s)
            if config.late_file_timeout_s <= 0.0 or wait_s >= config.late_file_timeout_s:
                try:
                    product_path = build_mcit_multisensor_frame(
                        scan_filename=scan_filename,
                                    cappi_root=config.cappi_root,
                        ot_output_root=config.ot_output_root,
                        output_root=config.output_root,
                        date_str=date_str,
                        frame_time=frame_time,
                        max_delta_s=config.max_delta_s,
                        abi_l2_root=config.abi_l2_root,
                        allow_partial_context=True,
                                )
                except (KeyError, OSError, ValueError):
                    product_path = None
                first_pending.pop(key, None)
                if product_path is not None:
                    available += 1
                    print(
                        "[realtime:multisensor-builder] wrote degraded product "
                        f"{product_path}",
                        flush=True,
                    )
                    continue

                timed_out[key] = time.monotonic()
                print(
                    "[realtime:multisensor-builder] timed out without minimum "
                    f"MCIT/CAPPI/grid context for {date_str} {frame_time:%H:%M:%S}; "
                    "continuing in order",
                    flush=True,
                )
                continue

            # Do not publish newer products ahead of an older pending scan;
            # cell_selection's temporal state must consume frames in order.
            break

        for date_str in iter_date_strings(config.date_start, config.date_end):
            if date_str >= today:
                continue
            date_scans = [scan for scan in scans if scan[0] == date_str]
            if all(
                multisensor_frame_path(config.output_root, date_str, frame_time).exists()
                or (date_str, frame_time) in timed_out
                for _, frame_time, _ in date_scans
            ):
                marker = config.output_root / "frames" / date_str / ".realtime_complete"
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.touch()

        status = (available, discovered)
        if status != previous_status:
            print(
                "[realtime:multisensor-builder] "
                f"{available}/{discovered} discovered products available",
                flush=True,
            )
            previous_status = status
        time.sleep(max(config.poll_interval_s, 0.1))


def _raise_keyboard_interrupt(signum: int, frame: object) -> None:
    raise KeyboardInterrupt


def main() -> None:
    signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)
    config = load_build_config(_CFG_PATH)
    if config.runtime_mode == "realtime":
        build_multisensor_realtime(config)
        return
    if config.runtime_mode != "batch":
        raise ValueError(
            "runtime.mode must be 'batch' or 'realtime', "
            f"got {config.runtime_mode!r}"
        )
    build_multisensor_batch(config, config.batch_workers)


if __name__ == "__main__":
    main()
