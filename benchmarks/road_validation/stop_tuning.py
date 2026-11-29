"""Tune stop thresholds on three RoadTrack cameras and score the other three."""

import argparse
import importlib
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import chdir
from dataclasses import replace
from functools import partial
from math import hypot
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.road_validation.roadtrack import (
    CAMERAS,
    FPS,
    REVISION,
    SCENE,
    Alert,
    _matches,
    _progress,
    _project_alerts,
    _project_tracks,
    _select,
    _summarize,
    _validate_checkout,
)
from traffic_trajectory.calibration import GroundPlane
from traffic_trajectory.detector import StoppedVehicleEvent
from traffic_trajectory.streaming import StreamingEvents

FIT_CAMERAS = frozenset(("K204", "K221", "K287"))
SPEED_LIMITS_KMH = (2, 4, 7, 10)
RADII_M = (0.5, 1, 2, 3)
DWELLS_S = (2, 3, 4, 5)
MIN_MEAN_CONFIDENCE = 0.20


def _speed_samples(upstream, detections, frames, projection, ratio, lane_boundary):
    tracker = upstream.HomoTracker(
        projection, fps=FPS, match_thresh=100, iou_thresh=0.99, x0=lane_boundary
    )
    samples = defaultdict(list)
    for frame in range(1, frames + 1):
        tracker.predict()
        tracker.update(detections.get(frame, []))
        for track in tracker.tracks:
            if track.is_confirmed():
                x1, y1, x2, y2 = track.get_bbox()
                speed = hypot(*track.get_speed()) * 3.6 / ratio
                samples[track.id].append((frame, speed, track.conf, x1, y1, x2 - x1, y2 - y1))
    return samples


def _speed_alerts(samples):
    """Require measured low-speed observations and a fresh confidence average per run."""
    alerts = {f"speed:{speed}/{dwell}": [] for speed in SPEED_LIMITS_KMH for dwell in DWELLS_S}
    for track_id, observations in samples.items():
        if len(observations) <= min(DWELLS_S) * FPS:
            continue
        values = np.asarray(observations)
        frames, speeds, confidence = values[:, :3].T
        for ceiling in SPEED_LIMITS_KMH:
            qualifying = np.flatnonzero(speeds < ceiling)
            discontinuities = (np.diff(qualifying) > 1) | (
                np.diff(frames[qualifying]) > SCENE.thresholds.max_gap_s * FPS
            )
            for run in np.split(qualifying, np.flatnonzero(discontinuities) + 1):
                if len(run) <= min(DWELLS_S) * FPS:
                    continue
                average = np.cumsum(confidence[run]) / np.arange(1, len(run) + 1)
                for dwell in DWELLS_S:
                    enough = dwell * FPS
                    credible = np.flatnonzero(average[enough:] >= MIN_MEAN_CONFIDENCE)
                    if len(credible):
                        frame, _, _, x, y, w, h = values[run[enough + credible[0]]]
                        alerts[f"speed:{ceiling}/{dwell}"].append(
                            Alert(int(frame), (x, y, w, h), str(track_id))
                        )
    return alerts


def _passes(repository, filters, clip):
    group, folder, camera = clip
    upstream = importlib.import_module("run_roadtrack")
    ratio, lane_boundary = CAMERAS[camera]
    with chdir(repository):
        matrix = np.load(Path("homo_files") / f"{camera}.npy", allow_pickle=False)
        detections, frames = upstream.load_dets(
            folder / "data/det/yolo11m_nms05.txt", filters.get(camera, [])
        )
        labels = upstream.load_gt(folder / "data/gt/gt.txt")[0] if group == "P" else {}
    samples = _speed_samples(upstream, detections, frames, matrix, ratio, lane_boundary)
    alerts = _speed_alerts(samples)
    tracks = _project_tracks(detections, frames)
    matrix[:2] /= ratio
    ground = GroundPlane(tuple(map(tuple, matrix.tolist())), "m")
    for radius in RADII_M:
        for dwell in DWELLS_S:
            thresholds = replace(
                SCENE.thresholds, stopped_radius_m=radius, stopped_duration_s=dwell
            )
            scene = replace(SCENE, ground_plane=ground, tracks=tracks, thresholds=thresholds)
            alerts[f"radius:{radius}/{dwell}"] = _project_alerts(scene)
    return {
        "camera": camera,
        "clip": folder.name,
        "group": group,
        "frames": frames,
        **{key: _matches(upstream, labels, items) for key, items in alerts.items()},
    }


def _stream_pass(repository, filters, radius, dwell, clip):
    group, folder, camera = clip
    upstream = importlib.import_module("run_roadtrack")
    ratio, _ = CAMERAS[camera]
    with chdir(repository):
        matrix = np.load(Path("homo_files") / f"{camera}.npy", allow_pickle=False)
        detections, frames = upstream.load_dets(
            folder / "data/det/yolo11m_nms05.txt", filters.get(camera, [])
        )
        labels = upstream.load_gt(folder / "data/gt/gt.txt")[0] if group == "P" else {}
    tracks = _project_tracks(detections, frames)
    matrix[:2] /= ratio
    ground = GroundPlane(tuple(map(tuple, matrix.tolist())), "m")
    thresholds = replace(SCENE.thresholds, stopped_radius_m=radius, stopped_duration_s=dwell)
    state = StreamingEvents(replace(SCENE, ground_plane=ground, thresholds=thresholds))
    observations = defaultdict(list)
    for track in tracks:
        for sample in track.observations:
            observations[round(sample.timestamp_s * FPS) + 1].append((track.id, sample))
    alerts = []
    for frame in range(1, frames + 1):
        current = observations.get(frame, [])
        for event in state.update((frame - 1) / FPS, current):
            if isinstance(event, StoppedVehicleEvent):
                box = next(
                    sample.box for track_id, sample in current if track_id == event.track_id
                )
                alerts.append(Alert(frame, (box.x, box.y, box.width, box.height), event.track_id))
    return {
        "group": group,
        "frames": frames,
        "calibrated_stream": _matches(upstream, labels, alerts),
    }


def verify_stream(repository: Path, jobs: int, radius: float, dwell: float) -> dict:
    repository = repository.resolve()
    _validate_checkout(repository)
    sys.path.insert(0, str(repository))
    try:
        upstream = importlib.import_module("run_roadtrack")
        with chdir(repository):
            filters = json.loads(Path("filter_files/filter.json").read_text(encoding="utf-8"))
            clips = [clip for clip in _select(upstream, 0) if clip[2] not in FIT_CAMERAS]
        replay = partial(_stream_pass, repository, filters, radius, dwell)
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            results = list(pool.map(replay, clips, chunksize=4))
    finally:
        sys.path.pop(0)
    return {
        "settings": {"stopped_radius_m": radius, "stopped_duration_s": dwell},
        "roadtrack_revision": REVISION,
        "cameras": sorted(CAMERAS.keys() - FIT_CAMERAS),
        "input_counts": len(clips),
        "metrics": _summarize(results, "calibrated_stream"),
    }


def run(repository: Path, jobs: int) -> dict:
    repository = repository.resolve()
    _validate_checkout(repository)
    sys.path.insert(0, str(repository))
    started = perf_counter()
    try:
        with chdir(repository):
            upstream = importlib.import_module("run_roadtrack")
            filters = json.loads(Path("filter_files/filter.json").read_text(encoding="utf-8"))
            clips = _select(upstream, 0)
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            replay = partial(_passes, repository, filters)
            results = _progress(pool.map(replay, clips, chunksize=4), len(clips))
    finally:
        sys.path.pop(0)
    subsets = {
        "fit": [clip for clip in results if clip["camera"] in FIT_CAMERAS],
        "check": [clip for clip in results if clip["camera"] not in FIT_CAMERAS],
    }
    settings = [f"speed:{speed}/{dwell}" for speed in SPEED_LIMITS_KMH for dwell in DWELLS_S] + [
        f"radius:{radius}/{dwell}" for radius in RADII_M for dwell in DWELLS_S
    ]
    metrics = {
        name: {key: _summarize(clips, key) for key in settings} for name, clips in subsets.items()
    }
    selected = {
        method: max(
            (key for key in settings if key.startswith(f"{method}:")),
            key=lambda key: metrics["fit"][key]["f1"],
        )
        for method in ("speed", "radius")
    }
    return {
        "roadtrack_revision": REVISION,
        "elapsed_s": perf_counter() - started,
        "camera_splits": {
            name: sorted({clip["camera"] for clip in clips}) for name, clips in subsets.items()
        },
        "input_counts": {name: len(clips) for name, clips in subsets.items()},
        "settings": "speed in km/h or anchor radius in meters, followed by dwell in seconds",
        "selected_by_fit_f1": selected,
        "results": metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roadtrack_checkout", type=Path)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument(
        "--verify-stream",
        nargs=2,
        type=float,
        metavar=("RADIUS_M", "DWELL_S"),
        help="replay a frozen calibrated setting in streaming mode on the check cameras",
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.verify_stream:
        radius, dwell = args.verify_stream
        if not (0 < radius < float("inf") and 0 < dwell < float("inf")):
            parser.error("radius and dwell must be positive and finite")
        result = verify_stream(args.roadtrack_checkout, args.jobs, radius, dwell)
    else:
        result = run(args.roadtrack_checkout, args.jobs)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
