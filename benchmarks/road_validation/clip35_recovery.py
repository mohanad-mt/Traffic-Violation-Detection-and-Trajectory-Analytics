"""Compare causal vehicle recovery on AI City 2021 Track 4 training clip 35."""

import argparse
import json
import sys
from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import asdict, replace
from math import isclose
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from cv2.typing import MatLike

from benchmarks.assets import sha256
from benchmarks.road_validation.roadtrack import CONFIDENCE, FPS, SCENE, _project_alerts
from benchmarks.road_validation.track_guided_recovery import _window
from traffic_trajectory.box_tracking import BoxTracker
from traffic_trajectory.geometry import VehicleBox
from traffic_trajectory.tracker import FrameDetections
from traffic_trajectory.video import open_video

START_S = 91.0
STOP_S = 105.5
END_S = 126.0
DROPOUT_RANGE = (103.5, 118.0)
DROPOUT_DURATION_S = 5.1
TRAILER = VehicleBox(0, 221, 44, 57, 1)
VEHICLE_CLASSES = (2, 3, 5, 7)
FLOOR = 0.10
WEAK_LIMIT = CONFIDENCE - 0.001
CROP_BUDGET = 4
MODES = ("baseline", "previous_box_crop", "kalman_crop", "optical_flow")


def iou(a: VehicleBox, b: VehicleBox) -> float:
    width = max(0.0, min(a.x + a.width, b.x + b.width) - max(a.x, b.x))
    height = max(0.0, min(a.y + a.height, b.y + b.height) - max(a.y, b.y))
    overlap = width * height
    return overlap / (a.width * a.height + b.width * b.height - overlap)


def _box_from_prediction(xyxy: np.ndarray, frame: MatLike) -> VehicleBox | None:
    height, width = frame.shape[:2]
    left, top, right, bottom = np.clip(xyxy, 0, [width, height, width, height])
    if right - left < 4 or bottom - top < 4:
        return None
    return VehicleBox(float(left), float(top), float(right - left), float(bottom - top), 0)


def _detect(model, frame: MatLike, device: str, floor: float = FLOOR) -> list[VehicleBox]:
    result = model.predict(
        frame,
        imgsz=640,
        conf=floor,
        classes=list(VEHICLE_CLASSES),
        device=device,
        verbose=False,
    )[0].boxes
    return [
        VehicleBox(left, top, right - left, bottom - top, score)
        for left, top, right, bottom, score, _ in result.data.cpu().tolist()
        if right > left and bottom > top
    ]


def _crop_boxes(
    model, frame: MatLike, device: str, seed: VehicleBox, floor: float
) -> list[VehicleBox]:
    side = max(64, round(2.5 * max(seed.width, seed.height)))
    x, y, right, bottom = _window((seed.x + seed.width / 2, seed.y + seed.height / 2), side, frame)
    return [
        replace(box, x=box.x + x, y=box.y + y)
        for box in _detect(model, frame[y:bottom, x:right], device, floor)
    ]


def _flow_box(previous: MatLike, current: MatLike, box: VehicleBox) -> VehicleBox | None:
    height, width = previous.shape
    left, top = max(0, round(box.x)), max(0, round(box.y))
    right = min(width, round(box.x + box.width))
    bottom = min(height, round(box.y + box.height))
    if right - left < 8 or bottom - top < 8:
        return None
    points = cv2.goodFeaturesToTrack(
        previous[top:bottom, left:right],
        maxCorners=30,
        qualityLevel=0.02,
        minDistance=4,
    )
    if points is None or len(points) < 5:
        return None
    points[:, 0] += (left, top)
    moved, forward, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None)
    if moved is None:
        return None
    returned, backward, _ = cv2.calcOpticalFlowPyrLK(current, previous, moved, None)
    if returned is None:
        return None
    valid = (
        (forward[:, 0] == 1)
        & (backward[:, 0] == 1)
        & (np.linalg.norm(returned[:, 0] - points[:, 0], axis=1) <= 1.5)
    )
    if valid.sum() < 5 or valid.mean() < 0.5:
        return None
    displacement = moved[valid, 0] - points[valid, 0]
    dx, dy = np.median(displacement, axis=0)
    agreement = np.linalg.norm(displacement - [dx, dy], axis=1) <= 2
    if agreement.mean() < 0.7:
        return None
    shifted = np.array([box.x + dx, box.y + dy, box.x + box.width + dx, box.y + box.height + dy])
    return _box_from_prediction(shifted, current)


def _recover(
    tracker: BoxTracker, time_s: float, frame: MatLike, boxes: list[VehicleBox], measure
) -> tuple[list[VehicleBox], int]:
    from trackers.utils.predict_timing import PredictTiming

    engine = tracker.engine
    timing = PredictTiming(frame_step=1.0, elapsed_seconds=1 / FPS, frame_rate=FPS)
    association_overlap = engine.minimum_iou_threshold
    recovery_overlap = max(0.20, association_overlap)
    candidates = []
    checked = 0
    tracklets = sorted(engine.tracks, key=lambda track: track.time_since_update_seconds)
    for tracklet in tracklets:
        history = tracker.histories.get(f"vehicle-{tracklet.tracker_id}")
        if not history:
            continue
        last = history[-1]
        if time_s - last.timestamp_s > engine.maximum_time_without_update + 1e-9:
            continue
        predicted = _box_from_prediction(deepcopy(tracklet).predict(timing), frame)
        if predicted is None:
            continue
        if any(iou(predicted, box) >= association_overlap for box in (*boxes, *candidates)):
            continue
        measured = measure(predicted, last)
        if measured is None:
            continue
        checked += 1
        matches = [box for box in measured if iou(predicted, box) >= recovery_overlap]
        if matches:
            best = max(matches, key=lambda box: (iou(predicted, box), box.score))
            candidates.append(replace(best, score=min(best.score, WEAK_LIMIT)))
        if checked == CROP_BUDGET:
            break
    return candidates, checked


def _summarize(tracker: BoxTracker, start_s: float, dropout: tuple[float, float] | None) -> dict:
    tracks = tracker.tracks()
    matching_tracks = Counter(
        track.id
        for track in tracks
        for obs in track.observations
        if obs.timestamp_s + start_s >= STOP_S and obs.box and iou(obs.box, TRAILER) >= 0.5
    )
    alerts = [
        {
            **asdict(alert),
            "confirmed_s": round(start_s + (alert.frame - 1) / FPS, 3),
            "matches_trailer": (
                start_s + (alert.frame - 1) / FPS >= STOP_S
                and iou(VehicleBox(*alert.box, 1), TRAILER) >= 0.5
            ),
        }
        for alert in _project_alerts(replace(SCENE, tracks=tracks))
    ]
    report = {
        "trailer_observations": sum(matching_tracks.values()),
        "trailer_observations_by_track": dict(matching_tracks),
        "trailer_alerts": sum(alert["matches_trailer"] for alert in alerts),
        "other_alerts": sum(not alert["matches_trailer"] for alert in alerts),
        "alerts": alerts,
    }
    if dropout:
        dropout_tracks = Counter(
            track.id
            for track in tracks
            for obs in track.observations
            if dropout[0] <= round(start_s + obs.timestamp_s, 3) < dropout[1]
            and obs.box is not None
            and iou(obs.box, TRAILER) >= 0.5
        )
        report["trailer_observations_during_dropout"] = sum(dropout_tracks.values())
        report["trailer_tracks_during_dropout"] = dict(dropout_tracks)
    return report


def run(video: Path, weights: Path, device: str, dropout_start_s: float | None = None) -> dict:
    from ultralytics import YOLO

    cv2.setNumThreads(4)
    dropout = None
    if dropout_start_s is not None:
        gap_start = round(dropout_start_s * FPS) / FPS
        dropout = (gap_start, round(gap_start + DROPOUT_DURATION_S, 3))
        if not DROPOUT_RANGE[0] < dropout[0] < dropout[1] < DROPOUT_RANGE[1]:
            raise ValueError("dropout must leave observations before and after the gap")
    start_s, end_s = DROPOUT_RANGE if dropout else (START_S, END_S)
    model = YOLO(str(weights))
    trackers = {
        mode: BoxTracker("bytetrack", FPS, SCENE.thresholds.max_gap_s, CONFIDENCE)
        for mode in MODES
    }
    counts = {mode: Counter() for mode in MODES}
    previous = None
    full_matches = Counter()
    suppressed = 0
    trailer_tracks_before_dropout = []
    with open_video(video) as (capture, native_fps):
        stride = round(native_fps / FPS)
        if stride < 1 or not isclose(native_fps, FPS * stride, rel_tol=0.001):
            raise ValueError(f"expected a constant-rate multiple of {FPS} FPS, got {native_fps:g}")
        if not capture.set(cv2.CAP_PROP_POS_FRAMES, round(start_s * FPS) * stride):
            raise ValueError("could not seek to the start of the replay")
        for index in range(round((end_s - start_s) * FPS)):
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"video ended at sample {index}")
            time_s = index / FPS
            full = _detect(model, frame, device)
            video_time = round(start_s + time_s, 3)
            if video_time >= STOP_S:
                matches = [box for box in full if iou(box, TRAILER) >= 0.5]
                full_matches["frames"] += 1
                full_matches["matches"] += bool(matches)
                full_matches["strong_matches"] += any(box.score >= CONFIDENCE for box in matches)
            inside_dropout = dropout is not None and dropout[0] <= video_time < dropout[1]
            if dropout and video_time == dropout[0]:
                trailer_tracks_before_dropout = [
                    track.id
                    for track in trackers["baseline"].tracks()
                    if isclose(time_s - track.observations[-1].timestamp_s, 1 / FPS)
                    and track.observations[-1].box is not None
                    and iou(track.observations[-1].box, TRAILER) >= 0.5
                ]
            if inside_dropout:
                kept = [box for box in full if iou(box, TRAILER) < 0.25]
                suppressed += len(full) - len(kept)
                full = kept
            try_recovery = not dropout or inside_dropout
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            def flow(_predicted, last):
                if previous is None or not isclose(time_s - last.timestamp_s, 1 / FPS):
                    return None
                box = _flow_box(previous, gray, last.box)
                return [replace(box, score=FLOOR)] if box else []

            for mode, tracker in trackers.items():
                start = perf_counter()
                candidates, calls = [], 0
                if try_recovery and mode == "optical_flow":
                    candidates, calls = _recover(tracker, time_s, frame, full, flow)
                elif try_recovery and mode != "baseline":

                    def crop(predicted, last, mode=mode):
                        seed = predicted if mode == "kalman_crop" else last.box
                        return _crop_boxes(model, frame, device, seed, FLOOR)

                    candidates, calls = _recover(tracker, time_s, frame, full, crop)
                counts[mode]["recovery_ms"] += (perf_counter() - start) * 1_000
                counts[mode]["recovery_calls"] += calls
                counts[mode]["recovery_boxes"] += len(candidates)
                tracker.update_frame(
                    time_s, FrameDetections.from_boxes(full + candidates, CONFIDENCE)
                )
            previous = gray
            if index and index % 50 == 0:
                print(f"Processed {index} samples", file=sys.stderr, flush=True)
            for _ in range(stride - 1):
                capture.grab()
    return {
        "video_sha256": sha256(video),
        "weights_sha256": sha256(weights),
        "sampled_fps": FPS,
        "range_s": [start_s, end_s],
        "dropout_window_s": dropout,
        "trailer_tracks_before_dropout": trailer_tracks_before_dropout,
        "suppressed_full_frame_boxes": suppressed,
        "trailer_reference": asdict(TRAILER),
        "trailer_evaluation_start_s": STOP_S,
        "detector_floor": FLOOR,
        "activation_score": CONFIDENCE,
        "device": device,
        "full_frame_trailer": dict(full_matches),
        "modes": {
            mode: {**counts[mode], **_summarize(tracker, start_s, dropout)}
            for mode, tracker in trackers.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--dropout-start", type=float, help="Start time of the 5.1 s trailer detection gap"
    )
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        report = run(args.video, args.weights, args.device, args.dropout_start)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
