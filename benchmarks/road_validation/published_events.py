"""Compare published red-light and wrong-way rules on the road development clips."""

import argparse
import hashlib
import importlib
import json
import sys
from collections import defaultdict
from contextlib import redirect_stdout
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from benchmarks.assets import sha256
from benchmarks.road_validation.compare import DATA, observations, read_json
from traffic_trajectory.detection import make_detector
from traffic_trajectory.detector import detect_events
from traffic_trajectory.evaluate import evaluate
from traffic_trajectory.scenario import parse_scenario, track_record
from traffic_trajectory.tracker import FrameDetections, make_tracker
from traffic_trajectory.video import open_video

RED_REVISION = "4e00603f026c0bf7b07de99377929f3a4d9711ab"
WRONG_REVISION = "bfaa19c3de79a28b7521241934fc9ec53e4dd472"
CASES = (
    ("fog", "wrong.avi", DATA, "wrong."),
    ("shadow", "second.avi", DATA, "shadow."),
    ("njit-camera-1", "sample.avi", DATA.parent / "wrong_way", ""),
    ("night-camera-1", "camera-1.avi", DATA.parent / "night_transfer", "camera-1."),
    ("night-camera-2", "camera-2.avi", DATA.parent / "night_transfer", "camera-2."),
)
RED_RULES_DIR = Path("trafficviolations/detection/detectors")
RED_BLOBS = {
    "context_builder.py": "71dbf3a33a8e37458154c44e9450e047dc02c00b",
    "violation_checker.py": "d8febede5b82ff6b13c4431c31c0640ec1a44793",
}
WRONG_BLOBS = {
    "wrongway/pipeline.py": "14f3ef5053aeea0bc418d0642cdc9e9bc1685464",
    "wrongway/zones.py": "f5c9cf17633c103520afa5917e75b8157b15231c",
}


def load_upstream(checkout, modules):
    sys.path.insert(0, str(checkout.resolve()))
    try:
        return [importlib.import_module(module) for module in modules]
    finally:
        sys.path.pop(0)


def check_sources(checkout, hashes):
    for path, expected in hashes.items():
        raw = (checkout / path).read_bytes()
        lf = raw.replace(b"\r\n", b"\n")
        digests = {
            hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
            for data in (raw, lf, lf.replace(b"\n", b"\r\n"))
        }
        if expected not in digests:
            raise ValueError(f"unexpected content for {checkout / path}")


def make_tracks(fps, frames):
    tracker = make_tracker("bytetrack", fps, 0.75, 24, 0.20)
    for index, frame in enumerate(frames):
        boxes = [box for box in frame if box.score > 0.03]
        tracker.update_frame(index / fps, FrameDetections.from_boxes(boxes, 0.20))
    return tracker.tracks(), fps, len(frames)


def record(events, tracks, labels, tolerance, duration, identity=False):
    report = evaluate(
        {"events": events, "tracks": [track_record(track) for track in tracks]},
        labels,
        tolerance,
        duration_s=duration,
        identity_required=identity,
        radius_px=12.0 if identity else None,
    )
    return {"events": events, "metrics": report["overall"]}


def red_comparison(checkout, video, tracked):
    check_sources(checkout / RED_RULES_DIR, RED_BLOBS)
    context, checker, constants, detections = load_upstream(
        checkout,
        (
            "trafficviolations.detection.detectors.context_builder",
            "trafficviolations.detection.detectors.violation_checker",
            "trafficviolations.detection.constant",
            "core.detection.constants",
        ),
    )
    tracks, fps, frame_count = tracked
    scene = parse_scenario({**read_json(DATA / "red.scene.json"), "tracks": []})
    lane = scene.lane
    labels = read_json(DATA / "red.identity-labels.json")
    x1, y1 = scene.stop_line.segment[0]
    x2, y2 = scene.stop_line.segment[1]
    by_frame = defaultdict(list)
    for track in tracks:
        for observation in track.observations:
            x, y = observation.position
            in_lane = lane.polygon.contains((x, y))
            # This approach runs toward the top of the image across the stop line.
            downstream = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1) < 0
            frame = round(observation.timestamp_s * fps)
            by_frame[frame].append(
                {
                    "id": track.id,
                    "type": detections.OBJECT_TYPE.CAR.value,
                    "frame_idx": frame,
                    "lane": lane.id if in_lane and not downstream else None,
                    "roi": lane.id if in_lane and downstream else None,
                }
            )
    results = {}
    for name, intervals in (
        ("annotated_red", scene.stop_line.red_intervals_s),
        ("green_control", ()),
    ):
        builder = context.RLRContextBuilder()
        rules = checker.RedLightRunningViolations([{"signal": [lane.id]}])
        alerts = []
        for index in range(frame_count):
            timestamp = index / fps
            red = any(start <= timestamp < end for start, end in intervals)
            phase = {
                "id": "signal",
                "type": detections.OBJECT_TYPE.TRAFFIC_LIGHT.value,
                "state": constants.RED if red else constants.GREEN,
                "frame_idx": index,
            }
            for track_id in rules.evaluate(builder.build_context([phase, *by_frame[index]])):
                alerts.append(event("red_light_crossing_candidate", lane.id, track_id, timestamp))
        zone = replace(
            scene.zones[0], stop_line=replace(scene.stop_line, red_intervals_s=intervals)
        )
        phase_scene = replace(scene, zones=(zone,), tracks=tracks)
        project = [
            asdict(item)
            for item in detect_events(phase_scene)
            if item.type == "red_light_crossing_candidate"
        ]
        expected = labels if intervals else {"events": []}
        results[name] = {
            "red_intervals_s": intervals,
            "wicaksono": record(alerts, tracks, expected, 0.5, frame_count / fps, True),
            "project": record(project, tracks, expected, 0.5, frame_count / fps, True),
        }
    return {"video_sha256": sha256(video), "cases": results}


def event(category, lane, track, timestamp):
    return {
        "type": category,
        "lane_id": lane,
        "track_id": str(track),
        "start_s": timestamp,
        "confirmed_s": timestamp,
        "end_s": timestamp,
    }


def endpoint_zones(lane, width, height):
    polygon = np.asarray([edge[0] for edge in lane.polygon.edges], dtype=np.float32)
    forward = np.asarray(lane.forward)
    forward /= np.linalg.norm(forward)
    transverse = np.array([-forward[1], forward[0]])
    along = polygon @ forward
    across = polygon @ transverse
    midpoint = (along.min() + along.max()) / 2
    areas = {}
    for name, low, high in (
        ("upstream", along.min() - 1, midpoint),
        ("downstream", midpoint, along.max() + 1),
    ):
        clip = np.asarray(
            [
                s * forward + t * transverse
                for s, t in (
                    (low, across.min() - 1),
                    (high, across.min() - 1),
                    (high, across.max() + 1),
                    (low, across.max() + 1),
                )
            ],
            dtype=np.float32,
        )
        _, intersection = cv2.intersectConvexConvex(polygon, clip)
        areas[name] = (intersection.reshape(-1, 2) / [width, height]).tolist()
    return areas


def wrong_comparison(checkout, footage, tracked, weights):
    check_sources(checkout, WRONG_BLOBS)
    zones, config, pipeline = load_upstream(
        checkout, ("wrongway.zones", "wrongway.config", "wrongway.pipeline")
    )
    results = {}
    for case, filename, annotation, prefix in CASES:
        video = footage / filename
        tracks, fps, frame_count = tracked[case]
        scene = parse_scenario({**read_json(annotation / f"{prefix}scene.json"), "tracks": []})
        lane = scene.lane
        labels = read_json(annotation / f"{prefix}labels.json")
        for label in labels["events"]:
            label.pop("trajectory", None)  # The published video runner exports alert times only.
        with open_video(video) as (capture, _):
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        areas = endpoint_zones(lane, width, height)
        transitions = [("downstream", "upstream")]
        validator = zones.ZoneValidator(areas, wrong_transitions=transitions)
        category = "wrong_way_candidate"
        rule_only = []
        for track in tracks:
            for observation in track.observations:
                box = observation.box
                x = (int(box.x) + int(box.x + box.width)) // 2
                y = (int(box.y) + int(box.y + box.height)) // 2
                if validator.update(track.id, (x, y), (width, height)) == zones.WRONG:
                    rule_only.append(event(category, lane.id, track.id, observation.timestamp_s))
                    break
        project = [
            event(category, lane.id, item.track_id, item.confirmed_s)
            for item in detect_events(replace(scene, tracks=tracks))
            if item.type == category
        ]
        duration = frame_count / fps
        with TemporaryDirectory(dir=footage) as folder:
            log = Path(folder) / "events.jsonl"
            cfg = config.AppConfig(
                camera=case,
                source=str(video),
                confirmation="zones",
                zones=config.ZonesConfig(areas=areas, wrong_transitions=transitions),
                detection=config.DetectionConfig(model=str(weights), device="0"),
                alerts=config.AlertConfig(result_dir=folder, event_log=str(log), save_clips=False),
            )
            with redirect_stdout(sys.stderr):
                pipeline.run(cfg.validate(), show=False)
            raw_video = [
                event(category, lane.id, row["track_id"], row["t_s"])
                for row in map(json.loads, log.read_text(encoding="utf-8").splitlines())
                if row["kind"] == "violation"
            ]
        results[case] = {
            "video_sha256": sha256(video),
            "zones": areas,
            "labels": labels["events"],
            "by_alert_tolerance_s": {
                str(tolerance): {
                    "usmankhujaev_shared_tracks": record(
                        rule_only, [], labels, tolerance, duration
                    ),
                    "usmankhujaev_yolo11n": record(raw_video, [], labels, tolerance, duration),
                    "project": record(project, [], labels, tolerance, duration),
                }
                for tolerance in (1.0, 3.0)
            },
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wicaksono", type=Path)
    parser.add_argument("usmankhujaev", type=Path)
    parser.add_argument("footage", type=Path)
    parser.add_argument("rfdetr_weights", type=Path)
    parser.add_argument("yolo_weights", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(4)
    detector = make_detector("rfdetr", args.rfdetr_weights, 0.20, 0.03, device="cuda")
    tracked = {}
    for name, filename in [("red", "red.avi"), *((name, file) for name, file, *_ in CASES)]:
        print(f"Replaying {filename}", file=sys.stderr, flush=True)
        fps, boxes, _ = observations(detector, args.footage / filename)
        tracked[name] = make_tracks(fps, boxes)
    report = {
        "wicaksono_revision": RED_REVISION,
        "usmankhujaev_revision": WRONG_REVISION,
        "yolo_sha256": sha256(args.yolo_weights),
        "rfdetr_sha256": sha256(args.rfdetr_weights),
        "device": "cuda",
        "dependencies": {
            name: version(name)
            for name in (
                "numpy",
                "opencv-python",
                "rfdetr",
                "supervision",
                "torch",
                "trackers",
                "ultralytics",
            )
        },
        "red": red_comparison(args.wicaksono, args.footage / "red.avi", tracked["red"]),
        "wrong_way": wrong_comparison(args.usmankhujaev, args.footage, tracked, args.yolo_weights),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
