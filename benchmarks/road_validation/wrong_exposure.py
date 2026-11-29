"""Compare detector exposures on the road and nighttime wrong-way clips."""

import argparse
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from benchmarks.assets import sha256
from benchmarks.road_validation.compare import DATA, read_json
from benchmarks.road_validation.published_events import CASES
from traffic_trajectory.detection import _suppress, clahe_preprocessor, make_detector
from traffic_trajectory.detector import detect_wrong_way
from traffic_trajectory.evaluate import evaluate
from traffic_trajectory.scenario import parse_scenario, track_record
from traffic_trajectory.tracker import FrameDetections, make_tracker
from traffic_trajectory.video import decoded_frames, open_video


def _score(fps, rows, scene, labels, confidence):
    tracker = make_tracker("bytetrack", fps, scene.thresholds.max_gap_s, 24, confidence)
    for i, boxes in enumerate(rows):
        tracker.update_frame(i / fps, FrameDetections.from_boxes(boxes, confidence))
    tracks = tracker.tracks()
    events = detect_wrong_way(replace(scene, tracks=tracks))
    return evaluate(
        {
            "events": [asdict(event) for event in events],
            "tracks": [track_record(t) for t in tracks],
        },
        labels,
        1.0,
        radius_px=12.0,
        duration_s=len(rows) / fps,
    )["overall"]


def run(weights: Path, footage: Path, night_negative: Path, detector: str) -> dict:
    cv2.setNumThreads(4)
    detect = make_detector(detector, weights, 0.20, 0.03, device="cuda").predict_boxes
    lookup = np.rint((np.arange(256) / 255) ** 0.55 * 255).astype(np.uint8)
    transforms = {
        "raw": lambda frame: frame,
        "gamma": lambda frame: cv2.LUT(frame, lookup),
        "clahe": clahe_preprocessor(),
    }
    results = {}
    cases = [
        (name, footage / filename, folder, prefix) for name, filename, folder, prefix in CASES
    ]
    cases.append(("negative", night_negative, DATA.parent / "nighttime", ""))
    for name, video, annotation, prefix in cases:
        scene = parse_scenario({**read_json(annotation / f"{prefix}scene.json"), "tracks": []})
        labels = read_json(annotation / f"{prefix}labels.json")
        if name == "fog":
            labels["events"][0]["trajectory"] = read_json(DATA / "fog.manual-trace.json")[
                "tracks"
            ][0]["observations"]
        variants = {key: [] for key in (*transforms, "fused")}
        start = perf_counter()
        with open_video(video) as (cap, fps):
            for frame in decoded_frames(cap, strict_length=True):
                boxes = {key: detect(transform(frame)) for key, transform in transforms.items()}
                for key, values in boxes.items():
                    variants[key].append(values)
                variants["fused"].append(
                    _suppress([b for row in boxes.values() for b in row], 0.03)
                )
        print(f"{name} {len(variants['raw'])} frames", file=sys.stderr, flush=True)
        results[name] = {
            "video_sha256": sha256(video),
            "fps": fps,
            "elapsed_s": perf_counter() - start,
            "methods": {
                f"{method}/{confidence}": _score(fps, rows, scene, labels, confidence)
                for method, rows in variants.items()
                for confidence in (0.20, 0.12)
            },
        }
    return {
        "rfdetr_sha256": sha256(weights),
        "detector": detector,
        "device": "cuda",
        "cases": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rfdetr_weights", type=Path)
    parser.add_argument("footage", type=Path)
    parser.add_argument("night_negative", type=Path)
    parser.add_argument("--detector", choices=("rfdetr", "rfdetr-large"), default="rfdetr")
    args = parser.parse_args()
    result = run(args.rfdetr_weights, args.footage, args.night_negative, args.detector)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
