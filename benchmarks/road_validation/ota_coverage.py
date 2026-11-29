"""Check detector coverage against reference tracks on OTA wrong-way vehicles."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import ijson

from benchmarks.assets import fetch as fetch_weights
from benchmarks.road_validation.public_data import OTA, SCENES, fetch
from traffic_trajectory.detection import clahe_preprocessor, make_detector
from traffic_trajectory.geometry import VehicleBox

SAMPLE_FRACTIONS = (0.1, 0.3, 0.5, 0.7, 0.9)


def references(scene: str, root: Path) -> list[dict]:
    endpoint = f"{OTA}/{scene}/testdata"
    source = root / "object_detections.json"
    fetch(f"{endpoint}/object_detections.json", source)
    labels_path = root / "anomaly-labels.csv"
    with labels_path.open(newline="", encoding="utf-8-sig") as stream:
        labels = [
            row for row in csv.DictReader(stream) if int(row["label"]) in (22, 23)
        ]
    targets = {
        row["object_id"]: (
            int(float(row["start_timestamp"])),
            int(float(row["end_timestamp"])),
        )
        for row in labels
    }
    samples = {key: [None] * len(SAMPLE_FRACTIONS) for key in targets}
    if not targets:
        return []

    with source.open("rb") as stream:
        for frame in ijson.items(stream, "item", use_float=True):
            time = int(frame["timestamp"])
            for detection in frame["detections"]:
                key = detection["object_id"]
                if key not in targets:
                    continue
                start, end = targets[key]
                if not start <= time <= end:
                    continue
                filename = Path(frame["frame_key"]).stem + ".jpg"
                path = root / "frames" / Path(frame["shard"]).stem / filename
                if not path.is_file():
                    continue
                for i, fraction in enumerate(SAMPLE_FRACTIONS):
                    error = abs(time - (start + fraction * (end - start)))
                    old = samples[key][i]
                    if old is None or error < old[0]:
                        samples[key][i] = (error, time, path, tuple(detection["boundingbox"]))
    return [
        {
            "label": int(row["label"]),
            "object_id": key,
            "frames": sorted({sample[1:] for sample in samples[key] if sample is not None}),
        }
        for row in labels
        if (key := row["object_id"]) in samples
    ]


def overlap(box: VehicleBox, truth: tuple[float, float, float, float]) -> float:
    ax, ay, bx, by = truth
    width = min(bx, box.x + box.width) - max(ax, box.x)
    height = min(by, box.y + box.height) - max(ay, box.y)
    if width <= 0 or height <= 0:
        return 0.0
    intersection = width * height
    return intersection / (
        (bx - ax) * (by - ay) + box.width * box.height - intersection
    )


def measure(scene: str, data: Path) -> dict:
    cv2.setNumThreads(4)
    events = references(scene, data / scene)
    weights = fetch_weights("rfdetr-small", data)
    detector = make_detector("rfdetr", weights, 0.20, 0.03, device="cpu")
    enhance = clahe_preprocessor()
    counts = []
    for event in events:
        frames = event.pop("frames")
        count = {"raw_above_start": 0, "raw_above_floor": 0, "clahe_above_start": 0}
        for _, file, box in frames:
            image = cv2.imread(str(file))
            if image is None:
                raise ValueError(f"could not decode {file}")
            height, width = image.shape[:2]
            x1, y1, x2, y2 = box
            truth = (x1 * width, y1 * height, x2 * width, y2 * height)
            raw = detector.predict_boxes(image)
            enhanced = detector.predict_boxes(enhance(image))
            count["raw_above_floor"] += any(overlap(item, truth) >= 0.50 for item in raw)
            count["raw_above_start"] += any(
                item.score > 0.20 and overlap(item, truth) >= 0.50 for item in raw
            )
            count["clahe_above_start"] += any(
                item.score > 0.20 and overlap(item, truth) >= 0.50 for item in enhanced
            )
        counts.append({**event, "samples": len(frames), **count})
    return {"scene": scene, "reference_iou": 0.50, "events": counts}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=SCENES)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    print(f"OTA_COVERAGE={json.dumps(measure(args.scene, args.data))}")


if __name__ == "__main__":
    main()
