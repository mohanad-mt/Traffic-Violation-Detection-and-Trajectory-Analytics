"""Compare detectors on prepared road validation clips with the same ByteTrack and rules.

Use the clips and labels from the road validation, night transfer, and nighttime
recipes. Name the night extracts red-night.avi and night-negative.avi.
The asset names and checkpoint hashes are listed in MODELS.
"""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from time import perf_counter

import cv2
import torch

from benchmarks.assets import sha256
from benchmarks.road_validation.compare import DATA, Case, cases, replay
from traffic_trajectory.detection import make_detector
from traffic_trajectory.geometry import VehicleBox
from traffic_trajectory.video import decoded_frames, open_video

CACHE_FLOOR = 0.03

MODELS = {
    "yolo11m": (
        "yolo11m-ultralytics.pt",
        "d5ffc1a674953a08e11a8d21e022781b1b23a19b730afc309290bd9fb5305b95",
    ),
    "yolox-s": (
        "yolox-s.onnx",
        "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
    ),
    "rfdetr-small": (
        "rf-detr-small.pth",
        "d81979a9213a2109345158ce9232668df4c1ae52e9b8db3f2ec0a8cbad959b33",
    ),
}


def test_cases(clips: Path) -> tuple[Case, ...]:
    night = DATA.parent / "night_transfer"
    return (
        *cases(clips, clips / "night-negative.avi"),
        Case(
            "red-night",
            clips / "red-night.avi",
            DATA / "red.night.scene.json",
            DATA / "red.night.labels.json",
            0.5,
            12.0,
        ),
        *(
            Case(
                name,
                clips / f"{name}.avi",
                night / f"{name}.scene.json",
                night / f"{name}.labels.json",
                1.0,
                12.0,
            )
            for name in ("camera-1", "camera-2")
        ),
    )


def stock_detector(checkpoint):
    from ultralytics import YOLO

    model = YOLO(checkpoint)
    classes = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

    def predict(frame):
        result = model.predict(
            frame,
            imgsz=640,
            conf=CACHE_FLOOR,
            iou=0.7,
            classes=list(classes),
            rect=True,
            device="cpu",
            verbose=False,
        )[0].boxes
        return [
            VehicleBox(x, y, right - x, bottom - y, score, classes[int(label)])
            for x, y, right, bottom, score, label in result.data.tolist()
            if right > x and bottom > y
        ]

    return predict


def run(model_name: str, assets: Path, clips: Path, selected: list[str] | None) -> dict:
    name, expected = MODELS[model_name]
    checkpoint = assets / name
    digest = sha256(checkpoint)
    if digest != expected:
        raise ValueError(f"unexpected checkpoint hash: {checkpoint}")
    if model_name == "yolo11m":
        predict = stock_detector(checkpoint)
    else:
        backend = {"yolox-s": "yolox", "rfdetr-small": "rfdetr"}[model_name]
        predict = make_detector(backend, checkpoint, CACHE_FLOOR, device="cpu").predict_boxes
    report = {
        "model": model_name,
        "weights_sha256": digest,
        "device": "CPU",
        "cpu_threads": torch.get_num_threads(),
        "runtime": {k: version(k) for k in ("torch", "opencv-python", "trackers", "ultralytics")},
        "cases": {},
    }
    for case in test_cases(clips):
        if selected and case.name not in selected:
            continue
        if not case.video.is_file():
            raise FileNotFoundError(case.video)
        detections, inference_ms = [], []
        with open_video(case.video) as (capture, fps):
            for frame in decoded_frames(capture, strict_length=True):
                if not detections:
                    for _ in range(3):
                        predict(frame)
                start = perf_counter()
                detections.append(predict(frame))
                inference_ms.append((perf_counter() - start) * 1000)
        report["cases"][case.name] = {
            "video_sha256": sha256(case.video),
            "frames": len(detections),
            "fps": fps,
            "mean_detector_ms": mean(inference_ms),
            "runs": {
                key: replay(case, fps, detections, "bytetrack", start, continuation)
                for key, start, continuation in [
                    ("fixed", 0.20, 0.03),
                    ("clip35_thresholds", 0.30, 0.10),
                ]
            },
        }
        result = report["cases"][case.name]["runs"]["fixed"]["overall"]
        print(f"{model_name} {case.name} {len(detections)} frames {result}", flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--clips", type=Path, required=True)
    parser.add_argument(
        "--cases", nargs="+", choices=[case.name for case in test_cases(Path("."))]
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(4)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    metrics = run(args.model, args.assets, args.clips, args.cases)
    args.output.write_text(json.dumps(metrics, indent=2) + "\n")
