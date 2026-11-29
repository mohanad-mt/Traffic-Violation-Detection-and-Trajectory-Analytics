"""Fetch and inspect public footage and labels for road-event validation."""

import argparse
import base64
import csv
import json
import subprocess
from collections import Counter
from hashlib import md5
from pathlib import Path

ZENODO = "https://zenodo.org/records/14041920/files/rlr_occasions.mp4?download=1"
ZENODO_MD5 = "b8cdcc48799eb04df21bff98a33788e5"
OTA_REVISION = "a850526f75efb820361b552c1409c3dd0c78a75c"
OTA = f"https://huggingface.co/datasets/starwit/overhead-traffic-anomalies/resolve/{OTA_REVISION}"
SCENES = ("MononElmStreetNB", "RangelineS116thSt", "RangelineSMedicalDr")
WINDOW_PAD_MS = 4000


def fetch(url: str, destination: Path) -> None:
    if destination.is_file():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_suffix(f"{destination.suffix}.part")
    subprocess.run(
        [
            "curl",
            "--fail",
            "--location",
            "--silent",
            "--show-error",
            "--retry",
            "3",
            "--retry-all-errors",
            "--connect-timeout",
            "15",
            "--max-time",
            "140",
            "--retry-max-time",
            "280",
            "--output",
            str(part),
            url,
        ],
        check=True,
    )
    part.replace(destination)


def red_report(output: Path, preview: bool) -> dict:
    import cv2

    video = output / "rlr_occasions.mp4"
    fetch(ZENODO, video)
    with video.open("rb") as stream:
        digest = md5(usedforsecurity=False)
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != ZENODO_MD5:
        raise ValueError(f"checksum mismatch: {video}")

    capture = cv2.VideoCapture(str(video))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not capture.isOpened() or not fps or not frames:
            raise ValueError(f"could not decode {video}")
        if preview:
            print_previews(capture, fps, frames)
        return {
            "dataset": "Tiago Silva, Dataset for Traffic Evaluation",
            "doi": "10.5281/zenodo.14041920",
            "bytes": video.stat().st_size,
            "md5": digest.hexdigest(),
            "fps": fps,
            "frames": frames,
            "duration_s": frames / fps,
            "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        }
    finally:
        capture.release()


def print_previews(capture, fps: float, frames: int) -> None:
    import cv2
    import numpy as np

    indexes = np.linspace(0, frames - 1, 24, dtype=int).tolist()
    for start in range(0, len(indexes), 8):
        parts = []
        for index in indexes[start : start + 8]:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"could not decode frame {index}")
            thumbnail = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
            cv2.putText(
                thumbnail,
                f"{index / fps:.2f}s",
                (6, 19),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 220, 255),
                2,
            )
            parts.append(thumbnail)
        sheet = np.vstack([np.hstack(parts[:4]), np.hstack(parts[4:])])
        ok, encoded = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 55])
        if not ok:
            raise ValueError("could not encode preview")
        print(f"RED_PREVIEW_{start // 8}={base64.b64encode(encoded).decode('ascii')}")


def ota_report(scene: str, output: Path) -> dict:
    endpoint = f"{OTA}/{scene}/testdata"
    folder = output / scene
    labels_file = folder / "anomaly-labels.csv"
    index_file = folder / "index.csv"
    fetch(f"{endpoint}/anomaly-labels.csv", labels_file)
    fetch(f"{endpoint}/index.csv", index_file)
    with labels_file.open(newline="", encoding="utf-8-sig") as stream:
        labels = list(csv.DictReader(stream))
    counts = Counter(int(row["label"]) for row in labels)
    events = [
        {
            "object_id": row["object_id"],
            "label": int(row["label"]),
            "start_ms": int(float(row["start_timestamp"])),
            "end_ms": int(float(row["end_timestamp"])),
            "frames_in_window": 0,
            "shards": set(),
        }
        for row in labels
        if int(row["label"]) in (22, 23, 25)
    ]
    with index_file.open(newline="", encoding="utf-8-sig") as stream:
        rows = csv.DictReader(stream)
        required = {"timestamp_utc_ms", "shard"}
        if not required.issubset(rows.fieldnames or []):
            raise ValueError(f"{index_file}: unexpected fields {rows.fieldnames}")
        for row in rows:
            timestamp = int(row["timestamp_utc_ms"])
            for event in events:
                if (
                    event["start_ms"] - WINDOW_PAD_MS
                    <= timestamp
                    <= event["end_ms"] + WINDOW_PAD_MS
                ):
                    event["frames_in_window"] += 1
                    event["shards"].add(row["shard"])
    for event in events:
        event["shards"] = sorted(event["shards"])
    return {
        "scene": scene,
        "revision": OTA_REVISION,
        "rows": len(labels),
        "wrong_way_22": counts[22],
        "wrong_way_23": counts[23],
        "breakdown_25": counts[25],
        "events": events,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("red", *SCENES))
    parser.add_argument("output", type=Path)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    report = (
        red_report(args.output, args.preview)
        if args.source == "red"
        else ota_report(args.source, args.output)
    )
    print(f"DATA_REPORT={json.dumps(report)}")


if __name__ == "__main__":
    main()
