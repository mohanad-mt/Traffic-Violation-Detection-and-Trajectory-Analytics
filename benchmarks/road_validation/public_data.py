"""Fetch and inspect public footage and labels for road-event validation."""

import argparse
import base64
import csv
import json
import subprocess
import tarfile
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

    windows = (
        (51, 52, 53, 53.5, 54, 54.5, 55, 56),
        (104, 105, 106, 107, 107.5, 108, 108.5, 109),
        (120, 121, 122, 123, 123.5, 124, 124.5, 125),
    )
    for group, times in enumerate(windows):
        parts = []
        for seconds in times:
            index = round(seconds * fps)
            if index >= frames:
                raise ValueError(f"preview time outside video: {seconds}")
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"could not decode frame {index}")
            thumbnail = cv2.resize(frame, (480, 270), interpolation=cv2.INTER_AREA)
            cv2.line(thumbnail, (270, 151), (402, 146), (255, 180, 60), 1)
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
        print(f"RED_PREVIEW_{group}={base64.b64encode(encoded).decode('ascii')}")


def ota_report(scene: str, output: Path, fetch_frames: bool) -> dict:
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
    selected = {event["object_id"]: set() for event in events}
    with index_file.open(newline="", encoding="utf-8-sig") as stream:
        rows = csv.DictReader(stream)
        required = {"timestamp_utc_ms", "shard", "filename"}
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
                    shard = Path(row["shard"]).name
                    event["shards"].add(shard)
                    key = Path(row["filename"]).stem + ".jpg"
                    selected[event["object_id"]].add((shard, key))
    if fetch_frames:
        decoded = extract_frames(endpoint, folder, selected)
        for event in events:
            event["verified_jpegs"] = len(decoded & selected[event["object_id"]])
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


def extract_frames(
    endpoint: str,
    output: Path,
    selected: dict[str, set[tuple[str, str]]],
) -> set[tuple[str, str]]:
    wanted_by_shard: dict[str, set[str]] = {}
    for matches in selected.values():
        for shard, key in matches:
            wanted_by_shard.setdefault(shard, set()).add(key)

    decoded = set()
    for shard, wanted in sorted(wanted_by_shard.items()):
        if not shard.startswith("frames-") or not shard.endswith(".tar"):
            raise ValueError(f"unexpected frame shard name: {shard}")
        archive_path = output / "shards" / shard
        fetch(f"{endpoint}/frames_shards/{shard}", archive_path)
        frames_dir = output / "frames" / Path(shard).stem
        frames_dir.mkdir(parents=True, exist_ok=True)
        pending = wanted.copy()
        with tarfile.open(archive_path, mode="r|*") as archive:
            for member in archive:
                key = Path(member.name).name
                if not member.isfile() or key not in pending:
                    continue
                with archive.extractfile(member) as stream:
                    data = stream.read()
                if not data.startswith(bytes.fromhex("ffd8")) or not data.endswith(
                    bytes.fromhex("ffd9")
                ):
                    raise ValueError(f"invalid JPEG: {shard}/{key}")
                (frames_dir / key).write_bytes(data)
                pending.remove(key)
                decoded.add((shard, key))
                if not pending:
                    break
        if pending:
            raise ValueError(f"{shard}: missing {len(pending)} indexed frames")
        size = archive_path.stat().st_size
        print(f"VERIFIED_SHARD={shard} extracted={len(wanted)} bytes={size}")
    return decoded


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("red", *SCENES))
    parser.add_argument("output", type=Path)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--fetch-frames", action="store_true")
    args = parser.parse_args()
    report = (
        red_report(args.output, args.preview)
        if args.source == "red"
        else ota_report(args.source, args.output, args.fetch_frames)
    )
    print(f"DATA_REPORT={json.dumps(report)}")


if __name__ == "__main__":
    main()
