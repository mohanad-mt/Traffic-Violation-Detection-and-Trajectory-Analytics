import argparse
import json
import sys
from dataclasses import asdict, replace
from math import isfinite
from pathlib import Path

from .detector import detect_events
from .scenario import parse_scenario, track_record


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect candidate events from tracks or video.")
    parser.add_argument("scenario", help="Path to a scenario JSON file, or - to read from stdin")
    parser.add_argument("--video", type=Path, help="Video file")
    parser.add_argument(
        "--timestamp-source",
        choices=("fps", "pts"),
        default="fps",
        help="Use frame index and FPS, or decoded presentation timestamps",
    )
    parser.add_argument(
        "--strict-video", action="store_true", help="Check the declared frame count"
    )
    parser.add_argument(
        "--stream-events", action="store_true", help="Write each confirmed event as a JSON line"
    )
    detector_args = parser.add_mutually_exclusive_group()
    detector_args.add_argument("--background", type=Path, help="Empty-road reference image")
    detector_args.add_argument(
        "--model", type=Path, help="Local model weights or checkpoint directory"
    )
    parser.add_argument(
        "--detector", choices=("yolox", "rtdetr", "rfdetr", "rfdetr-large"), default="yolox"
    )
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default="cpu", help="Neural inference device"
    )
    parser.add_argument(
        "--yolox-input-color",
        choices=("rgb", "bgr"),
        default="rgb",
        help="Use bgr for upstream YOLOX exports and rgb for OpenCV Zoo",
    )
    parser.add_argument(
        "--confidence", type=float, default=0.35, help="Detector score cutoff for starting a track"
    )
    parser.add_argument(
        "--continuation-confidence",
        type=float,
        help="Lower detector cutoff for extending existing tracks",
    )
    parser.add_argument(
        "--detection-roi",
        nargs=4,
        type=int,
        metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
        help="Run the detector on a rectangle in video pixels",
    )
    parser.add_argument(
        "--detection-tile-size",
        type=int,
        help="Also run the detector on overlapping square crops of this size in pixels",
    )
    parser.add_argument(
        "--tile-confidence", type=float, help="Additional minimum score for crop boxes"
    )
    parser.add_argument(
        "--clahe", action="store_true", help="Enhance local luminance contrast before detection"
    )
    parser.add_argument("--min-blob-area-px", type=int, default=100, help="Foreground area cutoff")
    parser.add_argument(
        "--track-distance-px", type=float, default=24, help="Point tracker distance gate"
    )
    parser.add_argument("--tracker", choices=("point", "bytetrack", "ocsort"), default="point")
    parser.add_argument(
        "--include-tracks", action="store_true", help="Include trajectory histories"
    )
    parser.add_argument(
        "--include-ground-tracks",
        action="store_true",
        help="Project tracks using the scene's ground_plane calibration",
    )
    args = parser.parse_args()
    if args.video is None and args.timestamp_source != "fps":
        parser.error("--timestamp-source pts requires --video")
    if args.video is None and (args.strict_video or args.stream_events):
        parser.error("--strict-video and --stream-events require --video")
    if args.stream_events and (args.include_tracks or args.include_ground_tracks):
        parser.error("--stream-events cannot include full trajectory histories")
    if args.tracker != "point" and args.model is None:
        parser.error("box tracking requires --model")
    if args.model is None and (args.device != "cpu" or args.yolox_input_color != "rgb"):
        parser.error("--device cuda and --yolox-input-color bgr require --model")
    if args.detector != "yolox" and (args.model is None or args.yolox_input_color != "rgb"):
        parser.error(f"--detector {args.detector} requires --model and uses RGB inputs")
    if args.continuation_confidence is not None:
        if args.model is None:
            parser.error("--continuation-confidence requires --model")
        if not 0 < args.continuation_confidence <= args.confidence:
            parser.error("--continuation-confidence must be positive and at most --confidence")
    if args.detection_roi is not None and args.model is None:
        parser.error("--detection-roi requires --model")
    if args.clahe and (args.video is None or args.model is None):
        parser.error("--clahe requires --video and --model")
    if args.detection_tile_size is not None:
        if args.model is None:
            parser.error("--detection-tile-size requires --model")
        if args.detection_tile_size <= 0:
            parser.error("--detection-tile-size must be positive")
    if args.tile_confidence is not None:
        if args.detection_tile_size is None:
            parser.error("--tile-confidence requires --detection-tile-size")
        if not 0 < args.tile_confidence < 1:
            parser.error("--tile-confidence must be between 0 and 1")

    try:
        if args.scenario == "-":
            payload = json.load(sys.stdin.buffer)
        else:
            payload = json.loads(Path(args.scenario).read_text(encoding="utf-8"))
        if args.video is None:
            if args.background is not None or args.model is not None:
                raise ValueError("--background and --model require --video")
            scenario = parse_scenario(payload)
        else:
            if not isinstance(payload, dict) or "tracks" in payload:
                raise ValueError("video scenario must be an object without a tracks field")
            if args.background is None and args.model is None:
                raise ValueError("--video requires either --background or --model")
            if not 0 < args.confidence < 1:
                raise ValueError("--confidence must be between 0 and 1")
            if args.min_blob_area_px <= 0:
                raise ValueError("--min-blob-area-px must be positive")
            if not isfinite(args.track_distance_px) or args.track_distance_px <= 0:
                raise ValueError("--track-distance-px must be finite and positive")
            scenario = parse_scenario({**payload, "tracks": []})
            try:
                import cv2

                from .detection import clahe_preprocessor, make_detector
                from .video import foreground_detector, stream_video_events, track_video
            except ImportError as error:
                raise ValueError("video mode requires requirements-video.txt") from error
            try:
                if args.model is not None:
                    roi = tuple(args.detection_roi) if args.detection_roi is not None else None
                    predictor = make_detector(
                        args.detector,
                        args.model,
                        args.confidence,
                        args.continuation_confidence,
                        roi,
                        tile_size=args.detection_tile_size,
                        tile_confidence=args.tile_confidence,
                        device=args.device,
                        input_color=args.yolox_input_color,
                    )
                    if args.clahe:
                        enhance = clahe_preprocessor()

                        def detect(frame):
                            return predictor(enhance(frame))
                    else:
                        detect = predictor
                else:
                    detect = foreground_detector(args.background, args.min_blob_area_px)
                if args.stream_events:
                    for event in stream_video_events(
                        args.video,
                        detect,
                        scenario,
                        args.track_distance_px,
                        tracker_name=args.tracker,
                        confidence=args.confidence,
                        strict_length=args.strict_video,
                        timestamp_source=args.timestamp_source,
                    ):
                        print(json.dumps(asdict(event)), flush=True)
                    return
                tracks = track_video(
                    args.video,
                    detect,
                    scenario.thresholds.max_gap_s,
                    args.track_distance_px,
                    tracker_name=args.tracker,
                    confidence=args.confidence,
                    strict_length=args.strict_video,
                    timestamp_source=args.timestamp_source,
                )
            except cv2.error as error:
                raise ValueError(f"OpenCV could not process the input: {error}") from error
            scenario = replace(scenario, tracks=tracks)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    output = {"events": [asdict(event) for event in detect_events(scenario)]}
    if args.timestamp_source == "pts":
        output["timestamp_source"] = "pts"
    if args.include_tracks:
        output["tracks"] = [track_record(track) for track in scenario.tracks]
    if args.include_ground_tracks:
        from .trajectory import project_track

        if scenario.ground_plane is None:
            parser.error("--include-ground-tracks requires a ground_plane in the scene")
        output["ground_tracks"] = {
            "unit": scenario.ground_plane.unit,
            "tracks": [
                {
                    "id": track.id,
                    "observations": list(
                        project_track(track, scenario.ground_plane, scenario.thresholds.max_gap_s)
                    ),
                }
                for track in scenario.tracks
            ],
        }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
