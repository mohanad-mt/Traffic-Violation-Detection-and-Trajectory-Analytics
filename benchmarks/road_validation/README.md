# Road validation clips

Each clip has one event in the annotated area. The NJIT timestamps come from the project's detector logs, rounded to whole seconds. For the Zenodo clip, the label is a visual estimate from the sedan crossing the line at about 6.3 s in the source. The overhead signals are red for the full extract.

| Case | Source and extract | SHA-256 |
| --- | --- | --- |
| Wrong way | [NJIT foggy highway clip](https://web.njit.edu/~cliu/NJDOT/wrong-way/wrong_way_cam3.mp4), 0–8 s. [Timestamp log](https://web.njit.edu/~cliu/NJDOT/wrong-way/wrong-way.txt) | `91eea63673d648e42d348204d7bbc831cabe36a80f13675ca853e3c6aedb4588` |
| Wrong way in shadow | [NJIT shadowed highway clip](https://web.njit.edu/~cliu/NJDOT/wrong-way/wrong_way_cam2.mp4), 1–8 s. [Timestamp log](https://web.njit.edu/~cliu/NJDOT/wrong-way/wrong-way.txt) | `b94ca1e81f437c3c98ee50b78066fb378cc7c8e65440aa18f36e90a42e1bbd39` |
| Stopped vehicle | [NJIT highway clip](https://web.njit.edu/~cliu/NJDOT/stopped-veh/CCTV_1-2014-9-4-11-0.mp4), 30–51 s. [Timestamp log](https://web.njit.edu/~cliu/NJDOT/stopped-veh/stopped-veh.txt) | `5126407d4e3de00a22a36abf8a4e4bb5d5252952505c01d763e1a956be43b23f` |
| Red light | [Tiago Silva, Dataset for Traffic Evaluation](https://doi.org/10.5281/zenodo.14041920), `rlr_occasions.mp4`, 4.5–7.8 s | `58b953698121e06c43a4f6398b11bab7485782f8b82c91a556b6d32923d7bd78` |

## Results

| Run | Onset tolerance | Matched | Extra alerts | Notes |
| --- | ---: | ---: | ---: | --- |
| Foggy wrong way, full frame at 0.35 | ±1.0 s | 0/1 | 0 | Only 15 vehicle observations across the clip. |
| Foggy wrong way, crop at 0.08 | ±1.0 s | 0/1 | 0 | 11 observations. The reference vehicle did not yield a usable track. |
| Highway stop, full frame at 0.35 | ±1.0 s | 0/1 | 0 | No stop alert. |
| Highway stop, full frame at 0.08 | ±1.0 s | 1/1 | 1 | The matched alert started at 4.40 s. A second track near the same spot emitted another alert after a gap. |
| Highway stop, full frame at 0.08, 5 s re-alert gap | ±1.0 s | 1/1 | 0 | The earlier alert kept its onset and confirmation times. |
| Highway stop, crop at 0.08 | ±1.0 s | 0/1 | 1 | The single alert started at 2.80 s, 2.20 s before the reference. It matches at ±3.0 s. |
| Highway stop, crop with continuation cutoff 0.08 | ±1.0 s | 0/1 | 0 | No alert at either track-start cutoff, 0.20 or 0.35. |
| Red light, full frame at 0.35 | ±0.5 s | 1/1 | 0 | Estimated crossing at 2.24 s, confirmed at 2.50 s. The label is 1.80 s. |
| Shadowed wrong way, crop at 0.08 | ±1.0 s | 0/1 | 0 | YOLOX-S and YOLOX-M both missed the event. |

The foggy clip had intermittent detections. A contrast trial applied OpenCV CLAHE to the Lab luminance channel with clip limit 2 and 8 × 8 tiles. It produced 22 observations with the original crop and 65 with crop `100 133 202 240`. Both runs missed the reference event. Each clip has one positive, so these scores describe the clips.

## Reproduce

Use the YOLOX-S weights from the [nighttime check](../nighttime/README.md). From the repo root, put the source files next to the commands or replace the input paths.

```sh
python benchmarks/wrong_way/prepare_clip.py wrong_way_cam3.mp4 build/road/wrong.avi --start-frame 0 --source-frames 120
python benchmarks/wrong_way/prepare_clip.py CCTV_1-2014-9-4-11-0.mp4 build/road/stop.avi --start-frame 450 --source-frames 315 --size 320 240
python benchmarks/wrong_way/prepare_clip.py rlr_occasions.mp4 build/road/red.avi --start-frame 135 --source-frames 99 --size 1280 720 --source-fps 30 --stride 3 --resize 480 270

python -m traffic_trajectory benchmarks/road_validation/wrong.scene.json --video build/road/wrong.avi --model object_detection_yolox_2022nov.onnx --confidence 0.08 --detection-roi 78 85 211 240 > build/road/wrong.json
python -m traffic_trajectory benchmarks/road_validation/stop.scene.json --video build/road/stop.avi --model object_detection_yolox_2022nov.onnx --confidence 0.08 > build/road/stop.json
python -m traffic_trajectory benchmarks/road_validation/red.scene.json --video build/road/red.avi --model object_detection_yolox_2022nov.onnx > build/road/red.json

python -m traffic_trajectory.evaluate build/road/wrong.json benchmarks/road_validation/wrong.labels.json --tolerance-s 1
python -m traffic_trajectory.evaluate build/road/stop.json benchmarks/road_validation/stop.labels.json --tolerance-s 1
python -m traffic_trajectory.evaluate build/road/red.json benchmarks/road_validation/red.labels.json --tolerance-s 0.5
```

Omit `--confidence` and `--detection-roi` for the full-frame 0.35 runs. For the highway stop crop, add `--detection-roi 130 25 260 146` to the stop command. Use `--include-tracks` to inspect how long each vehicle track survives.

### Stop re-alert gap

Copy `stop.scene.json` and add `"stopped_realert_gap_s": 5` to its `thresholds`. Repeat the full-frame 0.08 run with that file. The shorter stationary fragment ends at 10.80 s and the next track starts at 15.07 s. Both stay close to the original stop.

### Wrong-way detector checks

The [manual trace](fog.manual-trace.json) uses approximate bottom centers from the footage. Run it through track mode to check the event rule with a continuous path.

```sh
python -m traffic_trajectory benchmarks/road_validation/fog.manual-trace.json > build/road/fog-rule.json
python -m traffic_trajectory.evaluate build/road/fog-rule.json benchmarks/road_validation/wrong.labels.json --tolerance-s 1

python benchmarks/wrong_way/prepare_clip.py wrong_way_cam2.mp4 build/road/shadow.avi --start-frame 15 --source-frames 105
python -m traffic_trajectory benchmarks/road_validation/shadow.scene.json --video build/road/shadow.avi --model object_detection_yolox_2022nov.onnx --confidence 0.08 --detection-roi 35 55 245 240 > build/road/shadow.json
python -m traffic_trajectory.evaluate build/road/shadow.json benchmarks/road_validation/shadow.labels.json --tolerance-s 1
```

The larger model trial used the upstream `yolox_m.onnx` with SHA-256 `21ff6cfdeb53b013bac2249599e55f00bff3cfdfdab37ed7a4620818c1d15b3f`. It expects BGR. The benchmark swapped channels before passing frames to the existing detector, which swaps again for the OpenCV Zoo export. [Upstream weights and preprocessing](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/demo/ONNXRuntime/README.md)

```python
import cv2
from pathlib import Path

from traffic_trajectory.video import track_video
from traffic_trajectory.yolox import YoloXDetector

detector = YoloXDetector(Path("yolox_m.onnx"), 0.08, roi=(35, 55, 245, 240))
tracks = track_video(
    Path("build/road/shadow.avi"),
    lambda frame: detector(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)),
    max_gap_s=0.75,
    max_distance_px=24,
)
```

Use the shadow scene and labels to score those tracks. For the fog runs, use `wrong.avi` with the wrong-way scene and labels. Set `roi=None` for the full frame or `roi=(78, 85, 211, 240)` for the crop.

## Public validation data

The [public validation run](https://github.com/mohanad-mt/Traffic-Violation-Detection-and-Trajectory-Analytics/actions/runs/46256307229) verified and decoded the 178.6 s Zenodo video. The source is an edited compilation. Use uninterrupted extracts and mark the stop line, controlling signal state, and crossing time for each extract. The additional nighttime clip spans 51.6–55.4 s and uses the same reference camera as the daylight clip. Its crossing is estimated visually near 53.6 s. [Night scene](red.night.scene.json) · [Night labels](red.night.labels.json) · [Source and license](https://doi.org/10.5281/zenodo.14041920)

For OTA, the three test label files contain eight wrong-way events and one breakdown event. The downloader joins the labels to the pinned camera indexes with four seconds of padding on each side. This selects nine tar files totaling 2.12 GB. The [acquisition run](https://github.com/mohanad-mt/Traffic-Violation-Detection-and-Trajectory-Analytics/actions/runs/46255812443) verified all 4,658 indexed JPEGs in those windows. [OTA release and attribution](https://huggingface.co/datasets/starwit/overhead-traffic-anomalies/tree/a850526f75efb820361b552c1409c3dd0c78a75c)

```sh
python -m benchmarks.road_validation.public_data red build/public-data
python -m benchmarks.road_validation.public_data MononElmStreetNB build/public-data --fetch-frames
python -m benchmarks.road_validation.public_data RangelineS116thSt build/public-data --fetch-frames
python -m benchmarks.road_validation.public_data RangelineSMedicalDr build/public-data --fetch-frames
```

Install the [detector dependencies](../../README.md#detectors-and-trackers) and `ijson==3.6.0` to run `python -m benchmarks.road_validation.ota_coverage SCENE build/public-data`. This uses the release's reference tracks to choose five frames per wrong-way event. The [workflow](../../.github/workflows/public-data-validation.yml) records the CPU setup for rerunning both experiments, and the [run record](../runs/public-data.json) has the per-clip counts.

RoadTrack's raw-video release uses a separate [author access request](https://docs.google.com/forms/d/e/1FAIpQLSfexdOzSz_kMgp7_ctYRjfPOlfvNVoATGkg9ihLK-YoEvqlZQ/viewform). The authors require a signed data-use agreement, an academic email address, and an affiliation. The released detection-file replay remains reproducible without the raw archive.
