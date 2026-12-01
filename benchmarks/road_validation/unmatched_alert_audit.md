# Unmatched alerts in the detector comparison

The eight-clip CPU run used ByteTrack with a 0.20 track-start threshold and a 0.03 continuation threshold. I reran the ten relevant model and clip pairs and checked the resulting events against the original scores. I inspected the source video and the emitted track at each unmatched alert. Times below are relative to the prepared clips. [Detector comparison](../runs/stock-yolo11m-pipeline.json)

| Detector and clip | Track | Estimated onset | Confirmation | Finding |
| --- | --- | ---: | ---: | --- |
| YOLO11m, night red light | vehicle-2 | 1.961 s | 2.20 s | Second alert for the same car. The car and truck boxes coincided and seeded two IDs. |
| YOLOX-S, highway stop | vehicle-18 | 7.333 s | 10.40 s | Correct stopped car. The onset was 2.333 s after the 5.0 s reference and outside the 1 s tolerance. |
| YOLOX-S, highway stop | vehicle-28 | 15.867 s | 18.93 s | Repeat alert for the same stopped car after the track split. |
| RF-DETR-S, highway stop | vehicle-37 | 3.867 s | 6.933 s | Correct stopped car. The onset was 1.133 s before the 5.0 s reference and outside the 1 s tolerance. |
| RF-DETR-S, night wrong-way camera 1 | vehicle-2 | 3.733 s | 5.067 s | Correct vehicle. The onset was 1.733 s after the 2.0 s reference. Three of four trajectory points were within 12 px. |
| RF-DETR-S, shadow | vehicle-23 | 1.20 s | 4.267 s | False stop. The box settled on a fixed median-side feature while the labeled vehicle passed elsewhere. |
| RF-DETR-S, night wrong-way camera 2 | vehicle-2 | 3.20 s | 6.267 s | False stop. The box stayed on roadside background at the left frame edge while the labeled vehicle moved across the far end of the road. |

The highway stop labels provide a rounded source timestamp. The source video later boxes the stopped car at about (200, 80) in prepared-frame pixels. The three unmatched highway alerts used that same location. The first YOLOX-S stationary run ended at 12.80 s after the box drifted, and the next sustained run started at 15.87 s under a new ID. For night camera 1, evaluating the unchanged prediction at a two-second tolerance matched it to the same reference track. The benchmark continues to use its original windows. [NJIT highway stop timing](https://web.njit.edu/~cliu/NJDOT/stopped-veh/stopped-veh.txt) · [NJIT wrong-way timing](https://web.njit.edu/~cliu/NJDOT/wrong-way/wrong-way.txt)

## YOLO11m duplicate

The raw boxes attached to `vehicle-0` and `vehicle-2` were classified as car and truck at 1.5, 1.9 and 2.0 s. Their IoUs were 0.9912, 0.9850 and 0.9908. The short track crossed the line but covered only one of the four hand-traced positions, so the evaluator counted it as an unmatched alert. A replay of the cached boxes using the existing class-agnostic suppression helper at IoU 0.70 removed the second alert and kept the matched alert at 2.10 s. This was a one-clip diagnostic. [Night crossing label](red.night.labels.json) · [Suppression helper](../../traffic_trajectory/detection.py)

## YOLO11m misses

At the 0.03 detector floor, YOLO11m had zero nearby boxes across the 15 traced fog and nighttime wrong-way samples. It also had zero nearby boxes in four sampled frames of the shadowed wrong-way vehicle and zero frames with a box bottom center within 4 px of the annotated highway stop location over the 120 frames from the reference onset onward. The audit points to missing detections for these clips. The baseline scores still measure timely alerts under the shared settings. [Trace sample results](../runs/stock-yolo11m-pipeline.json)
