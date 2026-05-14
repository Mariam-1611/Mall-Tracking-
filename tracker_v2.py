"""
Person Detection & Tracking Pipeline  — v2 (Dense Crowd Fix)
=============================================================
Changes from v1:
  - Model   : yolov8n → yolov8m  (much better at small/occluded people)
  - imgsz   : default 640 → 1280  (higher res catches small distant people)
  - conf    : 0.40 → 0.25         (catch more true detections in crowd)
  - iou     : 0.50 → 0.45         (tighter NMS for densely packed people)
  - Unique color per track ID     (easier to distinguish many boxes)

Usage:
    pip install ultralytics opencv-python
    python tracker_v2.py --input mall_video.mp4 --output output_v2.mp4

Note: yolov8m is ~50 MB and downloads automatically on first run.
      Higher imgsz means slower processing — expected ~5-8 FPS on CPU.
"""

import cv2
import argparse
import time
from ultralytics import YOLO
from collections import defaultdict

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
MODEL_NAME      = "yolov8m.pt"   # medium model — much better for crowds
PERSON_CLASS_ID = 0
CONF_THRESHOLD  = 0.25           # lower = more detections caught
IOU_THRESHOLD   = 0.45
IMG_SIZE        = 1280           # higher resolution = better small person detection
TRAIL_LENGTH    = 25
FONT            = cv2.FONT_HERSHEY_SIMPLEX


def id_to_color(track_id: int):
    """Generate a unique, vivid BGR color per track ID."""
    palette = [
        (0, 255, 80),    (0, 200, 255),  (255, 80, 0),   (255, 0, 160),
        (80, 255, 255),  (255, 200, 0),  (120, 0, 255),  (0, 255, 180),
        (255, 100, 100), (100, 255, 100),(100, 100, 255), (255, 180, 0),
        (0, 180, 255),   (180, 0, 255),  (255, 0, 80),   (0, 255, 120),
    ]
    return palette[track_id % len(palette)]


def draw_box(frame, x1, y1, x2, y2, track_id, conf):
    color = id_to_color(track_id)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    label = f"ID:{track_id} {conf:.2f}"
    (tw, th), _ = cv2.getTextSize(label, FONT, 0.5, 1)
    cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
    cv2.putText(frame, label, (x1 + 2, y1 - 3), FONT, 0.5,
                (0, 0, 0), 1, cv2.LINE_AA)


def draw_trail(frame, trail, track_id):
    color = id_to_color(track_id)
    for i in range(1, len(trail)):
        alpha = i / len(trail)
        t = max(1, int(3 * alpha))
        cv2.line(frame, trail[i - 1], trail[i], color, t)


def draw_overlay(frame, fps, person_count, frame_num):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 50), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
    cv2.putText(frame, f"FPS: {fps:.1f}",        (12, 33), FONT, 0.75, (80, 255, 80),  2, cv2.LINE_AA)
    cv2.putText(frame, f"Persons: {person_count}",(160, 33), FONT, 0.75, (80, 200, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, f"Frame: {frame_num}",    (w - 180, 33), FONT, 0.65, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(frame, "YOLOv8m + ByteTrack | Dense Crowd Mode",
                (12, h - 12), FONT, 0.42, (180, 180, 180), 1, cv2.LINE_AA)


def run_pipeline(input_path: str, output_path: str, show: bool = False):
    print(f"[INFO] Loading {MODEL_NAME} ...")
    model = YOLO(MODEL_NAME)

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open: {input_path}")

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"[INFO] Input  : {input_path}  ({width}x{height} @ {fps_in:.1f} fps, {total} frames)")
    print(f"[INFO] Output : {output_path}")
    print(f"[INFO] Settings: conf={CONF_THRESHOLD}, iou={IOU_THRESHOLD}, imgsz={IMG_SIZE}\n")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out    = cv2.VideoWriter(output_path, fourcc, fps_in, (width, height))

    trails      = defaultdict(list)
    frame_idx   = 0
    fps_display = 0.0
    fps_alpha   = 0.1
    perf_log    = []

    while True:
        t0 = time.perf_counter()
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        results = model.track(
            frame,
            persist   = True,
            tracker   = "bytetrack.yaml",
            classes   = [PERSON_CLASS_ID],
            conf      = CONF_THRESHOLD,
            iou       = IOU_THRESHOLD,
            imgsz     = IMG_SIZE,
            verbose   = False,
        )

        boxes     = results[0].boxes
        n_persons = 0

        if boxes is not None and boxes.id is not None:
            xyxy      = boxes.xyxy.cpu().numpy().astype(int)
            track_ids = boxes.id.cpu().numpy().astype(int)
            confs     = boxes.conf.cpu().numpy()
            n_persons = len(track_ids)

            for (x1, y1, x2, y2), tid, conf in zip(xyxy, track_ids, confs):
                draw_box(frame, x1, y1, x2, y2, tid, conf)
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                trails[tid].append((cx, cy))
                if len(trails[tid]) > TRAIL_LENGTH:
                    trails[tid].pop(0)
                draw_trail(frame, trails[tid], tid)

        dt          = time.perf_counter() - t0
        fps_display = (1 - fps_alpha) * fps_display + fps_alpha * (1.0 / max(dt, 1e-6))

        draw_overlay(frame, fps_display, n_persons, frame_idx)
        out.write(frame)
        perf_log.append((frame_idx, fps_display, n_persons))

        if show:
            cv2.imshow("Tracker v2", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        if frame_idx % 30 == 0:
            pct = frame_idx / max(total, 1) * 100
            print(f"  Frame {frame_idx:>5}/{total} ({pct:5.1f}%)  "
                  f"FPS: {fps_display:5.1f}  Persons: {n_persons}")

    cap.release()
    out.release()
    if show:
        cv2.destroyAllWindows()

    avg_fps     = sum(r[1] for r in perf_log) / max(len(perf_log), 1)
    avg_persons = sum(r[2] for r in perf_log) / max(len(perf_log), 1)
    max_persons = max((r[2] for r in perf_log), default=0)

    print("\n" + "=" * 55)
    print("  PIPELINE SUMMARY  (v2 — Dense Crowd Mode)")
    print("=" * 55)
    print(f"  Model             : {MODEL_NAME}")
    print(f"  Image size        : {IMG_SIZE}")
    print(f"  Conf threshold    : {CONF_THRESHOLD}")
    print(f"  Frames processed  : {frame_idx}")
    print(f"  Avg FPS           : {avg_fps:.1f}")
    print(f"  Avg persons/frame : {avg_persons:.1f}")
    print(f"  Max persons/frame : {max_persons}")
    print(f"  Output saved to   : {output_path}")
    print("=" * 55)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  required=True)
    parser.add_argument("--output", default="output_v2.mp4")
    parser.add_argument("--show",   action="store_true")
    args = parser.parse_args()

    run_pipeline(args.input, args.output, show=args.show)
