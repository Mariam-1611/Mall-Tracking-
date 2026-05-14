"""
Person Detection & Tracking Pipeline
=====================================
Method     : Transfer Learning
Detector   : YOLOv8n (Ultralytics) — pretrained on COCO
Tracker    : ByteTrack (built-in to Ultralytics)
Video I/O  : OpenCV

Usage:
    pip install ultralytics opencv-python
    python tracker.py --input mall_video.mp4 --output output_tracked.mp4

Requirements:
    ultralytics >= 8.0
    opencv-python >= 4.8
"""

import cv2
import argparse
import time
from ultralytics import YOLO
from collections import defaultdict

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
PERSON_CLASS_ID   = 0        # COCO class index for "person"
CONF_THRESHOLD    = 0.4      # Minimum detection confidence
IOU_THRESHOLD     = 0.5      # NMS IoU threshold
BOX_COLOR         = (0, 200, 100)   # BGR green for bounding box
ID_COLOR          = (255, 255, 255) # White for ID text
TRAIL_COLOR       = (0, 165, 255)   # Orange for movement trails
TRAIL_LENGTH      = 30       # Number of past positions to draw
FONT              = cv2.FONT_HERSHEY_SIMPLEX


def draw_box(frame, x1, y1, x2, y2, track_id, conf):
    """Draw bounding box, ID label, and confidence on frame."""
    # Box
    cv2.rectangle(frame, (x1, y1), (x2, y2), BOX_COLOR, 2)

    # Label background
    label = f"ID:{track_id}  {conf:.2f}"
    (tw, th), _ = cv2.getTextSize(label, FONT, 0.55, 1)
    cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), BOX_COLOR, -1)

    # Label text
    cv2.putText(frame, label, (x1 + 2, y1 - 4),
                FONT, 0.55, ID_COLOR, 1, cv2.LINE_AA)


def draw_trail(frame, trail):
    """Draw movement trail as fading dots."""
    for i in range(1, len(trail)):
        alpha = i / len(trail)
        thickness = max(1, int(3 * alpha))
        cv2.line(frame, trail[i - 1], trail[i], TRAIL_COLOR, thickness)


def draw_overlay(frame, fps, person_count, frame_num):
    """Draw HUD: FPS, count, frame number."""
    h, w = frame.shape[:2]

    # Semi-transparent top bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 50), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    cv2.putText(frame, f"FPS: {fps:.1f}", (12, 32),
                FONT, 0.75, (100, 255, 100), 2, cv2.LINE_AA)
    cv2.putText(frame, f"Persons: {person_count}", (160, 32),
                FONT, 0.75, (100, 200, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, f"Frame: {frame_num}", (w - 180, 32),
                FONT, 0.65, (200, 200, 200), 1, cv2.LINE_AA)

    # Watermark
    cv2.putText(frame, "YOLOv8 + ByteTrack", (12, h - 12),
                FONT, 0.45, (180, 180, 180), 1, cv2.LINE_AA)


def run_pipeline(input_path: str, output_path: str, show: bool = False):
    """Full detection + tracking pipeline."""

    # ── Load model ──────────────────────────────────────────────────────────
    print("[INFO] Loading YOLOv8n model...")
    model = YOLO("yolov8n.pt")   # auto-downloads on first run (~6 MB)

    # ── Open video ──────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {input_path}")

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"[INFO] Input  : {input_path}  ({width}x{height} @ {fps_in:.1f} fps, {total} frames)")
    print(f"[INFO] Output : {output_path}")

    # ── Writer ───────────────────────────────────────────────────────────────
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out    = cv2.VideoWriter(output_path, fourcc, fps_in, (width, height))

    # ── State ────────────────────────────────────────────────────────────────
    trails        = defaultdict(list)   # track_id → list of (cx, cy)
    frame_idx     = 0
    fps_display   = 0.0
    fps_alpha     = 0.1                 # EMA smoothing
    perf_log      = []                  # (frame_idx, fps, n_persons)

    print("[INFO] Processing frames...\n")

    while True:
        t0 = time.perf_counter()
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1

        # ── Run YOLOv8 + ByteTrack ───────────────────────────────────────────
        results = model.track(
            frame,
            persist    = True,          # maintain tracker state across calls
            tracker    = "bytetrack.yaml",
            classes    = [PERSON_CLASS_ID],
            conf       = CONF_THRESHOLD,
            iou        = IOU_THRESHOLD,
            verbose    = False,
        )

        boxes   = results[0].boxes
        n_persons = 0

        if boxes is not None and boxes.id is not None:
            xyxy       = boxes.xyxy.cpu().numpy().astype(int)
            track_ids  = boxes.id.cpu().numpy().astype(int)
            confs      = boxes.conf.cpu().numpy()
            n_persons  = len(track_ids)

            for (x1, y1, x2, y2), tid, conf in zip(xyxy, track_ids, confs):
                draw_box(frame, x1, y1, x2, y2, tid, conf)

                # Update trail with box centre
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                trails[tid].append((cx, cy))
                if len(trails[tid]) > TRAIL_LENGTH:
                    trails[tid].pop(0)
                draw_trail(frame, trails[tid])

        # ── FPS (EMA) ────────────────────────────────────────────────────────
        dt = time.perf_counter() - t0
        fps_display = (1 - fps_alpha) * fps_display + fps_alpha * (1.0 / max(dt, 1e-6))

        draw_overlay(frame, fps_display, n_persons, frame_idx)

        out.write(frame)
        perf_log.append((frame_idx, fps_display, n_persons))

        if show:
            cv2.imshow("Person Tracker", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        if frame_idx % 50 == 0:
            pct = frame_idx / max(total, 1) * 100
            print(f"  Frame {frame_idx:>5}/{total}  ({pct:5.1f}%)  "
                  f"FPS: {fps_display:5.1f}  Persons: {n_persons}")

    # ── Cleanup ──────────────────────────────────────────────────────────────
    cap.release()
    out.release()
    if show:
        cv2.destroyAllWindows()

    # ── Summary ──────────────────────────────────────────────────────────────
    avg_fps     = sum(r[1] for r in perf_log) / max(len(perf_log), 1)
    avg_persons = sum(r[2] for r in perf_log) / max(len(perf_log), 1)
    max_persons = max((r[2] for r in perf_log), default=0)

    print("\n" + "=" * 50)
    print("  PIPELINE SUMMARY")
    print("=" * 50)
    print(f"  Frames processed : {frame_idx}")
    print(f"  Avg processing FPS: {avg_fps:.1f}")
    print(f"  Avg persons/frame : {avg_persons:.1f}")
    print(f"  Max persons/frame : {max_persons}")
    print(f"  Output saved to   : {output_path}")
    print("=" * 50)

    return perf_log


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Person Detection & Tracking — YOLOv8 + ByteTrack")
    parser.add_argument("--input",  required=True,                    help="Path to input video file")
    parser.add_argument("--output", default="output_tracked.mp4",     help="Path to output video file")
    parser.add_argument("--show",   action="store_true",              help="Display video while processing")
    args = parser.parse_args()

    run_pipeline(args.input, args.output, show=args.show)
