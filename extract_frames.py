"""
Frame Extractor
===============
Extracts evenly-spaced frames from any video for visual inspection.

Usage:
    python extract_frames.py --input output_tracked.mp4 --n 20
    python extract_frames.py --input output_tracked.mp4 --n 20 --out_dir my_frames
"""

import cv2
import os
import argparse


def extract_frames(video_path: str, n_frames: int = 20, out_dir: str = "frames"):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps   = cap.get(cv2.CAP_PROP_FPS)
    w     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"Video  : {video_path}")
    print(f"Frames : {total}  |  FPS: {fps:.1f}  |  Size: {w}x{h}")

    os.makedirs(out_dir, exist_ok=True)

    # Pick evenly-spaced frame indices
    step    = max(1, total // n_frames)
    indices = list(range(0, total, step))[:n_frames]

    saved = 0
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue
        path = os.path.join(out_dir, f"frame_{idx:05d}.jpg")
        cv2.imwrite(path, frame)
        saved += 1
        print(f"  Saved frame {idx:>6}  →  {path}")

    cap.release()
    print(f"\nDone. {saved} frames saved to '{out_dir}/'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",   default="output_tracked.mp4", help="Input video path")
    parser.add_argument("--n",       type=int, default=20,         help="Number of frames to extract")
    parser.add_argument("--out_dir", default="frames",             help="Output folder name")
    args = parser.parse_args()

    extract_frames(args.input, args.n, args.out_dir)
