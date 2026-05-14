# 🎯 Person Detection & Tracking — YOLOv8 + ByteTrack

A computer vision pipeline that detects and tracks people across video frames using **Transfer Learning** (YOLOv8 + ByteTrack). This project was developed as part of the Computer Vision course at **Zewail City of Science and Technology**.

---

## 📽️ Demo

**Input:** Westfield shopping mall — crowded indoor scene (2560×1440, 30.5 fps, 954 frames)

| Version | Model | Avg Persons/Frame | Avg FPS |
|---------|-------|:-----------------:|:-------:|
| v1 (Baseline) | YOLOv8n | 3.0 | 10.0 |
| v2 (Dense Crowd) | YOLOv8m | **43.5** | 1.3 |

---

## 🗂️ Repository Structure

```
person-detection-tracking/
│
├── tracker.py            # v1 — Baseline pipeline (YOLOv8n)
├── tracker_v2.py         # v2 — Dense Crowd pipeline (YOLOv8m)
├── extract_frames.py     # Utility: extract frames from output video
│
├── frames/               # Sample output frames (auto-created)
├── requirements.txt      # Python dependencies
└── README.md
```

---

## ⚙️ Setup

```bash
# 1. Create and activate conda environment
conda create -n object_tracking
conda activate object_tracking

# 2. Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Usage

### Run v1 — Baseline
```bash
python tracker.py --input mall_video.mp4 --output output_v1.mp4
```

### Run v2 — Dense Crowd (recommended)
```bash
python tracker_v2.py --input mall_video.mp4 --output output_v2.mp4
```

### Extract frames for inspection
```bash
python extract_frames.py --input output_v2.mp4 --n 20
```

---

## 🔬 Method: Transfer Learning

### Detection — YOLOv8
YOLOv8 (You Only Look Once v8) is a pretrained deep learning model from Ultralytics, trained on the **COCO dataset** (80 object classes). We use it in **inference mode only** — no training from scratch. We filter detections to class `0` (person) only.

### Tracking — ByteTrack
ByteTrack maintains persistent IDs across frames by associating detections using **IoU overlap + Kalman filter motion prediction**. Its key advantage: it uses **both high and low confidence detections**, making it robust for partially occluded people in dense crowds.

---

## 📊 Version Comparison

| Parameter | v1 (Baseline) | v2 (Dense Crowd) | Why it matters |
|-----------|:---:|:---:|---|
| Model | `yolov8n` (6.2 MB) | `yolov8m` (49.7 MB) | Medium model has 3× more parameters |
| Image size | 640 px | 1280 px | Higher res catches small/distant people |
| Confidence threshold | 0.40 | 0.25 | Lower = more true detections in crowd |
| IoU (NMS) | 0.50 | 0.45 | Less aggressive suppression when packed |
| Box colors | Single green | Unique per track ID | 16-color palette, easier to distinguish |
| **Avg persons/frame** | **3.0** | **43.5** | **14.5× improvement** |
| **Avg FPS** | **10.0** | **1.3** | Speed/accuracy tradeoff |
| Max persons/frame | 10 | 57 | — |

---

## 🧠 Pipeline Flow

```
Input Video
    │
    ▼
[Frame Read — OpenCV]
    │
    ▼
[YOLOv8 Detection]
  - Class filter: person only
  - Conf threshold applied
  - NMS with IoU threshold
    │
    ▼
[ByteTrack Association]
  - Match detections to existing tracks via IoU
  - Kalman filter predicts positions for occluded IDs
  - New IDs assigned to unmatched detections
    │
    ▼
[Visualization]
  - Colored bounding box per track ID
  - ID label + confidence score
  - Movement trail (last 25 positions)
  - HUD: FPS, person count, frame number
    │
    ▼
Output Video
```

---

## 📈 Results

- **Video:** Westfield Mall, London — 954 frames @ 2560×1440
- **v1:** Detected only isolated/prominent people (avg 3/frame) due to small model and high confidence threshold
- **v2:** Detected 38–57 people per frame consistently across the entire scene
- **Tracking stability:** Core IDs (e.g. ID:1, ID:4, ID:7, ID:13) persisted for hundreds of frames
- **High ID numbers** (e.g. ID:1932) reflect total unique tracklets created — expected in a busy 954-frame scene with constant occlusion

---

## ⚠️ Limitations

- Processing speed on CPU: ~1.3 FPS (v2) — GPU recommended for real-time use
- Upper background region has fewer detections (people are <15 px tall, heavily occluded by railing)
- ID switches occur when two people overlap and separate — inherent to any tracker without ReID

---

## 🛠️ Requirements

```
ultralytics>=8.0
opencv-python>=4.8
```

---

## 📚 References

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [ByteTrack: Multi-Object Tracking by Associating Every Detection Box](https://arxiv.org/abs/2110.06864)
- Video source: [Pexels — George Morina](https://www.pexels.com/video/high-angle-view-of-a-crowded-shopping-mall-15007111/) (free, royalty-free)
