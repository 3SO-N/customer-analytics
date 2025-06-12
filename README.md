# Customer Analytics System — Real-Time Demographic Intelligence

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![YOLOv8](https://img.shields.io/badge/YOLOv8-ultralytics_8.2.103-orange)
![DeepFace](https://img.shields.io/badge/DeepFace-0.0.93-green)
![OpenCV](https://img.shields.io/badge/OpenCV-4.9.0-red?logo=opencv)
![Real--Time](https://img.shields.io/badge/Processing-Real--Time-brightgreen)
![Retail Analytics](https://img.shields.io/badge/Domain-Retail_Analytics-blueviolet)

---

## Overview

Modern retail stores generate a continuous stream of foot traffic, yet most businesses have no structured way to understand who their customers are — their age, gender, how long they spend in different zones, or which areas attract the most attention.

This system addresses that gap. It processes a live webcam feed or recorded video from an in-store camera and produces, in real time, a rich profile of customer activity: who is in the store, demographic breakdowns, dwell time per visitor, and spatial heatmaps of high-traffic zones.

A produce or grocery store, for example, can use this data to make evidence-based decisions about shelf placement, staffing hours, promotional targeting, and store layout — replacing guesswork with measurable intelligence.

---

## Multi-Agent Architecture

The system is organized as a sequential pipeline of specialized agents. Each agent has a single responsibility and communicates only with its neighbors in the chain.

```
Webcam / Video File
        |
        v
 VideoCaptureAgent       -- reads frames from camera (index 0) or a video file
        |
        v
  DetectionAgent         -- runs YOLO11n to detect all persons in each frame
        |                   (class 0, confidence threshold >= 0.4)
        v
 DemographicsAgent       -- crops the upper 40% of each bounding box (face region)
        |                   and calls DeepFace.analyze() for age + gender
        |                   (runs every 10 frames to control CPU/GPU load)
        v
   HeatmapAgent          -- accumulates (cx, cy) person centers across all frames
        |                   using a float32 accumulator + Gaussian blur + JET colormap
        v
   ReportAgent           -- tracks unique visitor IDs, age buckets, gender counts,
        |                   first/last seen timestamps, and dwell time per person
        v
   OutputAgent           -- draws annotated bounding boxes and demographic labels
                            on each frame, writes the session video (MP4),
                            and saves all outputs on exit
```

**Key design decisions:**
- DeepFace inference is rate-limited to every 10th frame per detection to keep the pipeline real-time on consumer hardware.
- The heatmap accumulator dynamically resizes if the video resolution changes mid-session.
- All agents are gracefully degraded — if a camera is unavailable or DeepFace cannot detect a face, the pipeline continues without crashing.

---

## Analytics Output

At the end of each session, the system writes the following to `outputs/`:

| Output | Path | Description |
|---|---|---|
| Annotated video | `outputs/videos/session_<timestamp>.mp4` | Full session recording with bounding boxes, gender color coding, age, and per-frame person count |
| Heatmap image | `outputs/heatmaps/heatmap_<timestamp>.png` | JET colormap heatmap showing spatial density of all detected persons across the session |
| Visitor CSV | `outputs/reports/report_<timestamp>.csv` | One row per tracked visitor: `track_id`, `first_seen`, `last_seen`, `dwell_seconds`, `age`, `gender`, `confidence` |
| Analytics chart | `outputs/reports/report_<timestamp>_chart.png` | Side-by-side bar chart (age distribution by decade) and pie chart (gender ratio) |
| Session log | `logs/session_<timestamp>.log` | Timestamped debug and info log for the full session |

**Session summary printed to console on exit:**
```
--- Session Summary ---
Total Visitors   : 47
Gender Breakdown : {'Male': 28, 'Female': 16, 'Unknown': 3}
Avg Dwell Time   : 38.4 seconds
Session Duration : 612.0 seconds
```

**Age groups tracked:** 0-9, 10-19, 20-29, 30-39, 40-49, 50-59, 60+

**Gender color coding in live view:**
- Blue bounding box — Male
- Red bounding box — Female
- Gray bounding box — Unknown (face not detected or low confidence)

---

## How to Run

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run with default webcam (camera index 0)

```bash
python src/main.py
```

Press `Q` in the display window to stop the session and save all outputs.

### Run with a video file

```bash
python src/main.py --source path/to/store_footage.mp4
```

### Run smoke test (no camera required)

Verifies all six agents initialize and behave correctly using synthetic dummy frames:

```bash
python src/main.py --test
```

### Optional: change log verbosity

```bash
python src/main.py --log-level DEBUG
```

---

## Project Structure

```
CustomerAnalytics/
├── src/
│   ├── main.py              # Entry point — argument parsing, pipeline orchestration
│   ├── video_capture.py     # VideoCaptureAgent — OpenCV VideoCapture wrapper
│   ├── detection.py         # DetectionAgent — YOLO11n person detection
│   ├── demographics.py      # DemographicsAgent — DeepFace age/gender analysis
│   ├── heatmap.py           # HeatmapAgent — Gaussian heatmap accumulation
│   ├── report.py            # ReportAgent — visitor stats, CSV + chart export
│   ├── output_display.py    # OutputAgent — frame annotation, video writer, display
│   └── utils.py             # Shared helpers: logging setup, directory creation
├── outputs/
│   ├── videos/              # Annotated session recordings (.mp4)
│   ├── heatmaps/            # Spatial heatmap images (.png)
│   └── reports/             # CSV visitor logs and analytics charts (.png)
├── logs/                    # Per-session log files
├── yolo11n.pt               # YOLO11 nano model weights
└── requirements.txt
```

---

## Tech Stack

| Component | Library | Version |
|---|---|---|
| Language | Python | 3.11 |
| Person detection | Ultralytics YOLO | 8.2.103 |
| Demographic analysis | DeepFace | 0.0.93 |
| Computer vision / video I/O | OpenCV | 4.9.0 |
| Numerical accumulation | NumPy | 1.26.4 |
| Data export | Pandas | 2.2.2 |
| Chart generation | Matplotlib | 3.9.0 |

The YOLO11 nano model (`yolo11n.pt`) is used for its balance of inference speed and accuracy on CPU. DeepFace runs with `enforce_detection=False` to handle partial or low-resolution face crops robustly without raising exceptions.
