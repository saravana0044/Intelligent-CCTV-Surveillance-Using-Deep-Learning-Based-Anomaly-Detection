# Intelligent CCTV Surveillance — Motion-Based Anomaly Detection

A Streamlit application that analyses CCTV-style video and flags frames with
unusual amounts of motion. It uses classic computer-vision techniques —
OpenCV **MOG2 background subtraction** followed by **contour analysis** — to
find moving regions and measure what percentage of the frame is moving.

> **Note on method:** this project detects *unusual motion*; it does not use a
> deep-learning model and does not identify people, objects, or specific
> activities. A frame is flagged when the moving area exceeds a threshold you
> set, so lighting changes, camera shake, or a busy scene can also trigger
> alerts.

## Features

- **Two input modes**
  - Upload a CCTV video file (`.mp4`, `.avi`, `.mov`, `.mkv`)
  - Live webcam monitoring for a chosen duration (5–60 seconds)
- **Adjustable settings** in the sidebar:
  - Motion sensitivity (MOG2 variance threshold)
  - Minimum motion area for a contour to count as movement
  - Alert threshold — motion percentage above which a frame is flagged as
    unusual motion
- **Live dashboard** showing total frames, normal frames, and unusual-motion
  frames, with bounding boxes drawn around moving regions and a
  NORMAL / UNUSUAL MOTION status overlay
- **Security alerts table** recording the time, frame number, and motion
  percentage of flagged frames (sampled periodically during processing)
- **Downloadable CSV alert report** (`cctv_alerts.csv` for uploaded video,
  `webcam_alerts.csv` for webcam monitoring)

## How it works

For each frame (resized to 640×360):

1. MOG2 background subtraction produces a foreground mask of moving pixels.
2. Morphological opening removes small noise from the mask.
3. Contours larger than the minimum motion area are kept as moving regions.
4. The moving area is expressed as a percentage of the frame.
5. If that percentage exceeds the alert threshold, the frame is counted as
   unusual motion and an alert entry is recorded.

## Setup

Requires Python. A webcam is needed only for live monitoring mode.

```bash
git clone https://github.com/saravana0044/Intelligent-CCTV-Surveillance-Using-Deep-Learning-Based-Anomaly-Detection.git
cd Intelligent-CCTV-Surveillance-Using-Deep-Learning-Based-Anomaly-Detection
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run intelligent.py
```

## Usage

1. Choose **Upload CCTV Video** or **Live Webcam** in the sidebar.
2. Adjust the sensitivity, minimum motion area, and alert threshold if
   needed.
3. Upload a video and click **Start Surveillance**, or click **Start Webcam
   Surveillance** for live monitoring.
4. Review the alerts table and download the CSV report if alerts were
   recorded.

## Tech stack

- Python
- OpenCV (MOG2 background subtraction, contour detection)
- Streamlit (web UI)
- NumPy, pandas (alert table and CSV export)

## Project structure

```text
.
├── intelligent.py     # Streamlit app: video/webcam motion analysis
├── requirements.txt
└── README.md
```

## Possible future improvements

- Person/object detection to reduce false alerts from lighting or shadows
- Alert snapshots saved alongside the CSV report
- Email or messaging notifications for flagged events
