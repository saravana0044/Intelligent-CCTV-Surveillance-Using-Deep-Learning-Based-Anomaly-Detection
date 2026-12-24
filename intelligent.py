
import cv2
import streamlit as st
import numpy as np
import pandas as pd
import tempfile
import os
import time
from datetime import datetime

# =====================================
# INTELLIGENT CCTV SURVEILLANCE SYSTEM
# =====================================

st.set_page_config(
    page_title="Intelligent CCTV Surveillance",
    page_icon="📹",
    layout="wide"
)

# Custom design
st.markdown("""
<style>
.main {
    background-color: #101827;
}
h1 {
    color: #38bdf8;
}
.stMetric {
    background-color: #1e293b;
    padding: 15px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

st.title("📹 Intelligent CCTV Surveillance")
st.caption("Motion-Based Anomaly Detection | OpenCV Computer Vision")

st.divider()

# =====================================
# SIDEBAR SETTINGS
# =====================================

st.sidebar.header("⚙️ System Settings")

source = st.sidebar.selectbox(
    "Select CCTV Input",
    ["Upload CCTV Video", "Live Webcam"]
)

motion_threshold = st.sidebar.slider(
    "Motion Sensitivity (MOG2 variance threshold)",
    5, 100, 40,
    help="Lower values make background subtraction more sensitive to motion.",
)

min_area = st.sidebar.slider(
    "Minimum Motion Area",
    100, 5000, 700
)

alert_threshold = st.sidebar.slider(
    "Alert Threshold (%)",
    1, 50, 10
)

# =====================================
# DASHBOARD
# =====================================

col1, col2, col3 = st.columns(3)

total_frames = col1.empty()
normal_frames = col2.empty()
anomaly_frames = col3.empty()

video_display = st.empty()
status_display = st.empty()

# =====================================
# VIDEO PROCESSING FUNCTION
# =====================================

def process_video(cap, max_seconds=None):

    background = cv2.createBackgroundSubtractorMOG2(
        history=300,
        varThreshold=motion_threshold,
        detectShadows=False
    )

    frame_count = 0
    normal_count = 0
    anomaly_count = 0
    alerts = []

    start_time = time.time()

    while cap.isOpened():

        if max_seconds is not None:
            if time.time() - start_time >= max_seconds:
                break

        ret, frame = cap.read()

        if not ret:
            break

        frame_count += 1

        # Resize video
        frame = cv2.resize(frame, (640, 360))

        # Background subtraction
        mask = background.apply(frame)

        # Remove noise
        kernel = np.ones((5, 5), np.uint8)

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            kernel
        )

        # Find motion areas
        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        motion_area = 0
        detected_objects = []

        for contour in contours:

            area = cv2.contourArea(contour)

            if area > min_area:

                x, y, w, h = cv2.boundingRect(contour)

                motion_area += area

                detected_objects.append((x, y, w, h))

        # Calculate motion percentage
        frame_area = frame.shape[0] * frame.shape[1]

        motion_percentage = (
            motion_area / frame_area
        ) * 100

        # Detect unusual motion
        if motion_percentage > alert_threshold:

            anomaly_count += 1

            status = "UNUSUAL MOTION DETECTED"
            color = (0, 0, 255)

            # Store alert
            if frame_count % 15 == 0:

                alerts.append({
                    "Time": datetime.now().strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),
                    "Frame": frame_count,
                    "Motion (%)": round(
                        motion_percentage, 2
                    ),
                    "Status": status
                })

        else:

            normal_count += 1

            status = "NORMAL ACTIVITY"
            color = (0, 255, 0)

        # Draw detection boxes
        for x, y, w, h in detected_objects:

            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                color,
                2
            )

        # Add status text
        cv2.putText(
            frame,
            status,
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )

        cv2.putText(
            frame,
            f"Motion: {motion_percentage:.2f}%",
            (15, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        # Display metrics
        total_frames.metric(
            "Total Frames", frame_count
        )

        normal_frames.metric(
            "Normal Frames", normal_count
        )

        anomaly_frames.metric(
            "Unusual Motion Frames", anomaly_count
        )

        if status != "NORMAL ACTIVITY":
            status_display.warning(status)
        else:
            status_display.success(status)

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        video_display.image(
            rgb_frame,
            channels="RGB",
            use_container_width=True
        )

        time.sleep(0.01)

    cap.release()

    return pd.DataFrame(alerts), frame_count, normal_count, anomaly_count


# =====================================
# VIDEO UPLOAD MODE
# =====================================

if source == "Upload CCTV Video":

    uploaded_file = st.file_uploader(
        "Upload CCTV Video",
        type=["mp4", "avi", "mov", "mkv"]
    )

    if uploaded_file is not None:

        st.video(uploaded_file)

        if st.button("▶ Start Surveillance", type="primary"):

            suffix = os.path.splitext(uploaded_file.name)[1] or ".mp4"
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=suffix
            ) as temp_file:

                uploaded_file.seek(0)
                temp_file.write(
                    uploaded_file.read()
                )

                temp_path = temp_file.name

            cap = cv2.VideoCapture(temp_path)

            if not cap.isOpened():

                st.error("Unable to open video.")

            else:

                with st.spinner("Analyzing CCTV footage..."):

                    alerts, total, normal, anomaly = (
                        process_video(cap)
                    )

                st.success("Video Analysis Completed!")

                if not alerts.empty:

                    st.subheader("🚨 Security Alerts")

                    st.dataframe(
                        alerts,
                        use_container_width=True
                    )

                    csv_data = alerts.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        "Download Alert Report",
                        csv_data,
                        "cctv_alerts.csv",
                        "text/csv"
                    )

                else:

                    st.info(
                        "No unusual motion alerts recorded."
                    )

                st.write("### Final Analysis")

                st.write(f"Total Frames: {total}")
                st.write(f"Normal Frames: {normal}")
                st.write(f"Unusual Motion Frames: {anomaly}")

            if os.path.exists(temp_path):
                os.remove(temp_path)


# =====================================
# LIVE WEBCAM MODE
# =====================================

else:

    st.info(
        "Connect your webcam before starting surveillance."
    )

    duration = st.sidebar.slider(
        "Webcam Monitoring Duration (seconds)",
        5, 60, 15
    )

    if st.button("📹 Start Webcam Surveillance",
                 type="primary"):

        cap = cv2.VideoCapture(0)

        if not cap.isOpened():

            st.error(
                "Webcam not found. Check camera connection."
            )

        else:

            st.warning(
                "Webcam monitoring started."
            )

            with st.spinner("Monitoring webcam..."):

                alerts, total, normal, anomaly = (
                    process_video(
                        cap,
                        max_seconds=duration
                    )
                )

            st.success("Webcam monitoring completed.")

            if not alerts.empty:

                st.subheader("🚨 Webcam Security Alerts")

                st.dataframe(
                    alerts,
                    use_container_width=True
                )

                csv_data = alerts.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    "Download Webcam Alert Report",
                    csv_data,
                    "webcam_alerts.csv",
                    "text/csv"
                )

            else:

                st.info(
                    "No unusual motion alerts recorded."
                )

            st.write("### Final Analysis")
            st.write(f"Total Frames: {total}")
            st.write(f"Normal Frames: {normal}")
            st.write(f"Unusual Motion Frames: {anomaly}")

# =====================================
# FOOTER
# =====================================

st.divider()

st.caption(
    "Intelligent CCTV Surveillance System | "
    "Python + OpenCV | Academic Computer Vision Project"
)
