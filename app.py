import os
import cv2
import sys
from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename
from ultralytics import YOLO

from accident_engine import AADSPipeline

# Ensure local SORT package is available for fallback tracking.
sort_dir = os.path.abspath("sort")
if sort_dir not in sys.path:
    sys.path.insert(0, sort_dir)

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Runtime tuning
DEFAULT_TRACKER_BACKEND = os.getenv("AADS_TRACKER_BACKEND", "deepsort")
DETECTION_CONFIDENCE = float(os.getenv("AADS_CONF", "0.2"))
FRAME_SKIP = int(os.getenv("AADS_FRAME_SKIP", "2"))
TARGET_WIDTH = int(os.getenv("AADS_TARGET_WIDTH", "960"))
SCORE_THRESHOLD_NORM = float(os.getenv("AADS_SCORE_THR_NORM", "0.7"))

# Example default road ROI polygon. Tune per camera view.
ROI_POINTS = [(180, 160), (780, 160), (940, 540), (40, 540)]

try:
    MODEL = YOLO("yolov8n.pt")
except Exception as exc:
    raise RuntimeError(f"Failed to load YOLO model at startup: {exc}")


def process_video(video_path, tracker_backend=DEFAULT_TRACKER_BACKEND):
    pipeline = AADSPipeline(
        model=MODEL,
        tracker_backend=tracker_backend,
        conf_threshold=DETECTION_CONFIDENCE,
        frame_skip=FRAME_SKIP,
        target_width=TARGET_WIDTH,
        persistence_frames=3,
        accident_score_threshold_norm=SCORE_THRESHOLD_NORM,
        roi_points=ROI_POINTS,
    )

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {"status": "error", "error": "Could not open video file."}

    frame_idx = 0
    frames_analyzed = 0
    frames_triggered = []
    involved_ids = set()
    max_score_norm = 0.0
    overall_status = "Normal"
    status_rank = {"Normal": 0, "Uncertain": 1, "Suspicious": 2, "Accident": 3}
    uncertain_frames = []
    last_confidence = 0.0
    fps_avg_runtime = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        result = pipeline.process_frame(frame, frame_idx)

        if result["skipped"]:
            continue

        frames_analyzed += 1
        if result["analysis"]["score_norm_by_id"]:
            frame_peak = max(result["analysis"]["score_norm_by_id"].values())
            max_score_norm = max(max_score_norm, frame_peak)
        event_state = result["event_state"]
        frame_status = event_state.get("status", "Normal")
        if status_rank.get(frame_status, 0) > status_rank.get(overall_status, 0):
            overall_status = frame_status
        last_confidence = float(event_state.get("confidence", 0.0))

        if event_state.get("uncertain_ids"):
            uncertain_frames.append(frame_idx)

        fps_avg_runtime = float(result.get("fps_avg", fps_avg_runtime))

        if event_state["accident_in_frame"]:
            frames_triggered.append(frame_idx)
            involved_ids.update(event_state["alert_ids"])

    cap.release()

    events = pipeline.get_events(finalize=True)

    return {
        "status": "success",
        "tracker_backend": pipeline.tracker.backend,
        "accident_detected": len(events) > 0,
        "status": overall_status,
        "confidence": float(max(last_confidence, max_score_norm)),
        "uncertain": len(uncertain_frames) > 0,
        "uncertain_frames": uncertain_frames,
        "total_frames_read": frame_idx,
        "total_frames_analyzed": frames_analyzed,
        "fps_avg": fps_avg_runtime,
        "max_score_norm": float(max_score_norm),
        "score_threshold_norm": float(SCORE_THRESHOLD_NORM),
        "accident_triggers": {
            "involved_vehicle_ids": sorted(involved_ids),
            "triggered_at_frames": frames_triggered,
        },
        "event_timeline": events,
        "event_clips": pipeline.get_saved_event_clips(),
    }


@app.route("/analyze", methods=["POST"])
def analyze_video():
    if "video" not in request.files:
        return jsonify({"error": "No 'video' file uploaded. Provide form-data key named 'video'."}), 400

    file = request.files["video"]
    if not file.filename:
        return jsonify({"error": "No selected file"}), 400

    tracker_backend = request.form.get("tracker", DEFAULT_TRACKER_BACKEND).strip().lower()
    if tracker_backend not in {"sort", "deepsort"}:
        return jsonify({"error": "Invalid tracker. Use 'sort' or 'deepsort'."}), 400

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    try:
        print(f"[*] Analyzing video: {filename} | tracker={tracker_backend}")
        result = process_video(filepath, tracker_backend=tracker_backend)
        return jsonify(result), 200 if result.get("status") == "success" else 500
    except Exception as exc:
        return jsonify({"status": "error", "error": f"Failed to process video: {exc}"}), 500
    finally:
        if os.path.exists(filepath):
            os.remove(filepath)


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("AADS FLASK API STARTED")
    print("=" * 60)
    print("POST /analyze")
    print("form-data: video=@your_video.mp4")
    print("optional form-data: tracker=sort|deepsort")
    print("=" * 60 + "\n")

    app.run(host="127.0.0.1", port=5000, debug=False)
