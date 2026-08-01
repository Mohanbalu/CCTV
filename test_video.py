import os
import cv2
import sys
import numpy as np
from ultralytics import YOLO

from accident_engine import AADSPipeline, open_video_writer, prepare_video_frame_for_writer, safe_destroy_all_windows

# Ensure local SORT package is available for fallback tracker backend.
sort_dir = os.path.abspath("sort")
if sort_dir not in sys.path:
    sys.path.insert(0, sort_dir)

input_video = r"C:\Users\mohan\OneDrive\Desktop\Projects\CCTV\video.mp4"
output_video = r"C:\Users\mohan\OneDrive\Desktop\Projects\CCTV\test_output.mp4"

DETECTION_CONFIDENCE = 0.2
EVAL_MODE = "balanced"
EVAL_FPS = 12
FRAME_SKIP = 2
TARGET_WIDTH = 640
ROI_POINTS = [(180, 160), (780, 160), (940, 540), (40, 540)]
TRACKER_BACKEND = "deepsort"


def main():
    model = YOLO("yolov8n.pt")
    preset = AADSPipeline.get_preset_config(EVAL_MODE, fps=EVAL_FPS)
    pipeline = AADSPipeline(
        model=model,
        tracker_backend=TRACKER_BACKEND,
        conf_threshold=DETECTION_CONFIDENCE,
        frame_skip=FRAME_SKIP,
        target_width=TARGET_WIDTH,
        persistence_frames=3,
        roi_points=ROI_POINTS,
        **preset,
    )

    classifier_model_name = None
    if pipeline.classifier_model is not None:
        classifier_model_name = getattr(pipeline.classifier_model, "model_name", None)
        if classifier_model_name is None:
            classifier_model_name = pipeline.classifier_model.__class__.__name__

    print("[PIPELINE_CONFIG]")
    print(f"threshold={pipeline.accident_score_threshold_norm}")
    print(f"classifier_enabled={pipeline.classifier_enabled}")
    print(f"classifier_model={classifier_model_name}")
    print(f"tracker_backend={pipeline.tracker.backend}")

    cap = cv2.VideoCapture(input_video)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open input video: {input_video}")

    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 20.0

    out = None
    width = None
    height = None
    written_frames = 0

    frame_index = 0
    max_score = 0.0
    timeline_events = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_index += 1
            result = pipeline.process_frame(frame, frame_index)
            visualized_frame = result["visualized_frame"]

            if out is None:
                height, width = visualized_frame.shape[:2]
                if width <= 0 or height <= 0:
                    raise RuntimeError("Processed frame has invalid dimensions.")
                out = open_video_writer(output_video, fps, width, height)

            frame_to_write = prepare_video_frame_for_writer(visualized_frame, width, height)
            frame_to_write = frame_to_write.astype(np.uint8)
            out.write(frame_to_write)
            written_frames += 1
            print(f"[VIDEO] Written Frames={written_frames}")

            analysis = result.get("analysis", {})
            score_values = analysis.get("score_norm_by_id", {})
            if score_values:
                max_score = max(max_score, max(score_values.values()))

            if result.get("event_state", {}).get("accident_in_frame"):
                timeline_events += 1

            if frame_index % 30 == 0:
                print(f"Processed {frame_index} frames")
    finally:
        if out is not None:
            out.release()
        cap.release()
        safe_destroy_all_windows()

    if out is None:
        raise RuntimeError("No frames were written to the output video.")

    print(f"[VIDEO] Output Size = {os.path.getsize(output_video)/1024/1024:.2f} MB")

    events = pipeline.get_events(finalize=True)

    print("Input Video:")
    print(input_video)
    print("Output Video:")
    print(output_video)
    print("Frames Processed:")
    print(frame_index)
    print("Max Score:")
    print(f"{max_score:.3f}")
    print("Timeline Events:")
    print(len(events))


if __name__ == "__main__":
    main()
