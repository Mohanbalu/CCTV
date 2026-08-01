import os
import cv2
import sys
import glob
import re
from ultralytics import YOLO

from accident_engine import AADSPipeline, open_video_writer, prepare_video_frame_for_writer, safe_destroy_all_windows

sort_dir = os.path.abspath("sort")
if sort_dir not in sys.path:
    sys.path.insert(0, sort_dir)

INPUT_DIR = os.path.join("dataset", "tunnel_simulated")
OUTPUT_VIDEO = "step6_accident_result.mp4"
DETECTION_CONFIDENCE = 0.2
ROI_POINTS = [(180, 160), (780, 160), (940, 540), (40, 540)]


def get_frame_sequence(base_dir):
    all_files = glob.glob(os.path.join(base_dir, "**", "*.[jp][pn][g]"), recursive=True)
    sequences = {}
    for f in all_files:
        basename = os.path.basename(f)
        match = re.match(r"(.*_)(\d+)\.(jpg|png|jpeg)$", basename, re.IGNORECASE)
        if match:
            prefix, num, _ = match.groups()
            sequences.setdefault(prefix, []).append((int(num), f))

    if not sequences:
        return []

    best_prefix = max(sequences, key=lambda k: len(sequences[k]))
    return [p for _, p in sorted(sequences[best_prefix], key=lambda x: x[0])]


def run_accident_detection():
    print("\n" + "=" * 60)
    print("STEP 6: ACCIDENT DETECTION (HYBRID SCORING + TIMELINE)")
    print("=" * 60)

    frames = get_frame_sequence(INPUT_DIR)
    if not frames:
        print("[!] No frame sequence found.")
        return

    model = YOLO("yolov8n.pt")
    pipeline = AADSPipeline(
        model=model,
        tracker_backend="deepsort",
        conf_threshold=DETECTION_CONFIDENCE,
        frame_skip=1,
        target_width=960,
        persistence_frames=3,
        accident_score_threshold_norm=0.7,
        roi_points=ROI_POINTS,
    )

    sample = cv2.imread(frames[0])
    processed = pipeline.preprocess_frame(sample)
    h, w = processed.shape[:2]
    out = open_video_writer(OUTPUT_VIDEO, 8.0, w, h)
    written_frames = 0

    try:
        for idx, frame_path in enumerate(frames, start=1):
            frame = cv2.imread(frame_path)
            if frame is None:
                continue

            result = pipeline.process_frame(frame, idx)
            vis = result["visualized_frame"]

            event_state = result["event_state"]
            if event_state["accident_in_frame"]:
                ids = event_state["alert_ids"]
                print(f"    [!] Frame {idx}: Accident alert IDs={ids}")

            vis = prepare_video_frame_for_writer(vis, w, h)
            out.write(vis)
            written_frames += 1
            print(f"[VIDEO] Written Frames={written_frames}")

            if idx % 10 == 0:
                print(f"    -> Processed {idx}/{len(frames)}")
    finally:
        out.release()
        safe_destroy_all_windows()

    print(f"[VIDEO] Output Size = {os.path.getsize(OUTPUT_VIDEO)/1024/1024:.2f} MB")

    final_events = pipeline.get_events(finalize=True)
    print("\n[✓] STEP 6 complete")
    print(f"    Output video: {OUTPUT_VIDEO}")
    print(f"    Event timeline count: {len(final_events)}")
    for event in final_events:
        print(
            "    Event #{event_id}: start={start_frame}, peak={peak_frame}, end={end_frame}, "
            "vehicles={involved_vehicle_ids}, peak_score_norm={peak_score_norm:.2f}".format(**event)
        )


if __name__ == "__main__":
    run_accident_detection()
