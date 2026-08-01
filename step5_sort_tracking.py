import os
import cv2
import sys
import glob
import re
from ultralytics import YOLO

from accident_engine import AADSPipeline, open_video_writer, prepare_video_frame_for_writer, safe_destroy_all_windows

# Add SORT local repo to Python path for fallback tracker backend.
sort_dir = os.path.abspath("sort")
if sort_dir not in sys.path:
    sys.path.insert(0, sort_dir)

INPUT_DIR = os.path.join("dataset", "tunnel_simulated")
OUTPUT_VIDEO = "step5_tracking_result.mp4"
DETECTION_CONFIDENCE = 0.2
ROI_POINTS = [(180, 160), (780, 160), (940, 540), (40, 540)]


def get_frame_sequence(base_dir):
    print(f"[*] Analyzing {base_dir} to extract a frame sequence...")
    all_files = glob.glob(os.path.join(base_dir, "**", "*.[jp][pn][g]"), recursive=True)

    sequences = {}
    for f in all_files:
        basename = os.path.basename(f)
        match = re.match(r"(.*_)(\d+)\.(jpg|png|jpeg)$", basename, re.IGNORECASE)
        if match:
            prefix, num, _ = match.groups()
            sequences.setdefault(prefix, []).append((int(num), f))

    if not sequences:
        print("[!] No numbered sequence found. Falling back to sorted first 60 images.")
        all_files.sort()
        return all_files[:60]

    best_prefix = max(sequences, key=lambda k: len(sequences[k]))
    frames = [p for _, p in sorted(sequences[best_prefix], key=lambda x: x[0])]
    print(f"[✓] Sequence selected: {best_prefix}* with {len(frames)} frames")
    return frames


def run_tracking():
    print("\n" + "=" * 60)
    print("STEP 5: TRACKING PIPELINE (STABILIZED IDS + TRAJECTORY)")
    print("=" * 60)

    frames = get_frame_sequence(INPUT_DIR)
    if not frames:
        print("[!] No frames found.")
        return

    model = YOLO("yolov8n.pt")
    pipeline = AADSPipeline(
        model=model,
        tracker_backend="deepsort",
        conf_threshold=DETECTION_CONFIDENCE,
        frame_skip=2,
        target_width=960,
        roi_points=ROI_POINTS,
    )

    first = cv2.imread(frames[0])
    if first is None:
        print("[!] Failed to read first frame.")
        return
    first_out = pipeline.preprocess_frame(first)
    h, w = first_out.shape[:2]

    out = open_video_writer(OUTPUT_VIDEO, 8.0, w, h)
    written_frames = 0

    print(f"[*] Writing output to {OUTPUT_VIDEO}...")
    try:
        for idx, frame_path in enumerate(frames, start=1):
            frame = cv2.imread(frame_path)
            if frame is None:
                continue

            result = pipeline.process_frame(frame, idx)
            vis = result["visualized_frame"]

            meta = f"Frame:{idx}/{len(frames)} Tracks:{len(result['analysis']['active_ids'])} Skip:{result['skipped']}"
            cv2.putText(vis, meta, (15, vis.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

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
    print("\n[✓] STEP 5 complete: tracking video generated.")


if __name__ == "__main__":
    run_tracking()
