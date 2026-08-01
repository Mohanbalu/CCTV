import csv
import json
import os
import cv2
import sys
import glob
import re
import time
from ultralytics import YOLO

from accident_engine import AADSPipeline, open_video_writer, prepare_video_frame_for_writer, safe_destroy_all_windows

sort_dir = os.path.abspath("sort")
if sort_dir not in sys.path:
    sys.path.insert(0, sort_dir)

INPUT_DIR = os.path.join("dataset", "extracted")
OUTPUT_VIDEO = "step7_final_output.mp4"
METRICS_JSON = "step7_metrics.json"
GROUND_TRUTH_PATH = "ground_truth_eval.csv"
SCORE_TIMELINE_CSV = "step7_score_timeline.csv"
DETECTION_CONFIDENCE = 0.2
EVAL_MODE = "balanced"
EVAL_FPS = 12
FRAME_SKIP = 2
TARGET_WIDTH = 640

# Example trapezoid road ROI (tune for your camera):
# - Top points near vanishing road center
# - Bottom points near visible road edges
ROI_POINTS = [(180, 160), (780, 160), (940, 540), (40, 540)]


def get_frame_sequence(base_dir):
    all_files = glob.glob(os.path.join(base_dir, "**", "*.[jp][pn][g]"), recursive=True)
    sequences = {}
    for f in all_files:
        basename = os.path.basename(f)
        match = re.match(r"(.*_)(\d+)\.(jpg|png|jpeg)$", basename, re.IGNORECASE)
        if match:
            prefix, num, _ = match.groups()
            parent_key = os.path.relpath(os.path.dirname(f), base_dir)
            sequences.setdefault((parent_key, prefix), []).append((int(num), f))

    if not sequences:
        return []

    best_prefix = max(sequences, key=lambda k: len(sequences[k]))
    return [p for _, p in sorted(sequences[best_prefix], key=lambda x: x[0])]


def infer_frame_label(frame_path):
    parts = [part.lower() for part in frame_path.replace("/", os.sep).split(os.sep)]
    if "accident" in parts:
        return 1
    if "non accident" in parts or "non_accident" in parts or "non-accident" in parts:
        return 0
    return 0


def write_ground_truth_csv(path, frames, labels):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "is_accident"])
        for idx in range(1, len(frames) + 1):
            writer.writerow([idx, 1 if labels.get(idx, False) else 0])


def load_ground_truth(path):
    """
    Supported formats:
    1) CSV with columns: frame,is_accident
    2) JSON object: {"labels": {"1": 0, "2": 1, ...}}
    """
    if not os.path.exists(path):
        return {}

    labels = {}
    if path.lower().endswith(".csv"):
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if not row:
                    continue
                frame_value = (row.get("frame") or "").strip()
                label_value = (row.get("is_accident") or "").strip()
                if not frame_value or not label_value:
                    continue
                try:
                    frame = int(frame_value)
                    labels[frame] = int(label_value) == 1
                except ValueError:
                    continue
    elif path.lower().endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        raw = data.get("labels", {})
        for k, v in raw.items():
            labels[int(k)] = bool(v)

    return labels


def build_ground_truth_from_frames(frames):
    labels = {}
    for idx, frame_path in enumerate(frames, start=1):
        labels[idx] = bool(infer_frame_label(frame_path))
    return labels


def evaluate_predictions(pred_by_frame, gt_by_frame):
    tp = fp = fn = tn = 0

    if not gt_by_frame:
        return {
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "evaluated_frames": 0,
            "note": "Ground-truth file missing or empty.",
        }

    frames = sorted(gt_by_frame.keys())
    for frame_idx in frames:
        pred = bool(pred_by_frame.get(frame_idx, False))
        truth = bool(gt_by_frame[frame_idx])

        if pred and truth:
            tp += 1
        elif pred and not truth:
            fp += 1
        elif (not pred) and truth:
            fn += 1
        else:
            tn += 1

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    accuracy = (tp + tn) / max(1, tp + fp + fn + tn)

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "evaluated_frames": len(frames),
    }


def run_end_to_end_pipeline():
    print("\n" + "=" * 60)
    print("STEP 7: END-TO-END EVALUATION")
    print("=" * 60)

    frames = get_frame_sequence(INPUT_DIR)
    if not frames:
        print("[!] No frame sequence found.")
        return

    model = YOLO("yolov8n.pt")
    preset = AADSPipeline.get_preset_config(EVAL_MODE, fps=EVAL_FPS)
    pipeline = AADSPipeline(
        model=model,
        tracker_backend="deepsort",
        conf_threshold=DETECTION_CONFIDENCE,
        frame_skip=FRAME_SKIP,
        target_width=TARGET_WIDTH,
        persistence_frames=3,
        roi_points=ROI_POINTS,
        **preset,
    )

    first = cv2.imread(frames[0])
    first_processed = pipeline.preprocess_frame(first)
    h, w = first_processed.shape[:2]
    out = open_video_writer(OUTPUT_VIDEO, 8.0, w, h)
    written_frames = 0

    total_detections = 0
    unique_ids = set()
    frames_with_alert = 0
    max_score_norm = 0.0
    pred_by_frame = {}
    score_timeline = []
    last_alert = False
    last_score_norm = 0.0

    t0 = time.time()
    try:
        for idx, frame_path in enumerate(frames, start=1):
            frame = cv2.imread(frame_path)
            if frame is None:
                continue

            result = pipeline.process_frame(frame, idx)
            analysis = result["analysis"]

            total_detections += len(analysis["active_ids"])
            unique_ids.update(analysis["active_ids"])

            frame_max = 0.0
            if analysis["score_norm_by_id"]:
                frame_max = max(analysis["score_norm_by_id"].values())
            max_score_norm = max(max_score_norm, frame_max)

            is_alert = result["event_state"]["accident_in_frame"]
            if result.get("skipped"):
                pred_by_frame[idx] = bool(last_alert)
                frame_max = last_score_norm
            else:
                pred_by_frame[idx] = bool(is_alert)
                last_alert = bool(is_alert)
                last_score_norm = float(frame_max)

            if pred_by_frame[idx]:
                frames_with_alert += 1

            score_timeline.append({
                "frame": idx,
                "score_norm": float(frame_max),
                "alert": int(bool(pred_by_frame[idx])),
                "state": result["event_state"].get("status", "Normal"),
            })

            vis = prepare_video_frame_for_writer(result["visualized_frame"], w, h)
            out.write(vis)
            written_frames += 1
            print(f"[VIDEO] Written Frames={written_frames}")

            if idx % 15 == 0:
                print(f"    -> Processed {idx}/{len(frames)}")
    finally:
        out.release()
        safe_destroy_all_windows()

    print(f"[VIDEO] Output Size = {os.path.getsize(OUTPUT_VIDEO)/1024/1024:.2f} MB")
    elapsed = max(1e-6, time.time() - t0)
    fps = len(frames) / elapsed

    events = pipeline.get_events(finalize=True)
    gt_labels = load_ground_truth(GROUND_TRUTH_PATH)
    if not gt_labels:
        gt_labels = build_ground_truth_from_frames(frames)
        write_ground_truth_csv(GROUND_TRUTH_PATH, frames, gt_labels)
        print(f"[i] Ground truth was missing; wrote a CSV using folder labels to {GROUND_TRUTH_PATH}")
    metrics = evaluate_predictions(pred_by_frame, gt_labels)

    print("\n" + "=" * 60)
    print("FINAL METRICS")
    print("=" * 60)
    print(f"Total Frames Processed : {len(frames)}")
    print(f"Total Detections       : {total_detections}")
    print(f"Average Detections/Frm : {total_detections / max(1, len(frames)):.2f}")
    print(f"Unique Tracked IDs     : {len(unique_ids)}")
    print(f"Frames With Alerts     : {frames_with_alert}")
    print(f"Timeline Events        : {len(events)}")
    print(f"Max Score Norm         : {max_score_norm:.3f}")
    print(f"Pipeline FPS           : {fps:.2f}")

    print("\nEVALUATION (FRAME-LEVEL)")
    print(f"TP={metrics['tp']} FP={metrics['fp']} FN={metrics['fn']} TN={metrics['tn']}")
    print(
        f"Precision={metrics['precision']:.4f} "
        f"Recall={metrics['recall']:.4f} "
        f"F1={metrics['f1']:.4f} "
        f"Accuracy={metrics['accuracy']:.4f}"
    )
    if "note" in metrics:
        print(f"Note: {metrics['note']}")

    with open(SCORE_TIMELINE_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["frame", "score_norm", "alert", "state"])
        writer.writeheader()
        writer.writerows(score_timeline)

    report = {
        "summary": {
            "total_frames_processed": len(frames),
            "total_detections": total_detections,
            "unique_tracked_ids": len(unique_ids),
            "frames_with_alert": frames_with_alert,
            "timeline_events": len(events),
            "max_score_norm": max_score_norm,
            "pipeline_fps": fps,
        },
        "evaluation": metrics,
        "events": events,
        "ground_truth_path": GROUND_TRUTH_PATH,
        "score_timeline_path": SCORE_TIMELINE_CSV,
        "config": {
            "mode": EVAL_MODE,
            "frame_skip": FRAME_SKIP,
            "target_width": TARGET_WIDTH,
        },
    }

    with open(METRICS_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\n[✓] STEP 7 complete. Output video: {OUTPUT_VIDEO}")
    print(f"[✓] Metrics JSON saved to: {METRICS_JSON}")


if __name__ == "__main__":
    run_end_to_end_pipeline()
