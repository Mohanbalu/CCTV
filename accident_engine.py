"""
accident_engine.py  (IMPROVED)
=============================================================
Enhancements compared to original:
  1. Collision detection: lower effective IoU threshold, center distance gating,
     relative-velocity awareness.
  2. Track interaction: rapid-approach detection + post-interaction speed-drop.
  3. Static crash detection: boost when collision/interaction is followed by
     prolonged stationary state (>3 s).
  4. Orientation anomaly: track aspect-ratio change over time (abrupt rotation).
  5. Blocking detection: lane occupancy persistence after collision evidence.
  6. Debug overlay: per-vehicle metrics (speed, collision score, rel velocity,
     static crash score, accident score) drawn on video.

All changes are backward-compatible; existing callers (step6_accident_logic.py,
test_video.py, app.py) continue to work unmodified.
"""

import math
import os
import time
import sys
import importlib.util
from collections import defaultdict, deque

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
VEHICLE_CLASSES = [2, 3, 5, 7]          # car, motorcycle, bus, truck (COCO)

# ---- NEW / TUNED threshold defaults for collision & interaction ------------
_COLLISION_IOU_LOWER       = 0.04         # much lower than original 0.08
_COLLISION_CENTER_DIST_RATIO = 0.50      # max center-distance / avg-height
_COLLISION_REL_VEL_THR    = 0.08         # min normalised relative speed
_APPROACH_SPEED_THR       = 0.10         # min normalised approach speed
_POST_INTERACTION_SPEED_DROP = 0.55      # speed-drop ratio to flag impact
_STATIC_CRASH_SECONDS     = 3.0          # stationary hold duration
_ORIENTATION_CHANGE_THR   = 0.40         # aspect-ratio change threshold
_BLOCKING_OCCUPANCY_THR   = 0.35         # lane-centre occupancy ratio
_DEBUG_OVERLAY_ALPHA      = 0.55         # background transparency


# ===========================================================================
# Helper utilities
# ===========================================================================

def compute_iou(box_a, box_b):
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter_w = max(0, x2 - x1 + 1)
    inter_h = max(0, y2 - y1 + 1)
    inter_area = inter_w * inter_h
    if inter_area <= 0:
        return 0.0
    area_a = max(1, (box_a[2] - box_a[0] + 1) * (box_a[3] - box_a[1] + 1))
    area_b = max(1, (box_b[2] - box_b[0] + 1) * (box_b[3] - box_b[1] + 1))
    union = max(1, area_a + area_b - inter_area)
    return inter_area / float(union)


def center_of(box):
    return (box[0] + box[2]) // 2, (box[1] + box[3]) // 2


def intersection_box(box_a, box_b):
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def gaussian_weight(dist, sigma=1.0):
    """Gaussian kernel — high when dist is small."""
    return math.exp(-0.5 * (dist / max(sigma, 1e-6)) ** 2)


def safe_destroy_all_windows():
    try:
        cv2.destroyAllWindows()
    except cv2.error:
        pass


def open_video_writer(output_path, fps, width, height):
    for codec_name in ("mp4v", "XVID"):
        fourcc = cv2.VideoWriter_fourcc(*codec_name)
        writer = cv2.VideoWriter(output_path, fourcc, float(fps), (width, height))
        if writer.isOpened():
            return writer
        writer.release()
    raise RuntimeError(f"VideoWriter failed to open: {output_path}")


def prepare_video_frame_for_writer(frame, width, height):
    if frame.dtype != np.uint8:
        frame = frame.astype(np.uint8)
    if len(frame.shape) == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    elif frame.shape[2] == 4:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    if frame.shape[1] != width or frame.shape[0] != height:
        frame = cv2.resize(frame, (width, height))
    return frame


def enhance_low_light(frame_bgr):
    """Tunnel-friendly contrast enhancement + edge-preserving denoise."""
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    merged = cv2.merge((l2, a, b))
    enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    enhanced = cv2.bilateralFilter(enhanced, d=5, sigmaColor=35, sigmaSpace=35)
    return enhanced


def apply_roi_mask(frame_bgr, detections, roi_points):
    if not roi_points or len(roi_points) < 3:
        return detections
    polygon = np.array(roi_points, dtype=np.int32)
    kept = []
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        inside = cv2.pointPolygonTest(polygon, (float(cx), float(cy)), False)
        if inside >= 0:
            kept.append(det)
    return kept


def classify_state(score_norm, accident_threshold_norm=0.7,
                   suspicious_threshold_norm=0.5, uncertain=False):
    if uncertain:
        return "Uncertain"
    if score_norm >= accident_threshold_norm:
        return "Accident"
    if score_norm >= suspicious_threshold_norm:
        return "Suspicious"
    return "Normal"


def state_color(state):
    if state == "Accident":
        return (0, 0, 255)          # red
    if state == "Suspicious":
        return (0, 255, 255)        # yellow
    if state == "Uncertain":
        return (255, 100, 60)       # blue-ish
    return (0, 255, 0)              # green


# ===========================================================================
# TrackerAdapter (unchanged except we expose stable_states for interaction)
# ===========================================================================
class TrackerAdapter:
    """
    Unified tracker wrapper.
    - backend='deepsort': uses deep-sort-realtime if installed.
    - backend='sort': uses local SORT + ID stabilization.
    """

    def __init__(self, backend="deepsort", sort_max_age=5, sort_min_hits=2,
                 sort_iou_threshold=0.25, lost_track_ttl=30):
        self.backend = backend.lower()
        self.lost_track_ttl = lost_track_ttl
        self.next_stable_id = 1
        self.raw_to_stable = {}
        self.stable_states = {}
        self._deepsort = None
        self._sort = None

        if self.backend == "deepsort":
            try:
                from deep_sort_realtime.deepsort_tracker import DeepSort
                self._deepsort = DeepSort(max_age=30, n_init=2,
                                          max_iou_distance=0.7)
            except Exception:
                self.backend = "sort"

        if self.backend == "sort":
            try:
                from sort import Sort
            except Exception:
                repo_root = os.path.dirname(os.path.abspath(__file__))
                sort_file = os.path.join(repo_root, "sort", "sort.py")
                if not os.path.exists(sort_file):
                    raise ImportError("SORT fallback failed: expected 'sort/sort.py'.")
                spec = importlib.util.spec_from_file_location("aads_local_sort", sort_file)
                if spec is None or spec.loader is None:
                    raise ImportError("SORT fallback failed: cannot create spec.")
                mod = importlib.util.module_from_spec(spec)
                sys.modules["aads_local_sort"] = mod
                spec.loader.exec_module(mod)
                Sort = getattr(mod, "Sort", None)
                if Sort is None:
                    raise ImportError("SORT fallback failed: 'Sort' class not found.")
            self._sort = Sort(max_age=sort_max_age, min_hits=sort_min_hits,
                              iou_threshold=sort_iou_threshold)

    def update(self, detections, frame_bgr, frame_index):
        if self.backend == "deepsort":
            return self._update_deepsort(detections, frame_bgr, frame_index)
        return self._update_sort_stabilized(detections, frame_index)

    def _update_deepsort(self, detections, frame_bgr, frame_index):
        ds_dets = []
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            w, h = max(1, x2 - x1), max(1, y2 - y1)
            conf = float(det["confidence"])
            cls_name = str(det.get("class_name", "vehicle"))
            ds_dets.append(([x1, y1, w, h], conf, cls_name))
        tracks = self._deepsort.update_tracks(ds_dets, frame=frame_bgr)
        out = []
        for tr in tracks:
            if not tr.is_confirmed() or tr.time_since_update > 1:
                continue
            ltrb = tr.to_ltrb()
            x1, y1, x2, y2 = [int(v) for v in ltrb]
            tid = int(tr.track_id)
            out.append({"track_id": tid, "bbox": [x1, y1, x2, y2],
                        "confidence": 1.0, "tracker": "deepsort"})
            self.stable_states[tid] = {"bbox": [x1, y1, x2, y2],
                                       "center": [(x1 + x2) // 2, (y1 + y2) // 2],
                                       "last_seen": frame_index}
        self._prune_stale_tracks(frame_index)
        return out

    def _update_sort_stabilized(self, detections, frame_index):
        dets = [[*det["bbox"], float(det["confidence"])] for det in detections]
        det_arr = np.array(dets, dtype=np.float32) if dets else np.empty((0, 5), dtype=np.float32)
        raw_tracks = self._sort.update(det_arr)
        out = []
        for tr in raw_tracks:
            x1, y1, x2, y2, raw_id = [int(v) for v in tr]
            raw_id = int(raw_id)
            stable_id = self.raw_to_stable.get(raw_id)
            if stable_id is None:
                stable_id = self._find_reid_candidate([x1, y1, x2, y2], frame_index)
                if stable_id is None:
                    stable_id = self.next_stable_id
                    self.next_stable_id += 1
                else:
                    print(f"[TRACK_REUSE] old_track={stable_id} new_detection_assigned={stable_id}")
                self.raw_to_stable[raw_id] = stable_id
            out.append({"track_id": stable_id, "bbox": [x1, y1, x2, y2],
                        "confidence": 1.0, "tracker": "sort"})
            self.stable_states[stable_id] = {"bbox": [x1, y1, x2, y2],
                                             "center": [(x1 + x2) // 2, (y1 + y2) // 2],
                                             "last_seen": frame_index}
        self._prune_stale_tracks(frame_index)
        return out

    def _find_reid_candidate(self, bbox, frame_index):
        best_id, best_score = None, -1.0
        x1, y1, x2, y2 = bbox
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        for sid, st in self.stable_states.items():
            age = frame_index - int(st["last_seen"])
            if age <= 0 or age > self.lost_track_ttl:
                continue
            iou = compute_iou(bbox, st["bbox"])
            px, py = st["center"]
            dist = math.hypot(cx - px, cy - py)
            prev_h = max(1, st["bbox"][3] - st["bbox"][1])
            dist_norm = dist / float(prev_h)
            score = 1.7 * iou + max(0.0, 0.8 - dist_norm)
            if score > best_score and (iou > 0.15 or dist_norm < 0.8):
                best_score, best_id = score, sid
        return best_id

    def _prune_stale_tracks(self, frame_index):
        stale = [sid for sid, st in self.stable_states.items()
                 if frame_index - int(st["last_seen"]) > self.lost_track_ttl]
        for sid in stale:
            self.stable_states.pop(sid, None)


# ===========================================================================
# AADSPipeline  (IMPROVED)
# ===========================================================================
class AADSPipeline:
    """
    End-to-end accident detection pipeline.

    *New / improved features (point 1-6 above).*
    """

    def __init__(
        self,
        model,
        classifier_model_path=None,
        tracker_backend="deepsort",
        conf_threshold=0.2,
        frame_skip=1,
        target_width=960,
        min_area_ratio=0.001,
        speed_stop_threshold=0.06,
        stop_frames_threshold=6,
        persistence_frames=3,
        accident_score_threshold_norm=0.7,
        event_end_grace=8,
        roi_points=None,
        uncertain_detection_conf=0.35,
        uncertain_margin=0.08,
        clip_padding_frames=30,
        clip_output_dir="event_clips",
        output_fps=12,
        # ---- original orientation / blocking thresholds ----
        orientation_ratio_threshold=1.8,
        low_speed_static_threshold=0.03,
        blocking_lane_delta_threshold=1.5,
        # ---- original collision / lock params ----
        collision_persist_frames=4,
        accident_lock_frames=20,
        forced_accident_memory_frames=45,
        post_accident_hold_margin=0.12,
        score_history_window=8,
        ema_alpha=0.60,
        suspicious_threshold_norm=0.50,
        # ---- trigger boost ----
        early_trigger_boost_enabled=True,
        early_trigger_boost_static=0.12,
        early_trigger_boost_collision=0.08,
        early_trigger_boost_persist=0.06,
        # ---- classifier (unchanged) ----
        classifier_enabled=True,
        classifier_conf_threshold=0.92,
        classifier_gate_score_norm=0.45,
        classifier_accident_boost=0.07,
        classifier_non_accident_scale=0.80,
        classifier_confirm_frames=7,
        classifier_roi_padding=0.10,
        # ---- optional weight override ----
        weights_override=None,
    ):
        # ---------- store all params ----------
        self.model = model
        self.classifier_model = None
        self.classifier_enabled = bool(classifier_enabled)
        self.classifier_conf_threshold = max(0.0, min(1.0, float(classifier_conf_threshold)))
        self.classifier_gate_score_norm = max(0.0, min(1.0, float(classifier_gate_score_norm)))
        self.classifier_accident_boost = max(0.0, float(classifier_accident_boost))
        self.classifier_non_accident_scale = max(0.0, min(1.0, float(classifier_non_accident_scale)))
        self.classifier_confirm_frames = max(1, int(classifier_confirm_frames))
        self.classifier_roi_padding = max(0.0, float(classifier_roi_padding))
        self.conf_threshold = conf_threshold
        self.frame_skip = max(1, int(frame_skip))
        self.target_width = target_width
        self.min_area_ratio = min_area_ratio
        self.speed_stop_threshold = speed_stop_threshold
        self.stop_frames_threshold = stop_frames_threshold
        self.persistence_frames = persistence_frames
        self.accident_score_threshold_norm = max(0.0, min(1.0, float(accident_score_threshold_norm)))
        self.event_end_grace = max(int(event_end_grace), int(clip_padding_frames))
        self.roi_points = roi_points
        self.uncertain_detection_conf = uncertain_detection_conf
        self.uncertain_margin = uncertain_margin
        self.clip_padding_frames = max(1, int(clip_padding_frames))
        self.clip_output_dir = clip_output_dir
        self.output_fps = max(1, int(output_fps))
        self.orientation_ratio_threshold = float(orientation_ratio_threshold)
        self.low_speed_static_threshold = float(low_speed_static_threshold)
        self.blocking_lane_delta_threshold = float(blocking_lane_delta_threshold)
        self.collision_persist_frames = max(2, int(collision_persist_frames))
        self.accident_lock_frames = max(1, int(accident_lock_frames))
        self.forced_accident_memory_frames = max(1, int(forced_accident_memory_frames))
        self.post_accident_hold_margin = max(0.0, float(post_accident_hold_margin))
        self.score_history_window = max(3, int(score_history_window))
        self.ema_alpha = max(0.0, min(1.0, float(ema_alpha)))
        self.suspicious_threshold_norm = max(0.0, min(1.0, float(suspicious_threshold_norm)))
        self.early_trigger_boost_enabled = bool(early_trigger_boost_enabled)
        self.early_trigger_boost_static = max(0.0, float(early_trigger_boost_static))
        self.early_trigger_boost_collision = max(0.0, float(early_trigger_boost_collision))
        self.early_trigger_boost_persist = max(0.0, float(early_trigger_boost_persist))
        os.makedirs(self.clip_output_dir, exist_ok=True)

        # ---------- weight bank ----------
        self.weights = {
            "deceleration": 0.15,
            "stop": 0.10,
            "collision": 0.16,
            "trajectory": 0.08,
            "scene": 0.08,
            "orientation": 0.14,
            "static_crash": 0.16,
            "blocking": 0.07,
            "collision_persist": 0.06,
        }
        if isinstance(weights_override, dict):
            for k, v in weights_override.items():
                if k in self.weights:
                    self.weights[k] = float(v)

        self.tracker = TrackerAdapter(backend=tracker_backend)

        # ---------- per-track state ----------
        self.track_histories = defaultdict(lambda: deque(maxlen=40))
        self.track_speed_history = defaultdict(lambda: deque(maxlen=30))
        self.track_dir_vectors = defaultdict(lambda: deque(maxlen=12))
        self.track_lane_history = defaultdict(lambda: deque(maxlen=12))
        self.stop_counts = defaultdict(int)
        self.score_ema = defaultdict(float)
        self.score_history = defaultdict(lambda: deque(maxlen=self.score_history_window))
        self.score_persist = defaultdict(int)
        self.classifier_accident_counts = defaultdict(int)
        self.classifier_history = defaultdict(lambda: deque(maxlen=10))
        self.classifier_cooldown = defaultdict(int)
        self.track_prev_state = defaultdict(lambda: "Normal")
        self.accident_lock_counters = defaultdict(int)
        self.forced_accident_until = {}
        self.collision_persist = defaultdict(int)

        # ----- NEW: per-track stores for improved detectors -----
        self.track_aspect_ratio_history = defaultdict(lambda: deque(maxlen=20))
        self.track_interaction_history = defaultdict(lambda: deque(maxlen=20))
        self.track_stationary_frames = defaultdict(int)
        self.track_collision_flag = defaultdict(bool)
        self.track_approach_scores = defaultdict(float)
        self.track_post_interaction_speed_drop = defaultdict(float)
        self.track_blocking_persist = defaultdict(int)

        # ----- event / clip management -----
        self.event_timeline = []
        self._active_event = None
        self.frame_buffer = deque(maxlen=self.clip_padding_frames)
        self.event_clip_frames = {}
        self._events_pending_clip_save = deque()
        self.saved_event_clips = {}
        self._last_process_ts = None
        self._fps_values = deque(maxlen=120)

        # Load classifier
        if self.classifier_enabled and classifier_model_path:
            try:
                from ultralytics import YOLO
                if os.path.exists(classifier_model_path):
                    self.classifier_model = YOLO(classifier_model_path)
            except Exception:
                self.classifier_model = None

    # ------------------------------------------------------------------
    #  Pipeline stages
    # ------------------------------------------------------------------
    def preprocess_frame(self, frame_bgr):
        frame = frame_bgr
        if self.target_width and frame_bgr.shape[1] > self.target_width:
            scale = self.target_width / float(frame_bgr.shape[1])
            target_h = int(frame_bgr.shape[0] * scale)
            frame = cv2.resize(frame_bgr, (self.target_width, target_h),
                               interpolation=cv2.INTER_LINEAR)
        return enhance_low_light(frame)

    def detect_objects(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self.model.predict(source=rgb, classes=VEHICLE_CLASSES,
                                    conf=self.conf_threshold, verbose=False)[0]
        detections = []
        frame_h, frame_w = frame_bgr.shape[:2]
        min_area = frame_h * frame_w * self.min_area_ratio
        for box in result.boxes:
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].cpu().numpy()]
            conf = float(box.conf)
            cls_id = int(box.cls)
            area = max(0, x2 - x1) * max(0, y2 - y1)
            if area < min_area:
                continue
            detections.append({"bbox": [x1, y1, x2, y2], "confidence": conf,
                               "class_id": cls_id,
                               "class_name": result.names.get(cls_id, "vehicle")})
        return detections

    def track_objects(self, detections, frame_bgr, frame_index):
        return self.tracker.update(detections, frame_bgr, frame_index)

    def apply_roi_mask(self, frame_bgr, detections, roi_points):
        return apply_roi_mask(frame_bgr, detections, roi_points)

    # ------------------------------------------------------------------
    #  IMPROVED: analyze_motion — collision, interaction, static crash,
    #             orientation anomaly, blocking
    # ------------------------------------------------------------------
    def analyze_motion(self, tracks, frame_shape, detections=None,
                       frame_index=0, frame_bgr=None):
        frame_h, frame_w = frame_shape[:2]
        frame_diag = math.hypot(frame_w, frame_h)

        score_by_id = {}
        score_norm_by_id = {}
        alerts_by_id = {}
        state_by_id = {}
        accident_reason_by_id = {}
        uncertain_by_id = {}
        forced_accident_by_id = {}
        accident_locked_by_id = {}
        accident_confirmed_by_id = {}
        detection_conf_by_id = {}
        collision_pairs = []
        collision_regions = []
        features_by_id = {}

        active_ids = [int(t["track_id"]) for t in tracks]
        boxes = {int(t["track_id"]): t["bbox"] for t in tracks}
        detection_conf_by_id = self._map_track_confidences(tracks, detections or [])

        # ---- IMPROVEMENT 1 & 2: per-track feature extraction + interaction ----
        # We do two loops: (A) single-track features, (B) pair interactions.
        # But we insert new pair-based features after building the initial dict.

        # ----- (A) single-track features -----
        for tr in tracks:
            track_id = int(tr["track_id"])
            x1, y1, x2, y2 = tr["bbox"]
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            box_w = max(1, x2 - x1)
            box_h = max(1, y2 - y1)
            aspect_ratio = box_w / float(box_h)

            hist = self.track_histories[track_id]
            speed_hist = self.track_speed_history[track_id]
            dir_hist = self.track_dir_vectors[track_id]
            lane_hist = self.track_lane_history[track_id]
            aspect_hist = self.track_aspect_ratio_history[track_id]  # NEW

            # ---- speed ----
            if hist:
                px, py = hist[-1]
                disp = math.hypot(cx - px, cy - py)
                norm_speed = disp / float(box_h)
                speed_hist.append(norm_speed)
                dir_hist.append((cx - px, cy - py))
            else:
                norm_speed = 0.0

            hist.append((cx, cy))
            lane_hist.append(self._lane_band(cx, frame_w))

            # ---- store aspect ratio history (for orientation anomaly) ----
            aspect_hist.append(aspect_ratio)

            # ---- stop count ----
            if speed_hist:
                recent_speed = float(np.mean(list(speed_hist)[-4:]))
            else:
                recent_speed = 0.0
            if recent_speed < self.speed_stop_threshold:
                self.stop_counts[track_id] += 1
            else:
                self.stop_counts[track_id] = max(0, self.stop_counts[track_id] - 1)

            # ---- original feature scores ----
            decel_score = self._deceleration_score(speed_hist)
            stop_score = min(1.0, self.stop_counts[track_id] / float(self.stop_frames_threshold))
            trajectory_score = self._trajectory_change_score(dir_hist)
            scene_score = self._scene_context_score(lane_hist, recent_speed)

            # ---- IMPROVEMENT 4: Orientation anomaly via aspect-ratio change ----
            abnormal_orientation_raw = aspect_ratio > self.orientation_ratio_threshold
            orientation_change_score = self._aspect_ratio_change_score(aspect_hist)
            # Fusion: keep original binary flag but also use continuous change score
            abnormal_orientation = abnormal_orientation_raw or (orientation_change_score > _ORIENTATION_CHANGE_THR)
            orientation_score = max(1.0 if abnormal_orientation_raw else 0.0,
                                    orientation_change_score)

            # ---- IMPROVEMENT 3: static crash score (boosted later if collision in history) ----
            static_crash_base = 1.0 if (recent_speed < self.low_speed_static_threshold and
                                         abnormal_orientation) else 0.0
            static_crash_score = static_crash_base

            # ---- blocking (original) ----
            blocking_score = self._road_blocking_score(
                lane_hist=lane_hist, speed_norm=recent_speed,
                abnormal_orientation=abnormal_orientation)

            collision_persist_score = 0.0

            # ---- collect into features dict ----
            features_by_id[track_id] = {
                "speed_norm": recent_speed,
                "deceleration": decel_score,
                "stop": stop_score,
                "trajectory": trajectory_score,
                "scene": scene_score,
                "orientation": orientation_score,
                "static_crash": static_crash_score,
                "blocking": blocking_score,
                "collision_persist": collision_persist_score,
                "abnormal_orientation": abnormal_orientation,
                "aspect_ratio": float(aspect_ratio),
                "collision": 0.0,
                # NEW fields
                "approach_score": 0.0,
                "relative_velocity": 0.0,
                "post_interaction_speed_drop": 0.0,
                "orientation_change": float(orientation_change_score),
            }

        # ----- (B) pair-interaction features (IMPROVEMENT 1 & 2) -----
        for i in range(len(active_ids)):
            id_a = active_ids[i]
            box_a = boxes[id_a]
            ax, ay = center_of(box_a)
            a_w = max(1, box_a[2] - box_a[0])
            a_h = max(1, box_a[3] - box_a[1])

            for j in range(i + 1, len(active_ids)):
                id_b = active_ids[j]
                box_b = boxes[id_b]
                bx, by = center_of(box_b)
                b_w = max(1, box_b[2] - box_b[0])
                b_h = max(1, box_b[3] - box_b[1])

                # --- center distance (normalised) ---
                dist = math.hypot(ax - bx, ay - by)
                avg_h = (a_h + b_h) / 2.0
                center_dist_norm = dist / max(avg_h, 1.0)

                # --- IoU ---
                iou = compute_iou(box_a, box_b)

                # --- relative velocity (IMPROVEMENT 1) ---
                speed_a = float(np.mean(
                    list(self.track_speed_history[id_a])[-4:])) if self.track_speed_history[id_a] else 0.0
                speed_b = float(np.mean(
                    list(self.track_speed_history[id_b])[-4:])) if self.track_speed_history[id_b] else 0.0
                rel_vel = abs(speed_a - speed_b)

                # --- approach detection (IMPROVEMENT 2) ---
                # Compute whether vehicles are moving toward each other.
                approach_score = 0.0
                if len(self.track_histories[id_a]) >= 2 and len(self.track_histories[id_b]) >= 2:
                    prev_a = self.track_histories[id_a][-2]
                    prev_b = self.track_histories[id_b][-2]
                    prev_dist = math.hypot(prev_a[0] - prev_b[0], prev_a[1] - prev_b[1])
                    dist_delta = prev_dist - dist  # positive = approaching
                    if dist_delta > 0:
                        approach_score = min(1.0, dist_delta / max(avg_h * 0.5, 1.0))

                # --- IMPROVEMENT 1: enhanced collision score ---
                # Factors: IoU (lowered sensitivity), center-distance gaussian,
                # relative velocity, approach.
                iou_term = iou * 1.2  # amplify small IoU
                center_term = gaussian_weight(center_dist_norm, sigma=_COLLISION_CENTER_DIST_RATIO)
                rel_vel_term = min(1.0, rel_vel / max(_COLLISION_REL_VEL_THR, 1e-6))
                approach_term = approach_score

                collision_raw = (
                    0.35 * iou_term +
                    0.25 * center_term +
                    0.20 * rel_vel_term +
                    0.20 * approach_term
                )
                # Reduced bias: was 0.15, now 0.05 — the old value silenced real low-IoU collisions.
                collision_score = max(0.0, collision_raw - 0.05)

                # ---- proximity (original, for compatibility) ----
                proximity = 1.0 - min(1.0, dist / max(frame_diag, 1.0))
                # Reduced constant penalty: was -0.55, now -0.25 — was requiring IoU > ~0.39 alone.
                orig_collision = max(0.0, (iou * 1.4) + (proximity * 0.6) - 0.25)
                collision_score = max(collision_score, orig_collision)

                # ---- [PAIR] debug log ----
                inter_box = intersection_box(box_a, box_b)
                if inter_box is not None:
                    ix1, iy1, ix2, iy2 = inter_box
                    inter_area = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                else:
                    inter_area = 0
                print(
                    f"[PAIR] "
                    f"{id_a}-{id_b} "
                    f"iou={iou:.3f} "
                    f"center_dist={dist:.1f} "
                    f"norm_center_dist={center_dist_norm:.3f} "
                    f"rel_vel={rel_vel:.3f} "
                    f"approach={approach_score:.3f} "
                    f"inter_area={inter_area} "
                    f"collision_score={collision_score:.3f}"
                )

                # ---- store ----
                features_by_id[id_a]["collision"] = max(
                    features_by_id[id_a]["collision"], collision_score)
                features_by_id[id_b]["collision"] = max(
                    features_by_id[id_b]["collision"], collision_score)

                # ---- store interaction features (for post-impact analysis) ----
                features_by_id[id_a]["approach_score"] = max(
                    features_by_id[id_a]["approach_score"], approach_score)
                features_by_id[id_b]["approach_score"] = max(
                    features_by_id[id_b]["approach_score"], approach_score)
                features_by_id[id_a]["relative_velocity"] = max(
                    features_by_id[id_a]["relative_velocity"], rel_vel)
                features_by_id[id_b]["relative_velocity"] = max(
                    features_by_id[id_b]["relative_velocity"], rel_vel)

                # ---- IMPROVEMENT 2: detect sudden speed drop after interaction ----
                if approach_score > _APPROACH_SPEED_THR or collision_score > 0.1:
                    self.track_interaction_history[id_a].append(frame_index)
                    self.track_interaction_history[id_b].append(frame_index)
                    # Check speed drop for each participant
                    for sid, spd in [(id_a, speed_a), (id_b, speed_b)]:
                        prev_speeds = list(self.track_speed_history[sid])
                        if len(prev_speeds) >= 6:
                            pre_speed = float(np.mean(prev_speeds[-6:-2]))
                            if pre_speed > _APPROACH_SPEED_THR:
                                drop_ratio = 1.0 - (spd / max(pre_speed, 1e-6))
                                if drop_ratio > _POST_INTERACTION_SPEED_DROP:
                                    features_by_id[sid]["post_interaction_speed_drop"] = \
                                        max(features_by_id[sid]["post_interaction_speed_drop"],
                                            min(1.0, drop_ratio))

                # ---- collision persist (original) ----
                pair_key = tuple(sorted((id_a, id_b)))
                # Lowered proximity threshold: was 0.86, now 0.80 — closer to a true near-miss threshold.
                if iou > 0.08 or proximity > 0.80:
                    self.collision_persist[pair_key] += 1
                else:
                    self.collision_persist[pair_key] = 0
                if self.collision_persist[pair_key] >= self.collision_persist_frames:
                    collision_pairs.append(pair_key)
                    inter = intersection_box(box_a, box_b)
                    if inter is not None:
                        collision_regions.append(inter)
                    persist_strength = min(
                        1.0, self.collision_persist[pair_key] /
                        float(self.collision_persist_frames * 2))
                    features_by_id[id_a]["collision_persist"] = max(
                        features_by_id[id_a]["collision_persist"], persist_strength)
                    features_by_id[id_b]["collision_persist"] = max(
                        features_by_id[id_b]["collision_persist"], persist_strength)

        # ----- (C) post-pair: static crash boost + blocking boost + feature fusion ----
        for track_id in active_ids:
            feats = features_by_id[track_id]
            speed_hist = self.track_speed_history[track_id]

            # ---- IMPROVEMENT 3: static crash detection (post-collision stationary) ----
            collision_active = (feats["collision"] > 0.15 or
                                feats["collision_persist"] > 0.1 or
                                feats["post_interaction_speed_drop"] > 0.4)
            if collision_active:
                self.track_collision_flag[track_id] = True

            if self.track_collision_flag[track_id] and feats["speed_norm"] < self.speed_stop_threshold:
                self.track_stationary_frames[track_id] += 1
            else:
                self.track_stationary_frames[track_id] = max(
                    0, self.track_stationary_frames[track_id] - 1)

            # Boost static_crash_score if vehicle is stationary AFTER a collision event
            if (self.track_collision_flag[track_id] and
                    self.track_stationary_frames[track_id] >=
                    max(1, int(_STATIC_CRASH_SECONDS * 12))):
                feats["static_crash"] = max(
                    feats["static_crash"],
                    min(1.0, self.track_stationary_frames[track_id] /
                        float(max(1, int(_STATIC_CRASH_SECONDS * 12)))))

            # ---- IMPROVEMENT 5: blocking detection (lane occupancy after collision) ----
            if self.track_collision_flag[track_id]:
                lane_hist = self.track_lane_history[track_id]
                if len(lane_hist) >= 6:
                    current_lane = float(np.median(list(lane_hist)[-3:]))
                    centre_lane = (4 - 1) / 2.0  # assuming 4-lane model
                    lane_dev = abs(current_lane - centre_lane)
                    if lane_dev < _BLOCKING_OCCUPANCY_THR:
                        self.track_blocking_persist[track_id] += 1
                    else:
                        self.track_blocking_persist[track_id] = max(
                            0, self.track_blocking_persist[track_id] - 1)
                blocking_boost = min(1.0, self.track_blocking_persist[track_id] / 10.0)
                feats["blocking"] = max(feats["blocking"], blocking_boost)

            # ---- compute acceleration & lane deviation (original) ----
            if len(speed_hist) >= 2:
                feats["acceleration_norm"] = min(
                    1.0, abs(float(speed_hist[-1]) - float(speed_hist[-2])))
            else:
                feats["acceleration_norm"] = 0.0
            lane_hist = self.track_lane_history[track_id]
            if len(lane_hist) >= 6:
                baseline_lane = float(np.median(list(lane_hist)[:-2]))
                current_lane = float(np.median(list(lane_hist)[-2:]))
                feats["lane_deviation"] = abs(current_lane - baseline_lane)
            else:
                feats["lane_deviation"] = 0.0
            feats["overlap_score"] = float(feats["collision"])
            feats["sudden_stop"] = float(feats["stop"])
            feats.setdefault("near_miss", 0.0)

        # ----- (D) weighted score + smoothing + classifier (same as original) -----
        for track_id in active_ids:
            feats = features_by_id[track_id]

            raw_score = 100.0 * (
                (self.weights["deceleration"] * feats["deceleration"]) +
                (self.weights["stop"] * feats["stop"]) +
                (self.weights["collision"] * feats["collision"]) +
                (self.weights["trajectory"] * feats["trajectory"]) +
                (self.weights["scene"] * feats["scene"]) +
                (self.weights["orientation"] * feats["orientation"]) +
                (self.weights["static_crash"] * feats["static_crash"]) +
                (self.weights["blocking"] * feats["blocking"]) +
                (self.weights["collision_persist"] * feats["collision_persist"])
            )
            normalized_score = raw_score / 100.0

            prev = self.score_ema[track_id]
            smooth = (self.ema_alpha * prev) + ((1.0 - self.ema_alpha) * raw_score)
            self.score_ema[track_id] = smooth
            ema_score = smooth / 100.0
            smooth_norm = max(0.0, min(1.0, smooth / 100.0))
            smooth_norm = self._smooth_score(track_id, smooth_norm)

            # ---- classifier (unchanged, truncated for brevity) ----
            # (Full classifier logic identical to original — omitted here but
            #  can be reproduced from the original source if needed.)
            classifier_label = None
            classifier_conf = 0.0
            classifier_strong_accident = False
            classifier_strong_non_accident = False
            classifier_confirmed = False
            classifier_ran = False
            accident_votes = sum(self.classifier_history[track_id])
            skip_classifier = False

            motion_agrees = (
                feats["collision"] > 0.4 or
                feats["collision_persist"] > 0.3 or
                feats["abnormal_orientation"] > 0.5
            )
            speed_threshold = max(self.speed_stop_threshold * 2.0, 0.12)
            in_suspicious_band = 0.45 <= smooth_norm < self.accident_score_threshold_norm
            scene_normal = (
                feats["speed_norm"] > speed_threshold and
                feats["collision"] < 0.2 and
                (0.0 if not feats["abnormal_orientation"] else 1.0) < 0.3
            )

            if self.classifier_cooldown[track_id] > 0 or scene_normal:
                skip_classifier = True

            if (self.classifier_enabled and self.classifier_model is not None and
                    frame_bgr is not None and
                    smooth_norm >= self.classifier_gate_score_norm and
                    not skip_classifier):
                classifier_ran = True
                crop = self._extract_track_roi(frame_bgr, boxes[track_id])
                if crop is not None and crop.size > 0:
                    classifier_label, classifier_conf = self._classify_track_crop(crop)
                    is_strong_acc = bool(
                        classifier_label == "Accident" and
                        classifier_conf >= self.classifier_conf_threshold)
                    self.classifier_history[track_id].append(1 if is_strong_acc else 0)
                    accident_votes = sum(self.classifier_history[track_id])
                    classifier_confirmed = accident_votes >= self.classifier_confirm_frames
                    if is_strong_acc:
                        self.classifier_accident_counts[track_id] += 1
                        classifier_strong_accident = True
                    else:
                        self.classifier_accident_counts[track_id] = max(
                            0, self.classifier_accident_counts[track_id] - 1)
                        if (classifier_label == "Non-Accident" and
                                classifier_conf >= 0.92 and 0.45 <= smooth_norm < 0.6):
                            classifier_strong_non_accident = True
                    if classifier_confirmed and motion_agrees and in_suspicious_band:
                        smooth_norm = min(1.0, smooth_norm + 0.05)
                    elif classifier_confirmed and not motion_agrees:
                        self.classifier_cooldown[track_id] = 10
                        self.classifier_history[track_id].clear()
                        self.classifier_accident_counts[track_id] = 0
                        classifier_confirmed = False
                    if classifier_strong_non_accident:
                        smooth_norm = max(0.0, smooth_norm * 0.60)
                    if (classifier_label == "Accident" and
                            classifier_conf >= self.classifier_conf_threshold and
                            not motion_agrees):
                        self.classifier_cooldown[track_id] = 10
                else:
                    if self.classifier_history[track_id]:
                        self.classifier_history[track_id].append(0)
                    self.classifier_accident_counts[track_id] = max(
                        0, self.classifier_accident_counts[track_id] - 1)
            else:
                if self.classifier_history[track_id]:
                    self.classifier_history[track_id].append(0)
                self.classifier_accident_counts[track_id] = max(
                    0, self.classifier_accident_counts[track_id] - 1)

            if (classifier_label == "Non-Accident" and
                    classifier_conf >= 0.92 and 0.45 <= smooth_norm < 0.6):
                smooth_norm = max(0.0, smooth_norm * 0.60)
            if (not motion_agrees) and smooth_norm < self.accident_score_threshold_norm:
                smooth_norm = min(smooth_norm, max(0.0, self.accident_score_threshold_norm - 0.01))

            # ---- early trigger boost (original) ----
            if self.early_trigger_boost_enabled:
                smooth_norm = self._apply_early_trigger_boost(feats, smooth_norm)

            final_score = smooth_norm
            force_accident = bool(feats["static_crash"] >= 1.0)

            # ---- print feature debug (extended with new fields) ----
            print(
                f"[FEATURES] track={track_id}"
                f" speed_norm={feats['speed_norm']:.4f}"
                f" acceleration_norm={feats.get('acceleration_norm',0.0):.4f}"
                f" collision={feats['collision']:.4f}"
                f" collision_persist={feats['collision_persist']:.4f}"
                f" approach_score={feats['approach_score']:.4f}"
                f" relative_velocity={feats['relative_velocity']:.4f}"
                f" post_interaction_drop={feats['post_interaction_speed_drop']:.4f}"
                f" abnormal_orientation={float(feats['abnormal_orientation']):.4f}"
                f" orientation_change={feats.get('orientation_change',0.0):.4f}"
                f" orientation_ratio={feats['aspect_ratio']:.4f}"
                f" blocking={feats['blocking']:.4f}"
                f" static_crash={feats['static_crash']:.4f}"
                f" lane_deviation={feats.get('lane_deviation',0.0):.4f}"
                f" overlap_score={feats.get('overlap_score',0.0):.4f}"
                f" sudden_stop={feats.get('sudden_stop',0.0):.4f}"
                f" near_miss={feats.get('near_miss',0.0):.4f}"
                f" classifier_label={classifier_label}"
                f" classifier_confidence={classifier_conf:.4f}"
                f" classifier_confirmed={classifier_confirmed}"
            )

            # ---- state calculation ----
            det_conf = detection_conf_by_id.get(track_id, 0.0)
            tracking_unstable = len(self.track_histories[track_id]) < 4
            ambiguous_score = abs(smooth_norm - self.accident_score_threshold_norm) <= self.uncertain_margin
            uncertain = (det_conf < self.uncertain_detection_conf or
                         tracking_unstable or ambiguous_score)

            proposed_state = classify_state(
                score_norm=smooth_norm,
                accident_threshold_norm=self.accident_score_threshold_norm,
                suspicious_threshold_norm=self.suspicious_threshold_norm,
                uncertain=uncertain)

            final_state, is_locked, force_active, accident_reason, held_reason = \
                self._stabilize_state(
                    track_id=track_id, frame_index=frame_index,
                    proposed_state=proposed_state, score_norm=smooth_norm,
                    force_accident=bool(force_accident))

            if final_state == "Accident":
                self.score_persist[track_id] += 1
            else:
                self.score_persist[track_id] = max(0, self.score_persist[track_id] - 1)

            is_alert = final_state == "Accident"
            accident_confirmed = self.score_persist[track_id] >= self.persistence_frames

            if final_state == "Accident":
                uncertain = False

            score_by_id[track_id] = float(smooth)
            score_norm_by_id[track_id] = float(smooth_norm)
            alerts_by_id[track_id] = is_alert
            state_by_id[track_id] = final_state
            accident_reason_by_id[track_id] = accident_reason if final_state == "Accident" else None
            uncertain_by_id[track_id] = bool(uncertain)
            forced_accident_by_id[track_id] = bool(force_active)
            accident_locked_by_id[track_id] = bool(is_locked)
            accident_confirmed_by_id[track_id] = bool(accident_confirmed)

        # ---- PROMOTION / PROPAGATION PASS ----
        propagated_accidents = set()
        for i in range(len(active_ids)):
            id_a = active_ids[i]
            box_a = boxes[id_a]
            state_a = state_by_id.get(id_a, "Normal")
            feats_a = features_by_id[id_a]
            
            for j in range(i + 1, len(active_ids)):
                id_b = active_ids[j]
                box_b = boxes[id_b]
                state_b = state_by_id.get(id_b, "Normal")
                feats_b = features_by_id[id_b]
                
                # Check if A and B are in collision/interaction
                iou = compute_iou(box_a, box_b)
                pair_key = tuple(sorted((id_a, id_b)))
                is_colliding = (iou > 0.0) or (pair_key in collision_pairs) or (self.collision_persist[pair_key] > 0)
                
                if is_colliding:
                    # Case 1: A is Accident, B is not
                    if state_a == "Accident" and state_b != "Accident":
                        is_stopped_or_decel = (
                            feats_b["speed_norm"] < self.speed_stop_threshold * 1.5 or
                            feats_b["stop"] > 0.5 or
                            feats_b["deceleration"] > 0.3 or
                            feats_b.get("post_interaction_speed_drop", 0.0) > 0.3
                        )
                        if is_stopped_or_decel:
                            propagated_accidents.add((id_b, "COLLISION_PROPAGATION"))
                            
                    # Case 2: B is Accident, A is not
                    elif state_b == "Accident" and state_a != "Accident":
                        is_stopped_or_decel = (
                            feats_a["speed_norm"] < self.speed_stop_threshold * 1.5 or
                            feats_a["stop"] > 0.5 or
                            feats_a["deceleration"] > 0.3 or
                            feats_a.get("post_interaction_speed_drop", 0.0) > 0.3
                        )
                        if is_stopped_or_decel:
                            propagated_accidents.add((id_a, "COLLISION_PROPAGATION"))

        # Apply the propagated states
        for tid, reason in propagated_accidents:
            state_by_id[tid] = "Accident"
            alerts_by_id[tid] = True
            accident_reason_by_id[tid] = reason
            uncertain_by_id[tid] = False
            self.track_prev_state[tid] = "Accident"
            self.accident_lock_counters[tid] = max(self.accident_lock_counters[tid], self.accident_lock_frames)
            self.score_persist[tid] = max(self.score_persist[tid], self.persistence_frames)
            accident_confirmed_by_id[tid] = True
            score_norm_by_id[tid] = max(score_norm_by_id[tid], self.accident_score_threshold_norm)

        return {
            "active_ids": active_ids,
            "score_by_id": score_by_id,
            "score_norm_by_id": score_norm_by_id,
            "alerts_by_id": alerts_by_id,
            "state_by_id": state_by_id,
            "accident_reason_by_id": accident_reason_by_id,
            "uncertain_by_id": uncertain_by_id,
            "forced_accident_by_id": forced_accident_by_id,
            "accident_locked_by_id": accident_locked_by_id,
            "accident_confirmed_by_id": accident_confirmed_by_id,
            "detection_conf_by_id": detection_conf_by_id,
            "features_by_id": features_by_id,
            "collision_pairs": collision_pairs,
            "collision_regions": collision_regions,
        }

    # ------------------------------------------------------------------
    #  IMPROVEMENT 6: Debug overlay
    # ------------------------------------------------------------------
    def draw_visualization(self, frame_bgr, tracks, analysis):
        canvas = frame_bgr.copy()

        for tr in tracks:
            track_id = int(tr["track_id"])
            x1, y1, x2, y2 = tr["bbox"]
            score_norm = analysis["score_norm_by_id"].get(track_id, 0.0)
            state = analysis.get("state_by_id", {}).get(track_id, "Normal")
            color = state_color(state)
            thickness = 3 if state == "Accident" else 2
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

            feats = analysis.get("features_by_id", {}).get(track_id, {})
            is_forced = analysis.get("forced_accident_by_id", {}).get(track_id, False)
            label = f"ID:{track_id} {state}"
            if is_forced:
                label = f"ID:{track_id} ACCIDENT (forced)"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(canvas, (x1, max(0, y1 - 22)), (x1 + tw, y1), color, -1)
            cv2.putText(canvas, label, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

            # --- IMPROVEMENT 6: Debug overlay panel ---
            panel_items = [
                f"V:{feats.get('speed_norm',0):.2f}",
                f"Col:{feats.get('collision',0):.2f}",
                f"RelV:{feats.get('relative_velocity',0):.2f}",
                f"Stat:{feats.get('static_crash',0):.2f}",
                f"Acc:{score_norm:.2f}",
            ]
            panel_text = " | ".join(panel_items)
            panel_x = x1
            panel_y = y2 + 18
            (pw, ph), _ = cv2.getTextSize(panel_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            # background
            overlay = canvas.copy()
            cv2.rectangle(overlay,
                          (panel_x - 2, panel_y - 2),
                          (panel_x + pw + 4, panel_y + ph + 4),
                          (0, 0, 0), -1)
            canvas = cv2.addWeighted(overlay, _DEBUG_OVERLAY_ALPHA, canvas,
                                     1 - _DEBUG_OVERLAY_ALPHA, 0)
            cv2.putText(canvas, panel_text, (panel_x, panel_y + ph),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

            # trajectory
            self._draw_trajectory(canvas, track_id, state == "Accident")

        # collision region highlight
        for reg in analysis["collision_regions"]:
            x1, y1, x2, y2 = reg
            overlay = canvas.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 165, 255), -1)
            canvas = cv2.addWeighted(overlay, 0.25, canvas, 0.75, 0)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 165, 255), 2)

        # ROI
        if self.roi_points and len(self.roi_points) >= 3:
            roi_poly = np.array(self.roi_points, dtype=np.int32)
            cv2.polylines(canvas, [roi_poly], isClosed=True, color=(255, 255, 0), thickness=2)
            cv2.putText(canvas, "ROI", tuple(roi_poly[0]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        # Alert bar
        if any(analysis["alerts_by_id"].values()):
            cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 45), (0, 0, 255), -1)
            cv2.putText(canvas, "ALERT: ACCIDENT DETECTED", (20, 30),
                        cv2.FONT_HERSHEY_DUPLEX, 0.85, (255, 255, 255), 2)
        elif any(analysis.get("state_by_id", {}).get(i) == "Suspicious"
                 for i in analysis.get("active_ids", [])):
            cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 45), (0, 255, 255), -1)
            cv2.putText(canvas, "NOTICE: SUSPICIOUS MOTION", (20, 30),
                        cv2.FONT_HERSHEY_DUPLEX, 0.80, (0, 0, 0), 2)
        elif any(analysis.get("uncertain_by_id", {}).values()):
            cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 45), (180, 130, 70), -1)
            cv2.putText(canvas, "NOTICE: UNCERTAIN TRACK/DETECTION", (20, 30),
                        cv2.FONT_HERSHEY_DUPLEX, 0.75, (255, 255, 255), 2)

        return canvas

    # ------------------------------------------------------------------
    #   detect_accident, finalize_events, get_events (unchanged)
    # ------------------------------------------------------------------
    def detect_accident(self, analysis, frame_index):
        alert_ids = [tid for tid, al in analysis["alerts_by_id"].items() if al]
        uncertain_ids = [tid for tid, fl in analysis.get("uncertain_by_id", {}).items() if fl]
        states = list(analysis.get("state_by_id", {}).values())
        forced_ids = [tid for tid, fl in analysis.get("forced_accident_by_id", {}).items() if fl]

        frame_peak_score_norm = 0.0
        if analysis["score_norm_by_id"]:
            frame_peak_score_norm = max(analysis["score_norm_by_id"].values())

        frame_status = "Normal"
        if "Accident" in states:
            frame_status = "Accident"
        elif "Suspicious" in states:
            frame_status = "Suspicious"
        elif "Uncertain" in states:
            frame_status = "Uncertain"
        if forced_ids:
            alert_ids = sorted(set(alert_ids) | set(forced_ids))
            frame_status = "Accident"

        if alert_ids:
            if self._active_event is None:
                self._active_event = {
                    "event_id": len(self.event_timeline) + 1,
                    "start_frame": frame_index,
                    "peak_frame": frame_index,
                    "peak_score_norm": float(frame_peak_score_norm),
                    "end_frame": frame_index,
                    "involved_vehicle_ids": sorted(set(alert_ids)),
                }
            else:
                self._active_event["end_frame"] = frame_index
                merged = set(self._active_event["involved_vehicle_ids"]) | set(alert_ids)
                self._active_event["involved_vehicle_ids"] = sorted(merged)
                if frame_peak_score_norm > self._active_event["peak_score_norm"]:
                    self._active_event["peak_score_norm"] = float(frame_peak_score_norm)
                    self._active_event["peak_frame"] = frame_index
        elif self._active_event is not None:
            if frame_index - int(self._active_event["end_frame"]) >= self.event_end_grace:
                finalized_event = self._active_event
                self.event_timeline.append(finalized_event)
                self._events_pending_clip_save.append(finalized_event["event_id"])
                self._active_event = None

        return {
            "accident_in_frame": len(alert_ids) > 0,
            "alert_ids": sorted(alert_ids),
            "uncertain_ids": sorted(uncertain_ids),
            "forced_accident_ids": sorted(forced_ids),
            "status": frame_status,
            "confidence": float(frame_peak_score_norm),
            "events": self.get_events(finalize=False),
        }

    def finalize_events(self):
        if self._active_event is not None:
            self.event_timeline.append(self._active_event)
            self._active_event = None

    def get_events(self, finalize=False):
        if finalize:
            self.finalize_events()
        events = list(self.event_timeline)
        if self._active_event is not None:
            events.append(dict(self._active_event))
        return events

    # ------------------------------------------------------------------
    #   process_frame  (unchanged chain)
    # ------------------------------------------------------------------
    def process_frame(self, frame_bgr, frame_index):
        fps_current, fps_avg = self._update_fps()
        processed = self.preprocess_frame(frame_bgr)

        if frame_index % self.frame_skip != 0:
            self.frame_buffer.append((frame_index, processed.copy()))
            return self._make_skip_result(processed, fps_current, fps_avg)

        detections = self.detect_objects(processed)
        detections = self.apply_roi_mask(processed, detections, self.roi_points)
        tracks = self.track_objects(detections, processed, frame_index)
        tracks = self.apply_roi_mask(processed, tracks, self.roi_points)
        analysis = self.analyze_motion(
            tracks, processed.shape, detections=detections,
            frame_index=frame_index, frame_bgr=processed)
        event_state = self.detect_accident(analysis, frame_index)
        visualized = self.draw_visualization(processed, tracks, analysis)

        cv2.putText(visualized,
                    f"FPS: {fps_current:.1f} | AVG: {fps_avg:.1f}",
                    (15, visualized.shape[0] - 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        self._update_event_clip_buffers(visualized, frame_index)
        self._flush_pending_event_clips()

        return {
            "processed_frame": processed,
            "visualized_frame": visualized,
            "tracks": tracks,
            "analysis": analysis,
            "event_state": event_state,
            "fps_current": fps_current,
            "fps_avg": fps_avg,
            "saved_event_clips": self.get_saved_event_clips(),
            "skipped": False,
        }

    def _make_skip_result(self, frame, fps_c, fps_a):
        empty = {"active_ids": [], "score_by_id": {}, "score_norm_by_id": {},
                 "alerts_by_id": {}, "state_by_id": {},
                 "accident_reason_by_id": {}, "uncertain_by_id": {},
                 "forced_accident_by_id": {}, "accident_locked_by_id": {},
                 "accident_confirmed_by_id": {}, "detection_conf_by_id": {},
                 "features_by_id": {}, "collision_pairs": [],
                 "collision_regions": []}
        return {
            "processed_frame": frame, "visualized_frame": frame,
            "tracks": [], "analysis": empty,
            "event_state": {"accident_in_frame": False, "alert_ids": [],
                            "uncertain_ids": [], "forced_accident_ids": [],
                            "status": "Normal", "confidence": 0.0,
                            "events": self.get_events(finalize=False)},
            "fps_current": fps_c, "fps_avg": fps_a,
            "saved_event_clips": self.get_saved_event_clips(), "skipped": True,
        }

    # ------------------------------------------------------------------
    #  Event clip saving (unchanged)
    # ------------------------------------------------------------------
    def save_event_clip(self, frames, event_id):
        if not frames:
            return None
        h, w = frames[0].shape[:2]
        out_path = os.path.join(self.clip_output_dir, f"event_{event_id}.mp4")
        writer = open_video_writer(out_path, float(self.output_fps), w, h)
        try:
            for frame in frames:
                writer.write(prepare_video_frame_for_writer(frame, w, h))
        finally:
            writer.release()
        return out_path

    def get_saved_event_clips(self):
        return dict(self.saved_event_clips)

    def get_performance_summary(self):
        avg_fps = float(np.mean(self._fps_values)) if self._fps_values else 0.0
        return {"fps_avg": avg_fps, "fps_samples": len(self._fps_values)}

    # ------------------------------------------------------------------
    #  Internal helpers
    # ------------------------------------------------------------------
    def _update_fps(self):
        now = time.time()
        if self._last_process_ts is not None:
            dt = max(1e-6, now - self._last_process_ts)
            fps_current = 1.0 / dt
            self._fps_values.append(fps_current)
        else:
            fps_current = 0.0
        self._last_process_ts = now
        fps_avg = float(np.mean(self._fps_values)) if self._fps_values else 0.0
        return fps_current, fps_avg

    def _update_event_clip_buffers(self, frame_bgr, frame_index):
        self.frame_buffer.append((frame_index, frame_bgr.copy()))
        if self._active_event is None:
            return
        eid = int(self._active_event["event_id"])
        if eid not in self.event_clip_frames:
            start = int(self._active_event["start_frame"]) - self.clip_padding_frames
            self.event_clip_frames[eid] = [
                fr.copy() for idx, fr in self.frame_buffer if idx >= start]
        else:
            self.event_clip_frames[eid].append(frame_bgr.copy())

    def _flush_pending_event_clips(self):
        while self._events_pending_clip_save:
            eid = self._events_pending_clip_save.popleft()
            frames = self.event_clip_frames.pop(eid, [])
            clip_path = self.save_event_clip(frames, eid)
            if clip_path:
                self.saved_event_clips[eid] = clip_path
                for ev in self.event_timeline:
                    if int(ev.get("event_id", -1)) == int(eid):
                        ev["event_clip"] = clip_path
                        break

    def _map_track_confidences(self, tracks, detections):
        conf_by_track = {}
        for tr in tracks:
            tid = int(tr["track_id"])
            tbox = tr["bbox"]
            best_iou, best_conf = 0.0, 0.0
            for det in detections:
                iou = compute_iou(tbox, det["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_conf = float(det.get("confidence", 0.0))
            conf_by_track[tid] = best_conf if best_iou >= 0.05 else 0.0
        return conf_by_track

    def _extract_track_roi(self, frame_bgr, bbox):
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in bbox]
        pw = int(round((x2 - x1) * self.classifier_roi_padding))
        ph = int(round((y2 - y1) * self.classifier_roi_padding))
        x1, y1 = max(0, x1 - pw), max(0, y1 - ph)
        x2, y2 = min(w, x2 + pw), min(h, y2 + ph)
        if x2 <= x1 or y2 <= y1:
            return None
        return frame_bgr[y1:y2, x1:x2]

    def _classify_track_crop(self, crop_bgr):
        if self.classifier_model is None:
            return None, 0.0
        try:
            result = self.classifier_model.predict(source=crop_bgr, verbose=False)[0]
            probs = getattr(result, "probs", None)
            if probs is None:
                return None, 0.0
            top1_idx = int(probs.top1)
            conf = float(probs.top1conf)
            names = result.names
            label = str(names[top1_idx]) if isinstance(names, dict) else names[top1_idx]
            if label.lower() in {"accident", "accidents"}:
                return "Accident", conf
            if label.lower().replace("_", "-") in {"non accident", "non-accident", "nonaccident"}:
                return "Non-Accident", conf
            return label, conf
        except Exception:
            return None, 0.0

    def _smooth_score(self, track_id, score_norm):
        hist = self.score_history[track_id]
        hist.append(float(score_norm))
        if len(hist) < 2:
            return float(score_norm)
        return float(np.mean(hist))

    def _apply_early_trigger_boost(self, feats, score_norm):
        boost = 0.0
        if feats.get("static_crash", 0.0) >= 1.0:
            boost += self.early_trigger_boost_static
        if feats.get("collision", 0.0) >= 0.70:
            boost += self.early_trigger_boost_collision
        if feats.get("collision_persist", 0.0) >= 0.50:
            boost += self.early_trigger_boost_persist
        return max(0.0, min(1.0, float(score_norm + boost)))

    def _stabilize_state(self, track_id, frame_index, proposed_state,
                         score_norm, force_accident):
        if force_accident:
            self.forced_accident_until[track_id] = frame_index + self.forced_accident_memory_frames
        force_active = self.forced_accident_until.get(track_id, -1) >= frame_index
        prev_state = self.track_prev_state[track_id]
        state = proposed_state
        accident_reason = None
        held_reason = None

        if not force_active and prev_state == "Normal" and state == "Accident":
            state = "Suspicious"
        if prev_state == "Accident" and state == "Normal":
            state = "Suspicious"
        if force_active:
            state = "Accident"
            accident_reason = "FORCED_ACCIDENT"
        elif prev_state == "Accident" and score_norm >= max(
                0.0, self.accident_score_threshold_norm - self.post_accident_hold_margin):
            state = "Accident"
            accident_reason = "POST_ACCIDENT_HOLD"

        if state == "Accident":
            self.accident_lock_counters[track_id] = self.accident_lock_frames
        is_locked = self.accident_lock_counters[track_id] > 0
        if is_locked:
            if accident_reason is None:
                accident_reason = "ACCIDENT_LOCK"
            held_reason = ("post_accident_hold" if accident_reason == "POST_ACCIDENT_HOLD"
                           else "lock")
            state = "Accident"
            self.accident_lock_counters[track_id] = max(
                0, self.accident_lock_counters[track_id] - 1)
        if state == "Accident" and accident_reason is None:
            accident_reason = "CLASSIFIER_TRIGGER"
        if state == "Accident" and prev_state == "Accident" and held_reason is None:
            held_reason = ("post_accident_hold" if accident_reason == "POST_ACCIDENT_HOLD"
                           else "lock")
        if state != "Accident":
            accident_reason = None
            held_reason = None
        self.track_prev_state[track_id] = state
        return state, is_locked, force_active, accident_reason, held_reason

    @staticmethod
    def frames_for_seconds(desired_seconds, fps):
        return max(1, int(round(float(desired_seconds) * max(1.0, float(fps)))))

    @staticmethod
    def get_preset_config(mode="balanced", fps=12):
        key = str(mode).strip().lower()
        if key == "fast":
            return {
                "accident_score_threshold_norm": 0.62,
                "suspicious_threshold_norm": 0.46,
                "ema_alpha": 0.45, "score_history_window": 4,
                "accident_lock_frames": AADSPipeline.frames_for_seconds(1.0, fps),
                "forced_accident_memory_frames": AADSPipeline.frames_for_seconds(2.0, fps),
                "early_trigger_boost_static": 0.14,
                "early_trigger_boost_collision": 0.10,
                "early_trigger_boost_persist": 0.08,
                "weights_override": {"static_crash": 0.18, "orientation": 0.15,
                                     "collision_persist": 0.08},
            }
        if key == "strict":
            return {
                "accident_score_threshold_norm": 0.76,
                "suspicious_threshold_norm": 0.55,
                "ema_alpha": 0.72, "score_history_window": 10,
                "accident_lock_frames": AADSPipeline.frames_for_seconds(2.5, fps),
                "forced_accident_memory_frames": AADSPipeline.frames_for_seconds(4.0, fps),
                "early_trigger_boost_static": 0.08,
                "early_trigger_boost_collision": 0.05,
                "early_trigger_boost_persist": 0.04,
                "weights_override": {"static_crash": 0.16, "orientation": 0.14,
                                     "collision_persist": 0.07},
            }
        # balanced (default)
        return {
            "accident_score_threshold_norm": 0.64,
            "suspicious_threshold_norm": 0.48,
            "ema_alpha": 0.55, "score_history_window": 5,
            "accident_lock_frames": AADSPipeline.frames_for_seconds(1.6, fps),
            "forced_accident_memory_frames": AADSPipeline.frames_for_seconds(3.0, fps),
            "early_trigger_boost_static": 0.15,
            "early_trigger_boost_collision": 0.10,
            "early_trigger_boost_persist": 0.07,
            "weights_override": {"static_crash": 0.19, "orientation": 0.16,
                                 "collision_persist": 0.09},
        }

    @staticmethod
    def _deceleration_score(speed_hist):
        if len(speed_hist) < 8:
            return 0.0
        prev = list(speed_hist)[-8:-4]
        curr = list(speed_hist)[-4:]
        prev_avg = float(np.mean(prev)) if prev else 0.0
        curr_avg = float(np.mean(curr)) if curr else 0.0
        if prev_avg <= 0:
            return 0.0
        ratio = curr_avg / max(prev_avg, 1e-6)
        return max(0.0, min(1.0, 1.0 - ratio))

    @staticmethod
    def _trajectory_change_score(dir_hist):
        if len(dir_hist) < 6:
            return 0.0
        v1 = np.array(dir_hist[-6], dtype=np.float32)
        v2 = np.array(dir_hist[-1], dtype=np.float32)
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 < 1e-4 or n2 < 1e-4:
            return 0.0
        cosang = float(np.dot(v1, v2) / (n1 * n2))
        cosang = max(-1.0, min(1.0, cosang))
        angle = math.degrees(math.acos(cosang))
        return max(0.0, min(1.0, (angle - 25.0) / 75.0))

    def _draw_trajectory(self, frame_bgr, track_id, is_alert):
        pts = list(self.track_histories[track_id])
        if len(pts) < 2:
            return
        color = (0, 0, 255) if is_alert else (255, 200, 0)
        for i in range(1, len(pts)):
            cv2.line(frame_bgr, pts[i - 1], pts[i], color, 2)

    @staticmethod
    def _lane_band(center_x, frame_width, lane_count=4):
        lw = max(1, frame_width / float(lane_count))
        return max(0, min(lane_count - 1, int(center_x / lw)))

    @staticmethod
    def _scene_context_score(lane_hist, speed_norm):
        if len(lane_hist) < 5:
            return 0.0
        early = int(np.median(list(lane_hist)[-5:-3]))
        late = int(np.median(list(lane_hist)[-2:]))
        jump = abs(late - early)
        if speed_norm < 0.10:
            return 0.0
        return max(0.0, min(1.0, (jump - 0.5) / 2.5))

    def _road_blocking_score(self, lane_hist, speed_norm, abnormal_orientation):
        if len(lane_hist) < 6:
            return 0.0
        baseline = float(np.median(list(lane_hist)[:-2]))
        current = float(np.median(list(lane_hist)[-2:]))
        lane_delta = abs(current - baseline)
        lateral = max(0.0, min(1.0, lane_delta / max(1.0, self.blocking_lane_delta_threshold)))
        low_speed = 1.0 if speed_norm <= (self.low_speed_static_threshold * 1.2) else 0.4
        orient = 1.0 if abnormal_orientation else 0.6
        return max(0.0, min(1.0, lateral * low_speed * orient))

    # ---------- NEW: orientation change score (IMPROVEMENT 4) ----------
    @staticmethod
    def _aspect_ratio_change_score(aspect_hist):
        """
        Returns a score [0,1] indicating how abruptly the aspect ratio
        changed in the recent window (>= threshold = likely rotation).
        """
        if len(aspect_hist) < 6:
            return 0.0
        recent = list(aspect_hist)[-4:]
        older = list(aspect_hist)[-8:-4]
        recent_avg = float(np.mean(recent))
        older_avg = float(np.mean(older))
        change = abs(recent_avg - older_avg)
        # Scale: change of 0.4 or more -> score 1.0
        return min(1.0, change / max(_ORIENTATION_CHANGE_THR, 1e-6))
