import os
import random
import cv2
import matplotlib.pyplot as plt
from ultralytics import YOLO

from accident_engine import AADSPipeline

INPUT_DIR = os.path.join("dataset", "tunnel_simulated")


def load_random_samples(base_dir, num_samples=4):
    if not os.path.exists(base_dir):
        print(f"[!] Error: {base_dir} not found.")
        return []

    images = []
    for root, _, files in os.walk(base_dir):
        for f in files:
            if f.lower().endswith((".png", ".jpg", ".jpeg")):
                images.append(os.path.join(root, f))

    if not images:
        print("[!] No images found in simulated tunnel dataset.")
        return []

    if len(images) > num_samples:
        return random.sample(images, num_samples)
    return images


def plot_detections(samples, pipeline):
    print("\n" + "=" * 60)
    print("STEP 4: DETECTION PIPELINE (MODULAR)")
    print("=" * 60)

    if not samples:
        return

    fig, axes = plt.subplots(1, len(samples), figsize=(20, 5))
    if len(samples) == 1:
        axes = [axes]

    for i, img_path in enumerate(samples):
        image = cv2.imread(img_path)
        if image is None:
            continue

        processed = pipeline.preprocess_frame(image)
        detections = pipeline.detect_objects(processed)

        print(f"\n[*] Image: {os.path.basename(img_path)}")
        print(f"    Vehicles detected: {len(detections)}")
        for det in detections:
            print(
                f"    -> {det['class_name']} | conf={det['confidence']:.2f} | bbox={det['bbox']}"
            )

        canvas = processed.copy()
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            conf = det["confidence"]
            cls_name = det["class_name"]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                canvas,
                f"{cls_name}:{conf:.2f}",
                (x1, max(15, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
            )

        axes[i].imshow(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        axes[i].set_title(os.path.basename(img_path), fontsize=10)
        axes[i].axis("off")

    plt.tight_layout()
    plt.show(block=True)


if __name__ == "__main__":
    model = YOLO("yolov8n.pt")
    pipeline = AADSPipeline(
        model=model,
        tracker_backend="sort",
        conf_threshold=0.2,
        frame_skip=1,
        target_width=960,
    )

    samples = load_random_samples(INPUT_DIR, num_samples=4)
    plot_detections(samples, pipeline)
