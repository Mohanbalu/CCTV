import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import glob
from concurrent.futures import ThreadPoolExecutor
import textwrap

INPUT_DIR = os.path.join("dataset", "extracted")
OUTPUT_DIR = os.path.join("dataset", "tunnel_simulated")

def verify_dataset(input_dir):
    print("\n" + "="*50)
    print("1. DATA VERIFICATION")
    print("="*50)
    
    valid_exts = {'.png', '.jpg', '.jpeg'}
    total_images = 0
    corrupted_images = 0
    structure = {}
    
    # Fast iteration
    for root, _, files in os.walk(input_dir):
        rel_path = os.path.relpath(root, input_dir)
        num_valid = 0
        
        for f in files:
            ext = os.path.splitext(f)[1].lower()
            if ext in valid_exts:
                img_path = os.path.join(root, f)
                # Quick load to see if it's readable
                img = cv2.imread(img_path)
                if img is None:
                    corrupted_images += 1
                else:
                    num_valid += 1
                    total_images += 1
                    
        if num_valid > 0:
            structure[rel_path] = num_valid
            print(f"[*] {rel_path} -> {num_valid} valid images")
            
    print(f"\n[✓] Total Valid Images: {total_images}")
    if corrupted_images > 0:
        print(f"[!] Warning: Found {corrupted_images} corrupted/unreadable images.")
        
    return structure, total_images

def simulate_tunnel(image):
    '''
    Transforms a normal daylight CCTV frame into a harsh, noisy, low-light tunnel environment.
    '''
    # 1. Reduce Brightness
    # Alpha < 1 reduces contrast, Beta < 0 reduces brightness directly
    img_dark = cv2.convertScaleAbs(image, alpha=0.5, beta=-20)
    
    # 2. Gamma Correction (Darkens further non-linearly)
    gamma = 2.0
    invGamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    img_gamma = cv2.LUT(img_dark, table)
    
    # 3. Add Gaussian Noise (Simulates poor sensor quality in dark tunnels)
    row, col, ch = img_gamma.shape
    noise = np.random.normal(0, 25, (row, col, ch)).astype(np.float32)
    img_noisy = cv2.add(img_gamma.astype(np.float32), noise)
    img_noisy = np.clip(img_noisy, 0, 255).astype(np.uint8)
    
    # 4. Blur (Simulates exhaust/dust/fog/poor focus in tunnel)
    img_blur = cv2.GaussianBlur(img_noisy, (5, 5), 1.5)
    
    return img_blur

def process_image(paths):
    in_path, out_path = paths
    img = cv2.imread(in_path)
    if img is not None:
        simulated = simulate_tunnel(img)
        cv2.imwrite(out_path, simulated)
        return True
    return False

def generate_tunnel_dataset():
    print("\n" + "="*50)
    print("2. TUNNEL ENVIRONMENT SIMULATION")
    print("="*50)
    
    if not os.path.exists(INPUT_DIR):
        print(f"[!] Error: {INPUT_DIR} does not exist. Did you run Step 1?")
        return False
        
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    tasks = []
    valid_exts = {'.png', '.jpg', '.jpeg'}
    
    # Build tasks to retain folder structure
    for root, _, files in os.walk(INPUT_DIR):
        for f in files:
            if os.path.splitext(f)[1].lower() in valid_exts:
                in_path = os.path.join(root, f)
                rel_path = os.path.relpath(root, INPUT_DIR)
                target_dir = os.path.join(OUTPUT_DIR, rel_path)
                
                os.makedirs(target_dir, exist_ok=True)
                out_path = os.path.join(target_dir, f)
                tasks.append((in_path, out_path))
                
    print(f"[*] Preparing to simulate conditions for {len(tasks)} images...")
    
    # Execute batch processing using ThreadPool
    processed_count = 0
    with ThreadPoolExecutor(max_workers=os.cpu_count()) as executor:
        results = list(executor.map(process_image, tasks))
        processed_count = sum(results)
            
    print(f"[✓] Successfully processed and saved {processed_count} images to {OUTPUT_DIR}")
    return tasks

def display_comparisons(tasks, num_pairs=3):
    print("\n" + "="*50)
    print("3. VISUALIZATION AND VERIFICATION")
    print("="*50)
    
    if not tasks: return
    
    # Pick random images to display
    np.random.seed(42) # For consistent samples
    sample_indices = np.random.choice(len(tasks), min(num_pairs, len(tasks)), replace=False)
    
    plt.close('all')
    fig, axes = plt.subplots(num_pairs, 2, figsize=(12, 4 * num_pairs))
    
    # Handle case where num_pairs is 1
    if num_pairs == 1:
        axes = [axes]
        
    for i, idx in enumerate(sample_indices):
        in_path, out_path = tasks[idx]
        img_orig = cv2.imread(in_path)
        img_sim = cv2.imread(out_path)
        
        if img_orig is not None and img_sim is not None:
            # Convert to RGB matplotlib format
            img_orig = cv2.cvtColor(img_orig, cv2.COLOR_BGR2RGB)
            img_sim = cv2.cvtColor(img_sim, cv2.COLOR_BGR2RGB)
            
            axes[i][0].imshow(img_orig)
            axes[i][0].set_title(f"ORIGINAL:\n{os.path.basename(in_path)}")
            axes[i][0].axis('off')
            
            axes[i][1].imshow(img_sim)
            axes[i][1].set_title("TUNNEL SIMULATED:\n(Low Light, Noise, Gamma, Blur)")
            axes[i][1].axis('off')
            
    plt.tight_layout()
    print("[*] Displaying comparison window...")
    plt.show(block=True)

if __name__ == "__main__":
    print("🚀 STEP 3: DATA PREPARATION & SIMULATION INITIALIZED\n")
    
    structure, count = verify_dataset(INPUT_DIR)
    if count > 0:
        tasks = generate_tunnel_dataset()
        display_comparisons(tasks, num_pairs=3)
        print("\n✅ STEP 3 COMPLETE.")
    else:
        print("\n❌ STEP 3 FAILED: No valid images found in dataset.")
