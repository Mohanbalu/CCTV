import os
import zipfile
import glob
from pathlib import Path
import matplotlib.pyplot as plt
import cv2
import textwrap

EXTRACT_DIR = os.path.join("dataset", "extracted")

def locate_dataset():
    possible_paths = ["dataset.zip", os.path.join("dataset", "dataset.zip")]
    for path in possible_paths:
        if os.path.exists(path):
            print(f"[*] Found dataset at: {path}")
            return path
    
    print("[!] ERROR: 'dataset.zip' not found.")
    print(f"    Please ensure the dataset file exists at one of these locations:")
    for path in possible_paths:
        print(f"      - .\\{path}")
    return None

def extract_dataset(zip_path):
    print(f"[*] Extracting '{zip_path}' to '{EXTRACT_DIR}'...")
    os.makedirs(EXTRACT_DIR, exist_ok=True)
    
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(EXTRACT_DIR)
        print(f"[✓] Extraction complete -> {EXTRACT_DIR}")
        return True
    except zipfile.BadZipFile:
        print(f"[!] ERROR: The file '{zip_path}' is not a valid zip file.")
        return False
    except Exception as e:
        print(f"[!] ERROR: Extraction failed: {e}")
        return False

def show_folder_structure_and_counts(extract_dir):
    print("\n" + "="*50)
    print("📁 FOLDER STRUCTURE & STATISTICS")
    print("="*50)
    
    total_images = 0
    total_videos = 0
    valid_image_exts = {'.png', '.jpg', '.jpeg'}
    valid_video_exts = {'.mp4', '.avi', '.mkv'}
    
    sample_images = []

    for root, dirs, files in os.walk(extract_dir):
        # Calculate level for tree representation
        level = root.replace(extract_dir, '').count(os.sep)
        indent = ' ' * 4 * level
        folder_name = os.path.basename(root)
        if not folder_name:
            folder_name = "extracted"
        print(f"{indent}📂 {folder_name}/")
        
        subindent = ' ' * 4 * (level + 1)
        
        num_imgs = 0
        num_vids = 0
        
        for f in files:
            ext = os.path.splitext(f)[1].lower()
            if ext in valid_image_exts:
                num_imgs += 1
                total_images += 1
                if len(sample_images) < 4:
                    sample_images.append(os.path.join(root, f))
            elif ext in valid_video_exts:
                num_vids += 1
                total_videos += 1
                
        if num_imgs > 0 or num_vids > 0:
            print(f"{subindent}└── 📊 Contains: {num_imgs} Images, {num_vids} Videos")

    print("\n" + "-"*50)
    print(f"📈 TOTAL IMAGES: {total_images}")
    print(f"📈 TOTAL VIDEOS: {total_videos}")
    print("="*50 + "\n")
    
    return sample_images

def verify_dataset(sample_images):
    if not sample_images:
        print("[!] No images found in the extracted directory to display.")
        return
        
    print("[*] Displaying up to 4 sample images for verification...")
    # Close any existing plots first
    plt.close('all')
    
    num_samples = min(len(sample_images), 4)
    fig, axes = plt.subplots(1, num_samples, figsize=(15, 5))
    
    # Handle single image case where axes is not an array
    if num_samples == 1:
        axes = [axes]
        
    for ax, img_path in zip(axes, sample_images[:num_samples]):
        img = cv2.imread(img_path)
        if img is not None:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            ax.imshow(img)
            ax.set_title(textwrap.shorten(os.path.basename(img_path), width=20))
            ax.axis('off')
        else:
            ax.set_title("Could not read image")
            ax.axis('off')
            
    plt.tight_layout()
    plt.show(block=True)

if __name__ == "__main__":
    print("🚀 STEP 1: DATASET ACQUISITION (LOCAL) INITIALIZED\n")
    
    # 1. Locate dataset
    zip_location = locate_dataset()
    if zip_location:
        # 2 & 3. Extract and Validate
        if extract_dataset(zip_location):
            # 4. Analyze Structure and Count
            samples = show_folder_structure_and_counts(EXTRACT_DIR)
            
            # 5. Verification Display
            verify_dataset(samples)
            
            print("\n✅ STEP 1 COMPLETE.")
    else:
        print("\n❌ STEP 1 FAILED: Cannot proceed without dataset.zip.")
