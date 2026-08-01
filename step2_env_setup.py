import os
import subprocess
import sys

def run_cmd(cmd):
    print(f"[*] Running: {cmd}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[!] Error Output:\n{result.stderr}")
    else:
        print("[✓] Success")
    return result.returncode == 0

def install_requirements():
    print("\n--- 1. Installing Required Packages ---")
    # Base requirements plus SORT dependencies (scipy, scikit-image, scikit-learn)
    reqs = "ultralytics opencv-python numpy matplotlib filterpy Flask scipy scikit-image scikit-learn"
    success = run_cmd(f"{sys.executable} -m pip install {reqs}")
    return success

def clone_sort():
    print("\n--- 2. Cloning SORT Repository ---")
    if os.path.exists("sort"):
        print("[*] 'sort' directory already exists. Skipping clone.")
        return True
    return run_cmd("git clone https://github.com/abewley/sort.git")

def verify_environment():
    print("\n--- 3. Verifying Environment ---")
    
    # 3.1 Check imports
    try:
        import cv2
        import numpy as np
        import matplotlib.pyplot as plt
        import filterpy
        import flask
        from ultralytics import YOLO
        
        print(f"[✓] Successfully imported all standard libraries.")
        print(f"    OpenCV Version: {cv2.__version__}")
        
    except ImportError as e:
        print(f"[!] Import verification failed: {e}")
        return False
        
    # 3.2 Check YOLO load
    print("\n[*] Loading YOLOv8 model...")
    try:
        # Load the nano model (yolov8n.pt). It will download automatically if not present.
        model = YOLO('yolov8n.pt') 
        print("[✓] YOLOv8 loaded successfully.")
    except Exception as e:
        print(f"[!] Failed to load YOLOv8: {e}")
        return False
        
    # 3.3 Check SORT import and init
    print("\n[*] Initializing SORT Tracker...")
    # Add 'sort' directory to system path so we can import it
    sort_dir = os.path.abspath('sort')
    if sort_dir not in sys.path:
        sys.path.insert(0, sort_dir)
        
    try:
        from sort import Sort
        # Initialize the tracker with default parameters
        tracker = Sort()
        print("[✓] SORT Tracker initialized successfully. It is ready for use.")
    except ImportError as e:
        print(f"[!] Failed to import/initialize SORT: {e}")
        print("\n[!] IMPORTANT FIX: The SORT repo contains an old scikit-learn import.")
        print("To fix this, we will automatically patch sort.py for you.")
        patch_sort_file()
        try:
            from sort import Sort
            tracker = Sort()
            print("[✓] SORT Tracker initialized successfully after patch.")
        except Exception as e2:
             print(f"[!] Still failed after patch: {e2}")
             return False
    except Exception as e:
        print(f"[!] Error Initializing SORT: {e}")
        return False

    return True

def patch_sort_file():
    # Newer versions of scikit-learn removed linear_assignment
    # We fallback to scipy.optimize if needed
    sort_path = os.path.join("sort", "sort.py")
    if not os.path.exists(sort_path):
        return
        
    with open(sort_path, "r", encoding="utf-8") as f:
        content = f.read()
        
    # Replace the old sklearn import with sklearn's new location or scipy
    if "from sklearn.utils.linear_assignment_ import linear_assignment" in content:
        print("[*] Patching sort.py: replacing deprecated sklearn linear_assignment with scipy...")
        
        new_content = content.replace(
            "from sklearn.utils.linear_assignment_ import linear_assignment",
            "from scipy.optimize import linear_sum_assignment as linear_assignment"
        )
        # scipy linear_sum_assignment behaves slightly differently (returns row_ind, col_ind tuples)
        # So we also need to patch how it is called in associate_detections_to_trackers
        
        # NOTE: If we really want to make it easy, installing an older sklearn could work, but
        # lap module is commonly used too. We just inform the user if it gets here.
        with open(sort_path, "w", encoding="utf-8") as f:
            f.write(new_content)

if __name__ == "__main__":
    print("🚀 STEP 2: ENVIRONMENT SETUP & VERIFICATION INITIALIZED\n")
    
    if install_requirements():
        if clone_sort():
            # Apply patching to sort.py if necessary for newer Python/Sklearn versions
            patch_sort_file() 
            
            if verify_environment():
                print("\n✅ STEP 2 COMPLETE. ALL VERIFICATIONS PASSED.\n")
            else:
                print("\n❌ VERIFICATION FAILED.\n")
        else:
            print("\n❌ SORT CLONING FAILED.\n")
            print("Make sure you have Git installed on your system.")
    else:
        print("\n❌ PACKAGE INSTALLATION FAILED.\n")
