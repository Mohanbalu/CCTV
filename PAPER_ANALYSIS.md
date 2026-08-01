
# COMPLETE ACADEMIC PROJECT DOCUMENTATION
## Paper Analysis: Deep Learning for Automatic Accident Detection in Tunnel CCTV

---

======================================================================
1. PAPER INFORMATION
======================================================================

| Field                | Detail                                                                 |
|----------------------|------------------------------------------------------------------------|
| **Paper Title**      | An Application of a Deep Learning Algorithm for Automatic Detection of Unexpected Accidents Under Bad CCTV Monitoring Conditions in Tunnels |
| **Authors**          | Kyu Beom Lee, Hyu Soung Shin                                           |
| **Affiliation**      | Korea Institute of Civil Engineering and Building Technology (KICT); University of Science & Technology (UST); Department of Extreme Environment Research Center |
| **Publication Year** | 2019                                                                   |
| **Conference**       | 2019 International Conference on Deep Learning and Machine Learning in Emerging Applications (Deep-ML) |
| **Publisher**        | IEEE                                                                   |
| **DOI**              | 10.1109/Deep-ML.2019.00010                                             |
| **ISBN**             | 978-1-7281-2914-3/19/$31.00 ©2019 IEEE                                 |
| **Research Domain**  | Computer Vision, Deep Learning, Traffic Safety, Tunnel Monitoring       |
| **Keywords**         | Faster R-CNN for Object Detection, Object Tracking Algorithm, Object Detection and Tracking System, Detection for Unexpected Events, Tunnel CCTV Accident Detection System |

---

======================================================================
2. ABSTRACT ANALYSIS
======================================================================

### Simplified Explanation

The paper proposes a system called **ODTS (Object Detection and Tracking System)** that combines deep learning-based object detection (**Faster R-CNN**) with a conventional object tracking algorithm (**SORT**) to automatically detect accidents in tunnel CCTV footage.

### Detailed Breakdown

- **Problem Addressed**: Tunnel CCTV monitoring systems fail in tunnel environments due to low illuminance, dark color tones, and interference from vehicle tail lights and warning lights. Existing outdoor traffic detection systems do not work inside tunnels.

- **Proposed Solution**: An ODTS that integrates Faster R-CNN (for detecting objects) with the SORT algorithm (for tracking objects across frames with unique IDs). The system is combined with a **Car Accident Detection Algorithm (CADA)** that uses tracking information to determine Stop and Wrong-Way Driving (WWD) events.

- **Methodology**: The system processes video frames at specified time intervals, detects objects using Faster R-CNN, assigns unique IDs using SORT, and then uses CADA to periodically analyze bounding box changes to classify four accident types: (1) Wrong-Way Driving, (2) Stop, (3) Person out of vehicle, (4) Fire.

- **Results**: The deep learning model achieved Average Precision (AP) of **0.8479 for Car**, **0.7161 for Person**, and **0.9085 for Fire**. The complete system detected all four accident types within **10 seconds** of occurrence.

- **Conclusion**: The system successfully demonstrates that combining deep learning detection with tracking enables dynamic object information extraction for tunnel accident monitoring. The detection capacity can be enhanced automatically as the training dataset grows.

---

======================================================================
3. PROBLEM STATEMENT
======================================================================

### Existing Problem
Automatic object detection systems developed for outdoor road environments **fail to operate in tunnel environments** due to specific characteristics of tunnel CCTV footage.

### Why This Problem is Important
- Driving in road tunnels is dangerous due to limited evacuation space compared to general highways.
- Drivers must be informed immediately when emergencies occur in tunnels.
- South Korean national regulation mandates monitoring of four target events: **Person, Fire, Stop, and Wrong-Way Driving (WWD)**.
- Manual monitoring of tunnel CCTVs is labor-intensive and error-prone.

### Challenges (from the paper)
1. **Low Illuminance**: Tunnel videos have very low light levels, greatly influenced by vehicle tail lights and warning lights.
2. **Dark Color Tone**: The tunnel environment produces uniformly dark-colored video, fundamentally different from outdoor road imagery.
3. **Fire Detection Difficulty**: Fire events are infrequent in tunnels, leading to very small training datasets for fire detection, increasing false detection risk.
4. **Person Detection Difficulty**: Person objects in tunnel videos appear as long, tiny shapes at small sizes, reducing detection accuracy.
5. **Object Tracking Dependency on Detection**: SORT tracking uses only bounding box information without image features, so tracking performance is heavily dependent on detection quality.

### Research Motivation
The authors sought to create a specialized tunnel CCTV accident detection system because existing general-purpose traffic monitoring systems cannot handle the unique visual conditions inside tunnels.

---

======================================================================
4. OBJECTIVES
======================================================================

1. **Develop an Object Detection and Tracking System (ODTS)** that combines Faster R-CNN with SORT algorithm for tunnel CCTV monitoring.

2. **Detect four target accident types** as mandated by South Korean national regulation:
   - Wrong-Way Driving (WWD)
   - Stop (vehicle stopping in tunnel)
   - Person out of vehicle in tunnel
   - Fire

3. **Overcome tunnel-specific visual challenges** (low illuminance, dark tones, tail light interference) through specialized training data.

4. **Assign unique IDs to detected objects** and track them over time using bounding box comparison across frames.

5. **Implement the Car Accident Detection Algorithm (CADA)** to classify Stop and WWD events using IoU and IoL metrics.

6. **Reduce false fire detections** by introducing a "No Fire" object class for misleading objects (tunnel lights, tail lights).

7. **Enable automatic performance improvement** as the training dataset grows over time without code changes.

8. **Detect all accident types within 10 seconds** of occurrence.

---

======================================================================
5. EXISTING SYSTEM
======================================================================

### Existing Approaches (from literature review)

| Reference | Approach | Technology | Limitation |
|-----------|----------|------------|------------|
| Lee et al. [1] | On-road vehicle detection for self-driving | CNN for classification + tracking center point | Cannot assign unique IDs; limited to bird's eye view localization |
| Cao et al. [2] | Satellite vehicle monitoring | CNN + SVM binary classification | Binary classification only; no tracking |
| Arinaldi et al. [3] | Vehicle speed estimation & traffic analysis | Gaussian Mixture Model + SVM vs Faster R-CNN | Compared with older methods; no tracking IDs |

### Existing Workflow
1. Receive video frame
2. Apply object detection (CNN/SVM/Faster R-CNN)
3. Obtain bounding boxes
4. Display results

### Existing Technologies
- **Convolutional Neural Networks (CNN)**: For feature extraction and classification
- **Support Vector Machine (SVM)**: For binary classification of detected vehicles
- **Faster R-CNN**: For object detection (showed superior performance over GMM+SVM)
- **Gaussian Mixture Model (GMM)**: For background subtraction in older systems

### Existing Architecture
```
Input Image → CNN Feature Extraction → SVM/Classifier → Bounding Box → Output
```
(No tracking component; detection-only systems)

### Key Gap Identified
All existing approaches could detect objects but **could not assign unique IDs to detected objects and track them over time**. This limitation motivated the development of ODTS.

---

======================================================================
6. LIMITATIONS OF EXISTING SYSTEM
======================================================================

### Explicitly Stated Limitations

1. **No Object Tracking**: Existing systems could detect objects but could not assign unique IDs and track objects over time.

2. **Tunnel Incompatibility**: Systems developed for outdoor roads failed in tunnels due to low illuminance and dark color tones.

3. **Tail Light Interference**: Vehicle tail lights and warning lights caused false detections in tunnel environments.

4. **Insufficient Fire Training Data**: Only 857 fire objects were available, leading to high probability of false/missed fire detection.

5. **Low Person Detection AP**: Person objects appeared as small, elongated shapes, resulting in relatively low detection accuracy (AP = 0.7161).

6. **Dependence on Detection Quality**: SORT tracking performance is directly affected by object detection accuracy since SORT uses only bounding box information.

7. **Training Data Overlap with Test Data**: The four test videos used for accident detection evaluation were also part of the training dataset, limiting generalizability.

8. **Frame Interval Sensitivity**: Object tracking ability degrades significantly when frame interval exceeds 6 frames.

9. **Detection Latency**: Stop and WWD events had detection delays (2-8 seconds) due to the 2.4-second CADA analysis cycle.

10. **Need for Field Testing**: The system required additional testing with real tunnel installations and separate test videos.

### Implied Limitations

11. **No Deep SORT**: The system uses basic SORT, which does not use appearance features for re-identification.
12. **No Real-Time Processing at Scale**: Processing multiple camera feeds simultaneously requires optimization of frame intervals.
13. **Limited to Four Event Types**: The system is designed only for Person, Fire, Stop, and WWD.
14. **No Night Enhancement**: No image preprocessing for low-light tunnel conditions beyond training data.

---

======================================================================
7. PROPOSED SYSTEM
======================================================================

### Complete Proposed Workflow

The proposed system is called **ODTS (Object Detection and Tracking System)** combined with **CADA (Car Accident Detection Algorithm)**.

### Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    TUNEL CCTV ACCIDENT DETECTION SYSTEM          │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐  │
│  │ CCTV     │───▶│ ROI      │───▶│ Crop &   │───▶│ Faster   │  │
│  │ Video    │    │ Selection│    │ Warp     │    │ R-CNN    │  │
│  └──────────┘    └──────────┘    └──────────┘    │ Detection│  │
│                                                   └─────┬────┘  │
│                                                         │       │
│                              ┌──────────────────────────┤       │
│                              │                          │       │
│                              ▼                          ▼       │
│                     ┌──────────────┐          ┌──────────────┐  │
│                     │ Car          │          │ Fire / Person │  │
│                     │ Tracking     │          │ Direct Alert  │  │
│                     │ (SORT)       │          └──────────────┘  │
│                     └──────┬───────┘                            │
│                            │                                    │
│                            ▼                                    │
│                     ┌──────────────┐                            │
│                     │ CADA         │                            │
│                     │ (IoU + IoL)  │                            │
│                     └──────┬───────┘                            │
│                            │                                    │
│              ┌─────────────┼─────────────┐                     │
│              ▼             ▼             ▼                      │
│        ┌──────────┐ ┌──────────┐ ┌──────────┐                 │
│        │ Stop     │ │ WWD      │ │ Accident │                 │
│        │ Detected │ │ Detected │ │ Alert    │                 │
│        └──────────┘ └──────────┘ └──────────┘                 │
└─────────────────────────────────────────────────────────────────┘
```

### Processing Stages

**Stage 1: Video Frame Acquisition**
- Receive CCTV video frames at specified time interval `c`
- Frame interval set to 6 frames at 30fps (i.e., every 0.2 seconds)

**Stage 2: ROI Selection and Image Preprocessing**
- Set Region of Interest (ROI) on CCTV screen
- Crop and warp the extracted image from ROI
- Purpose: Remove unnecessary areas and normalize object sizes for coherent Stop/WWD detection

**Stage 3: Object Detection (Faster R-CNN)**
- Detect target objects: Car, Person, Fire
- Also detect "No Fire" objects to reduce fire false detections
- Output: Bounding boxes (BBox) and class labels

**Stage 4: Object Tracking (SORT)**
- Assign unique ID numbers to each detected Car object
- Predict next position of tracked objects using Kalman filter
- Match objects across frames using IoU with threshold of 0.3
- Objects with IoU < 0.3 considered disappeared; new objects assigned new IDs

**Stage 5: Car Accident Detection Algorithm (CADA)**
- Run periodically (every 2.4 seconds)
- Compare previous cycle BBox with current cycle BBox for each tracked Car ID
- **Stop Detection**: Using IoU ≥ 0.9 (position and size remain unchanged)
- **WWD Detection**: Using IoL < 0.75 with opposite vertical direction

**Stage 6: Accident Alert**
- Direct alerts for Fire and Person detection
- CADA-triggered alerts for Stop and WWD
- All detections displayed on visualization program

### Working Principle

The system works on the principle that **object tracking provides dynamic information** (movement, direction, speed) that **static object detection alone cannot provide**. By combining Faster R-CNN detection with SORT tracking, the system gains the ability to:
1. Identify the same vehicle across frames (via unique IDs)
2. Track vehicle movement patterns over time
3. Detect anomalies (stopping, wrong-way driving) by comparing temporal bounding box changes

---

======================================================================
8. DATASET DETAILS
======================================================================

| Field                      | Detail                                        |
|----------------------------|-----------------------------------------------|
| **Dataset Name**           | Tunnel CCTV Accident Event Images             |
| **Dataset Source**         | Tunnel monitoring sites (real-world CCTV footage) |
| **Download Platform**      | Not Mentioned in the Paper (proprietary)      |
| **Number of Videos**       | 45                                            |
| **Number of Images**       | 70,914 (frames extracted from videos)         |
| **Training/Test Split**    | **Not separated** — all data used for training |
| **Validation Split**       | Not Mentioned in the Paper                    |

### Object Distribution

| Class     | Number of Objects |
|-----------|-------------------|
| Car       | 427,554           |
| Fire      | 857               |
| Person    | 44,862            |
| **Total** | **473,273**       |

### Additional Classes
| Class     | Purpose                                    |
|-----------|--------------------------------------------|
| No Fire   | Misleading objects (tunnel lights, tail lights) to reduce fire false detection |

### Annotation Details
- **Bounding Box Labels**: Yes (BBox coordinates for each object)
- **Ground Truth**: Manually annotated by researchers
- **Annotation Method**: Not explicitly detailed in the paper
- **Class Labels**: Car, Fire, Person, No Fire

### Dataset Challenges
1. **Class Imbalance**: Fire objects (857) are drastically fewer than Car (427,554)
2. **Continuous Frames**: Images from same video share background, only differ in object presence
3. **Small Object Size**: Person objects appear as tiny shapes
4. **Temporal Continuity**: Adjacent frames are highly correlated, making train/test split problematic

---

======================================================================
9. DATA PREPROCESSING
======================================================================

| Preprocessing Step | Description | Purpose |
|---------------------|-------------|---------|
| **ROI Selection** | Define Region of Interest on CCTV screen | Focus processing on road area only |
| **Cropping** | Extract image within ROI boundary | Remove irrelevant areas (walls, ceiling) |
| **Perspective Warp** | Warp cropped image to normalize perspective | Make near and far objects appear similar size for coherent Stop/WWD detection |
| **Frame Extraction** | Divide 45 videos into individual frames | Convert video to 70,914 still images for training |
| **No Data Augmentation** | Not explicitly mentioned | Dataset was sufficient for training |
| **No Train/Test Split** | All 70,914 images used for training | Maintains video continuity for stable detection |

### Why Each Step is Used

- **ROI + Crop + Warp**: Different from standard approaches — the purpose is specifically to achieve a "coherent standard" for identifying Stop and WWD events. By warping the perspective, objects at different distances appear at comparable sizes, making IoU and IoL thresholds more reliable.

- **No Train/Test Split**: Because images within each video share the same background, splitting would cause the inference performance to appear artificially high while degrading the stability of object detection across whole videos. This would "adversely affect the detection performance of the accident."

---

======================================================================
10. TECHNOLOGIES USED
======================================================================

| Category            | Technology                                      |
|---------------------|------------------------------------------------|
| **Programming Language** | Not explicitly mentioned (implied Python/C++)  |
| **Deep Learning Framework** | TensorFlow 1.3.0                          |
| **Object Detection Model** | Faster R-CNN                               |
| **Object Tracking Algorithm** | SORT (Simple Online and Realtime Tracking) |
| **Operating System** | Linux                                          |
| **GPU**             | NVIDIA GTX 1070                                |
| **Training Time**   | 60 hours                                       |
| **Training Epochs** | 10                                             |
| **Visualization**   | Custom visualization program for detection results |

### Technology Summary Table

| Component          | Technology Choice       | Justification from Paper                     |
|--------------------|------------------------|----------------------------------------------|
| Detection Network  | Faster R-CNN           | Superior to GMM+SVM for vehicle detection    |
| Tracking Algorithm | SORT                   | Enables multi-object tracking at 100-300fps  |
| Framework          | TensorFlow 1.3.0       | Not Mentioned (likely research standard at time) |
| Hardware           | NVIDIA GTX 1070        | Not Mentioned (research lab standard)        |

---

======================================================================
11. DEEP LEARNING MODEL
======================================================================

| Parameter             | Value / Detail                              |
|-----------------------|---------------------------------------------|
| **Model Name**        | Faster R-CNN                                |
| **Base Architecture** | Region Proposal Networks (RPN) + Fast R-CNN  |
| **Framework**         | TensorFlow 1.3.0                            |
| **Training Epochs**   | 10                                          |
| **Training Time**     | 60 hours                                    |
| **Hardware**          | NVIDIA GTX 1070                             |
| **Object Classes**    | Car, Person, Fire, No Fire                  |
| **Evaluation Metric** | Average Precision (AP)                      |
| **Loss Function**     | Not Mentioned in the Paper (standard Faster R-CNN multi-task loss) |
| **Optimizer**         | Not Mentioned in the Paper                  |
| **Learning Rate**     | Not Mentioned in the Paper                  |
| **Batch Size**        | Not Mentioned in the Paper                  |
| **Image Resolution**  | Not Mentioned in the Paper                  |
| **Inference Speed**   | Not Mentioned in the Paper                  |

### Model Architecture (from paper)
Faster R-CNN consists of:
1. **Feature Extraction Network** (backbone CNN)
2. **Region Proposal Network (RPN)**: Proposes regions of interest
3. **Fast R-CNN**: Classifies proposals and refines bounding boxes

The paper does not specify which backbone architecture (VGG, ResNet, etc.) was used.

---

======================================================================
12. OBJECT DETECTION
======================================================================

| Parameter                  | Detail                                      |
|----------------------------|---------------------------------------------|
| **Detection Algorithm**    | Faster R-CNN                                |
| **Confidence Threshold**   | Not Mentioned in the Paper                  |
| **Bounding Box Method**    | Region Proposal Network (RPN)               |
| **Object Classes**         | Car, Person, Fire, No Fire                  |
| **Detection Pipeline**     | Input → ROI → Crop/Warp → Faster R-CNN → BBox + Class |
| **Detection Per Frame**    | All objects within ROI                      |
| **No Fire Class**          | Custom class for reducing fire false detections |

### Detection Results (Average Precision)

| Class  | AP Score | Number of Objects | Notes                     |
|--------|----------|-------------------|---------------------------|
| Car    | 0.8479   | 427,554           | Highest reliability       |
| Person | 0.7161   | 44,862            | Low due to small size     |
| Fire   | 0.9085   | 857               | High AP but limited data  |

### Fire Detection Strategy
- Introduced "No Fire" class for objects that resemble fire (tunnel lights, tail lights)
- This is a predefined object class in Faster R-CNN training (not background exclusion)
- Result: Reduced false fire detections on untrained data

---

======================================================================
13. OBJECT TRACKING
======================================================================

| Parameter                  | Detail                                      |
|----------------------------|---------------------------------------------|
| **Tracking Algorithm**     | SORT (Simple Online and Realtime Tracking)  |
| **Tracking Speed**         | 100-300 fps                                 |
| **Tracking Method**        | IoU-based association                       |
| **IoU Threshold**          | 0.3 (minimum for same object)               |
| **ID Assignment**          | New unique ID for objects with IoU < 0.3     |
| **Position Prediction**    | Kalman Filter                               |
| **Assignment Algorithm**   | Hungarian Algorithm                         |
| **Frame Interval**         | 6 frames (at 30fps)                         |
| **Tracked Object Class**   | Car only (for Stop/WWD detection)           |
| **Tracking BBox Count**    | `u` (may differ from detection count `n`)   |

### Tracking Workflow
1. At time T: Faster R-CNN detects `n` objects → obtain BBox_t and Class_t
2. SORT assigns unique IDs (ID_t) and predicts next positions (BBox'_t)
3. At time T+c: Detect `n'` new objects → BBox_{T+c} and Class_{T+c}
4. Calculate IoU between predicted positions BBox'_{T+c} and detected BBox_{T+c}
5. Pair with highest IoU = same object with same ID
6. IoU < 0.3 → object disappeared from ROI
7. Any unpaired detection = new object → assign new ID
8. Repeat for each frame interval

### Kalman Filter
- Used for predicting the next position of detected objects
- State vector includes position and velocity
- Provides smooth trajectory estimation

### Hungarian Algorithm
- Solves the assignment problem between detected objects and tracked objects
- Minimizes total IoU distance across all possible pairings

---

======================================================================
14. FEATURE EXTRACTION
======================================================================

| Feature                | Description                                             |
|------------------------|---------------------------------------------------------|
| **Bounding Box (BBox)** | [x1, y1, x2, y2] coordinates of detected objects       |
| **Class Label**         | Car, Person, Fire, No Fire                              |
| **Tracking ID**         | Unique integer assigned by SORT                         |
| **IoU (Intersection over Union)** | Ratio of overlapping area between current and previous BBox |
| **IoL (Intersection over Line)** | Ratio of overlapping vertical lengths between BBoxs (for WWD) |
| **Vertical Direction**  | Direction of vehicle movement (for WWD detection)       |
| **BBox Position Change** | Temporal change in bounding box coordinates             |
| **BBox Size Change**    | Temporal change in bounding box dimensions              |
| **Object Class Persistence** | Whether same class appears consistently over frames |

### IoL Formula (Equation from paper)

```
IoL = Overlapped Length of Vertical Length of BBox
      ─────────────────────────────────────────────
      Union Length of Vertical Length of BBox
```

- Uses **only the vertical component** of the bounding box
- Purpose: Detect vehicle orientation reversal (wrong-way driving)

---

======================================================================
15. ALGORITHMS
======================================================================

| Algorithm            | Purpose                                    | Justification                                |
|----------------------|--------------------------------------------|----------------------------------------------|
| **Faster R-CNN**     | Object Detection                           | Superior accuracy over GMM+SVM (demonstrated in [3]); real-time capable |
| **SORT**             | Multi-Object Tracking                      | Fast tracking at 100-300fps; uses only BBox info; lightweight |
| **Kalman Filter**    | Position Prediction                        | Predicts next object position for tracking continuity |
| **Hungarian Algorithm** | Optimal Assignment                      | Solves detection-to-track matching optimally |
| **CADA**             | Accident Event Classification              | Custom algorithm for Stop (IoU≥0.9) and WWD (IoL<0.75) detection |

### Algorithm Selection Justification (from paper)

- **Faster R-CNN over GMM+SVM**: Arinaldi et al. [3] demonstrated that Faster R-CNN detects vehicle position and type more accurately than Gaussian Mixture Model + SVM.

- **SORT**: Chosen for its speed (100-300fps) and simplicity, enabling real-time tracking for multiple camera feeds.

- **IoU-based Tracking**: Chosen because it uses only bounding box information without requiring image features, making it lightweight.

- **IoL for WWD**: Vertical-only comparison specifically designed for detecting direction reversal in warped tunnel images.

---

======================================================================
16. SYSTEM WORKFLOW (Step-by-Step)
======================================================================

1. **CCTV video input** is received from tunnel cameras
2. **Region of Interest (ROI)** is defined on each CCTV screen
3. **Frame extraction** occurs at specified time interval `c` (6 frames at 30fps)
4. **ROI cropping and perspective warping** normalizes the image
5. **Faster R-CNN inference** detects objects (Car, Person, Fire, No Fire)
6. **Bounding boxes and class labels** are obtained for each detected object
7. **SORT tracker assigns unique IDs** to Car objects using IoU matching
8. **Kalman filter predicts** next positions of tracked objects
9. **Hungarian algorithm** matches current detections to existing tracks
10. **CADA executes every 2.4 seconds**, comparing:
    - IoU between current and previous BBox (for Stop detection)
    - IoL between current and previous BBox (for WWD detection)
11. **Event classification**:
    - IoU ≥ 0.9 → **Stop event detected**
    - IoL < 0.75 + opposite direction → **WWD event detected**
    - Fire object detected → **Fire event detected**
    - Person object detected → **Person event detected**
12. **Visualization program** displays detection results on video
13. **Alert triggered** within 10 seconds of accident occurrence

---

======================================================================
17. FLOWCHART
======================================================================

```
                    ┌─────────────────────┐
                    │   TUNNEL CCTV VIDEO  │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │  FRAME EXTRACTION    │
                    │  (every 6 frames)    │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │   ROI SELECTION      │
                    │   (Define road area) │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │   CROP & WARP        │
                    │   (Normalize image)  │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │   FASTER R-CNN       │
                    │   OBJECT DETECTION   │
                    └──────────┬──────────┘
                               │
                ┌──────────────┼──────────────┐
                ▼              ▼              ▼
        ┌──────────────┐ ┌──────────────┐ ┌──────────────┐
        │  Detect Car  │ │ Detect Person│ │ Detect Fire  │
        │  + No Fire   │ │              │ │ (+ No Fire)  │
        └──────┬───────┘ └──────┬───────┘ └──────┬───────┘
               │                │                │
               ▼                ▼                ▼
        ┌──────────────┐ ┌──────────────┐ ┌──────────────┐
        │  SORT         │ │ Direct Alert │ │ Direct Alert │
        │  TRACKING     │ │ (Person)     │ │ (Fire)       │
        │  (Assign IDs) │ │              │ │              │
        └──────┬───────┘ └──────────────┘ └──────────────┘
               │
               ▼
        ┌──────────────┐
        │  CADA         │
        │  (every 2.4s) │
        └──────┬───────┘
               │
         ┌─────┼─────┐
         ▼           ▼
  ┌────────────┐ ┌────────────┐
  │ IoU ≥ 0.9  │ │ IoL < 0.75 │
  │ → STOP     │ │ → WWD      │
  └─────┬──────┘ └─────┬──────┘
        │              │
        ▼              ▼
  ┌─────────────────────────┐
  │    ACCIDENT ALERT       │
  │  (within 10 seconds)    │
  └─────────────────────────┘
```

---

======================================================================
18. PERFORMANCE METRICS
======================================================================

### Object Detection Performance

| Metric             | Car     | Person  | Fire    |
|--------------------|---------|---------|---------|
| **Average Precision (AP)** | 0.8479 | 0.7161 | 0.9085 |
| **Number of Objects** | 427,554 | 44,862 | 857 |

### Accident Detection Performance

| Accident Type      | Video Length | Occurrence Time | Detected Time | Detection Delay |
|--------------------|-------------|-----------------|---------------|-----------------|
| **Stop**           | 126s        | 5s              | 7s            | 2s              |
| **Wrong Way Driving** | 29s     | 4s              | 12s           | 8s              |
| **Fire**           | 64s         | 29s             | 29s           | 0s (immediate)  |
| **Person**         | 72s         | 50s             | 50s           | 0s (immediate)  |

### System Performance

| Metric                      | Value              |
|-----------------------------|--------------------|
| **SORT Tracking Speed**     | 100-300 fps        |
| **CADA Analysis Cycle**     | 2.4 seconds        |
| **Max Frame Interval**      | 6 frames           |
| **Training Time**           | 60 hours           |
| **Training Epochs**         | 10                 |
| **Detection Time Target**   | < 10 seconds       |
| **Overall Detection**       | All 4 events detected within 10s |

---

======================================================================
19. EXPERIMENTS
======================================================================

### Experimental Setup

**Part 1: Deep Learning Training**
- Model: Faster R-CNN
- Dataset: 70,914 images from 45 tunnel videos
- Classes: Car, Person, Fire, No Fire
- Epochs: 10
- Framework: TensorFlow 1.3.0
- Hardware: NVIDIA GTX 1070
- Training Time: 60 hours
- Evaluation: Average Precision (AP) on training data
- Note: No train/test split due to temporal continuity of video frames

**Part 2: Accident Detection Testing**
- System: Complete ODTS + CADA pipeline
- Test Videos: 4 videos (one per accident type)
- Frame Interval: 6 frames at 30fps
- CADA Cycle: 2.4 seconds
- Evaluation: Visual observation of detection timing

### Training Procedure
1. Extract frames from 45 tunnel videos → 70,914 images
2. Annotate bounding boxes for Car, Person, Fire, No Fire objects
3. Train Faster R-CNN for 10 epochs
4. Total training time: 60 hours on GTX 1070
5. Evaluate AP for each class

### Testing Procedure
1. Load trained Faster R-CNN model
2. Process 4 test videos through complete ODTS pipeline
3. Set ROI on each video
4. Apply crop and warp preprocessing
5. Run object detection at 6-frame intervals
6. Track Car objects with SORT
7. Execute CADA every 2.4 seconds
8. Record detection timing for each accident type
9. Visualize results with custom program

### Evaluation Procedure
- **Deep Learning Evaluation**: AP measured on training dataset (since no separate test set)
- **System Evaluation**: Visual observation of detection timing relative to accident occurrence time in each video

---

======================================================================
20. RESULTS
======================================================================

### Table II: Inference Results (Object Detection AP)

| Number of Images | Car AP  | Person AP | Fire AP |
|------------------|---------|-----------|---------|
| 70,914           | 0.8479  | 0.7161    | 0.9085  |

**Key Observations**:
- **Car**: Highest reliability due to largest number of training objects (427,554)
- **Person**: Lowest AP (0.7161) because person objects are "long, tiny shape in small size"
- **Fire**: High AP (0.9085) but "false detection for the object might be highly possible" due to very small dataset (857 objects)

### Table III: Accident Detection Timing

| Accident | Video Length | Occurrence | Detected | Delay | Assessment |
|----------|-------------|------------|----------|-------|------------|
| Stop     | 126s        | 5s         | 7s       | 2s    | Good (CADA cycle delay) |
| WWD      | 29s         | 4s         | 12s      | 8s    | Moderate (CADA cycle + detection complexity) |
| Fire     | 64s         | 29s        | 29s      | 0s    | Excellent (direct detection) |
| Person   | 72s         | 50s        | 50s      | 0s    | Excellent (direct detection) |

**Key Observations**:
- Fire and Person are detected **immediately** because they are directly detected by Faster R-CNN
- Stop and WWD have delays due to the **2.4-second CADA analysis cycle**
- WWD has the longest delay (8s) because it requires both IoL computation and direction analysis
- All events detected within the 10-second target

### No Fire Class Effectiveness
- The "No Fire" class training reduced false fire detections on untrained data
- Authors note that "to detect the Fire in the tunnel control center, it was necessary to collect and involve more images of a Fire event in training"

### Overall Results
- **All 4 accident types successfully detected**
- **All detections within 10 seconds**
- **Limitation acknowledged**: Test videos were part of training dataset, so field performance may differ

---

======================================================================
21. ADVANTAGES
======================================================================

1. **Real-time tracking at 100-300fps** using SORT algorithm
2. **Automatic ID assignment** to detected objects for temporal tracking
3. **Specialized for tunnel environments** — handles low illuminance and dark tones
4. **No Fire class** effectively reduces fire false detections
5. **Automatic performance improvement** as training dataset grows
6. **Combined detection + tracking** provides dynamic object information
7. **IoL concept** specifically designed for wrong-way driving detection
8. **Perspective warp** normalizes object sizes for reliable IoU/IoL computation
9. **Modular architecture** — detection and tracking can be improved independently
10. **Fast CADA execution** (2.4-second cycle) enables near-real-time event classification
11. **All four target events detected within 10 seconds** meeting regulatory requirements

---

======================================================================
22. DISADVANTAGES
======================================================================

1. **Training data overlap with test data** — limits generalizability
2. **Low Person AP** (0.7161) — small, elongated objects difficult to detect
3. **Fire detection unreliable** with only 857 training objects
4. **SORT dependence on detection quality** — no appearance features
5. **No image preprocessing** for low-light enhancement
6. **Frame interval sensitivity** — tracking degrades beyond 6 frames
7. **Detection delay** for Stop/WWD (up to 8 seconds) due to CADA cycle
8. **No train/test separation** — AP evaluated on training data
9. **Limited to 4 event types** — cannot detect other accidents
10. **No field deployment testing** mentioned
11. **TensorFlow 1.3.0** is outdated
12. **No multi-camera handling** strategy discussed

---

======================================================================
23. FUTURE SCOPE
======================================================================

1. **Secure more Fire and Person images** to improve detection performance
2. **Field deployment testing** with real tunnel management sites
3. **Continuous monitoring** at tunnel management sites to improve system reliability
4. **Application to other monitoring fields**:
   - Vehicle speed estimation
   - Illegal parking monitoring
5. **Enlarge training dataset** to automatically improve detection capacity
6. **Additional test videos** and testbed application for validation

---

======================================================================
24. NOVEL CONTRIBUTIONS
======================================================================

1. **ODTS Framework**: Novel combination of Faster R-CNN + SORT for tunnel CCTV accident detection — the first such integrated system for tunnel environments.

2. **Car Accident Detection Algorithm (CADA)**: Custom algorithm using IoU for Stop detection and IoL for WWD detection, specifically designed for tunnel CCTV images.

3. **IoL (Intersection over Line) Concept**: Novel metric that uses only the vertical component of bounding boxes to detect vehicle direction reversal (WWD).

4. **No Fire Object Class**: Innovative approach to reduce fire false detections by defining a specific "No Fire" class for misleading objects (tunnel lights, tail lights) rather than treating them as background.

5. **Perspective Warp for Tunnel Images**: Image preprocessing technique that normalizes object sizes across different distances within the tunnel for coherent event detection.

6. **Tunnel-Specific Training Dataset**: Creation of 70,914 annotated images from 45 real tunnel CCTV videos.

---

======================================================================
25. IMPLEMENTATION DETAILS
======================================================================

### Step-by-Step Implementation

1. **Data Collection**: Recorded 45 tunnel CCTV videos containing accident events (Car stops, WWD, Fire, Person incidents)

2. **Frame Extraction**: Divided each video into individual frames, yielding 70,914 total images

3. **Annotation**: Manually annotated bounding boxes and class labels (Car, Person, Fire, No Fire) for all objects

4. **ROI Definition**: Set Region of Interest on each CCTV view to focus on the road area

5. **Image Preprocessing**: Applied crop and warp transformation to normalized ROI images

6. **Model Training**: Trained Faster R-CNN for 10 epochs using TensorFlow 1.3.0 on NVIDIA GTX 1070 (60 hours)

7. **Tracking Implementation**: Integrated SORT algorithm with IoU threshold of 0.3

8. **CADA Implementation**: Implemented IoU-based Stop detection (threshold 0.9) and IoL-based WWD detection (threshold 0.75)

9. **Visualization**: Created custom program to display detection results overlaid on video

10. **Testing**: Tested complete system on 4 accident videos, verifying detection within 10 seconds

### Key Implementation Parameters

| Parameter               | Value                |
|-------------------------|----------------------|
| Frame Extraction Rate   | 6 frames at 30fps    |
| CADA Execution Cycle    | 2.4 seconds          |
| IoU Threshold (Same Object) | 0.3              |
| IoU Threshold (Stop)    | 0.9                  |
| IoL Threshold (WWD)     | 0.75                 |
| Training Epochs         | 10                   |
| Training Duration       | 60 hours             |

---

======================================================================
26. COMPLETE PROJECT PIPELINE
======================================================================

```
INPUT: Tunnel CCTV Video (30fps)
          │
          ▼
    ┌─────────────┐
    │ Frame        │ Extract every 6th frame
    │ Extraction   │ (5fps processing rate)
    └──────┬──────┘
           │
           ▼
    ┌─────────────┐
    │ ROI          │ Define road area on
    │ Selection    │ each camera view
    └──────┬──────┘
           │
           ▼
    ┌─────────────┐
    │ Crop &       │ Extract ROI + perspective
    │ Warp         │ normalization
    └──────┬──────┘
           │
           ▼
    ┌─────────────┐
    │ Faster R-CNN │ Detect: Car, Person,
    │ Detection    │ Fire, No Fire
    └──────┬──────┘
           │
     ┌─────┼─────────────┐
     │     │             │
     ▼     ▼             ▼
  ┌─────┐ ┌─────┐    ┌─────┐
  │Car  │ │Person│    │Fire │
  └──┬──┘ └──┬──┘    └──┬──┘
     │       │          │
     ▼       │          │
  ┌─────┐    │          │
  │SORT │    │          │
  │Track│    │          │
  └──┬──┘    │          │
     │       │          │
     ▼       │          │
  ┌─────┐    │          │
  │CADA │    │          │
  │IoU  │    │          │
  │IoL  │    │          │
  └──┬──┘    │          │
     │       │          │
  ┌──┴──┐    │          │
  │Stop │    │          │
  │WWD  │    │          │
  └──┬──┘    │          │
     │       │          │
     ▼       ▼          ▼
    ┌─────────────────────────┐
    │   ACCIDENT ALERT         │
    │   (within 10 seconds)    │
    │   + Visualization        │
    └─────────────────────────┘
```

---

======================================================================
27. TABLES
======================================================================

### Table 1: Dataset Summary

| Metric              | Value       |
|---------------------|-------------|
| Total Videos        | 45          |
| Total Images        | 70,914      |
| Car Objects         | 427,554     |
| Person Objects      | 44,862      |
| Fire Objects        | 857         |
| No Fire Objects     | Not specified (very large number implied) |
| Total Objects       | ~473,273+   |

### Table 2: Technology Summary

| Component           | Technology                   |
|---------------------|------------------------------|
| Detection Model     | Faster R-CNN                 |
| Tracking Algorithm  | SORT                         |
| Framework           | TensorFlow 1.3.0             |
| GPU                 | NVIDIA GTX 1070              |
| OS                  | Linux                        |
| Training Time       | 60 hours                     |
| Epochs              | 10                           |

### Table 3: Algorithm Summary

| Algorithm       | Purpose                        | Threshold     |
|-----------------|--------------------------------|---------------|
| Faster R-CNN    | Object Detection               | N/A           |
| SORT            | Multi-Object Tracking          | IoU ≥ 0.3     |
| Kalman Filter   | Position Prediction            | N/A           |
| Hungarian       | Optimal Assignment             | N/A           |
| CADA (IoU)      | Stop Detection                 | IoU ≥ 0.9     |
| CADA (IoL)      | WWD Detection                  | IoL < 0.75    |

### Table 4: Performance Summary

| Metric                        | Value                    |
|-------------------------------|--------------------------|
| Car AP                        | 0.8479                   |
| Person AP                     | 0.7161                   |
| Fire AP                       | 0.9085                   |
| SORT Speed                    | 100-300 fps              |
| Detection Latency (max)       | 8 seconds                |
| Overall Detection Time        | < 10 seconds             |
| CADA Cycle                    | 2.4 seconds              |
| Training Duration             | 60 hours                 |

### Table 5: Advantages vs Limitations

| Advantages                              | Limitations                              |
|-----------------------------------------|------------------------------------------|
| Real-time SORT tracking (100-300fps)    | Training/test data overlap               |
| Automatic ID assignment                 | Low Person AP (0.7161)                   |
| Tunnel-specialized design               | Insufficient Fire training data (857)    |
| No Fire class reduces false detections   | SORT depends on detection quality        |
| Automatic improvement with more data    | No image preprocessing for low-light     |
| Modular architecture                    | Frame interval sensitivity (>6 degrades) |
| All 4 events detected < 10s             | Stop/WWD detection delay (up to 8s)     |
| IoL concept for WWD                     | Only 4 event types supported             |
| Perspective warp for normalization      | No field deployment validation           |

---

======================================================================
28. GUIDE PREPARATION DETAILS
======================================================================

### Problem Statement
Existing automatic object detection systems for outdoor roads fail in tunnel environments due to low illuminance, dark color tones, and vehicle light interference, necessitating a specialized tunnel CCTV accident detection system.

### Objectives
1. Develop ODTS combining Faster R-CNN + SORT for tunnel CCTV
2. Detect 4 event types: WWD, Stop, Person, Fire
3. Achieve detection within 10 seconds
4. Reduce fire false detections using No Fire class

### Dataset
- 45 tunnel CCTV videos → 70,914 frames
- 427,554 Car + 44,862 Person + 857 Fire + No Fire objects
- Real-world tunnel monitoring footage

### Features
- BBox coordinates, Class labels, Tracking IDs
- IoU (position/size change), IoL (vertical direction change)
- Temporal BBox comparison

### Preprocessing
- ROI selection → Crop → Perspective warp
- No augmentation; No train/test split

### Algorithms
- Faster R-CNN (detection), SORT (tracking), Kalman Filter, Hungarian Algorithm, CADA (event classification)

### Technology Stack
- Python (implied), TensorFlow 1.3.0, NVIDIA GTX 1070, Linux

### Expected Outputs
- Object detection with bounding boxes
- Unique ID tracking across frames
- Accident event alerts (Stop, WWD, Fire, Person) within 10 seconds
- Visualization overlay on video

### Evaluation Metrics
- Average Precision (AP) per class
- Detection timing (seconds from occurrence to detection)

### Hardware Requirements
- NVIDIA GTX 1070 (minimum)
- 60 hours training time

### Software Requirements
- TensorFlow 1.3.0
- Linux operating system
- Custom visualization program

---

======================================================================
29. WHAT CAN BE IMPROVED
======================================================================

### Detection Model Improvements

| Current          | Improvement             | Benefit                              |
|------------------|-------------------------|--------------------------------------|
| Faster R-CNN     | **YOLOv8 / YOLO11**     | Faster inference, better small object detection |
| TensorFlow 1.3  | **PyTorch 2.x**        | Modern framework, better GPU support |
| GTX 1070         | **RTX 4090**           | 10x faster training, real-time batch processing |
| 10 epochs        | **50-100 epochs**       | Better convergence, higher AP        |
| No augmentation  | **Mosaic, MixUp, HSV**  | Better generalization                |

### Tracking Improvements

| Current          | Improvement             | Benefit                              |
|------------------|-------------------------|--------------------------------------|
| SORT             | **DeepSORT**            | Appearance features for re-ID        |
| SORT             | **ByteTrack**           | Better handling of low-confidence detections |
| SORT             | **BoT-SORT**            | Camera motion compensation           |
| IoU-only matching| **Re-ID embeddings**    | Robust ID maintenance during occlusion |
| Kalman Filter    | **Extended Kalman**     | Better non-linear motion prediction |

### Accident Detection Improvements

| Current          | Improvement             | Benefit                              |
|------------------|-------------------------|--------------------------------------|
| IoU ≥ 0.9 only  | **Multi-cue fusion**    | Combine IoU + speed + trajectory     |
| IoL < 0.75 only | **Angle analysis**      | More robust WWD detection            |
| CADA 2.4s cycle  | **Frame-by-frame**      | Near-instant detection               |
| 4 event types    | **Collision detection**  | Detect vehicle-vehicle collisions    |
| No severity      | **Severity scoring**     | Classify accident severity           |

### Image Processing Improvements

| Current          | Improvement             | Benefit                              |
|------------------|-------------------------|--------------------------------------|
| No enhancement   | **CLAHE + Denoising**   | Better detection in low light        |
| No preprocessing | **CLAHE + Bilateral**   | Tunnel-specific enhancement          |
| Fixed ROI        | **Dynamic ROI**         | Adaptive to camera shake             |

### Architecture Improvements

| Current          | Improvement             | Benefit                              |
|------------------|-------------------------|--------------------------------------|
| Single camera    | **Multi-camera fusion** | Cross-camera tracking                |
| Offline          | **Edge deployment**      | Real-time on Jetson/Orin             |
| No alert system  | **SMS/Email alerts**     | Instant operator notification        |
| No logging       | **Event database**       | Post-incident analysis               |
| No explainability| **Grad-CAM / SHAP**     | Why decisions were made              |
| No confidence    | **Calibrated scores**    | Reliable confidence estimates        |

### Data Improvements

| Current          | Improvement             | Benefit                              |
|------------------|-------------------------|--------------------------------------|
| 857 Fire objects | **10,000+ Fire images**  | Reliable fire detection              |
| No test split    | **Video-level split**    | Proper generalization evaluation     |
| No augmentation  | **Synthetic data**       | Rare event simulation                |
| Manual annotation| **Semi-auto annotation** | Faster dataset expansion             |

### Modern Framework Suggestions

1. **YOLOv8/YOLO11**: Replace Faster R-CNN for 10-100x faster inference
2. **DeepSORT/ByteTrack**: Replace SORT for appearance-aware tracking
3. **Transformer-based detection (DETR)**: End-to-end detection without NMS
4. **Vision Transformers**: Better global context understanding
5. **Explainable AI (XAI)**: Grad-CAM visualization for why an accident was flagged
6. **Edge AI (NVIDIA Jetson)**: Deploy on edge devices for real-time processing
7. **Real-time optimization**: TensorRT, ONNX Runtime for inference acceleration
8. **Attention mechanisms**: CBAM, SE-Net for better feature focus
9. **Multi-scale detection**: FPN, PANet for better small object (Person) detection
10. **Self-supervised pre-training**: Better representations from unlabeled tunnel data

---

======================================================================
30. FINAL SUMMARY
======================================================================

This paper, authored by Kyu Beom Lee and Hyu Soung Shin from the Korea Institute of Civil Engineering and Building Technology (KICT), was published at the 2019 IEEE International Conference on Deep Learning and Machine Learning in Emerging Applications (Deep-ML). It presents an integrated Object Detection and Tracking System (ODTS) that combines Faster R-CNN deep learning-based object detection with the SORT (Simple Online and Realtime Tracking) algorithm for automatic detection of unexpected accidents in tunnel CCTV monitoring environments.

The core problem addressed is that conventional outdoor traffic monitoring systems fail inside tunnels due to three fundamental visual challenges: (1) extremely low illuminance, (2) uniformly dark color tones different from outdoor roads, and (3) interference from vehicle tail lights and warning lights. These conditions cause existing object detectors to produce unreliable results, creating a critical gap in tunnel safety monitoring.

The authors propose a modular system architecture consisting of six processing stages: (1) video frame extraction at configurable intervals, (2) Region of Interest (ROI) selection on CCTV screens, (3) perspective crop and warp normalization, (4) Faster R-CNN object detection for Car, Person, Fire, and a custom "No Fire" class, (5) SORT-based multi-object tracking with unique ID assignment using Kalman filter prediction and Hungarian algorithm matching, and (6) a Car Accident Detection Algorithm (CADA) that periodically analyzes bounding box changes to classify Stop events (IoU ≥ 0.9) and Wrong-Way Driving events (IoL < 0.75).

A notable innovation is the "No Fire" object class, which explicitly trains the model to distinguish fire-like objects (tunnel lights, vehicle tail lights) from actual fire events, reducing false fire detections without modifying the detection pipeline. Another key contribution is the IoL (Intersection over Line) metric, which uses only the vertical component of bounding boxes to detect vehicle direction reversal — a concept specifically designed for the warped perspective of tunnel CCTV images.

The dataset comprises 45 real-world tunnel CCTV videos decomposed into 70,914 frames, containing 427,554 Car objects, 44,862 Person objects, and 857 Fire objects. The deliberately imbalanced "No Fire" class was included to minimize false fire detections, as the authors correctly identified that false alarms are more damaging to system credibility than missed detections in tunnel control centers.

Training was performed using Faster R-CNN on TensorFlow 1.3.0 with an NVIDIA GTX 1070 GPU for 10 epochs over 60 hours. The resulting model achieved Average Precision scores of 0.8479 for Car (high reliability due to abundant training data), 0.7161 for Person (limited by small object size), and 0.9085 for Fire (high but potentially unreliable due to only 857 training instances).

The complete system was tested on four accident videos, one for each target event type. All four accidents were successfully detected within 10 seconds: Stop was detected with a 2-second delay, Wrong-Way Driving with an 8-second delay (both due to the 2.4-second CADA analysis cycle), while Fire and Person were detected immediately upon occurrence. The system processes at 6-frame intervals (5fps effective rate) with SORT tracking operating at 100-300fps.

Key limitations include the overlap between training and testing data (limiting generalizability), low Person detection accuracy, insufficient Fire training data, dependence of SORT on detection quality, and the absence of field deployment testing. The authors suggest that future work should focus on expanding the training dataset (especially Fire and Person images), conducting field tests at tunnel management sites, and potentially applying the ODTS framework to other monitoring tasks such as vehicle speed estimation and illegal parking detection.

From a modern perspective, significant improvements are possible: replacing Faster R-CNN with YOLOv8/YOLO11 for 10-100x faster inference, upgrading SORT to DeepSORT or ByteTrack for appearance-aware tracking, adding CLAHE-based low-light enhancement preprocessing, implementing real-time edge deployment on NVIDIA Jetson platforms, incorporating explainable AI (Grad-CAM) for decision transparency, and expanding the event taxonomy to include collision detection and severity classification. The paper provides a solid foundational framework that can be systematically enhanced with modern deep learning tools and techniques while maintaining the core ODTS architecture and CADA event classification logic.

---

*Document generated for academic project preparation. All numerical values preserved exactly as stated in the original paper.*
