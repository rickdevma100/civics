# Traffic Violation Detection System
## Complete Technical Documentation

---

# Table of Contents

1. [Overview](#overview)
2. [System Architecture](#system-architecture)
3. [Libraries Used](#libraries-used)
4. [Module Descriptions](#module-descriptions)
5. [Code Flow](#code-flow)
6. [Method Reference](#method-reference)
7. [Detection Algorithms](#detection-algorithms)

---

# Overview

This system detects traffic violations from video footage, specifically designed for **Indian roads** which follow **left-hand traffic** rules.

## What It Detects

| Violation Type | Description |
|----------------|-------------|
| **Wrong-Side Driving** | Vehicles driving on the wrong side of the road |
| **No Helmet** | Motorcycle riders without helmets |

## Key Features

- Real-time video processing
- Automatic vehicle tracking
- Evidence capture with annotations
- Production-ready logging

---

# System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         main.py                                  │
│                 (TrafficViolationDetector)                       │
│                   Main Orchestrator                              │
└──────────────┬───────────────────────────────────┬──────────────┘
               │                                   │
               ▼                                   ▼
┌──────────────────────────┐         ┌──────────────────────────┐
│     video_reader.py      │         │    vehicle_detector.py   │
│      (VideoReader)       │         │    (VehicleDetector)     │
│   Reads video frames     │         │   Detects vehicles       │
│   frame by frame         │         │   using YOLOv8 AI        │
└──────────────────────────┘         └──────────────────────────┘
                                                  │
                                                  ▼
                                     ┌──────────────────────────┐
                                     │   centroid_tracker.py    │
                                     │    (CentroidTracker)     │
                                     │   Tracks vehicles        │
                                     │   across frames          │
                                     └──────────────────────────┘
                                                  │
                        ┌─────────────────────────┴──────────────────────────┐
                        │                                                    │
                        ▼                                                    ▼
          ┌──────────────────────────┐               ┌──────────────────────────┐
          │   direction_tracker.py   │               │    helmet_detector.py    │
          │   (DirectionTracker)     │               │    (HelmetDetector)      │
          │   Checks wrong-side      │               │    Checks for helmets    │
          │   driving                │               │    on motorcycles        │
          └──────────────────────────┘               └──────────────────────────┘
                        │                                                    │
                        └─────────────────────────┬──────────────────────────┘
                                                  │
                                                  ▼
                                     ┌──────────────────────────┐
                                     │    violation_saver.py    │
                                     │    (ViolationSaver)      │
                                     │    Saves evidence        │
                                     │    images                │
                                     └──────────────────────────┘
```

---

# Libraries Used

## 1. OpenCV (cv2)

**What it does:** Computer vision library for image/video processing

**Used for:**
- Reading video files frame by frame
- Drawing bounding boxes on images
- Analyzing images (colors, edges, textures)
- Saving images to disk

**Example in code:**
```python
import cv2

# Read video
cap = cv2.VideoCapture("video.mp4")

# Read one frame
ret, frame = cap.read()

# Draw rectangle on frame
cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

# Save image
cv2.imwrite("output.jpg", frame)
```

---

## 2. NumPy

**What it does:** Numerical computing library for arrays and math

**Used for:**
- Image data is stored as NumPy arrays
- Mathematical calculations (distances, angles)
- Array operations on pixel data

**Example in code:**
```python
import numpy as np

# Calculate average
avg = np.mean(values)

# Calculate variance
var = np.var(values)
```

---

## 3. Ultralytics (YOLOv8)

**What it does:** State-of-the-art object detection AI

**What is YOLO?**
- YOLO = "You Only Look Once"
- Deep learning model that detects objects in images
- Can identify: cars, trucks, motorcycles, buses, people, etc.
- Very fast (real-time detection possible)

**Used for:**
- Detecting vehicles in each video frame
- Getting bounding box coordinates
- Classification (is it a car? motorcycle? truck?)

**Example in code:**
```python
from ultralytics import YOLO

# Load pre-trained model
model = YOLO("yolov8n.pt")

# Detect objects in image
results = model(frame)

# Get detected objects
for box in results[0].boxes:
    class_id = int(box.cls[0])      # What type of object
    confidence = float(box.conf[0])  # How sure (0-1)
    x1, y1, x2, y2 = box.xyxy[0]    # Bounding box coordinates
```

---

## 4. Python dataclasses

**What it does:** Creates simple classes for storing data

**Used for:**
- `Detection` - stores info about a detected vehicle
- `TrackedObject` - stores tracking history of a vehicle
- `HelmetDetection` - stores helmet check result

**Example in code:**
```python
from dataclasses import dataclass

@dataclass
class Detection:
    bbox: tuple       # (x1, y1, x2, y2)
    class_name: str   # "car", "motorcycle", etc.
    confidence: float # 0.0 to 1.0
```

---

# Module Descriptions

## 1. main.py - TrafficViolationDetector

**Purpose:** The main controller that coordinates everything

**Key Class:** `TrafficViolationDetector`

**What it does:**
1. Initializes all other modules
2. Reads video frame by frame
3. Calls detection on each frame
4. Checks for violations
5. Saves evidence
6. Shows progress

---

## 2. video_reader.py - VideoReader

**Purpose:** Reads video files and extracts frames

**Key Class:** `VideoReader`

**What it does:**
- Opens video file using OpenCV
- Provides frames one at a time (iterator pattern)
- Tracks current timestamp and frame number
- Handles frame skipping for faster processing

**Key Properties:**
| Property | Description |
|----------|-------------|
| `fps` | Frames per second |
| `width` | Video width in pixels |
| `height` | Video height in pixels |
| `total_frames` | Total number of frames |

---

## 3. vehicle_detector.py - VehicleDetector

**Purpose:** Detects vehicles in images using AI

**Key Class:** `VehicleDetector`

**How it works:**
1. Takes a video frame as input
2. Passes it through YOLOv8 neural network
3. Gets predicted bounding boxes
4. Filters to only keep vehicles (car, motorcycle, bus, truck)
5. Returns list of Detection objects

**Vehicle Classes Detected:**
| Class ID | Name |
|----------|------|
| 2 | car |
| 3 | motorcycle |
| 5 | bus |
| 7 | truck |

---

## 4. centroid_tracker.py - CentroidTracker

**Purpose:** Tracks vehicles across multiple frames

**Key Class:** `CentroidTracker`

**Why needed?**
- YOLO detects objects in each frame independently
- But we need to know "is this the SAME car as last frame?"
- Tracking assigns consistent IDs to objects

**How it works:**
1. Calculates center point (centroid) of each detection
2. Matches new centroids with existing tracked objects
3. Uses distance - closest match wins
4. Maintains history of positions for each tracked object

**Key Concept - Centroid:**
```
    ┌─────────────────┐
    │                 │
    │        •        │  ← Centroid (center point)
    │                 │
    └─────────────────┘
        Bounding Box
    
    Centroid = ((x1+x2)/2, (y1+y2)/2)
```

---

## 5. direction_tracker.py - DirectionTracker

**Purpose:** Detects wrong-side driving violations

**Key Class:** `DirectionTracker`

**How it works (Dashcam Mode for India):**

```
    DASHCAM VIEW (India - Left Hand Traffic)
    
    ┌──────────────────────────────────────────┐
    │                                          │
    │   YOUR LANE        │    ONCOMING LANE    │
    │   (Left Side)      │    (Right Side)     │
    │                    │                     │
    │   Vehicles here    │    Vehicles here    │
    │   should move      │    should move      │
    │   AWAY ↓           │    TOWARD ↑         │
    │                    │                     │
    │         ↓          │          ↑          │
    │         ↓          │          ↑          │
    └──────────────────────────────────────────┘
                         │
                    Lane Divider
                  (50% of frame width)
```

**Violation Detection:**
| Vehicle Position | Movement Direction | Violation? |
|-----------------|-------------------|------------|
| Left side (your lane) | Moving AWAY (↓) | No |
| Left side (your lane) | Moving TOWARD (↑) | **YES** |
| Right side (oncoming) | Moving TOWARD (↑) | No |
| Right side (oncoming) | Moving AWAY (↓) | **YES** |

---

## 6. helmet_detector.py - HelmetDetector

**Purpose:** Detects if motorcycle riders are wearing helmets

**Key Class:** `HelmetDetector`

**How it works:**
1. Extracts the upper region of motorcycle bounding box (where rider's head is)
2. Uses YOLO to detect if a person is present
3. Analyzes the head region using computer vision:
   - **Texture Analysis:** Helmets are smooth, hair is textured
   - **Color Analysis:** Helmets often have uniform/bright colors
   - **Shape Analysis:** Helmets have rounded contours

**Feature Scores:**
```
┌──────────────────────────────────────────────────────────────┐
│ Feature        │ Helmet Present     │ No Helmet              │
├──────────────────────────────────────────────────────────────┤
│ Texture        │ Smooth (low var)   │ Textured (high var)    │
│ Color          │ Uniform/Saturated  │ Skin tones/Hair colors │
│ Shape          │ Rounded contours   │ Irregular shapes       │
└──────────────────────────────────────────────────────────────┘
```

---

## 7. violation_saver.py - ViolationSaver

**Purpose:** Saves evidence images with annotations

**Key Class:** `ViolationSaver`

**What it does:**
1. Creates annotated copy of the frame
2. Draws red bounding box around violating vehicle
3. Adds violation type label
4. Adds timestamp
5. Saves to appropriate folder

**Output Structure:**
```
violations/
├── wrong_side/
│   ├── wrong_side_2-87_1.jpg    ← Timestamp 2.87s, Vehicle ID 1
│   └── wrong_side_3-23_2.jpg
└── no_helmet/
    ├── no_helmet_4-97_10.jpg
    └── no_helmet_10-70_14.jpg
```

---

# Code Flow

## Step-by-Step Processing

```
START
  │
  ▼
┌────────────────────────────────────────┐
│ 1. INITIALIZE                          │
│    - Load video file                   │
│    - Load YOLOv8 model                 │
│    - Create output directories         │
└────────────────────────────────────────┘
  │
  ▼
┌────────────────────────────────────────┐
│ 2. READ NEXT FRAME                     │◄─────────┐
│    video_reader.read()                 │          │
└────────────────────────────────────────┘          │
  │                                                 │
  ▼                                                 │
┌────────────────────────────────────────┐          │
│ 3. DETECT VEHICLES                     │          │
│    vehicle_detector.detect(frame)      │          │
│                                        │          │
│    Result: List of Detection objects   │          │
│    - bbox coordinates                  │          │
│    - class (car/motorcycle/bus/truck)  │          │
│    - confidence score                  │          │
└────────────────────────────────────────┘          │
  │                                                 │
  ▼                                                 │
┌────────────────────────────────────────┐          │
│ 4. TRACK VEHICLES                      │          │
│    centroid_tracker.update(detections) │          │
│                                        │          │
│    Result: TrackedObject dict          │          │
│    - Consistent IDs across frames      │          │
│    - Position history (centroids)      │          │
│    - Movement direction                │          │
└────────────────────────────────────────┘          │
  │                                                 │
  ▼                                                 │
┌────────────────────────────────────────┐          │
│ 5. CHECK WRONG-SIDE VIOLATIONS         │          │
│    direction_tracker.check_violations()│          │
│                                        │          │
│    For each tracked vehicle:           │          │
│    - Get lane position (left/right)    │          │
│    - Get movement direction            │          │
│    - Apply India traffic rules         │          │
│    - Flag if violation detected        │          │
└────────────────────────────────────────┘          │
  │                                                 │
  ▼                                                 │
┌────────────────────────────────────────┐          │
│ 6. CHECK HELMET VIOLATIONS             │          │
│    (Only for motorcycles)              │          │
│                                        │          │
│    helmet_detector.detect_helmet()     │          │
│    - Extract head region               │          │
│    - Analyze texture/color/shape       │          │
│    - Return has_helmet boolean         │          │
└────────────────────────────────────────┘          │
  │                                                 │
  ▼                                                 │
┌────────────────────────────────────────┐          │
│ 7. SAVE VIOLATIONS                     │          │
│    violation_saver.save_violation()    │          │
│                                        │          │
│    - Annotate frame with boxes/labels  │          │
│    - Save to violations/ folder        │          │
│    - Log warning message               │          │
└────────────────────────────────────────┘          │
  │                                                 │
  ▼                                                 │
┌────────────────────────────────────────┐          │
│ 8. MORE FRAMES?                        │          │
│    Yes ─────────────────────────────────────────►┘
│    No ──────► DONE
└────────────────────────────────────────┘
```

---

# Method Reference

## TrafficViolationDetector (main.py)

| Method | Purpose |
|--------|---------|
| `__init__()` | Initialize all modules and settings |
| `process()` | Main loop - process entire video |
| `_process_frame()` | Process a single frame |
| `_handle_wrong_side_violation()` | Handle and save wrong-side violation |
| `_check_helmet_violation()` | Check and save helmet violation |
| `_annotate_display_frame()` | Draw boxes and labels on frame |
| `_log_progress()` | Log processing progress |
| `_log_summary()` | Log final statistics |

---

## VideoReader (video_reader.py)

| Method | Purpose |
|--------|---------|
| `__init__(video_path)` | Open video file |
| `__iter__()` | Make iterable (for loop support) |
| `__next__()` | Get next frame (frame_num, timestamp, frame) |
| `release()` | Close video file |

---

## VehicleDetector (vehicle_detector.py)

| Method | Purpose |
|--------|---------|
| `__init__(model_path)` | Load YOLOv8 model |
| `detect(frame)` | Detect vehicles in frame, returns List[Detection] |
| `detect_with_visualization()` | Detect and draw boxes |
| `filter_motorcycles()` | Filter to only motorcycles |

---

## CentroidTracker (centroid_tracker.py)

| Method | Purpose |
|--------|---------|
| `__init__()` | Initialize tracker |
| `update(detections)` | Update tracked objects with new detections |
| `_register()` | Register new object |
| `_deregister()` | Remove lost object |
| `_calculate_distance()` | Calculate distance between centroids |

---

## DirectionTracker (direction_tracker.py)

| Method | Purpose |
|--------|---------|
| `__init__()` | Initialize with expected direction and mode |
| `check_violations()` | Check all objects for violations |
| `_check_dashcam_violation()` | Check using dashcam logic (India) |
| `_check_fixed_camera_violation()` | Check using fixed camera logic |
| `get_direction_string()` | Convert vector to readable string |
| `is_flagged()` | Check if object already flagged |

---

## HelmetDetector (helmet_detector.py)

| Method | Purpose |
|--------|---------|
| `__init__()` | Initialize with YOLO model |
| `detect_helmet()` | Detect helmet for one motorcycle |
| `_detect_person()` | Find person in region using YOLO |
| `_analyze_helmet()` | Analyze head region for helmet features |
| `detect_all_helmets()` | Process all motorcycles |
| `get_violations()` | Filter to no-helmet violations |

---

## ViolationSaver (violation_saver.py)

| Method | Purpose |
|--------|---------|
| `__init__()` | Create output directories |
| `save_violation()` | Annotate and save violation image |
| `_annotate_frame()` | Draw boxes and labels |
| `_generate_filename()` | Create unique filename |
| `is_already_saved()` | Check if already saved (avoid duplicates) |
| `get_statistics()` | Get violation counts |

---

# Detection Algorithms

## Centroid Tracking Algorithm

```python
# Simplified algorithm

For each new frame:
    1. Get centroids of all new detections
    
    2. If no existing objects:
        Register all detections as new objects
    
    3. If existing objects:
        Calculate distance from each existing object 
        to each new detection
        
        Use Hungarian algorithm to find best matches
        (minimize total distance)
        
        For matched pairs:
            Update existing object with new position
        
        For unmatched new detections:
            Register as new objects
        
        For unmatched existing objects:
            Increment "disappeared" counter
            If counter > threshold: remove object
```

---

## Wrong-Side Detection (Dashcam, India)

```python
# Simplified algorithm

For each tracked vehicle:
    1. Calculate average X position from recent centroids
    
    2. Determine lane:
        if avg_x < frame_width * 0.5:
            lane = "YOUR_LANE" (left side)
        else:
            lane = "ONCOMING_LANE" (right side)
    
    3. Calculate vertical movement:
        dy = last_y - first_y
        
        if dy < -20:  # Moving up in frame
            direction = "TOWARD_CAMERA"
        elif dy > 20:  # Moving down in frame
            direction = "AWAY_FROM_CAMERA"
    
    4. Check for violation:
        if lane == "YOUR_LANE" and direction == "TOWARD_CAMERA":
            VIOLATION!  # Wrong-way driver in your lane
        
        if lane == "ONCOMING_LANE" and direction == "AWAY_FROM_CAMERA":
            VIOLATION!  # Driving same direction as you in wrong lane
```

---

## Helmet Detection Algorithm

```python
# Simplified algorithm

For each motorcycle:
    1. Extract head region (top 25-35% of bounding box)
    
    2. Try to detect person using YOLO
    
    3. Analyze head region features:
        
        # Texture Analysis
        laplacian_variance = cv2.Laplacian(gray_image).var()
        if variance < 150:
            texture_score = HIGH  # Smooth = likely helmet
        else:
            texture_score = LOW   # Textured = likely no helmet
        
        # Color Analysis
        check saturation and brightness in HSV color space
        if uniform_color or bright_color:
            color_score = HIGH
        if skin_tones_detected:
            color_score = LOW
        
        # Shape Analysis
        find contours in edge image
        calculate circularity = 4π × area / perimeter²
        if circularity > 0.5:
            shape_score = HIGH  # Rounded = helmet
    
    4. Combine scores:
        total = texture_score * 0.35 + color_score * 0.35 + shape_score * 0.30
        
        if total >= threshold (0.55):
            HAS_HELMET
        else:
            NO_HELMET → VIOLATION!
```

---

# Summary

This system uses:
1. **YOLOv8** - AI-based object detection
2. **OpenCV** - Image processing and video handling
3. **Centroid Tracking** - Following objects across frames
4. **Lane Detection** - Determining which lane vehicles are in
5. **Feature Analysis** - Detecting helmets without explicit AI model

The code follows a modular design where each module has a single responsibility, making it easy to understand, test, and modify.

---

**Document generated on:** February 3, 2026
