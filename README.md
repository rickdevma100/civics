# Traffic Violation Detection System for Indian Roads

A modular Python application for detecting traffic violations (wrong-side driving and helmet violations) from video footage using computer vision and YOLO object detection.

## Features

- **Vehicle Detection**: Detects motorcycles, cars, buses, and trucks using YOLOv8
- **Wrong-Side Driving Detection**: Flags vehicles moving opposite to expected traffic flow
- **Helmet Detection**: Identifies motorcycle riders without helmets
- **Violation Evidence**: Saves annotated images with bounding boxes and timestamps
- **Centroid Tracking**: Maintains vehicle IDs across frames for accurate tracking

## Requirements

- Python 3.8 or higher
- Webcam or video file (MP4/AVI format)
- ~6MB disk space for YOLO model (downloaded automatically)

## Installation

1. **Navigate to the project directory:**
   ```bash
   cd /Users/rickdevmajumder/Civics/traffic_violation_detector
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Basic Usage

```bash
python main.py --input /path/to/traffic_video.mp4
```

### With Configuration Options

```bash
# Specify traffic direction (default: left_to_right)
python main.py --input video.mp4 --direction right_to_left

# Disable video display (faster processing)
python main.py --input video.mp4 --no-display

# Custom output directory
python main.py --input video.mp4 --output ./my_violations

# Skip frames for faster processing
python main.py --input video.mp4 --frame-skip 2

# Adjust detection confidence
python main.py --input video.mp4 --confidence 0.6
```

### Command-Line Options

| Option | Short | Description | Default |
|--------|-------|-------------|---------|
| `--input` | `-i` | Path to input video file (required) | - |
| `--direction` | `-d` | Expected traffic direction | `left_to_right` |
| `--output` | `-o` | Output directory for violations | `./violations` |
| `--no-display` | - | Disable live video display | `False` |
| `--frame-skip` | `-f` | Process every N frames | `1` |
| `--confidence` | `-c` | Detection confidence threshold | `0.5` |

### Traffic Directions

- `left_to_right` - Vehicles should move from left to right
- `right_to_left` - Vehicles should move from right to left
- `top_to_bottom` - Vehicles should move from top to bottom
- `bottom_to_top` - Vehicles should move from bottom to top

## Output

Violation images are saved to:
```
violations/
├── wrong_side/
│   └── wrong_side_<timestamp>_<vehicle_id>.jpg
└── no_helmet/
    └── no_helmet_<timestamp>_<vehicle_id>.jpg
```

Each saved image includes:
- Bounding box around the violating vehicle
- Violation type label (WRONG SIDE / NO HELMET)
- Video timestamp
- Vehicle type

## Project Structure

```
traffic_violation_detector/
├── main.py              # Main entry point with CLI
├── config.py            # Configuration settings
├── video_reader.py      # Video file processing
├── vehicle_detector.py  # YOLO-based vehicle detection
├── centroid_tracker.py  # Object tracking across frames
├── direction_tracker.py # Wrong-side detection
├── helmet_detector.py   # Helmet presence detection
├── violation_saver.py   # Save violation evidence
├── requirements.txt     # Python dependencies
└── README.md           # This file
```

## Keyboard Controls (During Processing)

- **q** - Quit processing
- **Space** - Pause/Resume

## Configuration

Edit `config.py` to adjust default behavior:

```python
# Detection confidence
DETECTION_CONFIDENCE = 0.5

# Minimum frames before flagging violations
MIN_FRAMES_FOR_DIRECTION = 10

# Movement threshold in pixels
MOVEMENT_THRESHOLD = 20

# Display settings
DISPLAY_VIDEO = True
```

## Limitations

- **Auto-rickshaw Detection**: Uses motorcycle class as fallback (COCO dataset limitation)
- **Helmet Detection**: Uses spatial inference; may have lower accuracy than dedicated models
- **Lighting Conditions**: Performance may vary in low-light conditions
- **Camera Angle**: Works best with fixed, side-view camera positions

## Troubleshooting

### "Module not found" Error
Ensure you're in the project directory and dependencies are installed:
```bash
cd /Users/rickdevmajumder/Civics/traffic_violation_detector
pip install -r requirements.txt
```

### YOLO Model Download Issue
The YOLOv8 model is downloaded automatically on first run. Ensure you have internet connectivity.

### Performance Issues
- Use `--frame-skip 2` or higher to skip frames
- Use `--no-display` to disable video window
- Consider using `yolov8n` (nano) model for faster inference

## License

This project is for educational purposes. Use responsibly and in compliance with local laws and regulations.
