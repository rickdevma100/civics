# Traffic Violation Detector Configuration

from enum import Enum
from pathlib import Path


class TrafficDirection(Enum):
    """Enum representing expected traffic flow directions."""
    LEFT_TO_RIGHT = "left_to_right"
    RIGHT_TO_LEFT = "right_to_left"
    TOP_TO_BOTTOM = "top_to_bottom"
    BOTTOM_TO_TOP = "bottom_to_top"


class Config:
    """
    Central configuration for the traffic violation detection system.
    Modify these values to adjust detection behavior.
    """
    
    # === Model Configuration ===
    # YOLO model to use. Options: yolov8n (nano), yolov8s (small), yolov8m (medium)
    # Nano is fastest, medium is most accurate
    YOLO_MODEL: str = "yolov8n.pt"
    
    # Confidence threshold for vehicle detection (0.0 to 1.0)
    DETECTION_CONFIDENCE: float = 0.5
    
    # === Traffic Direction ===
    # Expected direction of traffic flow
    EXPECTED_DIRECTION: TrafficDirection = TrafficDirection.LEFT_TO_RIGHT
    
    # Minimum frames to track before determining direction violation
    MIN_FRAMES_FOR_DIRECTION: int = 10
    
    # Movement threshold (pixels) to consider as significant movement
    MOVEMENT_THRESHOLD: int = 20
    
    # === Vehicle Classes ===
    # COCO class IDs for vehicles we want to detect
    # 2: car, 3: motorcycle, 5: bus, 7: truck
    VEHICLE_CLASSES: dict = {
        2: "car",
        3: "motorcycle",  # Also used for auto-rickshaw detection
        5: "bus",
        7: "truck"
    }
    
    # === Centroid Tracker ===
    # Maximum frames to keep tracking a disappeared object
    MAX_DISAPPEARED_FRAMES: int = 30
    
    # === Helmet Detection ===
    # Height ratio of rider area above motorcycle bounding box
    RIDER_HEIGHT_RATIO: float = 0.8
    
    # Minimum confidence for helmet detection
    HELMET_CONFIDENCE: float = 0.4
    
    # === Output Configuration ===
    # Base output directory for violations
    OUTPUT_DIR: Path = Path("./violations")
    
    # Subdirectories for different violation types
    WRONG_SIDE_DIR: str = "wrong_side"
    NO_HELMET_DIR: str = "no_helmet"
    
    # === Video Processing ===
    # Process every N frames (1 = process all frames)
    FRAME_SKIP: int = 1
    
    # Display video while processing
    DISPLAY_VIDEO: bool = True
    
    # === Colors (BGR format for OpenCV) ===
    COLOR_VEHICLE_OK: tuple = (0, 255, 0)       # Green
    COLOR_VIOLATION: tuple = (0, 0, 255)        # Red
    COLOR_MOTORCYCLE: tuple = (255, 165, 0)     # Orange
    COLOR_TEXT: tuple = (255, 255, 255)         # White
    COLOR_TEXT_BG: tuple = (0, 0, 0)            # Black


# Singleton instance for easy import
config = Config()
