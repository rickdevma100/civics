# Vehicle Detector Module
# Uses YOLOv8 for detecting vehicles in video frames

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path

# Import ultralytics for YOLO
try:
    from ultralytics import YOLO
except ImportError:
    raise ImportError(
        "ultralytics package is required. Install with: pip install ultralytics"
    )

# Set up logging
try:
    from logger import get_logger
    logger = get_logger("vehicle_detector")
except ImportError:
    import logging
    logger = logging.getLogger(__name__)


@dataclass
class Detection:
    """
    Represents a single vehicle detection.
    
    Attributes:
        bbox: Bounding box as (x1, y1, x2, y2) - top-left and bottom-right corners
        class_id: COCO class ID
        class_name: Human-readable class name
        confidence: Detection confidence score (0.0 to 1.0)
        centroid: Center point of bounding box (x, y)
    """
    bbox: Tuple[int, int, int, int]
    class_id: int
    class_name: str
    confidence: float
    centroid: Tuple[int, int]
    
    def get_area(self) -> int:
        """Calculate bounding box area."""
        x1, y1, x2, y2 = self.bbox
        return (x2 - x1) * (y2 - y1)


class VehicleDetector:
    """
    Detects vehicles in images using YOLOv8 model.
    
    Supports detection of: motorcycle, car, bus, truck.
    Auto-rickshaw is detected using motorcycle class as fallback.
    """
    
    # COCO class mapping for vehicles
    VEHICLE_CLASSES = {
        2: "car",
        3: "motorcycle",
        5: "bus",
        7: "truck"
    }
    
    def __init__(
        self, 
        model_path: str = "yolov8n.pt",
        confidence_threshold: float = 0.5,
        vehicle_classes: Optional[Dict[int, str]] = None
    ):
        """
        Initialize the vehicle detector.
        
        Args:
            model_path: Path to YOLO model weights or model name (e.g., 'yolov8n.pt')
            confidence_threshold: Minimum confidence for detections (0.0 to 1.0)
            vehicle_classes: Optional custom class mapping {class_id: class_name}
        """
        self.confidence_threshold = confidence_threshold
        self.vehicle_classes = vehicle_classes or self.VEHICLE_CLASSES
        
        # Load YOLO model
        logger.info(f"Loading YOLO model: {model_path}")
        self.model = YOLO(model_path)
        logger.debug("Model loaded successfully")
        
        # Get list of class IDs we're interested in
        self.target_class_ids = list(self.vehicle_classes.keys())
    
    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Detect vehicles in a frame.
        
        Args:
            frame: Input image in BGR format (OpenCV format)
            
        Returns:
            List of Detection objects for each detected vehicle
        """
        # Run YOLO inference
        results = self.model(frame, verbose=False)[0]
        
        detections = []
        
        # Process each detection
        for box in results.boxes:
            # Get class ID
            class_id = int(box.cls[0])
            
            # Skip if not a vehicle class we care about
            if class_id not in self.target_class_ids:
                continue
            
            # Get confidence
            confidence = float(box.conf[0])
            
            # Skip low confidence detections
            if confidence < self.confidence_threshold:
                continue
            
            # Get bounding box coordinates
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            bbox = (int(x1), int(y1), int(x2), int(y2))
            
            # Calculate centroid
            centroid = (
                int((x1 + x2) / 2),
                int((y1 + y2) / 2)
            )
            
            # Create detection object
            detection = Detection(
                bbox=bbox,
                class_id=class_id,
                class_name=self.vehicle_classes[class_id],
                confidence=confidence,
                centroid=centroid
            )
            
            detections.append(detection)
        
        return detections
    
    def detect_with_visualization(
        self, 
        frame: np.ndarray,
        draw_labels: bool = True
    ) -> Tuple[List[Detection], np.ndarray]:
        """
        Detect vehicles and return annotated frame.
        
        Args:
            frame: Input image in BGR format
            draw_labels: Whether to draw class labels on boxes
            
        Returns:
            Tuple of (list of detections, annotated frame copy)
        """
        detections = self.detect(frame)
        annotated_frame = frame.copy()
        
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            
            # Choose color based on vehicle type
            if det.class_name == "motorcycle":
                color = (255, 165, 0)  # Orange for motorcycles
            else:
                color = (0, 255, 0)  # Green for other vehicles
            
            # Draw bounding box
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
            
            if draw_labels:
                # Create label
                label = f"{det.class_name}: {det.confidence:.2f}"
                
                # Get label size for background
                (label_width, label_height), baseline = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2
                )
                
                # Draw label background
                cv2.rectangle(
                    annotated_frame,
                    (x1, y1 - label_height - baseline - 5),
                    (x1 + label_width, y1),
                    color,
                    -1
                )
                
                # Draw label text
                cv2.putText(
                    annotated_frame,
                    label,
                    (x1, y1 - baseline - 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    2
                )
        
        return detections, annotated_frame
    
    def filter_motorcycles(self, detections: List[Detection]) -> List[Detection]:
        """
        Filter detections to only include motorcycles.
        
        Args:
            detections: List of all vehicle detections
            
        Returns:
            List of motorcycle detections only
        """
        return [d for d in detections if d.class_name == "motorcycle"]
    
    def get_model_info(self) -> dict:
        """Get information about the loaded model."""
        return {
            "model_name": self.model.model.yaml.get("yaml_file", "unknown"),
            "confidence_threshold": self.confidence_threshold,
            "target_classes": self.vehicle_classes
        }
