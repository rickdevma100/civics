# Violation Saver Module
# Captures and saves violation evidence with annotations

import cv2
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Tuple, Optional
from dataclasses import dataclass
from enum import Enum

# Set up logging
try:
    from logger import get_logger
    logger = get_logger("violation_saver")
except ImportError:
    import logging
    logger = logging.getLogger(__name__)


class ViolationType(Enum):
    """Types of traffic violations."""
    WRONG_SIDE = "wrong_side"
    NO_HELMET = "no_helmet"


@dataclass
class ViolationRecord:
    """
    Record of a saved violation.
    
    Attributes:
        violation_type: Type of violation
        vehicle_id: ID of the violating vehicle
        timestamp: Video timestamp when violation occurred
        saved_path: Path where the violation image was saved
        vehicle_class: Type of vehicle
        bbox: Bounding box of the vehicle
    """
    violation_type: ViolationType
    vehicle_id: int
    timestamp: float
    saved_path: Path
    vehicle_class: str
    bbox: Tuple[int, int, int, int]


class ViolationSaver:
    """
    Captures and saves violation images with annotations.
    
    For each violation:
    - Draws bounding boxes around violating vehicle
    - Annotates with violation type and timestamp
    - Saves to appropriate subdirectory based on violation type
    """
    
    def __init__(
        self,
        output_dir: str = "./violations",
        wrong_side_subdir: str = "wrong_side",
        no_helmet_subdir: str = "no_helmet",
        gps_coords: Optional[Tuple[float, float]] = None
    ):
        """
        Initialize the violation saver.
        
        Args:
            output_dir: Base output directory for violation images
            wrong_side_subdir: Subdirectory for wrong-side violations
            no_helmet_subdir: Subdirectory for no-helmet violations
            gps_coords: Optional tuple of (latitude, longitude) from video
        """
        self.output_dir = Path(output_dir)
        self.wrong_side_dir = self.output_dir / wrong_side_subdir
        self.no_helmet_dir = self.output_dir / no_helmet_subdir
        
        # GPS coordinates from video
        self.latitude = gps_coords[0] if gps_coords else None
        self.longitude = gps_coords[1] if gps_coords else None
        
        # Create directories
        self._create_directories()
        
        # Track saved violations to avoid duplicates
        self.saved_violations: dict = {}
        
        # Unique counter for filenames
        self.violation_counter = 0
        
        # Colors (BGR format)
        self.color_violation = (0, 0, 255)  # Red
        self.color_text_bg = (0, 0, 0)      # Black
        self.color_text = (255, 255, 255)   # White
    
    def _create_directories(self) -> None:
        """Create output directories if they don't exist."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.wrong_side_dir.mkdir(parents=True, exist_ok=True)
        self.no_helmet_dir.mkdir(parents=True, exist_ok=True)
    
    def save_violation(
        self,
        frame: np.ndarray,
        violation_type: ViolationType,
        vehicle_id: int,
        vehicle_class: str,
        bbox: Tuple[int, int, int, int],
        timestamp: float,
        additional_bbox: Optional[Tuple[int, int, int, int]] = None
    ) -> Optional[ViolationRecord]:
        """
        Save a violation image with annotations.
        
        Args:
            frame: The video frame (BGR format)
            violation_type: Type of violation
            vehicle_id: Unique ID of the violating vehicle
            vehicle_class: Type of vehicle (car, motorcycle, etc.)
            bbox: Bounding box of the vehicle (x1, y1, x2, y2)
            timestamp: Video timestamp in seconds
            additional_bbox: Optional additional bounding box (e.g., rider region)
            
        Returns:
            ViolationRecord if saved successfully, None if already saved
        """
        # Create unique key to avoid duplicate saves
        violation_key = f"{violation_type.value}_{vehicle_id}"
        
        if violation_key in self.saved_violations:
            return None  # Already saved this violation
        
        # Create annotated frame
        annotated_frame = self._annotate_frame(
            frame, violation_type, vehicle_class, bbox, timestamp, additional_bbox
        )
        
        # Generate filename
        filename = self._generate_filename(violation_type, timestamp, vehicle_id)
        
        # Get save directory
        if violation_type == ViolationType.WRONG_SIDE:
            save_path = self.wrong_side_dir / filename
        else:
            save_path = self.no_helmet_dir / filename
        
        # Save the image
        success = cv2.imwrite(str(save_path), annotated_frame)
        
        if not success:
            logger.error(f"Failed to save violation image: {save_path}")
            return None
        
        # Create record
        record = ViolationRecord(
            violation_type=violation_type,
            vehicle_id=vehicle_id,
            timestamp=timestamp,
            saved_path=save_path,
            vehicle_class=vehicle_class,
            bbox=bbox
        )
        
        # Track that this violation has been saved
        self.saved_violations[violation_key] = record
        
        logger.debug(f"Saved {violation_type.value} violation: {save_path.name}")
        
        return record
    
    def _annotate_frame(
        self,
        frame: np.ndarray,
        violation_type: ViolationType,
        vehicle_class: str,
        bbox: Tuple[int, int, int, int],
        timestamp: float,
        additional_bbox: Optional[Tuple[int, int, int, int]] = None
    ) -> np.ndarray:
        """
        Create an annotated copy of the frame.
        
        Args:
            frame: Original frame
            violation_type: Type of violation
            vehicle_class: Type of vehicle
            bbox: Vehicle bounding box
            timestamp: Video timestamp
            additional_bbox: Optional additional bounding box
            
        Returns:
            Annotated frame copy
        """
        annotated = frame.copy()
        x1, y1, x2, y2 = bbox
        
        # Draw main bounding box (thick red)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), self.color_violation, 3)
        
        # Draw additional bounding box if provided (thinner)
        if additional_bbox:
            ax1, ay1, ax2, ay2 = additional_bbox
            cv2.rectangle(annotated, (ax1, ay1), (ax2, ay2), (0, 165, 255), 2)
        
        # Create violation label
        violation_text = violation_type.value.upper().replace("_", " ")
        timestamp_text = self._format_timestamp(timestamp)
        
        # Draw label background
        label = f"VIOLATION: {violation_text}"
        sublabel = f"{vehicle_class.upper()} | {timestamp_text}"
        
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2
        
        # Get text sizes
        (label_w, label_h), _ = cv2.getTextSize(label, font, font_scale, thickness)
        (sub_w, sub_h), _ = cv2.getTextSize(sublabel, font, 0.5, 1)
        
        # Position label above bounding box
        label_x = x1
        label_y = max(y1 - 40, label_h + sub_h + 20)
        
        # Draw background rectangle for labels
        bg_x1 = label_x - 5
        bg_y1 = label_y - label_h - sub_h - 15
        bg_x2 = label_x + max(label_w, sub_w) + 5
        bg_y2 = label_y + 5
        
        cv2.rectangle(annotated, (bg_x1, bg_y1), (bg_x2, bg_y2), self.color_text_bg, -1)
        
        # Draw main label
        cv2.putText(
            annotated, label,
            (label_x, label_y - sub_h - 5),
            font, font_scale, self.color_violation, thickness
        )
        
        # Draw sublabel
        cv2.putText(
            annotated, sublabel,
            (label_x, label_y),
            font, 0.5, self.color_text, 1
        )
        
        # Add timestamp watermark in corner
        watermark = f"Captured: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        cv2.putText(
            annotated, watermark,
            (10, annotated.shape[0] - 10),
            font, 0.4, (200, 200, 200), 1
        )
        
        return annotated
    
    def _generate_filename(
        self,
        violation_type: ViolationType,
        timestamp: float,
        vehicle_id: int
    ) -> str:
        """
        Generate filename for violation image.
        
        Format: <latitude>_<longitude>_<uniqueNumber>.jpg (when GPS available)
        Fallback: <violation_type>_<timestamp>_<vehicle_id>.jpg
        
        Args:
            violation_type: Type of violation
            timestamp: Video timestamp in seconds
            vehicle_id: Vehicle ID
            
        Returns:
            Generated filename
        """
        self.violation_counter += 1
        
        # Use GPS coordinates if available
        if self.latitude is not None and self.longitude is not None:
            return f"{self.latitude}_{self.longitude}_{self.violation_counter}.jpg"
        
        # Fallback to timestamp-based naming
        ts_str = f"{timestamp:.2f}".replace(".", "-")
        return f"{violation_type.value}_{ts_str}_{vehicle_id}.jpg"
    
    def _format_timestamp(self, seconds: float) -> str:
        """
        Format seconds into human-readable timestamp.
        
        Args:
            seconds: Time in seconds
            
        Returns:
            Formatted string like "01:23.45"
        """
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes:02d}:{secs:05.2f}"
    
    def get_statistics(self) -> dict:
        """
        Get statistics about saved violations.
        
        Returns:
            Dictionary with violation counts and paths
        """
        wrong_side_count = sum(
            1 for v in self.saved_violations.values()
            if v.violation_type == ViolationType.WRONG_SIDE
        )
        no_helmet_count = sum(
            1 for v in self.saved_violations.values()
            if v.violation_type == ViolationType.NO_HELMET
        )
        
        return {
            "total_violations": len(self.saved_violations),
            "wrong_side_violations": wrong_side_count,
            "no_helmet_violations": no_helmet_count,
            "output_directory": str(self.output_dir)
        }
    
    def clear_saved_flags(self) -> None:
        """Clear saved violation tracking (for video restart)."""
        self.saved_violations.clear()
        self.violation_counter = 0
    
    def set_gps_coordinates(self, latitude: float, longitude: float) -> None:
        """
        Set GPS coordinates for violation filenames.
        
        Args:
            latitude: GPS latitude
            longitude: GPS longitude
        """
        self.latitude = latitude
        self.longitude = longitude
        logger.info(f"GPS coordinates set: {latitude}, {longitude}")
    
    def is_already_saved(
        self, 
        violation_type: ViolationType, 
        vehicle_id: int
    ) -> bool:
        """
        Check if a violation has already been saved.
        
        Args:
            violation_type: Type of violation
            vehicle_id: Vehicle ID
            
        Returns:
            True if already saved
        """
        key = f"{violation_type.value}_{vehicle_id}"
        return key in self.saved_violations
