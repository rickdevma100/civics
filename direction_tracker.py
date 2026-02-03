# Direction Tracker Module
# Detects wrong-side driving violations based on vehicle position and movement

import math
from enum import Enum
from typing import Dict, List, Set, Tuple, Optional
from dataclasses import dataclass

# Import from local modules
from centroid_tracker import TrackedObject

try:
    from logger import get_logger
    logger = get_logger("direction_tracker")
except ImportError:
    import logging
    logger = logging.getLogger(__name__)


class TrafficDirection(Enum):
    """Expected traffic flow directions."""
    LEFT_TO_RIGHT = "left_to_right"
    RIGHT_TO_LEFT = "right_to_left"
    TOP_TO_BOTTOM = "top_to_bottom"
    BOTTOM_TO_TOP = "bottom_to_top"


class CameraMode(Enum):
    """Camera perspective mode."""
    FIXED = "fixed"          # Fixed roadside camera
    DASHCAM = "dashcam"      # Forward-facing dashcam


@dataclass
class DirectionViolation:
    """
    Represents a wrong-side driving violation.
    """
    object_id: int
    expected_direction: TrafficDirection
    actual_direction: Tuple[float, float]
    frame_count: int
    class_name: str
    bbox: Tuple[int, int, int, int]
    centroid: Tuple[int, int]
    reason: str = ""  # Why flagged as violation


class DirectionTracker:
    """
    Tracks vehicle movement direction and detects wrong-side violations.
    
    Supports two modes:
    1. FIXED camera: Track based on overall movement direction
    2. DASHCAM: Track based on lane position (left vs right of frame center)
    
    For dashcam:
    - Vehicles on RIGHT side of frame are in your lane (should move away/down)
    - Vehicles on LEFT side are in oncoming lane (should move toward/up)
    - Wrong-side = vehicle in YOUR lane moving TOWARD you
    """
    
    # Direction vectors for each traffic direction
    DIRECTION_VECTORS = {
        TrafficDirection.LEFT_TO_RIGHT: (1.0, 0.0),
        TrafficDirection.RIGHT_TO_LEFT: (-1.0, 0.0),
        TrafficDirection.TOP_TO_BOTTOM: (0.0, 1.0),
        TrafficDirection.BOTTOM_TO_TOP: (0.0, -1.0)
    }
    
    def __init__(
        self,
        expected_direction: TrafficDirection = TrafficDirection.LEFT_TO_RIGHT,
        min_frames: int = 10,
        movement_threshold: float = 30.0,
        angle_threshold: float = 120.0,
        camera_mode: CameraMode = CameraMode.DASHCAM,
        frame_width: int = 1920
    ):
        """
        Initialize the direction tracker.
        
        Args:
            expected_direction: Expected traffic flow direction (for fixed camera)
            min_frames: Minimum frames before checking for violations
            movement_threshold: Minimum pixels moved to consider
            angle_threshold: Angle difference to consider as wrong direction
            camera_mode: FIXED or DASHCAM
            frame_width: Width of video frame (for lane detection in dashcam mode)
        """
        self.expected_direction = expected_direction
        self.min_frames = min_frames
        self.movement_threshold = movement_threshold
        self.angle_threshold = angle_threshold
        self.camera_mode = camera_mode
        self.frame_width = frame_width
        
        self.expected_vector = self.DIRECTION_VECTORS[expected_direction]
        self.flagged_objects: Set[int] = set()
    
    def set_frame_dimensions(self, width: int, height: int):
        """Set frame dimensions for lane detection."""
        self.frame_width = width
        self.frame_height = height
    
    def check_violations(
        self, 
        tracked_objects: Dict[int, TrackedObject]
    ) -> List[DirectionViolation]:
        """
        Check tracked objects for wrong-side driving violations.
        
        Args:
            tracked_objects: Dictionary of tracked vehicles
            
        Returns:
            List of DirectionViolation objects
        """
        violations = []
        
        for object_id, tracked in tracked_objects.items():
            # Skip if already flagged
            if object_id in self.flagged_objects:
                continue
            
            # Need minimum frames for reliable direction detection
            if len(tracked.centroids) < self.min_frames:
                continue
            
            # Check if vehicle has moved enough
            movement = tracked.get_movement_distance()
            if movement < self.movement_threshold:
                continue
            
            # Check for violation based on camera mode
            if self.camera_mode == CameraMode.DASHCAM:
                is_violation, reason = self._check_dashcam_violation(tracked)
            else:
                is_violation, reason = self._check_fixed_camera_violation(tracked)
            
            if is_violation:
                violation = DirectionViolation(
                    object_id=object_id,
                    expected_direction=self.expected_direction,
                    actual_direction=tracked.direction_vector,
                    frame_count=len(tracked.centroids),
                    class_name=tracked.class_name,
                    bbox=tracked.bbox,
                    centroid=tracked.centroids[-1],
                    reason=reason
                )
                violations.append(violation)
                self.flagged_objects.add(object_id)
        
        return violations
    
    def _check_dashcam_violation(self, tracked: TrackedObject) -> Tuple[bool, str]:
        """
        Check for wrong-side violation in dashcam mode for INDIA (left-hand traffic).
        
        In India, vehicles drive on the LEFT side of the road.
        
        For a dashcam in India:
        - Your lane is on the LEFT side of the frame
        - Oncoming lane is on the RIGHT side of the frame
        - Wrong-side = vehicle on LEFT (your lane) coming TOWARD you
        - OR = vehicle on RIGHT (oncoming) going AWAY (same direction as you)
        
        EXCLUSIONS:
        - Vehicles AHEAD of you in your lane (backside visible, moving away or same direction)
          These are normal traffic and should NOT be flagged.
        """
        if len(tracked.centroids) < 2:
            return False, ""
        
        # Get vehicle position (use average of last few positions)
        recent_centroids = tracked.centroids[-min(5, len(tracked.centroids)):]
        avg_x = sum(c[0] for c in recent_centroids) / len(recent_centroids)
        avg_y = sum(c[1] for c in recent_centroids) / len(recent_centroids)
        
        # In India (left-hand traffic):
        # LEFT side of frame = your lane
        # RIGHT side of frame = oncoming lane
        lane_divider = self.frame_width * 0.50
        
        is_in_your_lane = avg_x < lane_divider  # LEFT side = your lane in India
        is_in_oncoming_lane = avg_x >= lane_divider  # RIGHT side = oncoming
        
        # Get movement direction
        first_centroid = tracked.centroids[0]
        last_centroid = tracked.centroids[-1]
        
        dy = last_centroid[1] - first_centroid[1]
        
        # Vertical movement indicates direction relative to camera:
        # Moving UP (dy < 0) = coming toward camera (appears to grow larger)
        # Moving DOWN (dy > 0) = going away from camera (appears to shrink)
        
        moving_toward_camera = dy < -30  # Significant upward movement
        moving_away_from_camera = dy > 30  # Significant downward movement
        is_relatively_stationary = abs(dy) <= 30  # Not moving much vertically
        
        # --- EXCLUSION: Vehicle AHEAD in your lane (backside visible) ---
        # If vehicle is in YOUR lane and:
        # - Moving AWAY from camera (going same direction as you), OR
        # - Relatively stationary (you're catching up or following)
        # These are vehicles AHEAD of you - their BACKSIDE is visible
        # This is NORMAL traffic, NOT a violation!
        
        if is_in_your_lane and (moving_away_from_camera or is_relatively_stationary):
            # This is a car ahead of you in your lane - backside visible
            # NOT a violation - skip it
            logger.debug(f"Excluding vehicle {tracked.object_id} - ahead in your lane (backside visible, dy={dy:.0f})")
            return False, ""
        
        # --- WRONG-SIDE VIOLATIONS ---
        
        # 1. Vehicle in YOUR lane (left side) but coming TOWARD you = WRONG SIDE
        #    This means it's driving against traffic in your lane (facing you)
        if is_in_your_lane and moving_toward_camera:
            return True, f"Vehicle in your lane (left) coming toward you (dy={dy:.0f})"
        
        # 2. Vehicle in ONCOMING lane (right side) but going AWAY = WRONG SIDE
        #    This means it's driving in your direction but in the wrong lane
        if is_in_oncoming_lane and moving_away_from_camera:
            return True, f"Vehicle in oncoming lane (right) going same direction (dy={dy:.0f})"
        
        return False, ""
    
    def _check_fixed_camera_violation(self, tracked: TrackedObject) -> Tuple[bool, str]:
        """
        Check for wrong-side violation with fixed camera.
        Uses simple direction comparison.
        """
        actual_vector = tracked.direction_vector
        
        if actual_vector == (0.0, 0.0):
            return False, ""
        
        # Calculate angle between expected and actual direction
        dot = (
            self.expected_vector[0] * actual_vector[0] + 
            self.expected_vector[1] * actual_vector[1]
        )
        dot = max(-1.0, min(1.0, dot))
        angle = math.degrees(math.acos(dot))
        
        if angle >= self.angle_threshold:
            direction = self.get_direction_string(actual_vector)
            return True, f"Moving {direction} (angle: {angle:.0f}°)"
        
        return False, ""
    
    def get_direction_string(self, vector: Tuple[float, float]) -> str:
        """Convert direction vector to readable string."""
        dx, dy = vector
        
        if abs(dx) < 0.1 and abs(dy) < 0.1:
            return "stationary"
        
        if abs(dx) > abs(dy):
            return "right" if dx > 0 else "left"
        else:
            return "down" if dy > 0 else "up"
    
    def set_expected_direction(self, direction: TrafficDirection) -> None:
        """Update expected traffic direction."""
        self.expected_direction = direction
        self.expected_vector = self.DIRECTION_VECTORS[direction]
        self.flagged_objects.clear()
    
    def set_camera_mode(self, mode: CameraMode) -> None:
        """Set camera mode."""
        self.camera_mode = mode
        self.flagged_objects.clear()
    
    def clear_flagged(self) -> None:
        """Clear all flagged violations."""
        self.flagged_objects.clear()
    
    def is_flagged(self, object_id: int) -> bool:
        """Check if object is flagged."""
        return object_id in self.flagged_objects
    
    def remove_stale_flags(self, active_ids: Set[int]) -> None:
        """Remove flags for non-active objects."""
        self.flagged_objects = self.flagged_objects.intersection(active_ids)
