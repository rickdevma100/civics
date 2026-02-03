# Centroid Tracker Module
# Tracks objects across frames using centroid-based matching

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from collections import OrderedDict
import math


@dataclass
class TrackedObject:
    """
    Represents a tracked object with its history.
    
    Attributes:
        object_id: Unique identifier for this tracked object
        centroids: List of centroid positions over time
        class_name: Vehicle class name
        bbox: Most recent bounding box
        disappeared: Number of consecutive frames object was not detected
        direction_vector: Calculated movement direction (dx, dy)
    """
    object_id: int
    centroids: List[Tuple[int, int]] = field(default_factory=list)
    class_name: str = ""
    bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)
    disappeared: int = 0
    direction_vector: Tuple[float, float] = (0.0, 0.0)
    
    def add_centroid(self, centroid: Tuple[int, int]) -> None:
        """Add a new centroid position to history."""
        self.centroids.append(centroid)
        self._update_direction()
    
    def _update_direction(self) -> None:
        """Calculate movement direction from centroid history."""
        if len(self.centroids) < 2:
            self.direction_vector = (0.0, 0.0)
            return
        
        # Use last N positions for smoother direction
        n = min(10, len(self.centroids))
        recent = self.centroids[-n:]
        
        # Calculate average direction
        dx = recent[-1][0] - recent[0][0]
        dy = recent[-1][1] - recent[0][1]
        
        # Normalize
        magnitude = math.sqrt(dx**2 + dy**2)
        if magnitude > 0:
            self.direction_vector = (dx / magnitude, dy / magnitude)
        else:
            self.direction_vector = (0.0, 0.0)
    
    def get_movement_distance(self) -> float:
        """Calculate total movement distance from first to last position."""
        if len(self.centroids) < 2:
            return 0.0
        
        first = self.centroids[0]
        last = self.centroids[-1]
        return math.sqrt((last[0] - first[0])**2 + (last[1] - first[1])**2)


class CentroidTracker:
    """
    Tracks vehicles across frames using centroid-based matching.
    
    Assigns unique IDs to each vehicle and maintains their position
    history for direction analysis.
    """
    
    def __init__(self, max_disappeared: int = 30, max_distance: int = 100):
        """
        Initialize the centroid tracker.
        
        Args:
            max_disappeared: Maximum consecutive frames to keep tracking
                           a disappeared object before deregistering
            max_distance: Maximum distance (pixels) to consider for matching
        """
        self.next_object_id = 0
        self.objects: Dict[int, TrackedObject] = OrderedDict()
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
    
    def register(
        self, 
        centroid: Tuple[int, int], 
        class_name: str,
        bbox: Tuple[int, int, int, int]
    ) -> int:
        """
        Register a new object with a unique ID.
        
        Args:
            centroid: Center point of the object
            class_name: Vehicle class name
            bbox: Bounding box coordinates
            
        Returns:
            The assigned object ID
        """
        tracked = TrackedObject(
            object_id=self.next_object_id,
            class_name=class_name,
            bbox=bbox
        )
        tracked.add_centroid(centroid)
        
        self.objects[self.next_object_id] = tracked
        self.next_object_id += 1
        
        return tracked.object_id
    
    def deregister(self, object_id: int) -> Optional[TrackedObject]:
        """
        Deregister an object that has disappeared.
        
        Args:
            object_id: ID of the object to deregister
            
        Returns:
            The deregistered TrackedObject or None
        """
        if object_id in self.objects:
            obj = self.objects[object_id]
            del self.objects[object_id]
            return obj
        return None
    
    def update(
        self, 
        detections: List[Tuple[Tuple[int, int], str, Tuple[int, int, int, int]]]
    ) -> Dict[int, TrackedObject]:
        """
        Update tracked objects with new detections.
        
        Args:
            detections: List of (centroid, class_name, bbox) tuples
            
        Returns:
            Dictionary of currently tracked objects {id: TrackedObject}
        """
        # If no detections, mark all existing objects as disappeared
        if len(detections) == 0:
            for object_id in list(self.objects.keys()):
                self.objects[object_id].disappeared += 1
                
                if self.objects[object_id].disappeared > self.max_disappeared:
                    self.deregister(object_id)
            
            return self.objects
        
        # If no existing objects, register all detections
        if len(self.objects) == 0:
            for centroid, class_name, bbox in detections:
                self.register(centroid, class_name, bbox)
            return self.objects
        
        # Get current object IDs and centroids
        object_ids = list(self.objects.keys())
        object_centroids = [
            self.objects[oid].centroids[-1] for oid in object_ids
        ]
        
        # Extract detection centroids
        detection_centroids = [d[0] for d in detections]
        
        # Calculate distance matrix
        distances = self._compute_distance_matrix(
            object_centroids, detection_centroids
        )
        
        # Match detections to existing objects using Hungarian-like greedy approach
        used_rows = set()
        used_cols = set()
        matches = []
        
        # Sort distances and greedily assign
        rows, cols = np.where(distances <= self.max_distance)
        if len(rows) > 0:
            # Sort by distance
            sorted_indices = np.argsort(distances[rows, cols])
            
            for idx in sorted_indices:
                row, col = rows[idx], cols[idx]
                
                if row in used_rows or col in used_cols:
                    continue
                
                matches.append((row, col))
                used_rows.add(row)
                used_cols.add(col)
        
        # Update matched objects
        for row, col in matches:
            object_id = object_ids[row]
            centroid, class_name, bbox = detections[col]
            
            self.objects[object_id].add_centroid(centroid)
            self.objects[object_id].bbox = bbox
            self.objects[object_id].disappeared = 0
        
        # Handle unmatched existing objects (disappeared)
        unmatched_objects = set(range(len(object_ids))) - used_rows
        for row in unmatched_objects:
            object_id = object_ids[row]
            self.objects[object_id].disappeared += 1
            
            if self.objects[object_id].disappeared > self.max_disappeared:
                self.deregister(object_id)
        
        # Register unmatched detections as new objects
        unmatched_detections = set(range(len(detections))) - used_cols
        for col in unmatched_detections:
            centroid, class_name, bbox = detections[col]
            self.register(centroid, class_name, bbox)
        
        return self.objects
    
    def _compute_distance_matrix(
        self, 
        centroids_a: List[Tuple[int, int]], 
        centroids_b: List[Tuple[int, int]]
    ) -> np.ndarray:
        """
        Compute Euclidean distance matrix between two sets of centroids.
        
        Args:
            centroids_a: First set of centroids
            centroids_b: Second set of centroids
            
        Returns:
            Distance matrix of shape (len(a), len(b))
        """
        a = np.array(centroids_a)
        b = np.array(centroids_b)
        
        # Compute pairwise distances
        distances = np.zeros((len(a), len(b)))
        for i, ca in enumerate(a):
            for j, cb in enumerate(b):
                distances[i, j] = np.sqrt(np.sum((ca - cb) ** 2))
        
        return distances
    
    def get_object(self, object_id: int) -> Optional[TrackedObject]:
        """Get a tracked object by ID."""
        return self.objects.get(object_id)
    
    def get_all_objects(self) -> Dict[int, TrackedObject]:
        """Get all currently tracked objects."""
        return self.objects.copy()
    
    def get_motorcycles(self) -> Dict[int, TrackedObject]:
        """Get all tracked motorcycles."""
        return {
            oid: obj for oid, obj in self.objects.items() 
            if obj.class_name == "motorcycle"
        }
