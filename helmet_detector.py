# Helmet Detector Module
# Uses YOLOv8 person detection + CV2 analysis for helmet detection

import cv2
import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False

# Import from local modules
from centroid_tracker import TrackedObject

# Set up logging
try:
    from logger import get_logger
    logger = get_logger("helmet_detector")
except ImportError:
    import logging
    logger = logging.getLogger(__name__)


@dataclass
class HelmetDetection:
    """Represents a helmet detection result for a motorcycle."""
    object_id: int
    has_helmet: bool
    confidence: float
    rider_bbox: Optional[Tuple[int, int, int, int]]
    motorcycle_bbox: Tuple[int, int, int, int]
    centroid: Tuple[int, int]


class HelmetDetector:
    """
    Detects helmet presence on motorcycle riders.
    
    Strategy:
    1. Use YOLO to detect persons within/near motorcycle bounding box
    2. For each person, extract head region (top portion)
    3. Analyze head region for helmet characteristics using CV2:
       - Smooth rounded surface (low texture variance)
       - Distinct colors (often bright/saturated)
       - Rounded shape contours
    """
    
    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence_threshold: float = 0.35,
        person_confidence: float = 0.3
    ):
        """
        Initialize the helmet detector.
        
        Args:
            model_path: Path to YOLO model (uses person detection)
            confidence_threshold: Threshold for helmet detection
            person_confidence: Confidence threshold for person detection
        """
        self.confidence_threshold = confidence_threshold
        self.person_confidence = person_confidence
        self.model = None
        
        if YOLO_AVAILABLE:
            try:
                self.model = YOLO(model_path)
                print(f"  Helmet detector using person detection from {model_path}")
            except Exception as e:
                print(f"  Warning: Could not load YOLO for person detection: {e}")
    
    def detect_helmet(
        self,
        frame: np.ndarray,
        motorcycle: TrackedObject
    ) -> HelmetDetection:
        """
        Detect helmet for a motorcycle rider.
        """
        bbox = motorcycle.bbox
        x1, y1, x2, y2 = bbox
        h, w = frame.shape[:2]
        
        # Expand search area to include rider above/around motorcycle
        moto_height = y2 - y1
        moto_width = x2 - x1
        
        search_x1 = max(0, x1 - int(moto_width * 0.2))
        search_y1 = max(0, y1 - int(moto_height * 0.6))  # Look above for rider
        search_x2 = min(w, x2 + int(moto_width * 0.2))
        search_y2 = min(h, y2 + int(moto_height * 0.1))
        
        search_region = frame[search_y1:search_y2, search_x1:search_x2]
        
        if search_region.size == 0:
            return self._create_result(motorcycle, True, 0.0, None)
        
        # Try to detect person in the search region
        person_bbox = self._detect_person(search_region)
        
        if person_bbox:
            # Extract head region from person
            px1, py1, px2, py2 = person_bbox
            person_height = py2 - py1
            
            # Head is typically top 25% of person
            head_y1 = py1
            head_y2 = py1 + int(person_height * 0.25)
            head_region = search_region[head_y1:head_y2, px1:px2]
            
            # Convert local bbox to global
            rider_bbox = (
                search_x1 + px1,
                search_y1 + head_y1,
                search_x1 + px2,
                search_y1 + head_y2
            )
        else:
            # No person detected - analyze top portion of motorcycle region
            head_height = int(moto_height * 0.35)
            head_width = int(moto_width * 0.6)
            head_x1 = (moto_width - head_width) // 2
            head_y1 = 0
            head_y2 = head_height
            
            head_region = search_region[head_y1:head_y2, head_x1:head_x1+head_width]
            rider_bbox = (
                search_x1 + head_x1,
                search_y1 + head_y1,
                search_x1 + head_x1 + head_width,
                search_y1 + head_y2
            )
        
        if head_region.size == 0 or head_region.shape[0] < 15 or head_region.shape[1] < 15:
            return self._create_result(motorcycle, True, 0.0, rider_bbox)
        
        # Analyze head region for helmet
        has_helmet, confidence = self._analyze_helmet(head_region)
        
        return self._create_result(motorcycle, has_helmet, confidence, rider_bbox)
    
    def _detect_person(self, region: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """Detect person in region using YOLO."""
        if self.model is None:
            return None
        
        try:
            results = self.model(region, verbose=False, classes=[0])[0]  # class 0 = person
            
            best_conf = 0
            best_box = None
            
            for box in results.boxes:
                conf = float(box.conf[0])
                if conf > best_conf and conf >= self.person_confidence:
                    best_conf = conf
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    best_box = (int(x1), int(y1), int(x2), int(y2))
            
            return best_box
            
        except Exception:
            return None
    
    def _analyze_helmet(self, head_region: np.ndarray) -> Tuple[bool, float]:
        """
        Analyze head region for helmet presence using CV2 techniques.
        
        Helmets typically have:
        1. Smooth surface (low texture variance)
        2. Uniform/distinct colors (not skin tones)
        3. Rounded shape
        
        Returns: (has_helmet, confidence)
        - has_helmet=True means helmet DETECTED (no violation)
        - has_helmet=False means NO helmet detected (violation)
        """
        h, w = head_region.shape[:2]
        
        # Convert to different color spaces
        gray = cv2.cvtColor(head_region, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(head_region, cv2.COLOR_BGR2HSV)
        
        scores = []
        
        # ===== Feature 1: Texture Smoothness =====
        # Helmets are smooth plastic/fiberglass, hair is textured
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        texture_var = laplacian.var()
        
        # Lower variance = smoother surface = more likely helmet
        if texture_var < 50:
            texture_score = 0.95  # Very smooth - likely helmet
        elif texture_var < 150:
            texture_score = 0.8
        elif texture_var < 400:
            texture_score = 0.5  # Moderate
        elif texture_var < 800:
            texture_score = 0.3
        else:
            texture_score = 0.15  # Very textured - likely hair/no helmet
        
        scores.append(('texture', texture_score, 0.35))
        
        # ===== Feature 2: Color Analysis =====
        # Helmets are often bright/saturated colors, or very dark/black
        # Skin/hair tends to be low saturation browns/blacks
        
        sat = hsv[:, :, 1]  # Saturation
        val = hsv[:, :, 2]  # Value/Brightness
        hue = hsv[:, :, 0]  # Hue
        
        avg_sat = np.mean(sat)
        avg_val = np.mean(val)
        sat_std = np.std(sat)
        
        # Check for helmet-like colors
        is_colorful = avg_sat > 80  # Bright colored helmet
        is_dark = avg_val < 60  # Black helmet
        is_bright = avg_val > 180  # White/light helmet
        is_uniform = sat_std < 40  # Uniform color
        
        color_score = 0.3  # Default
        
        if is_colorful and is_uniform:
            color_score = 0.9  # Colorful and uniform = likely helmet
        elif is_dark and is_uniform:
            color_score = 0.75  # Black helmet
        elif is_bright and is_uniform:
            color_score = 0.75  # White helmet
        elif is_uniform:
            color_score = 0.6  # Uniform color
        else:
            # Check for skin tones (no helmet)
            # Skin typically: Hue 0-25, Sat 30-150, Val 80-255
            skin_mask = (
                (hue >= 0) & (hue <= 25) &
                (sat >= 30) & (sat <= 150) &
                (val >= 80)
            )
            skin_ratio = np.mean(skin_mask)
            
            if skin_ratio > 0.3:
                color_score = 0.2  # Likely skin = no helmet
            else:
                color_score = 0.4
        
        scores.append(('color', color_score, 0.35))
        
        # ===== Feature 3: Shape/Edge Analysis =====
        # Helmets have smooth rounded edges
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 30, 100)
        
        # Calculate edge density and distribution
        edge_density = np.mean(edges > 0)
        
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        shape_score = 0.4  # Default
        
        if contours:
            # Get largest contour
            largest = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest)
            
            if area > 100:  # Significant contour
                perimeter = cv2.arcLength(largest, True)
                if perimeter > 0:
                    # Circularity: 4*pi*area / perimeter^2
                    # Circle = 1.0, irregular shapes < 1
                    circularity = 4 * np.pi * area / (perimeter ** 2)
                    
                    if circularity > 0.5:
                        shape_score = 0.85  # Rounded - likely helmet
                    elif circularity > 0.3:
                        shape_score = 0.6
                    else:
                        shape_score = 0.35  # Irregular
        
        # Lower edge density suggests smoother surface
        if edge_density < 0.05:
            shape_score = min(shape_score + 0.1, 1.0)
        elif edge_density > 0.2:
            shape_score = max(shape_score - 0.15, 0.0)
        
        scores.append(('shape', shape_score, 0.30))
        
        # ===== Combine Scores =====
        total_score = sum(score * weight for _, score, weight in scores)
        
        # Threshold: Higher score = more likely to have helmet
        has_helmet = total_score >= self.confidence_threshold
        
        return has_helmet, total_score
    
    def _create_result(
        self,
        motorcycle: TrackedObject,
        has_helmet: bool,
        confidence: float,
        rider_bbox: Optional[Tuple[int, int, int, int]]
    ) -> HelmetDetection:
        """Create a HelmetDetection result."""
        return HelmetDetection(
            object_id=motorcycle.object_id,
            has_helmet=has_helmet,
            confidence=confidence,
            rider_bbox=rider_bbox,
            motorcycle_bbox=motorcycle.bbox,
            centroid=motorcycle.centroids[-1] if motorcycle.centroids else (0, 0)
        )
    
    def detect_all_helmets(
        self,
        frame: np.ndarray,
        motorcycles: List[TrackedObject]
    ) -> List[HelmetDetection]:
        """Detect helmets for all motorcycles."""
        return [self.detect_helmet(frame, m) for m in motorcycles]
    
    def get_violations(
        self, 
        detections: List[HelmetDetection]
    ) -> List[HelmetDetection]:
        """Filter to only include no-helmet violations."""
        return [d for d in detections if not d.has_helmet]
