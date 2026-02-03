#!/usr/bin/env python3
"""
Traffic Violation Detection System for Indian Roads
====================================================

Main entry point that orchestrates all detection modules.

Features:
- Wrong-side driving detection (for India's left-hand traffic)
- Helmet violation detection for motorcycle riders
- Saves photographic evidence with annotations

Usage:
    python main.py --input video.mp4
    python main.py --input video.mp4 --direction right_to_left --no-display
"""

import argparse
import cv2
import sys
import time
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional

# Add current directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

# Import local modules
from logger import setup_logging, get_logger
from video_reader import VideoReader, format_timestamp
from vehicle_detector import VehicleDetector, Detection
from centroid_tracker import CentroidTracker, TrackedObject
from direction_tracker import DirectionTracker, TrafficDirection, DirectionViolation, CameraMode
from helmet_detector import HelmetDetector, HelmetDetection
from violation_saver import ViolationSaver, ViolationType
from coordinate_extractor import extract_gps


class TrafficViolationDetector:
    """
    Main class that orchestrates the traffic violation detection pipeline.
    
    Processes video frames to detect:
    1. Wrong-side driving violations
    2. No-helmet violations for motorcycle riders
    
    Saves photographic evidence of violations with annotations.
    """
    
    def __init__(
        self,
        video_path: str,
        traffic_direction: str = "left_to_right",
        output_dir: str = "./violations",
        display_video: bool = True,
        frame_skip: int = 1,
        confidence: float = 0.5,
        camera_mode: str = "dashcam",
        log_level: str = "INFO",
        log_file: Optional[str] = None
    ):
        """
        Initialize the traffic violation detector.
        
        Args:
            video_path: Path to input video file
            traffic_direction: Expected traffic flow direction
            output_dir: Directory to save violation images
            display_video: Whether to show video while processing
            frame_skip: Process every N frames (1 = all frames)
            confidence: Detection confidence threshold (0.0-1.0)
            camera_mode: Camera mode - 'dashcam' or 'fixed'
            log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
            log_file: Optional path to log file
        """
        # Set up logging
        setup_logging(log_level=log_level, log_file=log_file)
        self.logger = get_logger("main")
        
        self.video_path = video_path
        self.display_video = display_video
        self.frame_skip = frame_skip
        self.start_time = None
        
        # Parse traffic direction
        direction_map = {
            "left_to_right": TrafficDirection.LEFT_TO_RIGHT,
            "right_to_left": TrafficDirection.RIGHT_TO_LEFT,
            "top_to_bottom": TrafficDirection.TOP_TO_BOTTOM,
            "bottom_to_top": TrafficDirection.BOTTOM_TO_TOP
        }
        self.traffic_direction = direction_map.get(
            traffic_direction.lower(), 
            TrafficDirection.LEFT_TO_RIGHT
        )
        
        # Parse camera mode
        self.camera_mode = CameraMode.DASHCAM if camera_mode.lower() == "dashcam" else CameraMode.FIXED
        
        # Log configuration
        self.logger.info("=" * 60)
        self.logger.info("Traffic Violation Detection System - Starting")
        self.logger.info("=" * 60)
        self.logger.info(f"Input video: {video_path}")
        self.logger.info(f"Camera mode: {self.camera_mode.value}")
        self.logger.info(f"Traffic direction: {self.traffic_direction.value}")
        self.logger.info(f"Output directory: {output_dir}")
        self.logger.info(f"Display video: {display_video}")
        self.logger.info(f"Frame skip: {frame_skip}")
        self.logger.info(f"Confidence threshold: {confidence}")
        
        # Initialize modules
        self.logger.info("-" * 40)
        self.logger.info("Initializing modules...")
        
        try:
            self._init_modules(video_path, output_dir, confidence)
        except Exception as e:
            self.logger.error(f"Failed to initialize modules: {e}")
            raise
        
        # Statistics
        self.stats = {
            "frames_processed": 0,
            "vehicles_detected": 0,
            "motorcycles_detected": 0,
            "wrong_side_violations": 0,
            "no_helmet_violations": 0,
            "processing_time": 0.0
        }
        
        # Minimum bounding box size (area in pixels) for capturing violations
        # Vehicles must be this large (close enough) to capture clear photos
        self.min_bbox_size = 15000  # Approx 150x100 pixels minimum
        
        # Track violations waiting for vehicle to get closer
        self.pending_close_violations = {}  # {vehicle_id: {"type": ..., "detected": True}}
        
        self.logger.info("System initialization complete")
        self.logger.info("=" * 60)
    
    def _init_modules(self, video_path: str, output_dir: str, confidence: float):
        """Initialize all detection and tracking modules."""
        
        # Video reader
        self.video_reader = VideoReader(video_path, frame_skip=self.frame_skip)
        self.logger.info(f"  ✓ Video loaded: {self.video_reader.total_frames} frames, "
                        f"{self.video_reader.fps:.1f} FPS, "
                        f"{self.video_reader.width}x{self.video_reader.height}")
        
        # Vehicle detector
        self.vehicle_detector = VehicleDetector(
            model_path="yolov8n.pt",
            confidence_threshold=confidence
        )
        self.logger.info("  ✓ Vehicle detector ready (YOLOv8)")
        
        # Centroid tracker
        self.centroid_tracker = CentroidTracker(
            max_disappeared=30,
            max_distance=100
        )
        self.logger.info("  ✓ Centroid tracker ready")
        
        # Direction tracker
        self.direction_tracker = DirectionTracker(
            expected_direction=self.traffic_direction,
            min_frames=10,
            movement_threshold=20,
            angle_threshold=120,
            camera_mode=self.camera_mode,
            frame_width=self.video_reader.width
        )
        self.logger.info(f"  ✓ Direction tracker ready (mode: {self.camera_mode.value})")
        
        # Helmet detector
        self.helmet_detector = HelmetDetector(
            model_path="yolov8n.pt",
            confidence_threshold=0.55,
            person_confidence=0.3
        )
        self.logger.info("  ✓ Helmet detector ready")
        
        # Extract GPS coordinates from video
        gps_coords = None
        try:
            lat, lon = extract_gps(video_path)
            if lat is not None and lon is not None:
                gps_coords = (lat, lon)
                self.logger.info(f"  ✓ GPS coordinates extracted: {lat}, {lon}")
            else:
                self.logger.info("  ⚠ No GPS coordinates found in video")
        except Exception as e:
            self.logger.warning(f"  ⚠ Could not extract GPS: {e}")
        
        # Violation saver (with GPS coordinates)
        self.violation_saver = ViolationSaver(output_dir=output_dir, gps_coords=gps_coords)
        self.logger.info(f"  ✓ Violation saver ready (output: {output_dir})")
    
    def process(self) -> Dict:
        """
        Process the video and detect violations.
        
        Returns:
            Dictionary with processing statistics
        """
        self.logger.info("Starting video processing...")
        self.start_time = time.time()
        
        try:
            for frame_num, timestamp, frame in self.video_reader:
                # Process this frame
                display_frame = self._process_frame(frame, timestamp)
                
                self.stats["frames_processed"] += 1
                
                # Log progress periodically
                if self.stats["frames_processed"] % 100 == 0:
                    self._log_progress(timestamp)
                
                # Show video if enabled
                if self.display_video and display_frame is not None:
                    cv2.imshow("Traffic Violation Detection", display_frame)
                    
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        self.logger.info("Processing stopped by user (q pressed)")
                        break
                    elif key == ord(' '):
                        self.logger.debug("Processing paused (space pressed)")
                        cv2.waitKey(0)
        
        except KeyboardInterrupt:
            self.logger.warning("Processing interrupted by user (Ctrl+C)")
        
        except Exception as e:
            self.logger.error(f"Error during processing: {e}", exc_info=True)
            raise
        
        finally:
            # Cleanup
            cv2.destroyAllWindows()
            self.video_reader.release()
            
            # Calculate processing time
            self.stats["processing_time"] = time.time() - self.start_time
        
        # Log final summary
        self._log_summary()
        
        return self.stats
    
    def _process_frame(self, frame, timestamp: float):
        """Process a single video frame."""
        
        # Step 1: Detect vehicles
        detections = self.vehicle_detector.detect(frame)
        self.stats["vehicles_detected"] += len(detections)
        
        # Step 2: Update centroid tracker
        detection_data = [
            (d.centroid, d.class_name, d.bbox) for d in detections
        ]
        tracked_objects = self.centroid_tracker.update(detection_data)
        
        # Step 3: Check for wrong-side violations
        wrong_side_violations = self.direction_tracker.check_violations(tracked_objects)
        
        for violation in wrong_side_violations:
            self._handle_wrong_side_violation(frame, violation, timestamp)
        
        # Step 4: Check helmet violations for motorcycles
        motorcycles = [
            obj for obj in tracked_objects.values() 
            if obj.class_name == "motorcycle"
        ]
        self.stats["motorcycles_detected"] += len(motorcycles)
        
        for motorcycle in motorcycles:
            if not self.violation_saver.is_already_saved(
                ViolationType.NO_HELMET, 
                motorcycle.object_id
            ):
                if len(motorcycle.centroids) >= 5:
                    self._check_helmet_violation(frame, motorcycle, timestamp)
        
        # Step 5: Check pending violations - capture when vehicle gets close enough
        self._check_pending_close_violations(frame, tracked_objects, timestamp)
        
        # Step 6: Create display frame with annotations
        display_frame = self._annotate_display_frame(
            frame, tracked_objects, wrong_side_violations
        )
        
        return display_frame
    
    def _get_bbox_size(self, bbox):
        """Calculate bounding box area."""
        x1, y1, x2, y2 = bbox
        return (x2 - x1) * (y2 - y1)
    
    def _check_pending_close_violations(self, frame, tracked_objects, timestamp):
        """Check if pending violations are now close enough to capture."""
        to_remove = []
        
        for vehicle_id, pending in self.pending_close_violations.items():
            if vehicle_id in tracked_objects:
                tracked = tracked_objects[vehicle_id]
                bbox_size = self._get_bbox_size(tracked.bbox)
                
                # Capture if vehicle is now close enough
                if bbox_size >= self.min_bbox_size:
                    if pending["type"] == ViolationType.WRONG_SIDE:
                        self._save_wrong_side_violation(frame, tracked, timestamp, pending.get("direction"))
                    else:
                        self._save_helmet_violation(frame, tracked, timestamp)
                    to_remove.append(vehicle_id)
            else:
                # Vehicle left frame - remove pending
                to_remove.append(vehicle_id)
        
        for vid in to_remove:
            del self.pending_close_violations[vid]
    
    def _handle_wrong_side_violation(
        self, 
        frame, 
        violation: DirectionViolation, 
        timestamp: float
    ) -> None:
        """Handle a detected wrong-side violation - wait for closer shot."""
        vehicle_id = violation.object_id
        
        # Skip if already pending or saved
        if vehicle_id in self.pending_close_violations:
            return
        if self.violation_saver.is_already_saved(ViolationType.WRONG_SIDE, vehicle_id):
            return
        
        bbox_size = self._get_bbox_size(violation.bbox)
        
        # If vehicle is already close enough, save immediately
        if bbox_size >= self.min_bbox_size:
            record = self.violation_saver.save_violation(
                frame=frame,
                violation_type=ViolationType.WRONG_SIDE,
                vehicle_id=violation.object_id,
                vehicle_class=violation.class_name,
                bbox=violation.bbox,
                timestamp=timestamp
            )
            
            if record:
                self.stats["wrong_side_violations"] += 1
                direction_str = self.direction_tracker.get_direction_string(
                    violation.actual_direction
                )
                self.logger.warning(
                    f"WRONG SIDE VIOLATION: {violation.class_name} "
                    f"(ID: {violation.object_id}) moving {direction_str} "
                    f"at {format_timestamp(timestamp)} - Saved: {record.saved_path.name}"
                )
        else:
            # Add to pending - wait for vehicle to get closer
            self.pending_close_violations[vehicle_id] = {
                "type": ViolationType.WRONG_SIDE,
                "class_name": violation.class_name,
                "direction": violation.actual_direction
            }
            self.logger.debug(f"Waiting for vehicle {vehicle_id} to get closer...")
    
    def _save_wrong_side_violation(self, frame, tracked, timestamp, direction):
        """Save wrong-side violation when vehicle is close enough."""
        record = self.violation_saver.save_violation(
            frame=frame,
            violation_type=ViolationType.WRONG_SIDE,
            vehicle_id=tracked.object_id,
            vehicle_class=tracked.class_name,
            bbox=tracked.bbox,
            timestamp=timestamp
        )
        
        if record:
            self.stats["wrong_side_violations"] += 1
            direction_str = self.direction_tracker.get_direction_string(direction) if direction else "unknown"
            self.logger.warning(
                f"WRONG SIDE VIOLATION: {tracked.class_name} "
                f"(ID: {tracked.object_id}) at close range "
                f"at {format_timestamp(timestamp)} - Saved: {record.saved_path.name}"
            )
    
    def _check_helmet_violation(
        self, 
        frame, 
        motorcycle: TrackedObject, 
        timestamp: float
    ) -> None:
        """Check and handle helmet violation for a motorcycle - wait for closer shot."""
        vehicle_id = motorcycle.object_id
        
        # Skip if already pending
        if vehicle_id in self.pending_close_violations:
            return
        
        detection = self.helmet_detector.detect_helmet(frame, motorcycle)
        
        if not detection.has_helmet:
            bbox_size = self._get_bbox_size(motorcycle.bbox)
            
            # If vehicle is already close enough, save immediately
            if bbox_size >= self.min_bbox_size:
                record = self.violation_saver.save_violation(
                    frame=frame,
                    violation_type=ViolationType.NO_HELMET,
                    vehicle_id=motorcycle.object_id,
                    vehicle_class="motorcycle",
                    bbox=motorcycle.bbox,
                    timestamp=timestamp,
                    additional_bbox=detection.rider_bbox
                )
                
                if record:
                    self.stats["no_helmet_violations"] += 1
                    self.logger.warning(
                        f"NO HELMET VIOLATION: Motorcycle (ID: {motorcycle.object_id}) "
                        f"confidence: {detection.confidence:.2f} "
                        f"at {format_timestamp(timestamp)} - Saved: {record.saved_path.name}"
                    )
            else:
                # Add to pending - wait for vehicle to get closer
                self.pending_close_violations[vehicle_id] = {
                    "type": ViolationType.NO_HELMET,
                    "class_name": "motorcycle"
                }
                self.logger.debug(f"Waiting for motorcycle {vehicle_id} to get closer...")
    
    def _save_helmet_violation(self, frame, tracked, timestamp):
        """Save helmet violation when vehicle is close enough."""
        detection = self.helmet_detector.detect_helmet(frame, tracked)
        
        record = self.violation_saver.save_violation(
            frame=frame,
            violation_type=ViolationType.NO_HELMET,
            vehicle_id=tracked.object_id,
            vehicle_class="motorcycle",
            bbox=tracked.bbox,
            timestamp=timestamp,
            additional_bbox=detection.rider_bbox if detection else None
        )
        
        if record:
            self.stats["no_helmet_violations"] += 1
            self.logger.warning(
                f"NO HELMET VIOLATION: Motorcycle (ID: {tracked.object_id}) "
                f"at close range "
                f"at {format_timestamp(timestamp)} - Saved: {record.saved_path.name}"
            )
    
    def _annotate_display_frame(
        self, 
        frame, 
        tracked_objects: dict,
        violations: List[DirectionViolation]
    ):
        """Create annotated frame for display."""
        annotated = frame.copy()
        
        # Get IDs of vehicles with wrong-side violations
        violation_ids = {v.object_id for v in violations}
        
        # Draw all tracked vehicles
        for obj_id, tracked in tracked_objects.items():
            x1, y1, x2, y2 = tracked.bbox
            
            # Color based on violation status
            if obj_id in violation_ids or self.direction_tracker.is_flagged(obj_id):
                color = (0, 0, 255)  # Red for violations
            elif tracked.class_name == "motorcycle":
                color = (255, 165, 0)  # Orange for motorcycles
            else:
                color = (0, 255, 0)  # Green for normal
            
            # Draw bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            label = f"ID:{obj_id} {tracked.class_name}"
            cv2.putText(
                annotated, label,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5, color, 2
            )
            
            # Draw centroid trail
            if len(tracked.centroids) > 1:
                for i in range(1, min(len(tracked.centroids), 20)):
                    pt1 = tracked.centroids[i - 1]
                    pt2 = tracked.centroids[i]
                    cv2.line(annotated, pt1, pt2, color, 1)
        
        # Add status bar
        self._draw_status_bar(annotated)
        
        return annotated
    
    def _draw_status_bar(self, frame) -> None:
        """Draw status bar at top of frame."""
        height = 30
        cv2.rectangle(frame, (0, 0), (frame.shape[1], height), (0, 0, 0), -1)
        
        elapsed = time.time() - self.start_time if self.start_time else 0
        fps = self.stats["frames_processed"] / elapsed if elapsed > 0 else 0
        
        status = (
            f"Frames: {self.stats['frames_processed']} | "
            f"FPS: {fps:.1f} | "
            f"Vehicles: {self.stats['vehicles_detected']} | "
            f"Wrong Side: {self.stats['wrong_side_violations']} | "
            f"No Helmet: {self.stats['no_helmet_violations']}"
        )
        
        cv2.putText(
            frame, status,
            (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5, (255, 255, 255), 1
        )
    
    def _log_progress(self, timestamp: float) -> None:
        """Log processing progress."""
        progress = (self.stats["frames_processed"] / 
                   self.video_reader.total_frames * 100)
        elapsed = time.time() - self.start_time
        fps = self.stats["frames_processed"] / elapsed if elapsed > 0 else 0
        
        total_violations = (
            self.stats['wrong_side_violations'] + 
            self.stats['no_helmet_violations']
        )
        
        self.logger.info(
            f"Progress: {progress:.1f}% | "
            f"Time: {format_timestamp(timestamp)} | "
            f"FPS: {fps:.1f} | "
            f"Violations: {total_violations}"
        )
    
    def _log_summary(self) -> None:
        """Log final processing summary."""
        self.logger.info("=" * 60)
        self.logger.info("Processing Complete - Summary")
        self.logger.info("=" * 60)
        self.logger.info(f"Frames processed: {self.stats['frames_processed']}")
        self.logger.info(f"Processing time: {self.stats['processing_time']:.2f} seconds")
        
        if self.stats['processing_time'] > 0:
            avg_fps = self.stats['frames_processed'] / self.stats['processing_time']
            self.logger.info(f"Average FPS: {avg_fps:.2f}")
        
        self.logger.info(f"Total vehicles detected: {self.stats['vehicles_detected']}")
        self.logger.info(f"Motorcycles detected: {self.stats['motorcycles_detected']}")
        self.logger.info("-" * 40)
        self.logger.info("Violations detected:")
        self.logger.info(f"  • Wrong-side driving: {self.stats['wrong_side_violations']}")
        self.logger.info(f"  • No helmet: {self.stats['no_helmet_violations']}")
        
        saver_stats = self.violation_saver.get_statistics()
        self.logger.info(f"Violation images saved to: {saver_stats['output_directory']}")
        self.logger.info("=" * 60)


def main():
    """Main entry point with command-line interface."""
    parser = argparse.ArgumentParser(
        description="Traffic Violation Detection System for Indian Roads",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --input video.mp4
  python main.py --input video.mp4 --direction right_to_left
  python main.py --input video.mp4 --no-display --output ./my_violations
  python main.py --input video.mp4 --log-level DEBUG --log-file detection.log

Supported directions:
  left_to_right  - Traffic flows from left to right (default)
  right_to_left  - Traffic flows from right to left
  top_to_bottom  - Traffic flows from top to bottom
  bottom_to_top  - Traffic flows from bottom to top

Camera modes:
  dashcam  - Forward-facing dashcam (left = your lane in India)
  fixed    - Fixed roadside camera
        """
    )
    
    parser.add_argument(
        "--input", "-i",
        type=str,
        required=True,
        help="Path to input video file (MP4/AVI/MOV)"
    )
    
    parser.add_argument(
        "--direction", "-d",
        type=str,
        default="left_to_right",
        choices=["left_to_right", "right_to_left", "top_to_bottom", "bottom_to_top"],
        help="Expected traffic flow direction (default: left_to_right)"
    )
    
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="./violations",
        help="Output directory for violation images (default: ./violations)"
    )
    
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Disable video display (faster processing)"
    )
    
    parser.add_argument(
        "--frame-skip", "-f",
        type=int,
        default=1,
        help="Process every N frames (default: 1 = all frames)"
    )
    
    parser.add_argument(
        "--confidence", "-c",
        type=float,
        default=0.5,
        help="Detection confidence threshold 0.0-1.0 (default: 0.5)"
    )
    
    parser.add_argument(
        "--camera-mode", "-m",
        type=str,
        default="dashcam",
        choices=["dashcam", "fixed"],
        help="Camera mode: 'dashcam' or 'fixed' (default: dashcam)"
    )
    
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO)"
    )
    
    parser.add_argument(
        "--log-file",
        type=str,
        default=None,
        help="Path to log file (optional, logs to console by default)"
    )
    
    args = parser.parse_args()
    
    # Validate input file
    if not Path(args.input).exists():
        print(f"Error: Input video file not found: {args.input}")
        sys.exit(1)
    
    # Run detection
    try:
        detector = TrafficViolationDetector(
            video_path=args.input,
            traffic_direction=args.direction,
            output_dir=args.output,
            display_video=not args.no_display,
            frame_skip=args.frame_skip,
            confidence=args.confidence,
            camera_mode=args.camera_mode,
            log_level=args.log_level,
            log_file=args.log_file
        )
        
        stats = detector.process()
        
        # Exit with status based on violations found
        sys.exit(0)
        
    except Exception as e:
        print(f"Fatal error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
