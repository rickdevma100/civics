# Video Reader Module
# Handles video file input and frame-by-frame extraction

import cv2
from pathlib import Path
from datetime import datetime
from typing import Generator, Tuple, Optional


class VideoReader:
    """
    A class to read video files frame by frame with metadata extraction.
    
    Supports MP4 and AVI formats. Provides iterator interface for
    processing frames sequentially with timestamp information.
    """
    
    def __init__(self, video_path: str, frame_skip: int = 1):
        """
        Initialize the video reader.
        
        Args:
            video_path: Path to the input video file (MP4/AVI)
            frame_skip: Process every Nth frame (default: 1 = all frames)
        
        Raises:
            FileNotFoundError: If video file doesn't exist
            ValueError: If video file cannot be opened
        """
        self.video_path = Path(video_path)
        self.frame_skip = max(1, frame_skip)
        
        # Validate file exists
        if not self.video_path.exists():
            raise FileNotFoundError(f"Video file not found: {self.video_path}")
        
        # Open video capture
        self.cap = cv2.VideoCapture(str(self.video_path))
        
        if not self.cap.isOpened():
            raise ValueError(f"Cannot open video file: {self.video_path}")
        
        # Extract video properties
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.duration_seconds = self.total_frames / self.fps if self.fps > 0 else 0
        
        # Current frame counter
        self.current_frame = 0
        
    def __iter__(self) -> Generator[Tuple[int, float, 'np.ndarray'], None, None]:
        """
        Iterate through video frames.
        
        Yields:
            Tuple of (frame_number, timestamp_seconds, frame_image)
        """
        return self.read_frames()
    
    def read_frames(self) -> Generator[Tuple[int, float, 'np.ndarray'], None, None]:
        """
        Generator that yields frames from the video.
        
        Yields:
            Tuple containing:
                - frame_number (int): Current frame index
                - timestamp (float): Time in seconds from video start
                - frame (np.ndarray): The frame image in BGR format
        """
        while True:
            ret, frame = self.cap.read()
            
            if not ret:
                break
            
            # Calculate timestamp
            timestamp = self.current_frame / self.fps if self.fps > 0 else 0
            
            # Only yield frame if it matches skip pattern
            if self.current_frame % self.frame_skip == 0:
                yield (self.current_frame, timestamp, frame)
            
            self.current_frame += 1
    
    def get_frame_at(self, frame_number: int) -> Optional[Tuple[float, 'np.ndarray']]:
        """
        Get a specific frame by frame number.
        
        Args:
            frame_number: The frame index to retrieve
            
        Returns:
            Tuple of (timestamp, frame) or None if frame doesn't exist
        """
        if frame_number < 0 or frame_number >= self.total_frames:
            return None
        
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, frame = self.cap.read()
        
        if not ret:
            return None
        
        timestamp = frame_number / self.fps if self.fps > 0 else 0
        return (timestamp, frame)
    
    def reset(self) -> None:
        """Reset video to the beginning."""
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self.current_frame = 0
    
    def get_info(self) -> dict:
        """
        Get video information.
        
        Returns:
            Dictionary with video metadata
        """
        return {
            "path": str(self.video_path),
            "fps": self.fps,
            "total_frames": self.total_frames,
            "width": self.width,
            "height": self.height,
            "duration_seconds": self.duration_seconds,
            "frame_skip": self.frame_skip
        }
    
    def __del__(self):
        """Release video capture on deletion."""
        if hasattr(self, 'cap') and self.cap is not None:
            self.cap.release()
    
    def release(self) -> None:
        """Explicitly release video capture."""
        if self.cap is not None:
            self.cap.release()


def format_timestamp(seconds: float) -> str:
    """
    Format seconds into a human-readable timestamp.
    
    Args:
        seconds: Time in seconds
        
    Returns:
        Formatted string like "00:01:23.456"
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"
