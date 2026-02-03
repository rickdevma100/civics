#!/usr/bin/env python3
"""
Simple GPS Coordinate Extractor
Extracts latitude and longitude from video files.

Usage: python coordinate_extractor.py --input video.mp4
"""

import argparse
import subprocess
import json
import re
import sys
from pathlib import Path


def extract_gps(video_path: str) -> tuple:
    """
    Extract GPS coordinates from video file.
    
    Returns:
        Tuple of (latitude, longitude) or (None, None) if not found
    """
    # Try ExifTool first (most reliable)
    try:
        result = subprocess.run(
            ["exiftool", "-json", "-n", "-GPSLatitude", "-GPSLongitude", video_path],
            capture_output=True, text=True, timeout=30
        )
        if result.returncode == 0:
            data = json.loads(result.stdout)
            if data:
                lat = data[0].get("GPSLatitude")
                lon = data[0].get("GPSLongitude")
                if lat is not None and lon is not None:
                    return float(lat), float(lon)
    except (FileNotFoundError, subprocess.TimeoutExpired, json.JSONDecodeError):
        pass
    
    # Fallback to FFprobe
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", video_path],
            capture_output=True, text=True, timeout=30
        )
        if result.returncode == 0:
            data = json.loads(result.stdout)
            location = data.get("format", {}).get("tags", {}).get("location", "")
            # Parse ISO 6709: +12.3456-098.7654/
            match = re.match(r"([+-]\d+\.?\d*)\s*([+-]\d+\.?\d*)", location)
            if match:
                return float(match.group(1)), float(match.group(2))
    except (FileNotFoundError, subprocess.TimeoutExpired, json.JSONDecodeError):
        pass
    
    return None, None


def main():
    parser = argparse.ArgumentParser(description="Extract GPS coordinates from video")
    parser.add_argument("--input", "-i", required=True, help="Video file path")
    args = parser.parse_args()
    
    if not Path(args.input).exists():
        print(f"Error: File not found: {args.input}")
        sys.exit(1)
    
    lat, lon = extract_gps(args.input)
    
    if lat is not None and lon is not None:
        print(f"Latitude:  {lat}")
        print(f"Longitude: {lon}")
        print(f"\n📍 Google Maps: https://maps.google.com/?q={lat},{lon}")
    else:
        print("No GPS coordinates found in this video.")


if __name__ == "__main__":
    main()
