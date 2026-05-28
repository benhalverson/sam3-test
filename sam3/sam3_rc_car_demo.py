"""
SAM3 RC Car Detection Demo
Uses Meta's SAM3 model via Hugging Face to identify and segment RC cars in videos
"""

import os
import cv2
import numpy as np
from pathlib import Path
from gradio_client import Client
import argparse


class SAM3RCCarDetector:
    """Detector for RC cars in videos using SAM3 model"""
    
    def __init__(self):
        """Initialize the SAM3 client"""
        print("🚀 Initializing SAM3 model from Hugging Face...")
        self.client = Client("hasanbasbunar/SAM3")
        print("✅ SAM3 model loaded successfully!")
    
    def extract_frames(self, video_path: str, output_dir: str = "frames", 
                       frame_interval: int = 30) -> list:
        """
        Extract frames from video at specified intervals
        
        Args:
            video_path: Path to input video
            output_dir: Directory to save extracted frames
            frame_interval: Extract every Nth frame
            
        Returns:
            List of frame paths
        """
        print(f"📹 Extracting frames from video: {video_path}")
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Open video
        cap = cv2.VideoCapture(video_path)
        frame_count = 0
        saved_frames = []
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Save frame at intervals
            if frame_count % frame_interval == 0:
                frame_path = os.path.join(output_dir, f"frame_{frame_count:06d}.jpg")
                cv2.imwrite(frame_path, frame)
                saved_frames.append(frame_path)
                print(f"  💾 Saved frame {frame_count}")
            
            frame_count += 1
        
        cap.release()
        print(f"✅ Extracted {len(saved_frames)} frames from {frame_count} total frames")
        return saved_frames
    
    def detect_rc_cars(self, image_path: str, prompt: str = "RC car") -> dict:
        """
        Detect RC cars in an image using SAM3
        
        Args:
            image_path: Path to image
            prompt: Text prompt for detection (default: "RC car")
            
        Returns:
            Detection results from SAM3
        """
        print(f"🔍 Detecting '{prompt}' in {os.path.basename(image_path)}...")
        
        try:
            # Call SAM3 model with text prompt
            result = self.client.predict(
                image=image_path,
                text_prompt=prompt,
                api_name="/predict"
            )
            return result
        except Exception as e:
            print(f"❌ Error detecting in {image_path}: {e}")
            return None
    
    def process_video(self, video_path: str, output_dir: str = "output",
                     frame_interval: int = 30, prompt: str = "RC car"):
        """
        Process entire video to detect RC cars
        
        Args:
            video_path: Path to input video
            output_dir: Directory for output
            frame_interval: Process every Nth frame
            prompt: Detection prompt
        """
        print(f"\n{'='*60}")
        print(f"🎬 Processing video: {video_path}")
        print(f"🎯 Target: {prompt}")
        print(f"{'='*60}\n")
        
        # Extract frames
        frames_dir = os.path.join(output_dir, "frames")
        frames = self.extract_frames(video_path, frames_dir, frame_interval)
        
        # Create results directory
        results_dir = os.path.join(output_dir, "results")
        os.makedirs(results_dir, exist_ok=True)
        
        # Process each frame
        detections = []
        for i, frame_path in enumerate(frames):
            print(f"\n[Frame {i+1}/{len(frames)}]")
            result = self.detect_rc_cars(frame_path, prompt)
            
            if result:
                detections.append({
                    'frame': frame_path,
                    'frame_number': i,
                    'result': result
                })
                
                # Save result if it's an image path
                if isinstance(result, str) and os.path.exists(result):
                    result_path = os.path.join(results_dir, f"detection_{i:04d}.jpg")
                    os.rename(result, result_path)
                    print(f"  ✅ Detection saved to {result_path}")
        
        # Summary
        print(f"\n{'='*60}")
        print(f"📊 SUMMARY")
        print(f"{'='*60}")
        print(f"Total frames processed: {len(frames)}")
        print(f"Detections found: {len(detections)}")
        print(f"Results saved to: {results_dir}")
        print(f"{'='*60}\n")
        
        return detections


def main():
    """Main function to run the demo"""
    parser = argparse.ArgumentParser(
        description="Detect RC cars in videos using SAM3 model"
    )
    parser.add_argument(
        "video",
        type=str,
        help="Path to input video file"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="output",
        help="Output directory (default: output)"
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=30,
        help="Frame interval - process every Nth frame (default: 30)"
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="RC car",
        help="Detection prompt (default: 'RC car')"
    )
    
    args = parser.parse_args()
    
    # Verify video exists
    if not os.path.exists(args.video):
        print(f"❌ Error: Video file not found: {args.video}")
        return
    
    # Create detector and process video
    detector = SAM3RCCarDetector()
    detector.process_video(
        video_path=args.video,
        output_dir=args.output,
        frame_interval=args.interval,
        prompt=args.prompt
    )


if __name__ == "__main__":
    main()
