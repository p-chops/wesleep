import cv2
import os
from pathlib import Path

def extract_frames(video_path, output_dir="frames"):
    """Extract all frames from video"""
    Path(output_dir).mkdir(exist_ok=True)
    
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video: {fps} fps, {frame_count} frames")
    
    frame_num = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # Save frame
        frame_path = f"{output_dir}/frame_{frame_num:05d}.png"
        cv2.imwrite(frame_path, frame)
        frame_num += 1
        
        if frame_num % 30 == 0:
            print(f"Extracted {frame_num}/{frame_count} frames")
    
    cap.release()
    print(f"Done! Extracted {frame_num} frames to {output_dir}/")
    return fps

if __name__ == "__main__":
    import sys
    video_path = sys.argv[1] if len(sys.argv) > 1 else "input.mp4"
    extract_frames(video_path)
