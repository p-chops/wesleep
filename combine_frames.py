import cv2
import glob
from pathlib import Path

def combine_frames(frame_dir="output_frames", output_path="output.mp4", fps=30):
    """Combine frames back into video"""
    
    frame_paths = sorted(glob.glob(f"{frame_dir}/*.png"))
    
    if not frame_paths:
        print(f"No frames found in {frame_dir}")
        return
    
    # Read first frame to get dimensions
    first_frame = cv2.imread(frame_paths[0])
    height, width = first_frame.shape[:2]
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    print(f"Creating video: {output_path}")
    for i, frame_path in enumerate(frame_paths):
        frame = cv2.imread(frame_path)
        out.write(frame)
        
        if i % 30 == 0:
            print(f"  Writing frame {i}/{len(frame_paths)}")
    
    out.release()
    print(f"Done! Video saved to {output_path}")

if __name__ == "__main__":
    import sys
    fps = float(sys.argv[1]) if len(sys.argv) > 1 else 30
    combine_frames(fps=fps)
