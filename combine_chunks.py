import cv2
import glob
import sys
from pathlib import Path

def combine_video_chunks(chunks_dir, output_path="final_output.mp4"):
    """Combine all chunk videos into one final video"""
    
    chunk_paths = sorted(glob.glob(f"{chunks_dir}/chunk_*.mp4"))
    
    if not chunk_paths:
        print(f"No chunk videos found in {chunks_dir}")
        return
    
    print(f"Found {len(chunk_paths)} chunks to combine")
    
    # Get video properties from first chunk
    first_cap = cv2.VideoCapture(chunk_paths[0])
    fps = first_cap.get(cv2.CAP_PROP_FPS)
    width = int(first_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(first_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    first_cap.release()
    
    # Create output video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Read and write each chunk
    total_frames = 0
    for i, chunk_path in enumerate(chunk_paths):
        print(f"Processing chunk {i+1}/{len(chunk_paths)}: {chunk_path}")
        
        cap = cv2.VideoCapture(chunk_path)
        chunk_frames = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            out.write(frame)
            chunk_frames += 1
            total_frames += 1
        
        cap.release()
        print(f"  Added {chunk_frames} frames")
    
    out.release()
    print(f"\n✓ Combined {total_frames} total frames into: {output_path}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python combine_chunks.py <chunks_directory> [output.mp4]")
        print("Example: python combine_chunks.py output_chunks final_video.mp4")
        sys.exit(1)
    
    chunks_dir = sys.argv[1]
    output = sys.argv[2] if len(sys.argv) > 2 else "final_output.mp4"
    
    combine_video_chunks(chunks_dir, output)
