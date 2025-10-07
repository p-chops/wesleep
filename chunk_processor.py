import cv2
import os
import shutil
from pathlib import Path
from diffusers import StableDiffusionImg2ImgPipeline
import torch
from PIL import Image
import glob

def get_video_info(video_path):
    """Get video metadata"""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps
    cap.release()
    return fps, total_frames, duration

def extract_chunk_frames(video_path, start_frame, end_frame, output_dir):
    """Extract frames from a specific chunk of video"""
    Path(output_dir).mkdir(exist_ok=True)
    
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    
    frame_num = 0
    current_frame = start_frame
    
    while current_frame < end_frame:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_path = f"{output_dir}/frame_{frame_num:05d}.png"
        cv2.imwrite(frame_path, frame)
        frame_num += 1
        current_frame += 1
    
    cap.release()
    return frame_num

def process_chunk_frames(input_dir, output_dir, prompt, strength, seed, device="mps"):
    """Process frames with SD img2img"""
    Path(output_dir).mkdir(exist_ok=True)
    
    # Load model (only once per chunk)
    print("  Loading model...")
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        torch_dtype=torch.float32,
        safety_checker=None,
        requires_safety_checker=False
    ).to(device)
    
    pipe.enable_attention_slicing()
    
    frame_paths = sorted(glob.glob(f"{input_dir}/*.png"))
    generator = torch.Generator(device=device).manual_seed(seed)
    
    for i, frame_path in enumerate(frame_paths):
        print(f"  Processing frame {i+1}/{len(frame_paths)}")
        
        img = Image.open(frame_path).convert("RGB")
        
        # Resize if needed
        max_size = 768
        if max(img.size) > max_size:
            img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
        
        result = pipe(
            prompt=prompt,
            image=img,
            strength=strength,
            guidance_scale=7.5,
            generator=generator
        ).images[0]
        
        output_path = f"{output_dir}/frame_{i:05d}.png"
        result.save(output_path)
    
    # Clean up model from memory
    del pipe
    torch.mps.empty_cache() if device == "mps" else None

def combine_chunk_frames(frame_dir, output_path, fps):
    """Combine frames into video"""
    frame_paths = sorted(glob.glob(f"{frame_dir}/*.png"))
    
    if not frame_paths:
        print(f"No frames found in {frame_dir}")
        return
    
    first_frame = cv2.imread(frame_paths[0])
    height, width = first_frame.shape[:2]
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    for frame_path in frame_paths:
        frame = cv2.imread(frame_path)
        out.write(frame)
    
    out.release()

def process_video_in_chunks(
    video_path,
    output_dir="output_chunks",
    chunk_duration=5.0,  # seconds per chunk
    prompt="artistic style",
    strength=0.5,
    seed=42,
    device="mps"
):
    """Process a long video in chunks"""
    
    # Setup
    Path(output_dir).mkdir(exist_ok=True)
    temp_dir = "temp_processing"
    
    # Get video info
    print(f"Analyzing video: {video_path}")
    fps, total_frames, duration = get_video_info(video_path)
    frames_per_chunk = int(fps * chunk_duration)
    num_chunks = (total_frames + frames_per_chunk - 1) // frames_per_chunk
    
    print(f"Video: {duration:.1f}s, {fps} fps, {total_frames} frames")
    print(f"Processing in {num_chunks} chunks of ~{chunk_duration}s each")
    print(f"Prompt: '{prompt}', Strength: {strength}\n")
    
    # Process each chunk
    for chunk_idx in range(num_chunks):
        start_frame = chunk_idx * frames_per_chunk
        end_frame = min(start_frame + frames_per_chunk, total_frames)
        chunk_num_frames = end_frame - start_frame
        
        print(f"=== Chunk {chunk_idx + 1}/{num_chunks} ===")
        print(f"Frames {start_frame}-{end_frame} ({chunk_num_frames} frames)")
        
        # Create temp directories for this chunk
        extract_dir = f"{temp_dir}/extract_{chunk_idx}"
        process_dir = f"{temp_dir}/process_{chunk_idx}"
        
        # Check if output chunk already exists
        output_chunk_path = f"{output_dir}/chunk_{chunk_idx:04d}.mp4"
        if os.path.exists(output_chunk_path):
            print(f"Skipping chunk {chunk_idx + 1}: {output_chunk_path} already exists.")
            continue
        try:
            # Step 1: Extract frames
            print("Extracting frames...")
            extract_chunk_frames(video_path, start_frame, end_frame, extract_dir)
            
            # Step 2: Process frames
            print("Processing with Stable Diffusion...")
            process_chunk_frames(extract_dir, process_dir, prompt, strength, seed, device)
            
            # Step 3: Combine to video
            print(f"Creating video: {output_chunk_path}")
            combine_chunk_frames(process_dir, output_chunk_path, fps)
            
            # Step 4: Clean up this chunk's temp files
            print("Cleaning up temp files...")
            shutil.rmtree(extract_dir)
            shutil.rmtree(process_dir)
            
            print(f"✓ Chunk {chunk_idx + 1} complete!\n")
            
        except Exception as e:
            print(f"Error processing chunk {chunk_idx}: {e}")
            # Clean up on error
            if os.path.exists(extract_dir):
                shutil.rmtree(extract_dir)
            if os.path.exists(process_dir):
                shutil.rmtree(process_dir)
            continue
    
    # Final cleanup
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)
    
    print(f"\n=== All Done! ===")
    print(f"Output chunks saved to: {output_dir}/")
    print(f"To combine all chunks into one video, run:")
    print(f"  python combine_chunks.py {output_dir}")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 3:
        print("Usage: python process_video_chunks.py <video.mp4> <prompt> [chunk_duration] [strength]")
        print("Example: python process_video_chunks.py long_video.mp4 'oil painting' 5.0 0.5")
        sys.exit(1)
    
    video = sys.argv[1]
    prompt = sys.argv[2]
    chunk_duration = float(sys.argv[3]) if len(sys.argv) > 3 else 5.0
    strength = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
    
    process_video_in_chunks(video, prompt=prompt, chunk_duration=chunk_duration, strength=strength)
