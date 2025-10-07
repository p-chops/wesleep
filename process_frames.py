from diffusers import StableDiffusionImg2ImgPipeline
import torch
from PIL import Image
from pathlib import Path
import glob
import os
import argparse

# Fix for MPS backend issues
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

def process_frames(
    input_dir="frames",
    output_dir="output_frames",
    prompt="artistic style, high quality",
    strength=0.5,  # Lower = more similar to original
    guidance_scale=7.5,
    seed=42  # Same seed for consistency across frames
):
    # Setup
    Path(output_dir).mkdir(exist_ok=True)
    
    # Load model
    print("Loading model...")
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        torch_dtype=torch.float32,  # float32 works better on MPS for img2img
        safety_checker=None,
        requires_safety_checker=False
    )
    
    # Try MPS with float32
    device = "mps"
    pipe = pipe.to(device)
    
    # Memory optimizations
    pipe.enable_attention_slicing()
    
    # Get all frames
    frame_paths = sorted(glob.glob(f"{input_dir}/*.png"))
    print(f"Found {len(frame_paths)} frames to process")
    
    # Set seed for consistency
    generator = torch.Generator(device=device).manual_seed(seed)
    
    # Process each frame
    for i, frame_path in enumerate(frame_paths):
        print(f"Processing frame {i+1}/{len(frame_paths)}: {frame_path}")
        
        # Load image
        img = Image.open(frame_path).convert("RGB")
        
        # Resize if too large (saves memory)
        max_size = 768
        if max(img.size) > max_size:
            img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
        
        # Process with SD
        result = pipe(
            prompt=prompt,
            image=img,
            strength=strength,
            guidance_scale=guidance_scale,
            generator=generator
        ).images[0]
        
        # Save
        output_path = f"{output_dir}/frame_{i:05d}.png"
        result.save(output_path)
        
        print(f"  Saved to {output_path}")
    
    print(f"\nDone! Processed frames in {output_dir}/")

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Process video frames with Stable Diffusion.")
    parser.add_argument("--prompt", type=str, required=True, help="Text prompt for image generation.")
    parser.add_argument("--strength", type=float, default=0.5, help="Strength of the transformation (0.0-1.0).")
    args = parser.parse_args()

    process_frames(
        prompt=args.prompt,
        strength=args.strength,
        seed=42  # Keep same for temporal consistency
    )