from diffusers import StableDiffusionImg2ImgPipeline
import torch

# Download and cache the model (skip safety checker to avoid compatibility issues)
pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16,
    safety_checker=None,
    requires_safety_checker=False
)

# Move to MPS (Metal - M1 GPU)
pipe = pipe.to("mps")

# Enable memory optimizations
pipe.enable_attention_slicing()

print("Model downloaded and ready!")