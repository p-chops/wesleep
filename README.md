# Video Img2Img Processing Pipeline

A lightweight Python-only pipeline for processing videos with Stable Diffusion img2img on M1 Macs.

## Setup

1. **Install dependencies:**
```bash
chmod +x setup.sh
./setup.sh
```

Or manually:
```bash
mkdir -p ~/video-img2img
cd ~/video-img2img
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

2. **Download the model (one-time):**
```bash
python download_model.py
```

This downloads Stable Diffusion 1.5 to `~/.cache/huggingface/`

## Usage

### Quick Start (Full Pipeline)

```bash
python run_pipeline.py input.mp4 "cyberpunk style, neon lights" 0.6
```

Parameters:
- `input.mp4`: Your input video
- `"prompt"`: Style/transformation prompt
- `0.6`: Strength (0.0-1.0, lower = more like original)

### Step-by-Step

```bash
# 1. Extract frames
python extract_frames.py input.mp4

# 2. Process frames (edit prompt in script)
python process_frames.py

# 3. Combine back to video
python combine_frames.py 30  # fps
```

## Configuration

Edit `process_frames.py` to customize:
- `prompt`: Your transformation style
- `strength`: 0.3-0.7 recommended for video (lower = more temporal consistency)
- `guidance_scale`: 7.5 is standard (higher = more prompt adherence)
- `seed`: Same seed keeps style consistent across frames
- `max_size`: 768px default (lower = less memory)

## Memory Optimization Tips

For M1 Macs with limited RAM:
- Lower `strength` (0.3-0.5)
- Reduce `max_size` to 512 or 640
- Use SD-Turbo model (faster, lighter): change model to `"stabilityai/sd-turbo"`
- Process fewer frames at once (modify script to batch)

## Output

- Extracted frames: `frames/`
- Processed frames: `output_frames/`
- Final video: `output.mp4`

## Alternative Models

In `download_model.py` and `process_frames.py`, replace the model:

**Faster (SD-Turbo):**
```python
"stabilityai/sd-turbo"
```

**Better Quality (SDXL):**
```python
"stabilityai/stable-diffusion-xl-refiner-1.0"
```

## Troubleshooting

**Out of memory:** Lower resolution or strength
**Slow processing:** Use SD-Turbo model
**Flickering between frames:** Lower strength, use same seed
