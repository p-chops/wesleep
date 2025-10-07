#!/bin/bash

# Setup script for video img2img pipeline

echo "Setting up video processing pipeline..."

# Create project directory
mkdir -p ~/video-img2img
cd ~/video-img2img

# Create virtual environment
echo "Creating virtual environment..."
python3 -m venv venv
source venv/bin/activate

# Install dependencies
echo "Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

echo ""
echo "Setup complete!"
echo ""
echo "Next steps:"
echo "1. Activate the environment: source venv/bin/activate"
echo "2. Download the model: python download_model.py"
echo "3. Run the pipeline: python run_pipeline.py input.mp4 'your prompt' 0.5"
