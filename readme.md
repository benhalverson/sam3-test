# SAM3 RC Car Detection Demo

This demo uses Meta's SAM3 (Segment Anything Model 3) via Hugging Face to detect and segment RC cars in videos.

## Features

- 🎬 Video frame extraction at configurable intervals
- 🔍 RC car detection using SAM3's powerful segmentation
- 💾 Automatic saving of detection results
- 🎯 Customizable text prompts for detection
- 📊 Detailed progress reporting and summary statistics

## Installation

1. Install required dependencies:

```bash
pip install -r requirements-sam3.txt
```

## Usage

### Basic Usage

Detect RC cars in a video:

```bash
python sam3_rc_car_demo.py path/to/your/video.mp4
```

### Advanced Options

```bash
python sam3_rc_car_demo.py path/to/video.mp4 \
  --output results \
  --interval 15 \
  --prompt "remote control car"
```

### Parameters

- `video` (required): Path to input video file
- `--output`: Output directory (default: `output`)
- `--interval`: Process every Nth frame (default: 30 frames)
- `--prompt`: Detection prompt (default: "RC car")

## Examples

### Example 1: High-frequency sampling

Process every 10 frames for detailed tracking:

```bash
python sam3_rc_car_demo.py race_video.mp4 --interval 10
```

### Example 2: Custom prompt

Detect specific RC car types:

```bash
python sam3_rc_car_demo.py video.mp4 --prompt "monster truck RC car"
```

### Example 3: Custom output directory

```bash
python sam3_rc_car_demo.py video.mp4 --output my_results
```

## Output Structure

```
output/
├── frames/              # Extracted video frames
│   ├── frame_000000.jpg
│   ├── frame_000030.jpg
│   └── ...
└── results/             # Detection results with segmentation masks
    ├── detection_0000.jpg
    ├── detection_0001.jpg
    └── ...
```

## How It Works

1. **Frame Extraction**: The video is sampled at the specified interval (e.g., every 30th frame)
2. **SAM3 Detection**: Each frame is sent to the SAM3 model with a text prompt
3. **Segmentation**: SAM3 segments and highlights the detected RC cars
4. **Results**: Annotated images are saved showing the segmented regions

## Model Information

- **Model**: SAM3 (Segment Anything Model 3)
- **Source**: [hasanbasbunar/SAM3](https://hf.co/spaces/hasanbasbunar/SAM3)
- **Capabilities**: Text-prompted object segmentation
- **Platform**: Hugging Face Spaces

## Tips for Best Results

1. **Frame Interval**:

   - Use smaller intervals (10-15) for fast-moving RC cars
   - Use larger intervals (30-60) for slower videos or to save processing time

2. **Prompts**:

   - Be specific: "RC monster truck", "racing RC car", "toy remote control vehicle"
   - Try variations if initial results aren't optimal

3. **Video Quality**:
   - Higher resolution videos generally yield better results
   - Ensure good lighting and clear visibility of RC cars

## Troubleshooting

### Issue: No detections found

- Try adjusting the prompt to be more or less specific
- Reduce frame interval to sample more frames
- Ensure RC cars are clearly visible in the video

### Issue: Slow processing

- Increase frame interval to process fewer frames
- Reduce video resolution before processing

## Requirements

- Python 3.8+
- Internet connection (for Hugging Face API)
- Sufficient disk space for frame extraction

## Authentication

This demo is authenticated as user `benhalverson` on Hugging Face.

## License

This demo uses the SAM3 model hosted on Hugging Face. Please refer to the model's license for usage terms.
