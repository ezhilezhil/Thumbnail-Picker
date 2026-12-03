# Thumbnail Picker

**Upload a video and get the 5 best frames for your YouTube thumbnail — fully offline.**

Thumbnail Picker scans your video, scores every candidate frame (faces, open eyes, sharpness,
lighting, color, composition) and matches it against example thumbnails you like. It then
hands you the top picks as ready-to-use 1280×720 images. Nothing is uploaded to the internet:
the video is processed on your own computer.

![Upload screen](docs/upload-screen.png)

## Example output

Five picks from a test video, each from a different moment, ranked by score:

![Example picks](docs/example-picks.jpg)

## Features

- **Learns your style** – drop example thumbnails into [`references/`](references) and it
  favors frames with a similar number of people, face size and position, lighting and color.
- **Face-aware scoring** – frontal and side-view faces, eyes-open check, face sharpness
  (a plain background behind a sharp face is never treated as blurry).
- **Fast** – decodes only the video's keyframes with ffmpeg and scores them on several CPU
  threads. A 51-minute 1080p video takes about 12 seconds on a 10-core desktop.
- **Different moments** – near-duplicate frames are penalised, so you get real options.
- **Skips bad frames** – blur, fades, black frames and transitions are filtered out.
- **Large videos** – uploads stream straight to disk; free space is checked before uploading.
- **Animated progress screen** – full-screen animation with a live film strip of frames
  being scanned, progress ring, steps and time left.
- **Download** each pick as a 1280×720 JPG (YouTube's thumbnail size).

## How it works

![Pipeline](docs/pipeline.svg)

1. **Learn style** – measures each image in `references/` (faces, face size and position, brightness, contrast, color).
2. **Scan video** – ffmpeg decodes keyframes only (much faster than seeking); short clips with few keyframes fall back to OpenCV seeking across several processes.
3. **Score frames** – each frame gets a weighted score:

   | Factor | Weight |
   |---|---|
   | Match to your reference style | 22% |
   | Face present, size close to your style | 16% |
   | Face sharpness | 14% |
   | Eyes open | 10% |
   | Overall sharpness | 10% |
   | Lighting | 8% |
   | Color | 7% |
   | Composition (rule of thirds) | 7% |
   | Contrast | 6% |

   If a video has no faces at all (screen recordings, gameplay), the face factors are dropped automatically.
4. **Pick diverse** – greedily takes the best score, penalising frames that look like an earlier pick.
5. **Export** – checks a few frames around each pick, keeps the sharpest, crops to 16:9 and saves a 1280×720 JPG.

## Getting started

**Requirements:** Windows, macOS or Linux with Python 3.10+.

### Windows (one click)

Double-click **`start.bat`**. On first run it creates a virtual environment and installs
the dependencies, then opens the app at <http://127.0.0.1:5000>.

### Any platform

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Then open <http://127.0.0.1:5000>, drop in a video and wait for the picks.

### Command line

```bash
python analyzer.py my-video.mp4 output-folder
```

Prints the picks as JSON and writes the JPGs to `output-folder`.

## Customising the style

Put 5–20 thumbnails or screenshots you like into `references/` (`.jpg`, `.png`, `.webp`).
The style profile is rebuilt automatically whenever that folder changes. The more
consistent the examples, the stronger the effect.

## Project structure

```
├── app.py               # local Flask web server (upload, status, results)
├── analyzer.py          # video analysis: style profile, scanning, scoring, picking
├── templates/index.html # the web page (upload, animation, results)
├── references/          # example thumbnails that define your style
├── docs/                # images for this README
├── requirements.txt
└── start.bat            # one-click launcher for Windows
```

## Notes and limits

- It picks visually strong frames, but it cannot predict click-through rate.
- Face, eye and blur checks use classic OpenCV detectors: fast and offline, but less
  accurate than large AI models, especially for faces turned far away or in low light.
- It does not add text or graphics to the thumbnail.

## Tech

Python · Flask · OpenCV · NumPy · ffmpeg (via `imageio-ffmpeg`) · vanilla HTML/CSS/JS
