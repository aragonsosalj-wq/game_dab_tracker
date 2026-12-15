# Dab Tracker 🕺

Real-time webcam dab detector built with Python, OpenCV and MediaPipe.

It tracks your body and hands, measures how fast your wrists move, and counts your dabs live on screen.

<!-- Add a demo GIF here: ![demo](demo.gif) -->

## Features
- **Hand tracking**: labeled boxes around your left and right hands
- **Wrist speed** in shoulder widths per second, so it works at any distance from the camera (plus a rough m/s estimate)
- **HALF**: every fast swipe pops a "HUSS" on screen
- **DABS**: detects a real dab pose (one arm extended up and out, face tucked into the other elbow)
- **BEST**: your fastest swipe
- Optional sound on every HUSS

## How it works
- MediaPipe **Pose** gives shoulder, elbow and wrist positions. Wrist velocity is measured over a ~0.1 s window and divided by shoulder width, so the speed doesn't depend on how far you stand from the camera.
- A swipe is counted when the wrist speed goes above a threshold and then drops back down.
- A dab is detected from joint geometry: one elbow nearly straight with the wrist raised and pointing outward, and the other wrist close to the face, held for 0.15 s.
- MediaPipe **Hands** draws the hand bounding boxes.

## Setup
```bash
pip install -r requirements.txt
python dab_tracker.py
```
The first run downloads two small MediaPipe models into `models/`.

## Options
| Flag | Default | Description |
|---|---|---|
| `--camera` | `0` | Webcam index |
| `--threshold` | `4.0` | Swipe threshold (shoulders/s) |
| `--sound` | `huss.wav` | Sound file to play on each HUSS. On macOS it falls back to text-to-speech |

## Controls
`Q` quit · `R` reset counters · `+` / `-` adjust threshold

## Credits
Inspired by a dab-tracking video by @zoe.overflow.
