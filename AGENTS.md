# AGENTS.md

This file provides guidance to Codex (Codex.ai/code) when working with code in this repository.

## Project Overview

poe2-vision is a Path of Exile 2 dual-player auto-follow assistant for Windows. It detects two players (P1 and P2) on screen using computer vision, then controls P2 via a virtual Xbox 360 gamepad to automatically follow P1. The UI and documentation are in Chinese.

## Setup & Running

```bash
# Create conda environment
conda env create -f environment.yml
conda activate poe2-vision

# Run the application
python main.py

# Collect templates for color detection
python tools/pick_coords.py

# Train a YOLO model
python training/train_yolo.py

# Export YOLO model to ONNX
python training/export.py
```

Python 3.11 is required. NVIDIA GPU with CUDA 12.1 is optional but recommended for YOLO mode.

## Architecture

**Multi-threaded pipeline:** Screen Capture → Detection → Control Output

- **main.py / gui.py** — Entry point. CustomTkinter GUI with settings panel (left) and live visualization + logs (right).
- **auto_follow.py** (`FollowerBot`) — Core orchestrator running in its own thread. Manages the capture→detect→control loop at ~20-30 FPS.
- **color_detector.py** (`ColorDetector`) — Fast HSV color-based detection (~5-10ms). P1=golden/yellow, P2=cyan/blue. Includes template matching fallback and monster health bar exclusion (top 12% center).
- **yolo_detector.py** (`YOLODetector`) — YOLOv11-based detection (~50-100ms). Supports nano/small/medium/large/extra variants and custom P2-tuned models (`yolo11*-p2.yaml`).
- **tools/** — One-off utilities for template capture, debugging, benchmarking, and report generation.
- **tests/** — Test and diagnostic scripts.
- **training/** — YOLO training, export, data collection, and model config files.
- **gamepad_reader.py** — Reads physical gamepad via `inputs` library. Tracks sticks, buttons, triggers, D-pad.
- **overlay.py** — Transparent tkinter overlay showing detection boxes and direction vectors on top of the game.
- **settings_manager.py** — Singleton JSON persistence for all settings (`settings.json`).
- **gpu_matcher.py** — Optional CUDA-accelerated template matching.

**Threading model:**
1. `CaptureThread` — Async screen capture via `mss`, feeds frames into a queue (max 2 to minimize latency)
2. `FollowerBot._loop()` — Main bot thread processing frames, running detection, reading physical gamepad, outputting virtual gamepad commands
3. GUI thread — CustomTkinter event loop with real-time visualization updates
4. Overlay thread — Optional transparent game overlay

**Control flow:** The bot calculates a movement vector from P2→P1, maps it to virtual gamepad stick input via `vgamepad`. Physical controller input is passed through with manual override detection — when the player moves the physical stick beyond `override_threshold`, auto-follow pauses for `override_cooldown` seconds.

## Key Configuration (settings.json)

- `detection_mode`: `"color"` or `"yolo"`
- `yolo_model_path`: Path to trained YOLO `.pt` weights
- `follow_distance`: Pixel distance at which P2 stops moving toward P1
- `smooth_factor`: Stick input smoothing (0.0–1.0)
- `override_threshold`: Physical stick deadzone for manual override detection
- `controller_index`: Which physical gamepad to read (0-based)

## Key Dependencies

- **ultralytics** — YOLOv11 inference and training
- **vgamepad** — Virtual Xbox 360 controller (requires ViGEmBus driver)
- **mss** — Fast screen capture
- **customtkinter** — Modern tkinter GUI
- **inputs** — Physical gamepad reading
- **pywin32** — Windows API access for window management
