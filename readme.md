# Willow 5: Fitness Simulator & Benchmark Suite

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Powered By: Willow](https://img.shields.io/badge/Powered%20By-Willow%205%20MOGEN-007bff.svg)](https://willowdynamics.com)

A gamified, real-time reference implementation and performance benchmarking suite for the **Willow 5 Runtime SDK**. 

This repository demonstrates how to bridge standard computer vision (Google MediaPipe) with the deterministic physical reasoning of the Willow SDK to create a zero-latency, edge-executed fitness game. It automatically counts jumping jacks, evaluates form confidence, manages state, and proves extreme edge performance using an ultra-lightweight `.int8` Relational Distance Matrix (RDM) model.

---

## ✨ Features
* **Gamified Action Recognition:** Real-time counting and form evaluation using a pre-compiled `.int8` Willow model (No API keys required).
* **Live Telemetry HUD:** On-screen microsecond latency trackers isolating the Vision Layer (MediaPipe) from the Physics Layer (Willow).
* **Session Benchmarking:** Generates a Kaggle-style latency report upon exiting the game.
* **Headless Stress Testing:** Includes a dedicated `benchmark.py` script to isolate JIT compilation time and calculate the maximum theoretical FPS throughput of your CPU.

---

## 🚀 Quick Start Guide

### 1. Prerequisites
* Python 3.9 - 3.13
* A working webcam
* A standard CPU (No GPU or NPU required)

### 2. Installation
We highly recommend using a virtual environment to prevent dependency conflicts.

**Mac/Linux:**
```bash
python -m venv willow-env
source willow-env/bin/activate
pip install -r requirements.txt
```

**Windows:**
```cmd
python -m venv willow-env
willow-env\Scripts\activate
pip install -r requirements.txt
```

### 3. Execution (The Game)
To launch the interactive fitness game, run:
```bash
python game.py
```
Stand back so your torso and arms are clearly visible in the camera, and perform 10 jumping jacks! Press `Q` to exit and view your Session Benchmark Report.

### 4. Execution (The Headless Benchmark)
To run the pure-throughput mathematical stress test (bypassing the webcam entirely), run:
```bash
python benchmark.py
```
This will isolate the JIT Cold Start compilation and test the Willow physics engine against 10,000 frames of synthetic spatial data.

---

## 🧠 The Architecture: How It Works

This application strictly decouples the **Vision Layer** from the **Physics Layer**:

1. **Vision (MediaPipe):** Extracts a 33-point spatial topology from the webcam feed.
2. **Translation:** Maps the standard X, Y, Z coordinates into the Willow 75-point `[Frames, 75, 4]` data contract.
3. **Physics (Willow SDK):** The `WillowDetector` runs Continuous Subsequence Dynamic Time Warping (DTW) against the pre-compiled `.int8` jumping jack model.
4. **Normalization:** The engine uses **Left-Biased Scale Invariance** (measuring the distance between the left shoulder and left hip). This means the math evaluates flawlessly whether the user is 6'5" or 5'2".

---

## ⚠️ Known "Gotchas" & Troubleshooting

If you are modifying this code, watch out for these industry-standard traps:

### 1. Virtual Environment Portability (ModuleNotFoundError)
**Issue:** You renamed or moved the project folder, and suddenly Python says `ModuleNotFoundError: No module named 'cv2'`, even though your environment is activated.  
**Fix:** Python virtual environments use **absolute file paths**. If you move the folder, the environment breaks. You must delete the `willow-env` folder, recreate it (`python -m venv willow-env`), and reinstall the dependencies (`pip install -r requirements.txt`).

### 2. The File Association Trap (Cursor / VS Code)
**Issue:** Typing `game.py` in the Windows command line opens your code editor instead of running the game.  
**Fix:** Always execute the script by explicitly calling the Python interpreter: `python game.py`. This ensures the OS runs the script using your isolated virtual environment rather than your system's default text editor.

### 3. The Python 3.13 GIL Deadlock
**Issue:** If using Python 3.12 or 3.13, MediaPipe's `RunningMode.VIDEO` C++ thread dispatcher clashes with the Python Global Interpreter Lock (GIL), causing the webcam to freeze indefinitely.  
**Fix:** We bypassed Google's temporal threading entirely by using `RunningMode.IMAGE`. MediaPipe acts as a "dumb" spatial extractor, and we pass the raw frames to Willow, allowing Willow's math kernels to manage time and physics synchronously.

### 4. The "Mirror World" Geometry Destruction
**Issue:** Flipping the webcam feed (`cv2.flip`) *before* passing it to the AI causes the engine to confuse the left and right sides of the body, destroying the RDM mathematical signature.  
**Fix:** The raw, unflipped geometry must be passed to the Willow SDK. We only flip the frame at the very end of the loop (during the HUD Rendering phase) so the user gets a natural "mirror" effect without breaking the underlying physics.

### 5. Live Variable-FPS vs. Speed Gating
**Issue:** Cloud models are baked at a strict 30 or 60 FPS. Live webcams running CPU vision models fluctuate wildly (10-15 FPS). If the SDK strictly enforces frame-count speed limits, perfectly executed actions will be rejected for moving "too fast."  
**Fix:** Ensure your SDK integration disables frame-based Speed Gating (`tempo_variance`) when running in live, variable-FPS edge environments. 

### 6. Sensor Jitter & Native Overlap Tolerance (OTA Compliance)
**Issue:** At the peak of an action, sensor jitter can cause the DTW engine to register a false "falling edge," resulting in double-counting a single repetition.  
**Fix:** Do *not* hardcode UI debouncers or cooldown timers in your game loop. Hardcoded timers destroy the ability to deploy new models Over-The-Air (OTA). Instead, the Willow SDK natively enforces the **Overlap Tolerance** baked directly into the `.int8` model header. The SDK mathematically suppresses sensor echoes on its own, leaving the client application 100% "dumb" and fully OTA compliant.

---

## 📄 License
This project is licensed under the MIT License - see the [LICENSE.txt](LICENSE.txt) file for details.

*Note: The Willow Runtime SDK itself is proprietary and requires a partner license for commercial provisioning and cloud-model creation. Visit[willowdynamics.com](https://willowdynamics.com) for details on integrating the Spatial Intelligence Fabric into your enterprise stack.*