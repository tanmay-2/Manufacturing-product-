# Live Iron / Steel Detection (Control Room Demo)

A fully local FastAPI + HTML/CSS/JavaScript web app for a steel plant demo that uses OpenCV and the CLIP model (`openai/clip-vit-base-patch32`) to guess whether an object inside the centre green box looks like iron or steel.

> **Important:** This app guesses from visual appearance only. It does **not** test the material and cannot tell iron apart from steel.

## Why FastAPI Instead of Streamlit?

- In the original single-thread Streamlit version, synchronous CLIP checks blocked video capture/display and Streamlit's `st.image()` sent per-frame PNGs over WebSocket deltas, measuring **4.2 FPS** at `1280×720` on CPU.
- With **FastAPI + MJPEG streaming**, camera capture runs in its own thread (always keeping only the newest frame and dropping old ones), CLIP runs in a separate worker thread on a resized `224×224` copy of the green box crop, and the browser receives a smooth `1280×720` MJPEG feed (`>= 20 FPS`).

## Features

- **Dark control-room layout** built for distance readability: large `1280×720` video on the left and a high-contrast status card on the right (`IRON / STEEL` green, `NOT IRON` red, `NOT SURE` yellow).
- **Real-time telemetry**: live model score, camera FPS, stream FPS, model check time (`ms`), camera status, and compute device (`NVIDIA GPU` if CUDA is available, otherwise `CPU`).
- **Start / Stop buttons** and **Settings panel** for camera source (`0` for laptop camera or `rtsp://...`) and minimum score slider (default `0.70`).
- **Flicker smoothing**: requires 3 matching checks in a row before changing the result.
- **Detection history with thumbnails & CSV export**: saves one timestamped snapshot in `snapshots/` per confirmed `IRON / STEEL` object and lets you download `iron_detection_history.csv`.
- **RTSP reconnect & secret protection**: retries RTSP connections up to 5 times and masks RTSP passwords in UI messages, history, and CSV exports.

## Windows Setup Steps

1. **Install Python 3.10 – 3.12** from [python.org](https://www.python.org/downloads/) with **"Add python.exe to PATH"** checked.
2. **Open PowerShell** in this project folder (`f:\Tanmay\Product AI`).
3. **Create and activate a virtual environment**:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
4. **Install dependencies**:
   ```powershell
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
   *(If you have an NVIDIA GPU and want CUDA acceleration, install the CUDA-enabled PyTorch wheel from [pytorch.org](https://pytorch.org/get-started/locally/) inside `.venv`.)*
5. **Run the app**:
   ```powershell
   python iron_live_demo.py
   ```
   Or using Uvicorn directly:
   ```powershell
   uvicorn iron_live_demo:app --host 127.0.0.1 --port 8000
   ```
6. **Open in your browser**: Go to the URL printed in PowerShell (usually `http://127.0.0.1:8000`; if port `8000` is busy, the app automatically picks the next free port and prints it).
   - Keep `0` for the laptop camera or enter an RTSP URL (for example `rtsp://user:password@192.168.1.50:554/stream1`).
   - Click **Start** to begin and **Stop** to release the camera.
   - Note: The first run downloads `openai/clip-vit-base-patch32` (~600 MB) once into your local Hugging Face cache; subsequent runs load offline from cache.
