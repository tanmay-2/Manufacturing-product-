# Scrap Preparation Demo (Local Control Room App)

A fully local FastAPI + HTML/CSS/JavaScript web app that uses OpenCV and CLIP (`openai/clip-vit-base-patch32`) to inspect the centre box of a live camera or CCTV RTSP feed for scrap preparation items.

> **Important:** This is a **demo only — NOT a safety system**. It guesses from visible camera appearance only and **cannot see hidden, buried, or covered objects**.

## Categories & Display States

- **`CHECK OBJECT`** (red alert): `GAS CYLINDER`, `TYRE`, or `SEALED CONTAINER`
- **`CLEAR`** (green): `NORMAL METAL SCRAP` or `EMPTY BACKGROUND`
- **`NOT SURE`** (yellow): model score is below the **Minimum Score** slider (default `0.70`)

## Features

- **5-check alert confirmation**: Alerts trigger only after **5 matching checks in a row** to reduce false alarms and flicker.
- **One snapshot per alert**: Saves a timestamped JPEG in `snapshots/` with alert time, object label, and model score.
- **Operator Confirm / Dismiss workflow**: Operators can click **Confirm** or **Dismiss** on the latest alert or any history row; choices are saved locally in `snapshots/alerts_log.json` and included in **Download CSV** (`scrap_prep_alerts.csv`).
- **Threaded capture & inference**: Separate capture and model threads keep video smooth (`1280×720` display, `224×224` resized model crop, newest-frame-only sharing, CUDA GPU if available or CPU).
- **Local camera & RTSP support**: Accepts laptop camera index (`0`) or `rtsp://...` links with automatic RTSP reconnection and password masking.

## Windows Setup Steps

1. **Install Python 3.10 – 3.12** from [python.org](https://www.python.org/downloads/) with **"Add python.exe to PATH"** checked.
2. **Open PowerShell** in the project folder and create/activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
3. **Install dependencies**:
   ```powershell
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
   *(For NVIDIA GPU acceleration, install the CUDA-enabled PyTorch wheel from [pytorch.org](https://pytorch.org/get-started/locally/) inside `.venv`.)*
4. **Run the app**:
   ```powershell
   python iron_live_demo.py
   ```
5. **Open in your browser**: Visit the `http://127.0.0.1:<port>` URL printed in PowerShell (usually `8000`, or the next free port if `8000` is busy).
   - First run downloads `openai/clip-vit-base-patch32` (~600 MB) into your local Hugging Face cache; subsequent runs work offline.
