"""Live Scrap Preparation Demo (FastAPI + Threaded Capture + CLIP).  # Module summary docstring.

Run:                                                                 # How to start the app from PowerShell.
    python iron_live_demo.py                                         # Starts the local FastAPI server on port 8000 (or next free port).
    (or: uvicorn iron_live_demo:app --host 127.0.0.1 --port 8000)    # Alternative Uvicorn command.

Note: This is a demonstration only, NOT a safety system. It guesses  # Important safety disclaimer.
from visible camera appearance and cannot see hidden objects.       # Covered or buried hazards cannot be detected.
"""                                                                  # End docstring.
from collections import deque            # Fixed-length queue of frame timestamps to compute real FPS.
from contextlib import asynccontextmanager  # FastAPI lifespan hook for clean startup and shutdown.
import csv                               # Builds downloadable CSV reports of alerts and operator choices.
from datetime import datetime              # Generates local timestamps for alerts, decisions, and snapshots.
import io                                # In-memory text stream for CSV export without temporary files.
import json                              # Saves and loads alert history + operator choices locally on disk.
import os                                # OS detection and environment variables.
from pathlib import Path                 # Cross-platform file paths.
import socket                            # Probes whether a local port (e.g. 8000) is available.
import threading                         # Separates camera capture, CLIP inference, and model loading into threads.
import time                              # Monotonic timers and non-blocking sleeps.
from typing import Literal               # Restricts operator decision API values to "Confirmed" or "Dismissed".
from urllib.parse import urlsplit, urlunsplit  # Safely strips RTSP credentials before showing URLs.

# Use standard HTTPS downloads instead of XET to avoid intermittent Hugging Face CDN errors.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # Prevents XET CDN failures when downloading CLIP the first time.

import cv2                               # OpenCV for webcam/RTSP reading, crop resizing, box drawing, and JPEG encoding.
from fastapi import FastAPI, HTTPException  # Web server framework and HTTP error responses.
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse  # File, HTML, CSV, and MJPEG responses.
from fastapi.staticfiles import StaticFiles  # Serves CSS and JS assets from static/.
from PIL import Image                    # Pillow image conversion required by CLIPProcessor.
from pydantic import BaseModel, Field    # Request payload validation for API endpoints.

# Five visual scrap-preparation categories (3 balanced prompts each = 15 total).
GROUPS = {                               # Maps each category name to CLIP text descriptions.
    "GAS CYLINDER": [                    # Hazard category 1: pressurized gas cylinders.
        "a gas cylinder or LPG cylinder",                 # Common LPG / industrial gas cylinder.
        "a compressed gas bottle or propane tank",        # Welding or fuel gas bottle.
        "a pressurized metal tank or oxygen cylinder",    # Industrial pressure cylinder.
    ],                                   # End GAS CYLINDER prompts.
    "TYRE": [                            # Hazard category 2: rubber tyres.
        "a rubber tyre or car tire",                      # Standard vehicle tyre.
        "a scrap truck or tractor tyre",                  # Large rubber industrial tyre.
        "a black circular rubber tire",                   # General rubber tyre appearance.
    ],                                   # End TYRE prompts.
    "SEALED CONTAINER": [                # Hazard category 3: closed drums/containers that may trap pressure/liquids.
        "a sealed metal drum or closed barrel",           # Closed 200L drum or steel barrel.
        "a closed steel container or sealed canister",    # Sealed box, tin, or canister.
        "a closed jerrycan, tank or sealed bottle",       # Closed container with cap/lid on.
    ],                                   # End SEALED CONTAINER prompts.
    "NORMAL METAL SCRAP": [              # Safe/clear category 1: ordinary open scrap metal.
        "loose iron or steel scrap metal",                # General loose ferrous scrap.
        "open metal scrap pieces, bars, plates or pipes", # Cut open steel bars, plates, or open pipes.
        "shredded or cut scrap metal pile",               # Normal processed scrap heap.
    ],                                   # End NORMAL METAL SCRAP prompts.
    "EMPTY BACKGROUND": [                # Safe/clear category 2: empty floor/conveyor/workspace.
        "an empty room, empty floor or plain background", # Empty wall, floor, or plain view.
        "an empty conveyor belt, ground or table",        # Empty inspection area with no scrap.
        "a plain empty surface with no object",           # Neutral background with nothing inside box.
    ],                                   # End EMPTY BACKGROUND prompts.
}                                        # End of prompt groups.
PROMPTS = [p for items in GROUPS.values() for p in items]  # Flat list of all 15 prompts in group order.

ALERT_OBJECTS = {"GAS CYLINDER", "TYRE", "SEALED CONTAINER"}       # Categories that raise CHECK OBJECT alerts.
CLEAR_OBJECTS = {"NORMAL METAL SCRAP", "EMPTY BACKGROUND"}         # Categories that show CLEAR status.

MODEL_NAME = "openai/clip-vit-base-patch32"  # Local CLIP model identifier.
MODEL_INPUT_SIZE = 224         # CLIP input image size; only the cropped model copy is resized.
TARGET_WIDTH = 1280            # Desired camera display width (1280x720 HD).
TARGET_HEIGHT = 720            # Desired camera display height.
CHECK_INTERVAL_SECONDS = 0.25  # Minimum pause between starting CLIP checks.
REQUIRED_STREAK = 5            # Alert (or status switch) happens only after 5 matching checks in a row.
MAX_RTSP_RETRIES = 5           # Reconnect attempts if an RTSP camera drops.
RTSP_RETRY_WAIT_SECONDS = 2.0  # Seconds between RTSP reconnect attempts.
MAX_LOCAL_READ_FAILURES = 5    # Consecutive read failures allowed before reporting local webcam error.
JPEG_QUALITY = 80              # JPEG quality for smooth live MJPEG streaming.
MAX_HISTORY_ROWS = 200         # Maximum number of alert records kept in history.

BASE_DIR = Path(__file__).resolve().parent          # Project root folder path.
STATIC_DIR = BASE_DIR / "static"                    # Folder holding HTML, CSS, and JS UI files.
SNAPSHOT_DIR = BASE_DIR / "snapshots"               # Folder holding alert snapshot JPEGs and saved decisions JSON.
HISTORY_FILE = SNAPSHOT_DIR / "alerts_log.json"     # Local JSON file storing alert snapshots and operator choices.


def is_rtsp_source(source: str) -> bool:
    """Return True if the camera source looks like an RTSP link."""
    return source.strip().lower().startswith("rtsp://")  # Case-insensitive check for rtsp:// prefix.


def mask_rtsp_password(source: str) -> str:
    """Hide username and password in an RTSP link so secrets are never stored or logged."""
    cleaned = source.strip()             # Trim spaces from source string.
    if not cleaned:                      # Return dash if blank.
        return "-"                       # Placeholder for empty source.
    if not is_rtsp_source(cleaned):      # Local index or local test file.
        return f"Laptop camera ({cleaned})" if cleaned.isdigit() else cleaned  # Friendly webcam label.

    rest = cleaned[len("rtsp://") :]     # Strip rtsp:// scheme to inspect host/auth portion.
    authority, sep, path_part = rest.partition("/")  # Separate authority from stream path.
    if "@" in authority:                 # Credentials present before '@'.
        host_port = authority.rsplit("@", 1)[1]  # Keep only host[:port] after the last '@'.
        return f"rtsp://***@{host_port}{sep}{path_part}"  # Mask username and password.

    try:                                 # Otherwise parse cleanly with urlsplit.
        parts = urlsplit(cleaned)        # Split URL components.
        host = parts.hostname or ""      # Extract host safely.
        port = f":{parts.port}" if parts.port else ""  # Format port if present.
        return urlunsplit((parts.scheme, f"{host}{port}", parts.path, parts.query, parts.fragment))  # Rebuild URL.
    except ValueError:                   # Catch malformed port numbers or brackets.
        return "rtsp://***"              # Fallback safe redacted string.


def get_centre_box(width: int, height: int) -> tuple[int, int, int, int]:
    """Return (x1, y1, x2, y2) for the centre inspection box."""
    return width // 4, height // 6, (3 * width) // 4, (5 * height) // 6  # Central 50% width by 66% height.


def map_group_to_status(best_group: str, score: float, threshold: float) -> tuple[str, str]:
    """Convert top CLIP group and score into (status, object_name)."""
    if score < threshold:                # Below slider threshold -> uncertain.
        return "NOT SURE", ""            # Return NOT SURE with no confirmed object name.
    if best_group in ALERT_OBJECTS:      # Gas cylinder, tyre, or sealed container.
        return "CHECK OBJECT", best_group  # Return alert status with specific object name.
    return "CLEAR", best_group           # Normal metal scrap or empty background -> CLEAR.


def open_camera(source: str) -> cv2.VideoCapture:
    """Open a local camera (requesting 1280x720) or an RTSP/video link."""
    cleaned = source.strip()             # Trim extra spaces.
    if cleaned.isdigit():                # Local webcam index such as "0".
        idx = int(cleaned)               # Convert string to integer index.
        # DirectShow avoids slow MSMF/Obsensor probing delays on Windows.
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(idx)  # Open webcam.
        if not cap.isOpened() and os.name == "nt":  # Fallback if DirectShow fails on Windows.
            cap.release()                # Release failed handle.
            cap = cv2.VideoCapture(idx)  # Try OpenCV default backend.
    else:                                # RTSP link or video file path.
        cap = cv2.VideoCapture(cleaned)  # Open stream or file.
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Keep internal buffer minimal for low RTSP latency.

    if cap.isOpened():                   # Configure 1280x720 if camera supports it.
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, TARGET_WIDTH)   # Request 1280px width.
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, TARGET_HEIGHT) # Request 720px height.
    return cap                           # Return VideoCapture handle.


class DetectionStabilizer:
    """Wait for 5 matching checks in a row before alerting or switching status."""

    def __init__(self, required_streak: int = REQUIRED_STREAK):
        self.required_streak = required_streak  # Consecutive matching checks required (default 5).
        self.confirmed_status = "NOT SURE"      # Currently confirmed high-level status.
        self.confirmed_object = ""              # Currently confirmed object category name.
        self.pending_key: tuple[str, str] | None = None  # Candidate (status, object_name) building a streak.
        self.pending_count = 0                  # Current streak length for pending_key.
        self.saved_alert_key: tuple[str, str] | None = None  # Prevents duplicate snapshots for the same active alert.

    def reset(self) -> None:
        self.confirmed_status = "NOT SURE"      # Reset status when starting camera.
        self.confirmed_object = ""              # Clear object name.
        self.pending_key = None                 # Clear pending candidate.
        self.pending_count = 0                  # Reset streak counter.
        self.saved_alert_key = None             # Allow next confirmed alert to save a snapshot.

    def update(self, raw_status: str, raw_object: str) -> tuple[str, str, bool]:
        """Update with latest check and return (status, object_name, should_save_alert)."""
        raw_key = (raw_status, raw_object)      # Exact (status, object_name) pair that must match 5 times.
        current_key = (self.confirmed_status, self.confirmed_object)  # Currently active confirmed state.

        if raw_key == current_key:              # Check matches current confirmed state.
            self.pending_key = None             # Clear any partial streak toward a different state.
            self.pending_count = 0              # Reset streak count.
            return self.confirmed_status, self.confirmed_object, False  # Keep state; do not save duplicate snapshot.

        if raw_key == self.pending_key:         # Matches candidate currently building its 5-check streak.
            self.pending_count += 1             # Increment streak count.
        else:                                   # Different candidate appeared.
            self.pending_key = raw_key          # Start tracking new candidate.
            self.pending_count = 1              # First matching check of 5.

        if self.pending_count < self.required_streak:  # Not yet 5 matching checks in a row.
            return self.confirmed_status, self.confirmed_object, False  # Hold previous confirmed state.

        # Confirmed after required_streak (5) matching checks in a row.
        self.confirmed_status, self.confirmed_object = raw_key  # Promote candidate to confirmed state.
        self.pending_key = None                 # Clear pending tracker.
        self.pending_count = 0                  # Reset counter.

        if self.confirmed_status == "CHECK OBJECT":     # Confirmed hazard alert.
            if self.saved_alert_key != raw_key:         # Save once per alert occurrence.
                self.saved_alert_key = raw_key          # Latch so same object does not save on every frame.
                return self.confirmed_status, self.confirmed_object, True  # Signal caller to save 1 snapshot.
            return self.confirmed_status, self.confirmed_object, False     # Already saved for this alert.

        # Reset latch once confirmed state becomes CLEAR or NOT SURE.
        self.saved_alert_key = None             # Ready to alert again when a new hazard appears.
        return self.confirmed_status, self.confirmed_object, False  # Return new CLEAR / NOT SURE state.


class CLIPDetector:
    """Loads CLIP once, uses NVIDIA GPU if available, and caches text embeddings."""

    def __init__(self) -> None:
        self.device = "cpu"                     # Default compute device until CUDA check runs.
        self.device_label = "Detecting..."      # Device name shown in the UI.
        self._torch = None                      # Holds lazy-imported torch module.
        self.model = None                       # Loaded CLIPModel instance.
        self.processor = None                   # Loaded CLIPProcessor instance.
        self.text_features = None               # Precomputed normalized text embeddings.
        self.logit_scale = None                 # Learned CLIP temperature scale.
        self.status = "Loading model..."        # Status text shown in header badge.
        self.error = ""                         # Model load error message if any.
        self.ready_event = threading.Event()    # Signaled when model loading finishes or fails.

    def load_once(self) -> None:
        """Load CLIP from local cache first, or download once if missing."""
        if self.ready_event.is_set() and self.model is not None:  # Skip if already loaded.
            return                              # Exit early.

        try:                                    # Catch errors so UI displays a clean status message.
            self.status = "Loading AI libraries..."  # Update badge during heavy imports.
            self.error = ""                     # Clear previous error.
            import torch                        # Lazy-import PyTorch so web server opens immediately.
            from transformers import CLIPModel, CLIPProcessor  # Lazy-import CLIP classes.

            self._torch = torch                 # Save torch reference for classify_rgb().
            self.device = "cuda" if torch.cuda.is_available() else "cpu"  # Prefer NVIDIA GPU when available.
            if self.device == "cuda":           # Running on CUDA GPU.
                self.device_label = f"NVIDIA GPU ({torch.cuda.get_device_name(0)})"  # Show GPU model.
            else:                               # Running on CPU.
                self.device_label = "CPU"       # Show CPU label.

            self.status = "Loading model..."    # Update UI badge before reading weights.
            try:                                # Prefer local cache to avoid offline Hugging Face delays.
                model = CLIPModel.from_pretrained(MODEL_NAME, local_files_only=True)          # Load cached weights.
                processor = CLIPProcessor.from_pretrained(MODEL_NAME, local_files_only=True)  # Load cached processor.
            except OSError:                     # Not in cache yet -> download once.
                self.status = "Downloading model (~600 MB first run)..."  # Inform user.
                model = CLIPModel.from_pretrained(MODEL_NAME)             # Download weights.
                processor = CLIPProcessor.from_pretrained(MODEL_NAME)     # Download processor.

            model = model.to(self.device).eval()  # Move model to device in evaluation mode.

            # Precompute text embeddings once so checks only run the image encoder.
            text_inputs = processor(text=PROMPTS, return_tensors="pt", padding=True).to(self.device)  # Tokenize 15 prompts.
            with torch.no_grad():               # No gradients needed for inference.
                text_out = model.get_text_features(**text_inputs)  # Encode all prompt strings.
                text_feat = text_out.pooler_output if hasattr(text_out, "pooler_output") else text_out  # Handle tensor/output object.
                text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)  # Normalize embeddings.
                logit_scale = model.logit_scale.exp()  # Precompute temperature scale.

            self.model = model                  # Store loaded model.
            self.processor = processor          # Store loaded processor.
            self.text_features = text_feat      # Store cached prompt embeddings.
            self.logit_scale = logit_scale      # Store scale factor.
            self.status = f"Ready ({self.device_label})"  # Mark ready in UI.
            self.ready_event.set()              # Unblock model worker thread.
        except Exception as exc:                # Catch missing internet or load errors.
            self.error = f"Could not load CLIP model ({MODEL_NAME}): {exc}"  # Save error text.
            self.status = "Model error"         # Update badge.
            self.ready_event.set()              # Unblock waiting threads.

    def classify_rgb(self, rgb_image) -> tuple[dict[str, float], float]:
        """Run CLIP image encoding on a 224x224 RGB crop and return (group_scores, elapsed_ms)."""
        if self.model is None or self.processor is None or self._torch is None:  # Verify model loaded.
            raise RuntimeError(self.error or "Model is not loaded.")  # Raise error if unready.

        t0 = time.perf_counter()                # Measure real inference duration.
        inputs = self.processor(images=Image.fromarray(rgb_image), return_tensors="pt")  # Preprocess RGB crop.
        pixel_values = inputs["pixel_values"].to(self.device)  # Move image tensor to GPU/CPU.
        with self._torch.no_grad():             # Disable gradient tracking.
            img_out = self.model.get_image_features(pixel_values=pixel_values)  # Encode cropped image.
            img_feat = img_out.pooler_output if hasattr(img_out, "pooler_output") else img_out  # Extract tensor.
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)  # Normalize image embedding.
            logits = self.logit_scale * (img_feat @ self.text_features.T)  # Compare against 15 cached prompts.
            probs = logits.softmax(dim=1)[0].detach().cpu().tolist()  # Convert logits to probabilities.

        elapsed_ms = (time.perf_counter() - t0) * 1000.0  # Compute check duration in milliseconds.
        scores, start = {}, 0                   # Initialize per-category probability sums.
        for group, items in GROUPS.items():     # Sum prompt probabilities per scrap-prep category.
            scores[group] = sum(probs[start : start + len(items)])  # Total probability for this group.
            start += len(items)                 # Advance slice offset.
        return scores, elapsed_ms               # Return category scores and model latency.


def save_alert_snapshot(frame, object_name: str, score: float, source: str) -> dict[str, object]:
    """Save one JPEG snapshot for a CHECK OBJECT alert and return its metadata row."""
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)  # Ensure snapshots/ folder exists.
    now = datetime.now()                             # Capture local date and time.
    stamp = now.strftime("%Y%m%d_%H%M%S_%f")[:-3]    # Millisecond-precision ID suffix.
    alert_id = f"alert_{stamp}"                      # Unique alert identifier for Confirm/Dismiss updates.
    filename = f"{alert_id}.jpg"                     # Output JPEG filename.
    file_path = SNAPSHOT_DIR / filename              # Full path inside snapshots/.
    cv2.imwrite(str(file_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])  # Save JPEG snapshot to disk.

    return {                                         # Return structured alert record.
        "id": alert_id,                              # Unique ID used by Confirm / Dismiss API.
        "time": now.strftime("%Y-%m-%d %H:%M:%S"),   # Human-readable alert timestamp.
        "status": "CHECK OBJECT",                    # Alert category status.
        "label": object_name,                        # Specific detected object (e.g. GAS CYLINDER).
        "score": round(float(score), 4),             # Numeric model score.
        "score_pct": f"{score:.0%}",                 # Formatted percentage string.
        "source": mask_rtsp_password(source),        # Masked camera source (never stores RTSP password).
        "filename": filename,                        # JPEG filename.
        "snapshot_url": f"/snapshots/{filename}",    # URL path to view thumbnail and full snapshot.
        "operator_choice": "Pending",                # Initial operator choice before Confirm or Dismiss.
        "decision_time": "",                         # Timestamp filled when operator confirms or dismisses.
    }                                                # End alert row dictionary.


def load_saved_history() -> list[dict[str, object]]:
    """Load saved alert history and operator choices from snapshots/alerts_log.json."""
    if not HISTORY_FILE.is_file():       # Return empty list if no alerts were saved yet.
        return []                        # Empty history.
    try:                                 # Guard against corrupt or unreadable JSON.
        rows = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))  # Parse JSON array from disk.
        if isinstance(rows, list):       # Ensure valid list format.
            return rows[:MAX_HISTORY_ROWS]  # Keep at most MAX_HISTORY_ROWS entries.
    except (OSError, ValueError):        # Ignore read/JSON errors safely.
        pass                             # Fall through to empty list.
    return []                            # Return empty history if file was invalid.


def persist_history(rows: list[dict[str, object]]) -> None:
    """Write alert history and operator choices cleanly to snapshots/alerts_log.json."""
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)  # Ensure snapshots/ directory exists.
    tmp_path = HISTORY_FILE.with_suffix(".tmp")      # Write to temp file first so crashes never corrupt JSON.
    tmp_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")  # Serialize formatted JSON.
    tmp_path.replace(HISTORY_FILE)                   # Atomically replace alerts_log.json.


def _calc_fps(timestamps: deque[float], stale_after: float = 1.5) -> float:
    """Compute real FPS from recent frame timestamps, returning 0.0 when stalled."""
    if len(timestamps) < 2:                 # Need at least 2 timestamps to compute rate.
        return 0.0                          # Return 0.0 FPS when idle.
    now = time.perf_counter()               # Current monotonic clock.
    if now - timestamps[-1] > stale_after:  # Return 0.0 if stream has paused/stalled.
        return 0.0                          # Stalled FPS.
    span = timestamps[-1] - timestamps[0]   # Elapsed seconds across recent frames.
    if span <= 0:                           # Guard against division by zero.
        return 0.0                          # Return 0.0.
    return (len(timestamps) - 1) / span     # Frames per second.


class VisionEngine:
    """Coordinates separate capture and model threads with newest-frame-only sharing."""

    def __init__(self, detector: CLIPDetector) -> None:
        self.detector = detector            # Shared CLIP detector instance.
        self._frame_lock = threading.Lock() # Protects _latest_frame and _latest_frame_id.
        self._state_lock = threading.Lock() # Protects status, metrics, settings, and alert history.
        self._stop_event = threading.Event()  # Signals worker threads and MJPEG loop to stop.

        # Newest-frame slot (no queue; older unread frames are overwritten).
        self._latest_frame = None           # Holds only the newest BGR camera frame.
        self._latest_frame_id = 0           # Sequence number incremented per captured frame.

        # Runtime state.
        self._running = False               # True when capture and model threads are active.
        self._source = "0"                  # Active camera index or RTSP link (kept in memory only).
        self._threshold = 0.70              # Minimum score required to classify (default 0.70).
        self._camera_status = "Stopped"     # Current camera status text.
        self._camera_error = ""             # Last camera/RTSP error message.
        self._resolution = "-"              # Live camera dimensions (e.g. "1280x720").
        self._status = "STOPPED"            # High-level card status: CHECK OBJECT, CLEAR, NOT SURE, STOPPED.
        self._object_name = ""              # Specific detected object category name.
        self._score = 0.0                   # Latest model score (0.0 to 1.0).
        self._model_ms = 0.0                # Latest CLIP check latency in ms.
        self._streak_count = 0              # Current matching streak progress toward REQUIRED_STREAK (5).
        self._camera_timestamps: deque[float] = deque(maxlen=30)  # Capture timestamps for Camera FPS.
        self._stream_timestamps: deque[float] = deque(maxlen=30)  # MJPEG timestamps for Stream FPS.
        self._history: list[dict[str, object]] = load_saved_history()  # Restore saved alerts and choices.

        self._stabilizer = DetectionStabilizer(required_streak=REQUIRED_STREAK)  # 5-check alert stabilizer.
        self._capture_thread: threading.Thread | None = None  # Background camera reader thread.
        self._model_thread: threading.Thread | None = None    # Background CLIP worker thread.

    def start(self, source: str, threshold: float) -> dict[str, object]:
        """Start camera capture and model worker threads."""
        cleaned = source.strip()            # Trim whitespace from camera input.
        if not cleaned:                     # Require non-empty camera index or URL.
            raise ValueError("Please enter a camera number (like 0) or an RTSP link.")  # HTTP 400 error.

        with self._state_lock:              # Initialize session state atomically.
            if self._running:               # If already live, update threshold and return status.
                self._threshold = threshold # Apply new threshold immediately.
                return self.get_status()    # Return current state.

            self._source = cleaned          # Store camera source in memory.
            self._threshold = threshold     # Store minimum score slider value.
            self._running = True            # Mark live session active.
            self._camera_status = "Starting camera..."  # Update camera status tile.
            self._camera_error = ""         # Clear old error banner.
            self._resolution = "-"          # Reset resolution until first frame arrives.
            self._status = "NOT SURE"       # Start in neutral NOT SURE until 5 checks confirm.
            self._object_name = ""          # Clear previous object name.
            self._score = 0.0               # Reset score display.
            self._model_ms = 0.0            # Reset latency display.
            self._streak_count = 0          # Reset streak display.
            self._camera_timestamps.clear() # Clear old camera FPS samples.
            self._stream_timestamps.clear() # Clear old stream FPS samples.
            self._stabilizer.reset()        # Reset stabilizer state for fresh run.

        with self._frame_lock:              # Clear stale frame buffer.
            self._latest_frame = None       # Drop old frame.
            self._latest_frame_id = 0       # Reset sequence ID.

        self._stop_event.clear()            # Enable loops to run.
        self._capture_thread = threading.Thread(target=self._capture_loop, daemon=True, name="capture-worker")  # Capture thread.
        self._model_thread = threading.Thread(target=self._model_loop, daemon=True, name="model-worker")        # Model thread.
        self._capture_thread.start()        # Start capturing frames.
        self._model_thread.start()          # Start running CLIP checks.
        return self.get_status()            # Return initial live status.

    def stop(self) -> dict[str, object]:
        """Stop worker threads and release the camera cleanly."""
        self._stop_event.set()              # Signal all loops to exit.
        with self._state_lock:              # Update runtime state to STOPPED.
            self._running = False           # Mark stopped.
            if not self._camera_error:      # Keep error text if stopped due to a failure.
                self._camera_status = "Stopped"  # Clean stopped status.
            self._status = "STOPPED"        # Reset status card to STOPPED.
            self._object_name = ""          # Clear object name.
            self._score = 0.0               # Reset score.
            self._streak_count = 0          # Reset streak indicator.
            self._camera_timestamps.clear() # Clear FPS samples.
            self._stream_timestamps.clear() # Clear stream FPS samples.

        if self._capture_thread and self._capture_thread.is_alive():  # Wait briefly for cap.release().
            self._capture_thread.join(timeout=3.0)  # Join capture thread.
        if self._model_thread and self._model_thread.is_alive():      # Wait briefly for inference thread.
            self._model_thread.join(timeout=3.0)    # Join model thread.

        with self._frame_lock:              # Free latest frame memory.
            self._latest_frame = None       # Drop frame reference.
        return self.get_status()            # Return stopped state.

    def update_settings(self, threshold: float | None = None, source: str | None = None) -> dict[str, object]:
        """Update threshold anytime, and camera source when stopped."""
        with self._state_lock:              # Lock settings safely.
            if threshold is not None:       # Update threshold if provided.
                self._threshold = max(0.50, min(0.95, float(threshold)))  # Clamp slider range.
            if source is not None and not self._running and source.strip():  # Allow source edit only when stopped.
                self._source = source.strip()  # Store new source.
        return self.get_status()            # Return updated status.

    def record_operator_decision(self, alert_id: str, choice: str) -> dict[str, object]:
        """Save operator's Confirm or Dismiss decision for an alert and persist to disk."""
        decision_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")  # Record exact decision timestamp.
        with self._state_lock:              # Lock history list while updating.
            target_row = None               # Will hold matching alert record.
            for row in self._history:       # Search saved alerts by ID.
                if row.get("id") == alert_id:  # Found matching alert.
                    row["operator_choice"] = choice        # Save "Confirmed" or "Dismissed".
                    row["decision_time"] = decision_time   # Save decision timestamp.
                    target_row = row        # Mark found.
                    break                   # Stop searching.
            if target_row is None:          # Alert ID does not exist.
                raise KeyError(f"Alert '{alert_id}' not found.")  # Caller returns HTTP 404.
            persist_history(self._history)  # Save updated operator choice to alerts_log.json.
        return self.get_status()            # Return refreshed status including updated history.

    def get_status(self) -> dict[str, object]:
        """Return current status, metrics, streak progress, and alert history."""
        with self._state_lock:              # Read all fields atomically.
            display_label = (               # Build concise combined label for status card/API consumers.
                f"{self._status}: {self._object_name}"
                if self._object_name and self._status in {"CHECK OBJECT", "CLEAR"}
                else self._status
            )
            return {                        # JSON response dictionary.
                "running": self._running,   # True while camera is active.
                "model_ready": self.detector.ready_event.is_set() and not self.detector.error,  # True when CLIP loaded.
                "model_status": self.detector.status,  # Loading/ready status text.
                "model_error": self.detector.error,    # Model load error text if any.
                "device": self.detector.device_label,  # "NVIDIA GPU (...)" or "CPU".
                "camera_source_masked": mask_rtsp_password(self._source),  # Masked source without secrets.
                "camera_status": self._camera_status,  # Live/reconnecting/error text.
                "camera_error": self._camera_error,    # Fatal camera error text.
                "resolution": self._resolution,        # Frame resolution string.
                "camera_fps": round(_calc_fps(self._camera_timestamps), 1),  # Measured capture FPS.
                "stream_fps": round(_calc_fps(self._stream_timestamps), 1),  # Measured MJPEG stream FPS.
                "model_ms": round(self._model_ms, 1),  # Latest CLIP check latency in ms.
                "status": self._status,                # "CHECK OBJECT", "CLEAR", "NOT SURE", or "STOPPED".
                "object_name": self._object_name,      # Detected category name.
                "label": display_label,                # Combined label text.
                "score": round(self._score, 4),        # Model score (0.0 to 1.0).
                "threshold": round(self._threshold, 2),  # Current minimum score threshold.
                "required_streak": REQUIRED_STREAK,    # Number of matching checks required (5).
                "streak_count": self._streak_count,    # Current pending match count toward 5.
                "history": list(self._history),        # Shallow copy of saved alert rows.
            }                               # End status dictionary.

    def get_history_csv(self) -> str:
        """Build CSV content containing alerts, scores, snapshots, and operator choices."""
        buf = io.StringIO()                 # In-memory CSV buffer.
        writer = csv.writer(buf)            # CSV writer with automatic escaping.
        writer.writerow([                   # Write CSV header row.
            "Alert ID",                     # Unique alert ID.
            "Time",                         # Alert timestamp.
            "Status",                       # CHECK OBJECT.
            "Object Label",                 # GAS CYLINDER, TYRE, or SEALED CONTAINER.
            "Model Score",                  # Percentage score.
            "Operator Choice",              # Pending, Confirmed, or Dismissed.
            "Decision Time",                # Timestamp of Confirm/Dismiss.
            "Camera Source",                # Masked source (no password).
            "Snapshot",                     # Saved JPEG filename.
        ])                                  # End header row.
        with self._state_lock:              # Lock history while writing rows.
            for row in self._history:       # Iterate over all saved alerts.
                writer.writerow([           # Write one CSV line per alert.
                    row.get("id", ""),              # Alert ID.
                    row.get("time", ""),            # Alert timestamp.
                    row.get("status", "CHECK OBJECT"),  # Alert status.
                    row.get("label", ""),           # Object category.
                    row.get("score_pct", ""),       # Model score %.
                    row.get("operator_choice", "Pending"),  # Saved operator decision.
                    row.get("decision_time", ""),   # Operator decision timestamp.
                    row.get("source", ""),          # Masked camera source.
                    row.get("filename", ""),        # Snapshot filename.
                ])                          # End row fields.
        return buf.getvalue()               # Return full CSV string.

    def iter_mjpeg_frames(self):
        """Yield multipart JPEG frames from the newest frame slot without queueing."""
        last_sent_id = -1                   # Avoid re-encoding the same frame twice.
        while not self._stop_event.is_set():  # Stream until Stop or shutdown.
            with self._state_lock:          # Read running state and current alert status.
                running = self._running     # Active flag.
                active_status = self._status  # Used to color the box red on CHECK OBJECT alerts.
            if not running:                 # Exit stream cleanly when stopped.
                break                       # Stop yielding.

            with self._frame_lock:          # Read newest frame slot.
                frame_id = self._latest_frame_id  # Frame counter.
                frame = self._latest_frame  # Newest BGR frame.

            if frame is None or frame_id == last_sent_id:  # Wait briefly if no fresh frame yet.
                time.sleep(0.005)           # 5 ms yield.
                continue                    # Retry.

            last_sent_id = frame_id         # Mark frame ID as handled.
            display = frame.copy()          # Copy so box lines never enter model crop.
            h, w = display.shape[:2]        # Read frame dimensions.
            x1, y1, x2, y2 = get_centre_box(w, h)  # Compute centre detection box.
            box_color = (68, 68, 239) if active_status == "CHECK OBJECT" else (34, 197, 94)  # Red on alert, green otherwise.
            cv2.rectangle(display, (x1, y1), (x2, y2), box_color, 3)  # Draw inspection box.

            ok, encoded = cv2.imencode(".jpg", display, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])  # Encode JPEG.
            if not ok:                      # Skip on unexpected encode failure.
                continue                    # Next frame.

            with self._state_lock:          # Record streamed frame timestamp.
                self._stream_timestamps.append(time.perf_counter())  # Updates Stream FPS.

            jpg_bytes = encoded.tobytes()   # Convert encoded array to bytes.
            yield (                         # Yield multipart MJPEG chunk to browser.
                b"--frame\r\n"              # Boundary marker.
                b"Content-Type: image/jpeg\r\n\r\n" + jpg_bytes + b"\r\n"  # JPEG payload.
            )                               # End chunk.

    def _set_error(self, message: str) -> None:
        self._stop_event.set()              # Stop capture, model, and stream loops.
        with self._state_lock:              # Publish camera error safely.
            self._camera_error = message    # Store message for red alert banner.
            self._camera_status = "Error"   # Update tile status.
            self._running = False           # Mark stopped.
            self._status = "STOPPED"        # Reset status card.
            self._object_name = ""          # Clear object label.
            self._streak_count = 0          # Reset streak counter.
            self._camera_timestamps.clear() # Clear FPS.
            self._stream_timestamps.clear() # Clear stream FPS.

    def _capture_loop(self) -> None:
        with self._state_lock:              # Read camera source once at start.
            source = self._source           # Local source copy.
        rtsp_mode = is_rtsp_source(source)  # True for rtsp:// links.
        safe_source = mask_rtsp_password(source)  # Masked label safe for logs/UI.
        cap = open_camera(source)           # Open webcam or RTSP stream.

        # Retry initial RTSP connection if unreachable.
        if not cap.isOpened() and rtsp_mode:  # Initial RTSP open failed.
            for attempt in range(1, MAX_RTSP_RETRIES + 1):  # Retry up to 5 times.
                cap.release()               # Release failed handle.
                if self._stop_event.is_set():  # Exit if user clicked Stop.
                    return                  # Stop thread.
                with self._state_lock:      # Update reconnect warning.
                    self._camera_status = (
                        f"Cannot reach {safe_source}. Reconnecting ({attempt}/{MAX_RTSP_RETRIES})..."
                    )
                if self._stop_event.wait(RTSP_RETRY_WAIT_SECONDS):  # Sleep 2s (interruptible).
                    return                  # Stop if requested.
                cap = open_camera(source)   # Retry opening RTSP stream.
                if cap.isOpened():          # Connection succeeded.
                    break                   # Exit retry loop.

        if not cap.isOpened():              # Failed to open after retries.
            cap.release()                   # Clean up capture handle.
            if rtsp_mode:                   # Show RTSP error message.
                self._set_error(
                    f"Failed to open RTSP stream ({safe_source}) after {MAX_RTSP_RETRIES} tries. "
                    "Check the link, camera power, network connection, and credentials."
                )
            else:                           # Show local webcam error message.
                self._set_error(
                    f"Cannot open {safe_source}. Close other apps using the camera, "
                    "check Windows camera permissions, or try another index like 1."
                )
            return                          # Exit capture thread.

        read_failures = 0                   # Track consecutive read errors.
        try:                                # Guarantee cap.release() runs on exit.
            while not self._stop_event.is_set():  # Continuously grab newest frames.
                ok, frame = cap.read()      # Read next frame from camera.
                if not ok or frame is None: # Read failed or empty frame.
                    read_failures += 1      # Count consecutive failures.
                    if rtsp_mode:           # Reconnect on RTSP stream drop.
                        reconnected = False # Tracks reconnect success.
                        for attempt in range(1, MAX_RTSP_RETRIES + 1):  # Up to 5 attempts.
                            cap.release()   # Close dropped stream.
                            if self._stop_event.is_set():  # Stop requested.
                                return      # Exit loop.
                            with self._state_lock:  # Update reconnect status.
                                self._camera_status = (
                                    f"RTSP lost ({safe_source}). "
                                    f"Reconnecting ({attempt}/{MAX_RTSP_RETRIES})..."
                                )
                            if self._stop_event.wait(RTSP_RETRY_WAIT_SECONDS):  # Wait 2s.
                                return      # Exit if stopped.
                            cap = open_camera(source)  # Reopen RTSP stream.
                            if cap.isOpened():  # Check stream reads cleanly.
                                ok, frame = cap.read()  # Test first frame.
                                if ok and frame is not None:  # Recovered.
                                    read_failures = 0   # Reset error count.
                                    reconnected = True  # Flag recovery.
                                    break               # Resume capture loop.
                        if not reconnected: # All reconnect retries exhausted.
                            self._set_error(
                                f"Lost RTSP stream ({safe_source}) and could not reconnect "
                                f"after {MAX_RTSP_RETRIES} tries."
                            )
                            return          # Exit capture thread.
                    else:                   # Local camera transient failure handling.
                        if read_failures < MAX_LOCAL_READ_FAILURES:  # Allow a few dropped frames.
                            time.sleep(0.05)  # Brief 50 ms pause.
                            continue        # Retry read.
                        self._set_error(    # Report local camera disconnect/shutter.
                            f"No picture from {safe_source}. Check the camera connection "
                            "or privacy shutter."
                        )
                        return              # Exit capture thread.
                else:                       # Valid frame received.
                    read_failures = 0       # Reset failure counter.

                h, w = frame.shape[:2]      # Read frame height and width.
                with self._frame_lock:      # Overwrite single newest-frame slot (drop old frames).
                    self._latest_frame = frame  # Store newest frame.
                    self._latest_frame_id += 1  # Increment sequence ID.

                with self._state_lock:      # Update live resolution and Camera FPS.
                    self._resolution = f"{w}x{h}"         # Save resolution string.
                    self._camera_status = f"Live ({w}x{h})"  # Update status tile.
                    self._camera_timestamps.append(time.perf_counter())  # Record capture time.
        finally:                            # Always release camera resource.
            cap.release()                   # Release OpenCV VideoCapture handle.

    def _model_loop(self) -> None:
        self.detector.ready_event.wait()    # Wait for background CLIP loader to finish.
        if self.detector.error:             # Exit if model failed to load.
            return                          # Stop model thread.

        last_checked_id = -1                # Last frame ID sent to CLIP.
        while not self._stop_event.is_set():  # Check newest frames until stopped.
            cycle_start = time.perf_counter()  # Start timer for check pacing.

            with self._frame_lock:          # Grab newest frame without blocking capture.
                frame_id = self._latest_frame_id  # Current frame ID.
                frame = self._latest_frame  # Current BGR image.

            if frame is None or frame_id == last_checked_id:  # No new frame available yet.
                if self._stop_event.wait(0.02):  # Wait 20 ms or exit on Stop.
                    break                   # Exit loop.
                continue                    # Check again.

            last_checked_id = frame_id      # Mark frame ID checked.
            h, w = frame.shape[:2]          # Read frame height and width.
            x1, y1, x2, y2 = get_centre_box(w, h)  # Compute centre detection box.

            # Copy and resize only the green-box crop; display frame stays full resolution.
            crop_bgr = frame[y1:y2, x1:x2]  # Crop only inside the inspection box.
            crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB for CLIP.
            crop_resized = cv2.resize(      # Resize only the model copy to 224x224.
                crop_rgb,                   # Source RGB crop.
                (MODEL_INPUT_SIZE, MODEL_INPUT_SIZE),  # Target CLIP dimensions.
                interpolation=cv2.INTER_AREA,          # Clean downsampling filter.
            )                               # End resize.

            scores, elapsed_ms = self.detector.classify_rgb(crop_resized)  # Run CLIP and time it.
            best_group = max(scores, key=scores.get)  # Find highest-scoring category of the 5.
            score = scores[best_group]      # Winning category probability (0.0 to 1.0).

            with self._state_lock:          # Read threshold and camera source safely.
                threshold = self._threshold # Minimum score slider value.
                source = self._source       # Active camera source string.

            raw_status, raw_object = map_group_to_status(best_group, score, threshold)  # Map to CHECK OBJECT / CLEAR / NOT SURE.
            confirmed_status, confirmed_object, should_save = self._stabilizer.update(raw_status, raw_object)  # Enforce 5-in-a-row rule.

            saved_row = None                # Will hold new alert record if saved.
            if should_save:                 # Confirmed new CHECK OBJECT alert.
                annotated = frame.copy()    # Copy frame for snapshot saving.
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (68, 68, 239), 3)  # Draw red alert box on snapshot.
                saved_row = save_alert_snapshot(annotated, confirmed_object, score, source)  # Save JPEG and metadata.

            with self._state_lock:          # Publish updated status and optional saved alert row.
                if self._running:           # Do not overwrite STOPPED if user pressed Stop mid-check.
                    self._status = confirmed_status  # Update status card state.
                    self._object_name = confirmed_object  # Update object name.
                    self._score = score     # Update displayed confidence score.
                    self._model_ms = elapsed_ms  # Update displayed model check ms.
                    self._streak_count = self._stabilizer.pending_count  # Update streak progress.
                if saved_row is not None:   # New alert snapshot was saved.
                    self._history.insert(0, saved_row)  # Prepend newest alert at top.
                    del self._history[MAX_HISTORY_ROWS:]  # Keep list within max cap.
                    persist_history(self._history)        # Save alert row to disk immediately.

            elapsed_cycle = time.perf_counter() - cycle_start  # Time taken for this check.
            remaining = CHECK_INTERVAL_SECONDS - elapsed_cycle  # Pace fast GPU checks to CHECK_INTERVAL_SECONDS.
            if remaining > 0 and self._stop_event.wait(remaining):  # Sleep remaining time or exit on Stop.
                break                       # Exit loop.


class StartRequest(BaseModel):              # JSON body for POST /api/start.
    source: str = "0"                       # Laptop camera index or RTSP link.
    threshold: float = Field(default=0.70, ge=0.50, le=0.95)  # Minimum score slider value.


class SettingsRequest(BaseModel):           # JSON body for POST /api/settings.
    threshold: float | None = Field(default=None, ge=0.50, le=0.95)  # Optional threshold update.
    source: str | None = None               # Optional source update when stopped.


class DecisionRequest(BaseModel):           # JSON body for POST /api/alerts/{alert_id}/decision.
    choice: Literal["Confirmed", "Dismissed"]  # Operator choice restricted to Confirmed or Dismissed.


detector = CLIPDetector()                   # Single CLIP detector instance loaded once.
engine = VisionEngine(detector)             # Single threaded capture/model coordinator.


@asynccontextmanager                        # FastAPI lifespan hook for startup/shutdown.
async def lifespan(_app: FastAPI):          # Runs on server boot and shutdown.
    loader_thread = threading.Thread(target=detector.load_once, daemon=True, name="clip-loader")  # Background model loader.
    loader_thread.start()                   # Start loading CLIP without delaying web server startup.
    try:                                    # Yield control to FastAPI request handling.
        yield                               # Server active.
    finally:                                # Runs when server exits.
        engine.stop()                       # Ensure camera is released cleanly.


app = FastAPI(title="Live Scrap Preparation Demo", lifespan=lifespan)  # FastAPI app instance.
if STATIC_DIR.exists():                     # Mount static/ assets if folder exists.
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")  # Serve CSS and JS files.


@app.get("/", response_class=HTMLResponse)  # Root URL serves the control-room dashboard.
def index():                                # Handler for GET /.
    index_path = STATIC_DIR / "index.html"  # Path to index.html.
    if not index_path.exists():             # Return 404 if missing.
        raise HTTPException(status_code=404, detail="UI files not found.")  # Error response.
    return FileResponse(index_path)         # Serve HTML file.


@app.get("/video_feed")                     # Live MJPEG stream endpoint.
def video_feed():                           # Handler for GET /video_feed.
    return StreamingResponse(               # Stream continuous JPEG frames.
        engine.iter_mjpeg_frames(),         # Generator yielding newest frames.
        media_type="multipart/x-mixed-replace; boundary=frame",  # Browser MJPEG MIME type.
    )                                       # End StreamingResponse.


@app.get("/api/status")                     # Live polling endpoint returning status, metrics, and alert history.
def api_status():                           # Handler for GET /api/status.
    return engine.get_status()              # Serialize status dictionary as JSON.


@app.post("/api/start")                     # Starts camera capture and detection worker threads.
def api_start(req: StartRequest):           # Validates StartRequest JSON.
    try:                                    # Catch empty camera source validation error.
        return engine.start(req.source, req.threshold)  # Start engine and return status.
    except ValueError as exc:               # Blank camera source.
        raise HTTPException(status_code=400, detail=str(exc)) from exc  # Return HTTP 400.


@app.post("/api/stop")                      # Stops threads and releases camera.
def api_stop():                             # Handler for POST /api/stop.
    return engine.stop()                    # Stop engine and return stopped status.


@app.post("/api/settings")                  # Updates minimum score threshold or stopped source.
def api_settings(req: SettingsRequest):     # Validates SettingsRequest JSON.
    return engine.update_settings(threshold=req.threshold, source=req.source)  # Update settings and return status.


@app.post("/api/alerts/{alert_id}/decision")  # Saves operator Confirm or Dismiss decision for an alert.
def api_alert_decision(alert_id: str, req: DecisionRequest):  # Validates alert_id and DecisionRequest JSON.
    try:                                    # Update history row and persist to alerts_log.json.
        return engine.record_operator_decision(alert_id, req.choice)  # Return updated state.
    except KeyError as exc:                 # Alert ID not found.
        raise HTTPException(status_code=404, detail=str(exc)) from exc  # Return HTTP 404.


@app.get("/api/history.csv")                # Downloads saved alerts and operator choices as CSV.
def api_history_csv():                      # Handler for GET /api/history.csv.
    csv_text = engine.get_history_csv()     # Build CSV text.
    return Response(                        # Return downloadable CSV file.
        content=csv_text,                   # CSV string content.
        media_type="text/csv; charset=utf-8",  # CSV MIME type.
        headers={"Content-Disposition": 'attachment; filename="scrap_prep_alerts.csv"'},  # Download filename.
    )                                       # End Response.


@app.get("/snapshots/{filename}")           # Serves saved alert snapshot JPEGs safely.
def get_snapshot(filename: str):            # Captures filename parameter.
    if Path(filename).name != filename or not filename.lower().endswith(".jpg"):  # Block path traversal and non-JPGs.
        raise HTTPException(status_code=400, detail="Invalid snapshot filename.")  # HTTP 400.
    file_path = SNAPSHOT_DIR / filename     # Resolve path under snapshots/.
    if not file_path.is_file():             # Check file exists on disk.
        raise HTTPException(status_code=404, detail="Snapshot not found.")  # HTTP 404.
    return FileResponse(file_path, media_type="image/jpeg")  # Return JPEG bytes.


def find_free_port(host: str, preferred_port: int = 8000) -> int:
    """Return preferred_port if available, otherwise pick the next free local port."""
    for candidate in range(preferred_port, preferred_port + 21):  # Try ports 8000..8020.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:  # Create TCP socket probe.
            try:                            # Attempt bind.
                sock.bind((host, candidate))  # Succeeds if port is free.
                return candidate            # Return available port.
            except OSError:                 # Port busy or blocked.
                continue                    # Try next port.

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:  # Fallback to OS-assigned port.
        sock.bind((host, 0))                # Bind ephemeral port.
        return int(sock.getsockname()[1])   # Return assigned port.


if __name__ == "__main__":                  # Entry point for "python iron_live_demo.py".
    import uvicorn                          # ASGI web server.

    host = "127.0.0.1"                      # Bind strictly to localhost.
    env_port = os.environ.get("PORT")       # Respect explicit PORT env var if set.
    if env_port:                            # PORT provided by user.
        port = int(env_port)                # Parse port integer.
    else:                                   # Auto-pick 8000 or next free port.
        port = find_free_port(host, 8000)   # Find open port.
        if port != 8000:                    # Notify user if 8000 was occupied.
            print(f"Port 8000 is already in use. Starting on port {port} instead.", flush=True)  # Immediate print.

    print(f"Open in browser: http://{host}:{port}", flush=True)  # Print browser URL immediately.
    uvicorn.run(app, host=host, port=port)  # Run server until Ctrl+C.
