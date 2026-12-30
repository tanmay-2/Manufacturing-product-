"""Live Iron / Steel Detection Demo (FastAPI + Threaded Capture + CLIP).  # Module summary docstring.

Run:                                                                      # How to launch from terminal.
    python iron_live_demo.py                                              # Starts the local FastAPI web server.
    (or: uvicorn iron_live_demo:app --host 127.0.0.1 --port 8000)         # Alternative Uvicorn launch command.

Note: This is a guess from appearance only. It does not test the material  # Important limitation reminder.
and cannot tell iron apart from steel.                                    # Cannot separate iron vs steel alloys.
"""                                                                       # End of module docstring.
from collections import deque            # Fixed-length double-ended queue to track recent frame timestamps for FPS.
from contextlib import asynccontextmanager  # Helper to define FastAPI startup and shutdown lifecycle code.
import csv                               # Standard library module to build downloadable CSV history files.
from datetime import datetime              # Used to timestamp saved snapshots and history rows.
import io                                # In-memory text buffer used to write CSV text without creating a temp file.
import os                                # Operating system helpers (env vars, OS detection).
from pathlib import Path                 # Cross-platform object-oriented file and folder paths.
import socket                            # Used to probe whether a local TCP port (e.g. 8000) is free.
import threading                         # Runs camera capture, model checks, and model loading in parallel threads.
import time                              # Provides high-resolution timers and sleep pauses.
from urllib.parse import urlsplit, urlunsplit  # Safely parses RTSP URLs so passwords can be hidden.

# Use standard HTTPS downloads instead of XET to avoid intermittent Hugging Face CDN errors.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # Disables Hugging Face XET CDN transport before loading transformers.

import cv2                               # OpenCV library for camera capture, resizing, drawing boxes, and JPEG encoding.
from fastapi import FastAPI, HTTPException  # FastAPI web framework and HTTP error response class.
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse  # Response types for files, HTML, CSV, and MJPEG stream.
from fastapi.staticfiles import StaticFiles  # Serves CSS and JS files from the static/ folder.
from PIL import Image                    # Pillow image wrapper expected by CLIPProcessor.
from pydantic import BaseModel, Field    # Request body validation for /api/start and /api/settings.

# Text descriptions that CLIP compares against the picture inside the green box.
GROUPS = {                               # Maps each output label to a list of visual text prompts.
    "IRON / STEEL": [                    # Group 1: prompts representing iron or steel objects.
        "a rusty iron object",           # Catches oxidized/rusty iron or steel surfaces.
        "a piece of iron or steel metal",  # Catches general iron/steel metal pieces.
        "iron or steel scrap",           # Catches scrap metal piles or cut pieces.
        "a shiny stainless steel bar, pipe or sheet",  # Catches bright/polished steel products.
        "a dark carbon steel plate, beam or rod",      # Catches dark/mill-scale industrial steel.
        "a machined steel part or tool", # Catches smooth machined steel components.
    ],                                   # End of IRON / STEEL prompts.
    "NOT IRON": [                        # Group 2: prompts representing non-iron objects or empty scenes.
        "a plastic object",              # Catches plastic items.
        "a wooden object",               # Catches wood/cardboard-like brown textures.
        "a paper or cardboard object",   # Catches paper, boxes, and sheets.
        "a glass object",                # Catches transparent or reflective glass.
        "a copper or aluminium object",  # Catches non-ferrous metals like copper and aluminium.
        "a person, face or hand",        # Prevents human hands/faces in front of camera triggering iron.
        "an empty room or plain background",  # Catches empty floor, wall, or table when nothing is placed.
    ],                                   # End of NOT IRON prompts.
}                                        # End of prompt groups dictionary.
PROMPTS = [p for items in GROUPS.values() for p in items]  # Flattens all group prompts into one ordered list for CLIP.

MODEL_NAME = "openai/clip-vit-base-patch32"  # Hugging Face model ID for the local CLIP vision-language model.
MODEL_INPUT_SIZE = 224         # CLIP ViT-B/32 input size; resize only the model crop copy.
TARGET_WIDTH = 1280            # Desired display width (720p HD) requested from the camera.
TARGET_HEIGHT = 720            # Desired display height (720p HD) requested from the camera.
CHECK_INTERVAL_SECONDS = 0.25  # Minimum pause between model check starts.
REQUIRED_STREAK = 3            # Matching checks in a row needed before changing result.
MAX_RTSP_RETRIES = 5           # Maximum number of reconnect attempts if an RTSP link drops.
RTSP_RETRY_WAIT_SECONDS = 2.0  # Seconds to wait between RTSP reconnect attempts.
MAX_LOCAL_READ_FAILURES = 5    # Number of consecutive failed reads allowed before reporting a local camera error.
JPEG_QUALITY = 80              # JPEG compression quality (0-100) for fast MJPEG video streaming.
MAX_HISTORY_ROWS = 200         # Maximum number of detection rows kept in memory per session.

BASE_DIR = Path(__file__).resolve().parent  # Absolute path to the folder containing this script.
STATIC_DIR = BASE_DIR / "static"            # Folder containing index.html, style.css, and app.js.
SNAPSHOT_DIR = BASE_DIR / "snapshots"       # Folder where confirmed IRON / STEEL snapshot JPEGs are saved.


def is_rtsp_source(source: str) -> bool:
    """Return True if the camera source looks like an RTSP link."""
    return source.strip().lower().startswith("rtsp://")  # Checks for rtsp:// prefix ignoring spaces and case.


def mask_rtsp_password(source: str) -> str:
    """Hide username and password in an RTSP link so secrets are never shown or logged."""
    cleaned = source.strip()             # Removes leading and trailing whitespace from source string.
    if not cleaned:                      # If source is empty,
        return "-"                       # Return a dash placeholder.
    if not is_rtsp_source(cleaned):      # If it is a local camera index or file path (not RTSP),
        return f"Laptop camera ({cleaned})" if cleaned.isdigit() else cleaned  # Format digit index nicely, else return as-is.

    rest = cleaned[len("rtsp://") :]     # Strips the "rtsp://" scheme prefix to inspect authority and path.
    authority, sep, path_part = rest.partition("/")  # Splits host/credentials from the stream path.
    if "@" in authority:                 # Checks whether credentials ("user:pass@") are present before host.
        host_port = authority.rsplit("@", 1)[1]  # Splits on the last '@' so '@' inside passwords is still masked.
        return f"rtsp://***@{host_port}{sep}{path_part}"  # Replaces username and password with '***'.

    try:                                 # Falls back to standard URL parsing when no '@' is present.
        parts = urlsplit(cleaned)        # Breaks the URL into scheme, host, port, path, query, and fragment.
        host = parts.hostname or ""      # Extracts hostname safely (empty string if missing).
        port = f":{parts.port}" if parts.port else ""  # Formats ":port" only if a port number exists.
        return urlunsplit((parts.scheme, f"{host}{port}", parts.path, parts.query, parts.fragment))  # Rebuilds sanitized URL.
    except ValueError:                   # Handles malformed URLs (e.g. invalid port characters) without crashing.
        return "rtsp://***"              # Returns fully redacted RTSP placeholder on parse error.


def get_centre_box(width: int, height: int) -> tuple[int, int, int, int]:
    """Return (x1, y1, x2, y2) for the centre green detection box."""
    return width // 4, height // 6, (3 * width) // 4, (5 * height) // 6  # Covers central 50% width and 66% height.


def open_camera(source: str) -> cv2.VideoCapture:
    """Open a local camera (requesting 1280x720) or an RTSP/video link."""
    cleaned = source.strip()             # Trims accidental spaces around camera index or URL.
    if cleaned.isdigit():                # True for local camera numbers like "0" or "1".
        idx = int(cleaned)               # Converts string index to integer for OpenCV.
        # DirectShow avoids slow MSMF/Obsensor probing delays on Windows.
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(idx)  # Opens webcam using DSHOW on Windows.
        if not cap.isOpened() and os.name == "nt":  # If DirectShow fails on Windows,
            cap.release()                # Releases the failed capture handle.
            cap = cv2.VideoCapture(idx)  # Falls back to OpenCV's default camera backend.
    else:                                # Runs for RTSP links or video file paths.
        cap = cv2.VideoCapture(cleaned)  # Opens network stream or video file.
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Asks OpenCV to keep only 1 buffered frame to lower RTSP latency.

    if cap.isOpened():                   # Only configure resolution if the camera opened successfully.
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, TARGET_WIDTH)   # Requests 1280px frame width if camera supports it.
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, TARGET_HEIGHT) # Requests 720px frame height if camera supports it.
    return cap                           # Returns the OpenCV VideoCapture object to the caller.


class DetectionStabilizer:
    """Wait for several matching checks in a row before changing the shown result."""

    def __init__(self, required_streak: int = REQUIRED_STREAK):
        self.required_streak = required_streak  # Number of consecutive identical checks needed to confirm a change.
        self.confirmed_label = "NOT SURE"       # Currently displayed/confirmed result label.
        self.pending_label = None               # Candidate new label currently building a streak.
        self.pending_count = 0                  # How many times in a row pending_label has been seen.
        self.snapshot_saved_for_iron = False    # Prevents saving duplicate snapshots for the same iron/steel object.

    def reset(self) -> None:
        self.confirmed_label = "NOT SURE"       # Resets confirmed label to neutral when restarting camera.
        self.pending_label = None               # Clears any in-progress streak candidate.
        self.pending_count = 0                  # Resets streak counter to zero.
        self.snapshot_saved_for_iron = False    # Allows the next confirmed IRON / STEEL object to save a snapshot.

    def update(self, raw_label: str) -> tuple[str, bool]:
        """Update with the latest check and return (confirmed_label, should_save_snapshot)."""
        if raw_label == self.confirmed_label:   # If latest check already matches current confirmed label,
            self.pending_label = None           # Clear any partial streak toward another label.
            self.pending_count = 0              # Reset streak count.
            return self.confirmed_label, False  # Keep current label and do not save a new snapshot.

        if raw_label == self.pending_label:     # If latest check matches the candidate we were already tracking,
            self.pending_count += 1             # Increment the consecutive match counter.
        else:                                   # Otherwise a different candidate appeared,
            self.pending_label = raw_label      # Start tracking this new candidate label.
            self.pending_count = 1              # Set its streak count to 1.

        if self.pending_count < self.required_streak:  # If not enough matching checks in a row yet,
            return self.confirmed_label, False  # Keep showing the previous confirmed label (stops flicker).

        # Enough matching checks in a row: switch the confirmed result.
        self.confirmed_label = raw_label        # Promote the candidate to the new confirmed label.
        self.pending_label = None               # Clear pending candidate.
        self.pending_count = 0                  # Reset streak counter.

        if self.confirmed_label == "IRON / STEEL":      # If the newly confirmed object is IRON / STEEL,
            if not self.snapshot_saved_for_iron:        # Check whether we already saved a photo for this detection.
                self.snapshot_saved_for_iron = True     # Latch so remaining frames of the same object do not re-save.
                return self.confirmed_label, True       # Tell caller to save one snapshot now.
            return self.confirmed_label, False          # Already saved; do not save again.

        # Reset only after leaving IRON / STEEL, so one object is saved once.
        self.snapshot_saved_for_iron = False    # Ready to save again next time an IRON / STEEL object appears.
        return self.confirmed_label, False      # Return new non-iron/not-sure label without saving a snapshot.


class CLIPDetector:
    """Loads CLIP once, uses NVIDIA GPU if available, and caches text embeddings."""

    def __init__(self) -> None:
        self.device = "cpu"                     # Default compute device until PyTorch checks CUDA availability.
        self.device_label = "Detecting..."      # Human-readable device label shown in the UI.
        self._torch = None                      # Holds imported torch module so web server boots in ~1s.
        self.model = None                       # Holds the loaded CLIPModel instance.
        self.processor = None                   # Holds the loaded CLIPProcessor instance.
        self.text_features = None               # Precomputed normalized text prompt embeddings tensor.
        self.logit_scale = None                 # CLIP learned temperature multiplier for image-text similarity.
        self.status = "Loading model..."        # Status text displayed in the top bar pill.
        self.error = ""                         # Holds model load error message if loading fails.
        self.ready_event = threading.Event()    # Threading event signaled once loading finishes (or fails).

    def load_once(self) -> None:
        """Load CLIP from local cache first, or download once if missing."""
        if self.ready_event.is_set() and self.model is not None:  # Skip if model is already loaded.
            return                              # Exit early.

        try:                                    # Catch missing network/cache errors so UI shows a clean message.
            self.status = "Loading AI libraries..."  # Update status while importing heavy ML libraries.
            self.error = ""                     # Clear any previous error string.
            import torch                        # Lazy-import PyTorch so FastAPI binds its port immediately.
            from transformers import CLIPModel, CLIPProcessor  # Lazy-import Hugging Face CLIP classes.

            self._torch = torch                 # Store torch reference for classify_rgb().
            self.device = "cuda" if torch.cuda.is_available() else "cpu"  # Use NVIDIA GPU when CUDA is available.
            if self.device == "cuda":           # If running on an NVIDIA GPU,
                self.device_label = f"NVIDIA GPU ({torch.cuda.get_device_name(0)})"  # Show exact GPU model name.
            else:                               # Otherwise,
                self.device_label = "CPU"       # Show CPU mode.

            self.status = "Loading model..."    # Update UI status before reading weights.
            try:                                # Try local cache first to avoid slow offline Hub checks.
                model = CLIPModel.from_pretrained(MODEL_NAME, local_files_only=True)          # Load cached model weights.
                processor = CLIPProcessor.from_pretrained(MODEL_NAME, local_files_only=True)  # Load cached image/text processor.
            except OSError:                     # If not cached locally yet (first run on a machine),
                self.status = "Downloading model (~600 MB first run)..."  # Inform user in the UI badge.
                model = CLIPModel.from_pretrained(MODEL_NAME)             # Download model weights from Hugging Face.
                processor = CLIPProcessor.from_pretrained(MODEL_NAME)     # Download processor files from Hugging Face.

            model = model.to(self.device).eval()  # Move model to GPU/CPU and switch to inference (eval) mode.

            # Precompute text embeddings once so per-check inference only encodes the image.
            text_inputs = processor(text=PROMPTS, return_tensors="pt", padding=True).to(self.device)  # Tokenize prompts once.
            with torch.no_grad():               # Disable gradient tracking to save memory and time.
                text_out = model.get_text_features(**text_inputs)  # Encode all prompt strings into vectors.
                text_feat = text_out.pooler_output if hasattr(text_out, "pooler_output") else text_out  # Handle tensor or model output object.
                text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)  # L2-normalize each prompt embedding.
                logit_scale = model.logit_scale.exp()  # Precompute CLIP's exponential logit scale factor.

            self.model = model                  # Save model reference on instance.
            self.processor = processor          # Save processor reference on instance.
            self.text_features = text_feat      # Save cached text embeddings on GPU/CPU.
            self.logit_scale = logit_scale      # Save logit scale factor.
            self.status = f"Ready ({self.device_label})"  # Mark model ready in the UI.
            self.ready_event.set()              # Wake up model worker thread if waiting.
        except Exception as exc:                # Catch any download, disk, or CUDA error.
            self.error = f"Could not load CLIP model ({MODEL_NAME}): {exc}"  # Save readable error message.
            self.status = "Model error"         # Update status badge to error state.
            self.ready_event.set()              # Unblock any waiter so it can inspect self.error.

    def classify_rgb(self, rgb_image) -> tuple[dict[str, float], float]:
        """Run CLIP image encoding on an RGB crop and return (group_scores, elapsed_ms)."""
        if self.model is None or self.processor is None or self._torch is None:  # Guard against calling before load completes.
            raise RuntimeError(self.error or "Model is not loaded.")  # Raise clear error if unready.

        t0 = time.perf_counter()                # Start high-precision timer to measure real model latency.
        inputs = self.processor(images=Image.fromarray(rgb_image), return_tensors="pt")  # Preprocess 224x224 RGB image into tensor.
        pixel_values = inputs["pixel_values"].to(self.device)  # Move image tensor onto GPU or CPU.
        with self._torch.no_grad():             # Run forward pass without gradient calculation.
            img_out = self.model.get_image_features(pixel_values=pixel_values)  # Compute image embedding only.
            img_feat = img_out.pooler_output if hasattr(img_out, "pooler_output") else img_out  # Extract tensor across transformers versions.
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)  # L2-normalize image embedding.
            logits = self.logit_scale * (img_feat @ self.text_features.T)  # Cosine similarity scaled against cached text features.
            probs = logits.softmax(dim=1)[0].detach().cpu().tolist()  # Convert logits to probabilities summing to 1.0.

        elapsed_ms = (time.perf_counter() - t0) * 1000.0  # Compute elapsed check time in milliseconds.
        scores, start = {}, 0                   # Initialize group probability totals and slice offset.
        for group, items in GROUPS.items():     # Loop through "IRON / STEEL" and "NOT IRON".
            scores[group] = sum(probs[start : start + len(items)])  # Sum probabilities of all prompts in that group.
            start += len(items)                 # Advance slice offset to next group.
        return scores, elapsed_ms               # Return group probabilities and check duration in ms.


def save_snapshot(frame, label: str, score: float, source: str) -> dict[str, object]:
    """Save one JPEG snapshot with date/time and return a history row."""
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)  # Create snapshots/ folder if it does not exist yet.
    now = datetime.now()                             # Capture current local date and time.
    filename = f"iron_{now.strftime('%Y%m%d_%H%M%S_%f')[:-3]}.jpg"  # Unique timestamped filename down to milliseconds.
    file_path = SNAPSHOT_DIR / filename              # Full path to the output JPEG file.
    cv2.imwrite(str(file_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])  # Write annotated snapshot to disk at quality 90.

    return {                                         # Return structured metadata row for history table and CSV.
        "time": now.strftime("%Y-%m-%d %H:%M:%S"),   # Human-readable timestamp.
        "result": label,                             # Confirmed label ("IRON / STEEL").
        "score": round(float(score), 4),             # Numeric score rounded to 4 decimal places.
        "score_pct": f"{score:.0%}",                 # Formatted percentage string (e.g. "84%").
        "source": mask_rtsp_password(source),        # Masked camera source (never exposes RTSP password).
        "filename": filename,                        # Snapshot filename inside snapshots/.
        "snapshot_url": f"/snapshots/{filename}",    # Local HTTP route to display the thumbnail and modal preview.
    }                                                # End of history row dictionary.


def _calc_fps(timestamps: deque[float], stale_after: float = 1.5) -> float:
    """Compute real FPS from recent frame timestamps, returning 0.0 when stalled."""
    if len(timestamps) < 2:                 # Need at least 2 frames to measure an interval.
        return 0.0                          # Return 0.0 FPS when idle or starting up.
    now = time.perf_counter()               # Current monotonic clock time.
    if now - timestamps[-1] > stale_after:  # If no new frame arrived recently, stream has stalled.
        return 0.0                          # Report 0.0 FPS instead of a stale cached rate.
    span = timestamps[-1] - timestamps[0]   # Total elapsed seconds across the buffered frames.
    if span <= 0:                           # Guard against zero division.
        return 0.0                          # Return 0.0 if timestamps are identical.
    return (len(timestamps) - 1) / span     # Intervals divided by elapsed seconds equals real FPS.


class VisionEngine:
    """Coordinates separate capture and model threads with newest-frame-only sharing."""

    def __init__(self, detector: CLIPDetector) -> None:
        self.detector = detector            # Shared CLIPDetector instance loaded once at startup.
        self._frame_lock = threading.Lock() # Protects _latest_frame and _latest_frame_id across threads.
        self._state_lock = threading.Lock() # Protects status, FPS deques, settings, and history across threads.
        self._stop_event = threading.Event()  # Signals capture, model, and stream loops to exit cleanly.

        # Newest-frame slot (no queue; old frames are overwritten).
        self._latest_frame = None           # Holds only the single newest BGR frame from the camera.
        self._latest_frame_id = 0           # Increments on every new frame so consumers skip duplicates.

        # Live runtime state.
        self._running = False               # True while camera capture and model worker are active.
        self._source = "0"                  # Active camera index or RTSP URL (kept in memory only).
        self._threshold = 0.70              # Minimum score required before giving IRON / STEEL or NOT IRON.
        self._camera_status = "Stopped"     # Human-readable camera connection status.
        self._camera_error = ""             # Last camera/RTSP error message (empty when healthy).
        self._resolution = "-"              # Actual frame dimensions reported by OpenCV (e.g. "1280x720").
        self._label = "STOPPED"             # Current confirmed detection label shown on the big status card.
        self._score = 0.0                   # Latest model score (0.0 to 1.0).
        self._model_ms = 0.0                # Duration of the latest CLIP inference check in milliseconds.
        self._camera_timestamps: deque[float] = deque(maxlen=30)  # Recent capture timestamps for Camera FPS.
        self._stream_timestamps: deque[float] = deque(maxlen=30)  # Recent MJPEG send timestamps for Stream FPS.
        self._history: list[dict[str, object]] = []  # Confirmed IRON / STEEL detections in newest-first order.

        self._stabilizer = DetectionStabilizer(required_streak=REQUIRED_STREAK)  # Anti-flicker streak tracker.
        self._capture_thread: threading.Thread | None = None  # Background thread reading frames from camera.
        self._model_thread: threading.Thread | None = None    # Background thread running CLIP checks.

    def start(self, source: str, threshold: float) -> dict[str, object]:
        """Start camera capture and model worker threads."""
        cleaned = source.strip()            # Trim whitespace from the requested camera source.
        if not cleaned:                     # Reject empty camera source strings.
            raise ValueError("Please enter a camera number (like 0) or an RTSP link.")  # Turns into HTTP 400 error.

        with self._state_lock:              # Lock shared state while initializing a new live session.
            if self._running:               # If already running, just update threshold and return status.
                self._threshold = threshold # Apply new threshold immediately.
                return self.get_status()    # Return current state without spawning duplicate threads.

            self._source = cleaned          # Save camera source in memory.
            self._threshold = threshold     # Save minimum score threshold.
            self._running = True            # Mark engine active.
            self._camera_status = "Starting camera..."  # Initial UI status while OpenCV opens device.
            self._camera_error = ""         # Clear any earlier error banner.
            self._resolution = "-"          # Reset resolution until first frame arrives.
            self._label = "NOT SURE"        # Start in neutral NOT SURE state until streak confirms.
            self._score = 0.0               # Reset score readout.
            self._model_ms = 0.0            # Reset model timing readout.
            self._camera_timestamps.clear() # Clear old camera FPS samples.
            self._stream_timestamps.clear() # Clear old stream FPS samples.
            self._stabilizer.reset()        # Reset streak and snapshot latch for the new session.

        with self._frame_lock:              # Clear any leftover frame from a previous run.
            self._latest_frame = None       # Drop stale frame reference.
            self._latest_frame_id = 0       # Reset frame counter.

        self._stop_event.clear()            # Allow worker loops to run.
        self._capture_thread = threading.Thread(target=self._capture_loop, daemon=True, name="capture-worker")  # Create capture thread.
        self._model_thread = threading.Thread(target=self._model_loop, daemon=True, name="model-worker")        # Create model thread.
        self._capture_thread.start()        # Start reading camera frames in the background.
        self._model_thread.start()          # Start running CLIP checks in the background.
        return self.get_status()            # Return updated status to the browser.

    def stop(self) -> dict[str, object]:
        """Stop threads and wait briefly for camera release."""
        self._stop_event.set()              # Tell capture, model, and MJPEG stream threads to stop.
        with self._state_lock:              # Update status fields safely.
            self._running = False           # Mark engine stopped.
            if not self._camera_error:      # Preserve error message if stopped due to a fault.
                self._camera_status = "Stopped"  # Otherwise show clean "Stopped" status.
            self._label = "STOPPED"         # Update big status card to STOPPED.
            self._score = 0.0               # Reset displayed score.
            self._camera_timestamps.clear() # Reset camera FPS history.
            self._stream_timestamps.clear() # Reset stream FPS history.

        if self._capture_thread and self._capture_thread.is_alive():  # If capture thread is still exiting,
            self._capture_thread.join(timeout=3.0)  # Wait up to 3s for camera.release() to finish.
        if self._model_thread and self._model_thread.is_alive():      # If model thread is finishing an inference,
            self._model_thread.join(timeout=3.0)    # Wait up to 3s for clean exit.

        with self._frame_lock:              # Clear frame buffer memory once stopped.
            self._latest_frame = None       # Release last numpy image reference.
        return self.get_status()            # Return final stopped state.

    def update_settings(self, threshold: float | None = None, source: str | None = None) -> dict[str, object]:
        """Update threshold anytime, and camera source when stopped."""
        with self._state_lock:              # Lock shared settings.
            if threshold is not None:       # If slider value was sent,
                self._threshold = max(0.50, min(0.95, float(threshold)))  # Clamp between 0.50 and 0.95.
            if source is not None and not self._running and source.strip():  # Only swap source when camera is stopped.
                self._source = source.strip()  # Update stored camera source.
        return self.get_status()            # Return updated settings state.

    def get_status(self) -> dict[str, object]:
        """Return a snapshot of current status, metrics, and detection history."""
        with self._state_lock:              # Read all metrics atomically under one lock.
            return {                        # JSON-serializable payload sent to /api/status.
                "running": self._running,   # Whether capture/detection is currently active.
                "model_ready": self.detector.ready_event.is_set() and not self.detector.error,  # True if CLIP loaded cleanly.
                "model_status": self.detector.status,  # Human-readable model loading state.
                "model_error": self.detector.error,    # Non-empty if CLIP failed to load.
                "device": self.detector.device_label,  # "NVIDIA GPU (...)" or "CPU".
                "camera_source_masked": mask_rtsp_password(self._source),  # Safe display source without password.
                "camera_status": self._camera_status,  # Live/connecting/error status text.
                "camera_error": self._camera_error,    # Detailed error message if camera failed.
                "resolution": self._resolution,        # Active frame dimensions like "1280x720".
                "camera_fps": round(_calc_fps(self._camera_timestamps), 1),  # Measured capture FPS.
                "stream_fps": round(_calc_fps(self._stream_timestamps), 1),  # Measured MJPEG HTTP stream FPS.
                "model_ms": round(self._model_ms, 1),  # Latest CLIP check duration in milliseconds.
                "label": self._label,                  # Confirmed result label.
                "score": round(self._score, 4),        # Latest confidence score.
                "threshold": round(self._threshold, 2),  # Active minimum score threshold.
                "history": list(self._history),        # Shallow copy of detection history rows.
            }                               # End of status dictionary.

    def get_history_csv(self) -> str:
        """Build CSV content for confirmed IRON / STEEL detections."""
        buf = io.StringIO()                 # Create in-memory string buffer for CSV rows.
        writer = csv.writer(buf)            # Standard CSV writer handles escaping commas/quotes properly.
        writer.writerow(["Time", "Result", "Model Score", "Source", "Snapshot"])  # Write CSV column headers.
        with self._state_lock:              # Lock history list while iterating.
            for row in self._history:       # Loop over each saved detection record.
                writer.writerow([           # Write one CSV line per snapshot.
                    row["time"],            # Timestamp string.
                    row["result"],          # Confirmed label.
                    row["score_pct"],       # Score percentage string.
                    row["source"],          # Masked camera source (no password).
                    row["filename"],        # Saved JPEG filename.
                ])                          # End of row fields.
        return buf.getvalue()               # Return full CSV document text.

    def iter_mjpeg_frames(self):
        """Yield multipart JPEG frames from the newest frame slot without queueing."""
        last_sent_id = -1                   # Tracks last frame ID encoded to avoid re-sending the same frame.
        while not self._stop_event.is_set():  # Keep streaming until Stop is pressed or shutdown occurs.
            with self._state_lock:          # Check whether capture is still active.
                running = self._running     # Read running flag safely.
            if not running:                 # If camera stopped or errored out,
                break                       # End the HTTP MJPEG stream cleanly.

            with self._frame_lock:          # Read only the newest frame pointer under lock.
                frame_id = self._latest_frame_id  # Current frame sequence number.
                frame = self._latest_frame  # Current BGR image array.

            if frame is None or frame_id == last_sent_id:  # If no new frame has arrived yet,
                time.sleep(0.005)           # Yield CPU briefly (5 ms) before checking again.
                continue                    # Skip re-encoding the old frame.

            last_sent_id = frame_id         # Remember we are sending this frame ID.
            # Draw the green centre box on a copy so the shared frame stays clean.
            display = frame.copy()          # Copy so model thread never sees green rectangle pixels inside its crop.
            h, w = display.shape[:2]        # Read frame height and width.
            x1, y1, x2, y2 = get_centre_box(w, h)  # Compute centre detection box coordinates.
            cv2.rectangle(display, (x1, y1), (x2, y2), (34, 197, 94), 3)  # Draw green box onto display copy.

            ok, encoded = cv2.imencode(".jpg", display, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])  # Compress frame to JPEG.
            if not ok:                      # Skip frame if JPEG encoding unexpectedly failed.
                continue                    # Move to next frame.

            with self._state_lock:          # Record timestamp of streamed frame.
                self._stream_timestamps.append(time.perf_counter())  # Updates real Stream FPS metric.

            jpg_bytes = encoded.tobytes()   # Convert numpy byte array into Python bytes.
            yield (                         # Yield one HTTP multipart/x-mixed-replace frame chunk.
                b"--frame\r\n"              # Multipart boundary marker matching MediaType boundary.
                b"Content-Type: image/jpeg\r\n\r\n" + jpg_bytes + b"\r\n"  # JPEG header + raw JPEG payload.
            )                               # End of multipart chunk.

    def _set_error(self, message: str) -> None:
        self._stop_event.set()              # Stop all worker threads when a fatal camera error occurs.
        with self._state_lock:              # Lock shared state to publish the error.
            self._camera_error = message    # Store error string so UI displays alert banner.
            self._camera_status = "Error"   # Update camera status tile to "Error".
            self._running = False           # Flip running flag off.
            self._label = "STOPPED"         # Reset status card to STOPPED.
            self._camera_timestamps.clear() # Reset camera FPS to 0.0.
            self._stream_timestamps.clear() # Reset stream FPS to 0.0.

    def _capture_loop(self) -> None:
        with self._state_lock:              # Read configured camera source safely.
            source = self._source           # Local copy of source string for this thread.
        rtsp_mode = is_rtsp_source(source)  # True if source is an RTSP network camera URL.
        safe_source = mask_rtsp_password(source)  # Redacted label safe for UI messages.
        cap = open_camera(source)           # Open local webcam or RTSP stream.

        # Retry initial RTSP connection if unreachable.
        if not cap.isOpened() and rtsp_mode:  # If initial RTSP handshake failed,
            for attempt in range(1, MAX_RTSP_RETRIES + 1):  # Try reconnecting up to MAX_RTSP_RETRIES times.
                cap.release()               # Release failed capture handle before retrying.
                if self._stop_event.is_set():  # Exit immediately if user clicked Stop.
                    return                  # Stop capture thread.
                with self._state_lock:      # Update UI banner with current retry progress.
                    self._camera_status = ( # Show sanitized URL and attempt count.
                        f"Cannot reach {safe_source}. Reconnecting ({attempt}/{MAX_RTSP_RETRIES})..."
                    )                       # End of reconnect message.
                if self._stop_event.wait(RTSP_RETRY_WAIT_SECONDS):  # Sleep 2s unless Stop wakes us early.
                    return                  # Exit immediately if stopped during wait.
                cap = open_camera(source)   # Try opening the RTSP stream again.
                if cap.isOpened():          # If connection succeeded,
                    break                   # Exit retry loop and start reading frames.

        if not cap.isOpened():              # If camera still failed to open after any retries,
            cap.release()                   # Clean up capture object.
            if rtsp_mode:                   # Show RTSP-specific troubleshooting message.
                self._set_error(            # Publish fatal error and stop engine.
                    f"Failed to open RTSP stream ({safe_source}) after {MAX_RTSP_RETRIES} tries. "
                    "Check the link, camera power, network connection, and credentials."
                )                           # End of RTSP failure message.
            else:                           # Show local webcam troubleshooting message.
                self._set_error(            # Publish fatal error and stop engine.
                    f"Cannot open {safe_source}. Close other apps using the camera, "
                    "check Windows camera permissions, or try another index like 1."
                )                           # End of local camera failure message.
            return                          # Exit capture thread.

        read_failures = 0                   # Counts consecutive failed cap.read() calls.
        try:                                # Ensure cap.release() ALWAYS runs on exit.
            while not self._stop_event.is_set():  # Keep reading frames until stopped.
                ok, frame = cap.read()      # Grab the next frame from the camera/stream.
                if not ok or frame is None: # If frame read failed or returned empty,
                    read_failures += 1      # Increment consecutive failure counter.
                    if rtsp_mode:           # On RTSP network streams, attempt automatic recovery.
                        reconnected = False # Tracks whether any retry succeeded.
                        for attempt in range(1, MAX_RTSP_RETRIES + 1):  # Try up to 5 reconnects.
                            cap.release()   # Close broken RTSP socket.
                            if self._stop_event.is_set():  # Abort if user pressed Stop.
                                return      # Exit loop (finally still releases).
                            with self._state_lock:  # Show warning banner in UI during reconnect.
                                self._camera_status = (
                                    f"RTSP lost ({safe_source}). "
                                    f"Reconnecting ({attempt}/{MAX_RTSP_RETRIES})..."
                                )
                            if self._stop_event.wait(RTSP_RETRY_WAIT_SECONDS):  # Pause 2s (interruptible by Stop).
                                return      # Exit if stopped.
                            cap = open_camera(source)  # Reopen RTSP stream.
                            if cap.isOpened():  # Check if reopened stream produces a valid frame.
                                ok, frame = cap.read()  # Read test frame after reconnect.
                                if ok and frame is not None:  # Reconnect succeeded cleanly.
                                    read_failures = 0   # Reset failure counter.
                                    reconnected = True  # Flag success.
                                    break               # Resume normal capture loop.
                        if not reconnected: # If all reconnect attempts failed,
                            self._set_error(  # Report disconnect error and stop engine.
                                f"Lost RTSP stream ({safe_source}) and could not reconnect "
                                f"after {MAX_RTSP_RETRIES} tries."
                            )
                            return          # Exit capture thread.
                    else:                   # On local webcam, tolerate brief transient glitches.
                        if read_failures < MAX_LOCAL_READ_FAILURES:  # Allow a few dropped frames before failing.
                            time.sleep(0.05)  # Brief 50 ms pause before next read.
                            continue        # Retry reading next frame.
                        self._set_error(    # Too many failures: report camera disconnect/shutter issue.
                            f"No picture from {safe_source}. Check the camera connection "
                            "or privacy shutter."
                        )
                        return              # Exit capture thread.
                else:                       # Frame read succeeded.
                    read_failures = 0       # Reset consecutive error counter.

                h, w = frame.shape[:2]      # Get actual frame height and width in pixels.
                with self._frame_lock:      # Swap newest frame under lock (drops any unread older frame).
                    self._latest_frame = frame  # Overwrite slot with newest frame (no queue!).
                    self._latest_frame_id += 1  # Bump sequence ID so stream/model know a fresh frame exists.

                with self._state_lock:      # Update resolution, status, and Camera FPS timestamps.
                    self._resolution = f"{w}x{h}"         # Record live resolution string.
                    self._camera_status = f"Live ({w}x{h})"  # Show live resolution in status tile.
                    self._camera_timestamps.append(time.perf_counter())  # Record capture time for FPS math.
        finally:                            # Always executes even on error or early return.
            cap.release()                   # Release the webcam/RTSP handle cleanly.

    def _model_loop(self) -> None:
        self.detector.ready_event.wait()    # Wait until background startup finishes loading CLIP.
        if self.detector.error:             # If CLIP failed to load,
            return                          # Exit worker without running checks.

        last_checked_id = -1                # Remembers last frame ID processed by CLIP.
        while not self._stop_event.is_set():  # Loop until user stops detection.
            cycle_start = time.perf_counter()  # Record start of check cycle for pacing.

            with self._frame_lock:          # Grab newest frame reference without blocking capture.
                frame_id = self._latest_frame_id  # Latest frame ID available.
                frame = self._latest_frame  # Latest BGR frame available.

            if frame is None or frame_id == last_checked_id:  # If no new frame yet,
                if self._stop_event.wait(0.02):  # Wait 20 ms (interruptible by Stop).
                    break                   # Exit if stopped.
                continue                    # Poll again for a newer frame.

            last_checked_id = frame_id      # Mark this frame ID as being checked.
            h, w = frame.shape[:2]          # Read frame height and width.
            x1, y1, x2, y2 = get_centre_box(w, h)  # Compute coordinates of the centre green box.

            # Copy and resize only the centre box crop; leave the display frame untouched.
            crop_bgr = frame[y1:y2, x1:x2]  # Slice only the region inside the green box.
            crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)  # Convert OpenCV BGR colors to RGB for CLIP.
            crop_resized = cv2.resize(      # Resize only the cropped copy to 224x224 for faster inference.
                crop_rgb,                   # Input RGB crop.
                (MODEL_INPUT_SIZE, MODEL_INPUT_SIZE),  # Target (224, 224) CLIP size.
                interpolation=cv2.INTER_AREA,          # Clean area-averaging downscale filter.
            )                               # End of resize call.

            scores, elapsed_ms = self.detector.classify_rgb(crop_resized)  # Run CLIP and measure model time in ms.
            best = max(scores, key=scores.get)  # Pick whichever group ("IRON / STEEL" or "NOT IRON") scored higher.
            score = scores[best]            # Extract that winning group's probability (0.0 to 1.0).

            with self._state_lock:          # Read current threshold and source safely.
                threshold = self._threshold # Current slider minimum score.
                source = self._source       # Current camera source for snapshot metadata.

            raw_label = best if score >= threshold else "NOT SURE"  # Require minimum score; otherwise "NOT SURE".
            confirmed_label, should_save = self._stabilizer.update(raw_label)  # Apply 3-in-a-row anti-flicker rule.

            saved_row = None                # Will hold history row if a new snapshot is saved.
            if should_save:                 # True once when IRON / STEEL is newly confirmed.
                annotated = frame.copy()    # Copy full display frame so we can draw the green box on the snapshot.
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (34, 197, 94), 3)  # Draw green box onto saved snapshot.
                saved_row = save_snapshot(annotated, confirmed_label, score, source)  # Write JPEG + build history row.

            with self._state_lock:          # Publish latest result and optional snapshot row atomically.
                if self._running:           # Avoid overwriting "STOPPED" if user stopped during inference.
                    self._label = confirmed_label  # Update displayed status card label.
                    self._score = score     # Update displayed model score.
                    self._model_ms = elapsed_ms  # Update displayed check duration in ms.
                if saved_row is not None:   # If a new snapshot was saved,
                    self._history.insert(0, saved_row)  # Prepend newest detection to the top of history.
                    del self._history[MAX_HISTORY_ROWS:]  # Cap history length at MAX_HISTORY_ROWS.

            elapsed_cycle = time.perf_counter() - cycle_start  # Total time spent in this check cycle.
            remaining = CHECK_INTERVAL_SECONDS - elapsed_cycle  # Wait if cycle finished faster than 0.25s (e.g. on GPU).
            if remaining > 0 and self._stop_event.wait(remaining):  # Sleep remaining time unless Stop is pressed.
                break                       # Exit loop cleanly on Stop.


class StartRequest(BaseModel):              # JSON request schema for POST /api/start.
    source: str = "0"                       # Camera index ("0") or RTSP link.
    threshold: float = Field(default=0.70, ge=0.50, le=0.95)  # Minimum score validated between 0.50 and 0.95.


class SettingsRequest(BaseModel):           # JSON request schema for POST /api/settings.
    threshold: float | None = Field(default=None, ge=0.50, le=0.95)  # Optional updated slider threshold.
    source: str | None = None               # Optional updated camera source (applied only when stopped).


detector = CLIPDetector()                   # Single global CLIP model wrapper shared across the app.
engine = VisionEngine(detector)             # Single global camera + inference coordinator.


@asynccontextmanager                        # Registers async startup/shutdown handler for FastAPI.
async def lifespan(_app: FastAPI):          # Runs when Uvicorn starts and stops the application.
    # Load CLIP once in the background so the control room UI opens immediately.
    loader_thread = threading.Thread(target=detector.load_once, daemon=True, name="clip-loader")  # Background model loader.
    loader_thread.start()                   # Begin loading CLIP right away without blocking HTTP startup.
    try:                                    # Run the web server while yielded.
        yield                               # FastAPI handles requests during this yield.
    finally:                                # Runs when server shuts down (e.g. Ctrl+C).
        engine.stop()                       # Ensure camera and worker threads are cleanly released.


app = FastAPI(title="Live Iron / Steel Detection", lifespan=lifespan)  # Creates the FastAPI application instance.
if STATIC_DIR.exists():                     # Mounts static CSS/JS files if static/ folder exists.
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")  # Serves /static/* assets.


@app.get("/", response_class=HTMLResponse)  # Serves the main control-room webpage at root URL "/".
def index():                                # Handler for GET /.
    index_path = STATIC_DIR / "index.html"  # Path to the HTML page.
    if not index_path.exists():             # Return 404 if static/index.html is missing.
        raise HTTPException(status_code=404, detail="UI files not found.")  # Clear error response.
    return FileResponse(index_path)         # Streams index.html to the browser.


@app.get("/video_feed")                     # Live MJPEG video endpoint consumed by <img id="videoStream">.
def video_feed():                           # Handler for GET /video_feed.
    return StreamingResponse(               # Streams continuous JPEG frames over one HTTP connection.
        engine.iter_mjpeg_frames(),         # Generator yielding newest frames as multipart chunks.
        media_type="multipart/x-mixed-replace; boundary=frame",  # Standard browser MJPEG content type.
    )                                       # End of StreamingResponse.


@app.get("/api/status")                     # JSON polling endpoint returning live metrics, status, and history.
def api_status():                           # Handler for GET /api/status.
    return engine.get_status()              # FastAPI serializes returned dict as JSON.


@app.post("/api/start")                     # Endpoint triggered when user clicks the Start button.
def api_start(req: StartRequest):           # Validates JSON body with StartRequest.
    try:                                    # Handle blank camera source validation error cleanly.
        return engine.start(req.source, req.threshold)  # Starts capture + model threads and returns status.
    except ValueError as exc:               # Raised when camera source is empty.
        raise HTTPException(status_code=400, detail=str(exc)) from exc  # Sends HTTP 400 error to UI banner.


@app.post("/api/stop")                      # Endpoint triggered when user clicks the Stop button.
def api_stop():                             # Handler for GET/POST /api/stop.
    return engine.stop()                    # Stops threads, releases camera, and returns stopped status.


@app.post("/api/settings")                  # Endpoint triggered when user moves the Minimum Score slider.
def api_settings(req: SettingsRequest):     # Validates JSON body with SettingsRequest.
    return engine.update_settings(threshold=req.threshold, source=req.source)  # Updates settings and returns status.


@app.get("/api/history.csv")                # Endpoint triggered when user clicks Download CSV.
def api_history_csv():                      # Handler for GET /api/history.csv.
    csv_text = engine.get_history_csv()     # Builds CSV string from confirmed IRON / STEEL rows.
    return Response(                        # Returns downloadable CSV file response.
        content=csv_text,                   # CSV text body.
        media_type="text/csv; charset=utf-8",  # MIME type for spreadsheet apps.
        headers={"Content-Disposition": 'attachment; filename="iron_detection_history.csv"'},  # Prompts browser file download.
    )                                       # End of CSV Response.


@app.get("/snapshots/{filename}")           # Serves saved snapshot JPEGs for history thumbnails and preview modal.
def get_snapshot(filename: str):            # Captures filename from URL path.
    if Path(filename).name != filename or not filename.lower().endswith(".jpg"):  # Blocks directory traversal and non-JPGs.
        raise HTTPException(status_code=400, detail="Invalid snapshot filename.")  # Rejects unsafe filenames.
    file_path = SNAPSHOT_DIR / filename     # Resolves file path inside snapshots/.
    if not file_path.is_file():             # Check that the JPEG file exists on disk.
        raise HTTPException(status_code=404, detail="Snapshot not found.")  # Return HTTP 404 if missing.
    return FileResponse(file_path, media_type="image/jpeg")  # Send JPEG image bytes to browser.


def find_free_port(host: str, preferred_port: int = 8000) -> int:
    """Return preferred_port if available, otherwise pick the next free local port."""
    for candidate in range(preferred_port, preferred_port + 21):  # Try ports 8000 through 8020 in order.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:  # Create temporary IPv4 TCP socket.
            try:                            # Attempt to bind to check if the port is free.
                sock.bind((host, candidate))  # Succeeds only when no other app holds this port.
                return candidate            # Return the first free port found.
            except OSError:                 # Port is already in use or blocked on Windows.
                continue                    # Try the next candidate port.

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:  # Fallback if all 21 ports were busy.
        sock.bind((host, 0))                # Ask OS to assign any available ephemeral port.
        return int(sock.getsockname()[1])   # Return the OS-assigned port number.


if __name__ == "__main__":                  # Runs only when launched directly via "python iron_live_demo.py".
    import uvicorn                          # ASGI web server that runs FastAPI.

    host = "127.0.0.1"                      # Bind strictly to localhost for local-only access.
    env_port = os.environ.get("PORT")       # Check if user explicitly requested a port via $env:PORT.
    if env_port:                            # If PORT environment variable is set,
        port = int(env_port)                # Use that exact port number.
    else:                                   # Otherwise pick automatically starting from 8000.
        port = find_free_port(host, 8000)   # Finds 8000 or next available port.
        if port != 8000:                    # Inform user if port 8000 was occupied.
            print(f"Port 8000 is already in use. Starting on port {port} instead.", flush=True)  # Flush immediately.

    print(f"Open in browser: http://{host}:{port}", flush=True)  # Print clickable local URL in PowerShell.
    uvicorn.run(app, host=host, port=port)  # Start blocking Uvicorn HTTP server until Ctrl+C.
