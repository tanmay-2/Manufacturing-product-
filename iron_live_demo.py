"""Live Iron / Steel Detection Demo (FastAPI + Threaded Capture + CLIP).

Run:
    python iron_live_demo.py
    (or: uvicorn iron_live_demo:app --host 127.0.0.1 --port 8000)

Note: This is a guess from appearance only. It does not test the material
and cannot tell iron apart from steel.
"""
from collections import deque
from contextlib import asynccontextmanager
import csv
from datetime import datetime
import io
import os
from pathlib import Path
import socket
import threading
import time
from urllib.parse import urlsplit, urlunsplit

# Use standard HTTPS downloads instead of XET to avoid intermittent Hugging Face CDN errors.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import cv2
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

# Text descriptions that CLIP compares against the picture inside the green box.
GROUPS = {
    "IRON / STEEL": [
        "a rusty iron object",
        "a piece of iron or steel metal",
        "iron or steel scrap",
        "a shiny stainless steel bar, pipe or sheet",
        "a dark carbon steel plate, beam or rod",
        "a machined steel part or tool",
    ],
    "NOT IRON": [
        "a plastic object",
        "a wooden object",
        "a paper or cardboard object",
        "a glass object",
        "a copper or aluminium object",
        "a person, face or hand",
        "an empty room or plain background",
    ],
}
PROMPTS = [p for items in GROUPS.values() for p in items]

MODEL_NAME = "openai/clip-vit-base-patch32"
MODEL_INPUT_SIZE = 224         # CLIP ViT-B/32 input size; resize only the model crop copy.
TARGET_WIDTH = 1280
TARGET_HEIGHT = 720
CHECK_INTERVAL_SECONDS = 0.25  # Minimum pause between model check starts.
REQUIRED_STREAK = 3            # Matching checks in a row needed before changing result.
MAX_RTSP_RETRIES = 5
RTSP_RETRY_WAIT_SECONDS = 2.0
MAX_LOCAL_READ_FAILURES = 5
JPEG_QUALITY = 80
MAX_HISTORY_ROWS = 200

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
SNAPSHOT_DIR = BASE_DIR / "snapshots"


def is_rtsp_source(source: str) -> bool:
    """Return True if the camera source looks like an RTSP link."""
    return source.strip().lower().startswith("rtsp://")


def mask_rtsp_password(source: str) -> str:
    """Hide username and password in an RTSP link so secrets are never shown or logged."""
    cleaned = source.strip()
    if not cleaned:
        return "-"
    if not is_rtsp_source(cleaned):
        return f"Laptop camera ({cleaned})" if cleaned.isdigit() else cleaned

    rest = cleaned[len("rtsp://") :]
    authority, sep, path_part = rest.partition("/")
    if "@" in authority:
        host_port = authority.rsplit("@", 1)[1]
        return f"rtsp://***@{host_port}{sep}{path_part}"

    try:
        parts = urlsplit(cleaned)
        host = parts.hostname or ""
        port = f":{parts.port}" if parts.port else ""
        return urlunsplit((parts.scheme, f"{host}{port}", parts.path, parts.query, parts.fragment))
    except ValueError:
        return "rtsp://***"


def get_centre_box(width: int, height: int) -> tuple[int, int, int, int]:
    """Return (x1, y1, x2, y2) for the centre green detection box."""
    return width // 4, height // 6, (3 * width) // 4, (5 * height) // 6


def open_camera(source: str) -> cv2.VideoCapture:
    """Open a local camera (requesting 1280x720) or an RTSP/video link."""
    cleaned = source.strip()
    if cleaned.isdigit():
        idx = int(cleaned)
        # DirectShow avoids slow MSMF/Obsensor probing delays on Windows.
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(idx)
        if not cap.isOpened() and os.name == "nt":
            cap.release()
            cap = cv2.VideoCapture(idx)
    else:
        cap = cv2.VideoCapture(cleaned)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, TARGET_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, TARGET_HEIGHT)
    return cap


class DetectionStabilizer:
    """Wait for several matching checks in a row before changing the shown result."""

    def __init__(self, required_streak: int = REQUIRED_STREAK):
        self.required_streak = required_streak
        self.confirmed_label = "NOT SURE"
        self.pending_label = None
        self.pending_count = 0
        self.snapshot_saved_for_iron = False

    def reset(self) -> None:
        self.confirmed_label = "NOT SURE"
        self.pending_label = None
        self.pending_count = 0
        self.snapshot_saved_for_iron = False

    def update(self, raw_label: str) -> tuple[str, bool]:
        """Update with the latest check and return (confirmed_label, should_save_snapshot)."""
        if raw_label == self.confirmed_label:
            self.pending_label = None
            self.pending_count = 0
            return self.confirmed_label, False

        if raw_label == self.pending_label:
            self.pending_count += 1
        else:
            self.pending_label = raw_label
            self.pending_count = 1

        if self.pending_count < self.required_streak:
            return self.confirmed_label, False

        # Enough matching checks in a row: switch the confirmed result.
        self.confirmed_label = raw_label
        self.pending_label = None
        self.pending_count = 0

        if self.confirmed_label == "IRON / STEEL":
            if not self.snapshot_saved_for_iron:
                self.snapshot_saved_for_iron = True
                return self.confirmed_label, True
            return self.confirmed_label, False

        # Reset only after leaving IRON / STEEL, so one object is saved once.
        self.snapshot_saved_for_iron = False
        return self.confirmed_label, False


class CLIPDetector:
    """Loads CLIP once, uses NVIDIA GPU if available, and caches text embeddings."""

    def __init__(self) -> None:
        self.device = "cpu"
        self.device_label = "Detecting..."
        self._torch = None
        self.model = None
        self.processor = None
        self.text_features = None
        self.logit_scale = None
        self.status = "Loading model..."
        self.error = ""
        self.ready_event = threading.Event()

    def load_once(self) -> None:
        """Load CLIP from local cache first, or download once if missing."""
        if self.ready_event.is_set() and self.model is not None:
            return

        try:
            self.status = "Loading AI libraries..."
            self.error = ""
            import torch
            from transformers import CLIPModel, CLIPProcessor

            self._torch = torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            if self.device == "cuda":
                self.device_label = f"NVIDIA GPU ({torch.cuda.get_device_name(0)})"
            else:
                self.device_label = "CPU"

            self.status = "Loading model..."
            try:
                model = CLIPModel.from_pretrained(MODEL_NAME, local_files_only=True)
                processor = CLIPProcessor.from_pretrained(MODEL_NAME, local_files_only=True)
            except OSError:
                self.status = "Downloading model (~600 MB first run)..."
                model = CLIPModel.from_pretrained(MODEL_NAME)
                processor = CLIPProcessor.from_pretrained(MODEL_NAME)

            model = model.to(self.device).eval()

            # Precompute text embeddings once so per-check inference only encodes the image.
            text_inputs = processor(text=PROMPTS, return_tensors="pt", padding=True).to(self.device)
            with torch.no_grad():
                text_out = model.get_text_features(**text_inputs)
                text_feat = text_out.pooler_output if hasattr(text_out, "pooler_output") else text_out
                text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)
                logit_scale = model.logit_scale.exp()

            self.model = model
            self.processor = processor
            self.text_features = text_feat
            self.logit_scale = logit_scale
            self.status = f"Ready ({self.device_label})"
            self.ready_event.set()
        except Exception as exc:
            self.error = f"Could not load CLIP model ({MODEL_NAME}): {exc}"
            self.status = "Model error"
            self.ready_event.set()

    def classify_rgb(self, rgb_image) -> tuple[dict[str, float], float]:
        """Run CLIP image encoding on an RGB crop and return (group_scores, elapsed_ms)."""
        if self.model is None or self.processor is None or self._torch is None:
            raise RuntimeError(self.error or "Model is not loaded.")

        t0 = time.perf_counter()
        inputs = self.processor(images=Image.fromarray(rgb_image), return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)
        with self._torch.no_grad():
            img_out = self.model.get_image_features(pixel_values=pixel_values)
            img_feat = img_out.pooler_output if hasattr(img_out, "pooler_output") else img_out
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
            logits = self.logit_scale * (img_feat @ self.text_features.T)
            probs = logits.softmax(dim=1)[0].detach().cpu().tolist()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        scores, start = {}, 0
        for group, items in GROUPS.items():
            scores[group] = sum(probs[start : start + len(items)])
            start += len(items)
        return scores, elapsed_ms


def save_snapshot(frame, label: str, score: float, source: str) -> dict[str, object]:
    """Save one JPEG snapshot with date/time and return a history row."""
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    filename = f"iron_{now.strftime('%Y%m%d_%H%M%S_%f')[:-3]}.jpg"
    file_path = SNAPSHOT_DIR / filename
    cv2.imwrite(str(file_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])

    return {
        "time": now.strftime("%Y-%m-%d %H:%M:%S"),
        "result": label,
        "score": round(float(score), 4),
        "score_pct": f"{score:.0%}",
        "source": mask_rtsp_password(source),
        "filename": filename,
        "snapshot_url": f"/snapshots/{filename}",
    }


def _calc_fps(timestamps: deque[float], stale_after: float = 1.5) -> float:
    """Compute real FPS from recent frame timestamps, returning 0.0 when stalled."""
    if len(timestamps) < 2:
        return 0.0
    now = time.perf_counter()
    if now - timestamps[-1] > stale_after:
        return 0.0
    span = timestamps[-1] - timestamps[0]
    if span <= 0:
        return 0.0
    return (len(timestamps) - 1) / span


class VisionEngine:
    """Coordinates separate capture and model threads with newest-frame-only sharing."""

    def __init__(self, detector: CLIPDetector) -> None:
        self.detector = detector
        self._frame_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._stop_event = threading.Event()

        # Newest-frame slot (no queue; old frames are overwritten).
        self._latest_frame = None
        self._latest_frame_id = 0

        # Live runtime state.
        self._running = False
        self._source = "0"
        self._threshold = 0.70
        self._camera_status = "Stopped"
        self._camera_error = ""
        self._resolution = "-"
        self._label = "STOPPED"
        self._score = 0.0
        self._model_ms = 0.0
        self._camera_timestamps: deque[float] = deque(maxlen=30)
        self._stream_timestamps: deque[float] = deque(maxlen=30)
        self._history: list[dict[str, object]] = []

        self._stabilizer = DetectionStabilizer(required_streak=REQUIRED_STREAK)
        self._capture_thread: threading.Thread | None = None
        self._model_thread: threading.Thread | None = None

    def start(self, source: str, threshold: float) -> dict[str, object]:
        """Start camera capture and model worker threads."""
        cleaned = source.strip()
        if not cleaned:
            raise ValueError("Please enter a camera number (like 0) or an RTSP link.")

        with self._state_lock:
            if self._running:
                self._threshold = threshold
                return self.get_status()

            self._source = cleaned
            self._threshold = threshold
            self._running = True
            self._camera_status = "Starting camera..."
            self._camera_error = ""
            self._resolution = "-"
            self._label = "NOT SURE"
            self._score = 0.0
            self._model_ms = 0.0
            self._camera_timestamps.clear()
            self._stream_timestamps.clear()
            self._stabilizer.reset()

        with self._frame_lock:
            self._latest_frame = None
            self._latest_frame_id = 0

        self._stop_event.clear()
        self._capture_thread = threading.Thread(target=self._capture_loop, daemon=True, name="capture-worker")
        self._model_thread = threading.Thread(target=self._model_loop, daemon=True, name="model-worker")
        self._capture_thread.start()
        self._model_thread.start()
        return self.get_status()

    def stop(self) -> dict[str, object]:
        """Stop threads and wait briefly for camera release."""
        self._stop_event.set()
        with self._state_lock:
            self._running = False
            if not self._camera_error:
                self._camera_status = "Stopped"
            self._label = "STOPPED"
            self._score = 0.0
            self._camera_timestamps.clear()
            self._stream_timestamps.clear()

        if self._capture_thread and self._capture_thread.is_alive():
            self._capture_thread.join(timeout=3.0)
        if self._model_thread and self._model_thread.is_alive():
            self._model_thread.join(timeout=3.0)

        with self._frame_lock:
            self._latest_frame = None
        return self.get_status()

    def update_settings(self, threshold: float | None = None, source: str | None = None) -> dict[str, object]:
        """Update threshold anytime, and camera source when stopped."""
        with self._state_lock:
            if threshold is not None:
                self._threshold = max(0.50, min(0.95, float(threshold)))
            if source is not None and not self._running and source.strip():
                self._source = source.strip()
        return self.get_status()

    def get_status(self) -> dict[str, object]:
        """Return a snapshot of current status, metrics, and detection history."""
        with self._state_lock:
            return {
                "running": self._running,
                "model_ready": self.detector.ready_event.is_set() and not self.detector.error,
                "model_status": self.detector.status,
                "model_error": self.detector.error,
                "device": self.detector.device_label,
                "camera_source_masked": mask_rtsp_password(self._source),
                "camera_status": self._camera_status,
                "camera_error": self._camera_error,
                "resolution": self._resolution,
                "camera_fps": round(_calc_fps(self._camera_timestamps), 1),
                "stream_fps": round(_calc_fps(self._stream_timestamps), 1),
                "model_ms": round(self._model_ms, 1),
                "label": self._label,
                "score": round(self._score, 4),
                "threshold": round(self._threshold, 2),
                "history": list(self._history),
            }

    def get_history_csv(self) -> str:
        """Build CSV content for confirmed IRON / STEEL detections."""
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["Time", "Result", "Model Score", "Source", "Snapshot"])
        with self._state_lock:
            for row in self._history:
                writer.writerow([
                    row["time"],
                    row["result"],
                    row["score_pct"],
                    row["source"],
                    row["filename"],
                ])
        return buf.getvalue()

    def iter_mjpeg_frames(self):
        """Yield multipart JPEG frames from the newest frame slot without queueing."""
        last_sent_id = -1
        while not self._stop_event.is_set():
            with self._state_lock:
                running = self._running
            if not running:
                break

            with self._frame_lock:
                frame_id = self._latest_frame_id
                frame = self._latest_frame

            if frame is None or frame_id == last_sent_id:
                time.sleep(0.005)
                continue

            last_sent_id = frame_id
            # Draw the green centre box on a copy so the shared frame stays clean.
            display = frame.copy()
            h, w = display.shape[:2]
            x1, y1, x2, y2 = get_centre_box(w, h)
            cv2.rectangle(display, (x1, y1), (x2, y2), (34, 197, 94), 3)

            ok, encoded = cv2.imencode(".jpg", display, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if not ok:
                continue

            with self._state_lock:
                self._stream_timestamps.append(time.perf_counter())

            jpg_bytes = encoded.tobytes()
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + jpg_bytes + b"\r\n"
            )

    def _set_error(self, message: str) -> None:
        self._stop_event.set()
        with self._state_lock:
            self._camera_error = message
            self._camera_status = "Error"
            self._running = False
            self._label = "STOPPED"
            self._camera_timestamps.clear()
            self._stream_timestamps.clear()

    def _capture_loop(self) -> None:
        with self._state_lock:
            source = self._source
        rtsp_mode = is_rtsp_source(source)
        safe_source = mask_rtsp_password(source)
        cap = open_camera(source)

        # Retry initial RTSP connection if unreachable.
        if not cap.isOpened() and rtsp_mode:
            for attempt in range(1, MAX_RTSP_RETRIES + 1):
                cap.release()
                if self._stop_event.is_set():
                    return
                with self._state_lock:
                    self._camera_status = (
                        f"Cannot reach {safe_source}. Reconnecting ({attempt}/{MAX_RTSP_RETRIES})..."
                    )
                if self._stop_event.wait(RTSP_RETRY_WAIT_SECONDS):
                    return
                cap = open_camera(source)
                if cap.isOpened():
                    break

        if not cap.isOpened():
            cap.release()
            if rtsp_mode:
                self._set_error(
                    f"Failed to open RTSP stream ({safe_source}) after {MAX_RTSP_RETRIES} tries. "
                    "Check the link, camera power, network connection, and credentials."
                )
            else:
                self._set_error(
                    f"Cannot open {safe_source}. Close other apps using the camera, "
                    "check Windows camera permissions, or try another index like 1."
                )
            return

        read_failures = 0
        try:
            while not self._stop_event.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    read_failures += 1
                    if rtsp_mode:
                        reconnected = False
                        for attempt in range(1, MAX_RTSP_RETRIES + 1):
                            cap.release()
                            if self._stop_event.is_set():
                                return
                            with self._state_lock:
                                self._camera_status = (
                                    f"RTSP lost ({safe_source}). "
                                    f"Reconnecting ({attempt}/{MAX_RTSP_RETRIES})..."
                                )
                            if self._stop_event.wait(RTSP_RETRY_WAIT_SECONDS):
                                return
                            cap = open_camera(source)
                            if cap.isOpened():
                                ok, frame = cap.read()
                                if ok and frame is not None:
                                    read_failures = 0
                                    reconnected = True
                                    break
                        if not reconnected:
                            self._set_error(
                                f"Lost RTSP stream ({safe_source}) and could not reconnect "
                                f"after {MAX_RTSP_RETRIES} tries."
                            )
                            return
                    else:
                        if read_failures < MAX_LOCAL_READ_FAILURES:
                            time.sleep(0.05)
                            continue
                        self._set_error(
                            f"No picture from {safe_source}. Check the camera connection "
                            "or privacy shutter."
                        )
                        return
                else:
                    read_failures = 0

                h, w = frame.shape[:2]
                with self._frame_lock:
                    self._latest_frame = frame
                    self._latest_frame_id += 1

                with self._state_lock:
                    self._resolution = f"{w}x{h}"
                    self._camera_status = f"Live ({w}x{h})"
                    self._camera_timestamps.append(time.perf_counter())
        finally:
            cap.release()

    def _model_loop(self) -> None:
        self.detector.ready_event.wait()
        if self.detector.error:
            return

        last_checked_id = -1
        while not self._stop_event.is_set():
            cycle_start = time.perf_counter()

            with self._frame_lock:
                frame_id = self._latest_frame_id
                frame = self._latest_frame

            if frame is None or frame_id == last_checked_id:
                if self._stop_event.wait(0.02):
                    break
                continue

            last_checked_id = frame_id
            h, w = frame.shape[:2]
            x1, y1, x2, y2 = get_centre_box(w, h)

            # Copy and resize only the centre box crop; leave the display frame untouched.
            crop_bgr = frame[y1:y2, x1:x2]
            crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            crop_resized = cv2.resize(
                crop_rgb,
                (MODEL_INPUT_SIZE, MODEL_INPUT_SIZE),
                interpolation=cv2.INTER_AREA,
            )

            scores, elapsed_ms = self.detector.classify_rgb(crop_resized)
            best = max(scores, key=scores.get)
            score = scores[best]

            with self._state_lock:
                threshold = self._threshold
                source = self._source

            raw_label = best if score >= threshold else "NOT SURE"
            confirmed_label, should_save = self._stabilizer.update(raw_label)

            saved_row = None
            if should_save:
                annotated = frame.copy()
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (34, 197, 94), 3)
                saved_row = save_snapshot(annotated, confirmed_label, score, source)

            with self._state_lock:
                if self._running:
                    self._label = confirmed_label
                    self._score = score
                    self._model_ms = elapsed_ms
                if saved_row is not None:
                    self._history.insert(0, saved_row)
                    del self._history[MAX_HISTORY_ROWS:]

            elapsed_cycle = time.perf_counter() - cycle_start
            remaining = CHECK_INTERVAL_SECONDS - elapsed_cycle
            if remaining > 0 and self._stop_event.wait(remaining):
                break


class StartRequest(BaseModel):
    source: str = "0"
    threshold: float = Field(default=0.70, ge=0.50, le=0.95)


class SettingsRequest(BaseModel):
    threshold: float | None = Field(default=None, ge=0.50, le=0.95)
    source: str | None = None


detector = CLIPDetector()
engine = VisionEngine(detector)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Load CLIP once in the background so the control room UI opens immediately.
    loader_thread = threading.Thread(target=detector.load_once, daemon=True, name="clip-loader")
    loader_thread.start()
    try:
        yield
    finally:
        engine.stop()


app = FastAPI(title="Live Iron / Steel Detection", lifespan=lifespan)
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
def index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="UI files not found.")
    return FileResponse(index_path)


@app.get("/video_feed")
def video_feed():
    return StreamingResponse(
        engine.iter_mjpeg_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/status")
def api_status():
    return engine.get_status()


@app.post("/api/start")
def api_start(req: StartRequest):
    try:
        return engine.start(req.source, req.threshold)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/stop")
def api_stop():
    return engine.stop()


@app.post("/api/settings")
def api_settings(req: SettingsRequest):
    return engine.update_settings(threshold=req.threshold, source=req.source)


@app.get("/api/history.csv")
def api_history_csv():
    csv_text = engine.get_history_csv()
    return Response(
        content=csv_text,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="iron_detection_history.csv"'},
    )


@app.get("/snapshots/{filename}")
def get_snapshot(filename: str):
    if Path(filename).name != filename or not filename.lower().endswith(".jpg"):
        raise HTTPException(status_code=400, detail="Invalid snapshot filename.")
    file_path = SNAPSHOT_DIR / filename
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="Snapshot not found.")
    return FileResponse(file_path, media_type="image/jpeg")


def find_free_port(host: str, preferred_port: int = 8000) -> int:
    """Return preferred_port if available, otherwise pick the next free local port."""
    for candidate in range(preferred_port, preferred_port + 21):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((host, candidate))
                return candidate
            except OSError:
                continue

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


if __name__ == "__main__":
    import uvicorn

    host = "127.0.0.1"
    env_port = os.environ.get("PORT")
    if env_port:
        port = int(env_port)
    else:
        port = find_free_port(host, 8000)
        if port != 8000:
            print(f"Port 8000 is already in use. Starting on port {port} instead.", flush=True)

    print(f"Open in browser: http://{host}:{port}", flush=True)
    uvicorn.run(app, host=host, port=port)
