const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");
const liveDot = document.getElementById("liveDot");
const modelBadge = document.getElementById("modelBadge");
const alertBanner = document.getElementById("alertBanner");

const videoStream = document.getElementById("videoStream");
const videoPlaceholder = document.getElementById("videoPlaceholder");
const resolutionTag = document.getElementById("resolutionTag");
const sourceTag = document.getElementById("sourceTag");

const statusCard = document.getElementById("statusCard");
const statusLabel = document.getElementById("statusLabel");
const statusScore = document.getElementById("statusScore");
const scoreFill = document.getElementById("scoreFill");
const thresholdMark = document.getElementById("thresholdMark");

const cameraFpsEl = document.getElementById("cameraFps");
const streamFpsEl = document.getElementById("streamFps");
const modelMsEl = document.getElementById("modelMs");
const cameraStatusEl = document.getElementById("cameraStatus");
const deviceLabel = document.getElementById("deviceLabel");

const sourceInput = document.getElementById("sourceInput");
const thresholdSlider = document.getElementById("thresholdSlider");
const thresholdValue = document.getElementById("thresholdValue");

const historyBody = document.getElementById("historyBody");
const historyCount = document.getElementById("historyCount");

const snapshotModal = document.getElementById("snapshotModal");
const modalImage = document.getElementById("modalImage");
const modalCaption = document.getElementById("modalCaption");
const closeModalBtn = document.getElementById("closeModalBtn");

let streamActive = false;
let lastHistoryKey = "";

function applyStatusCardStyle(label) {
  statusCard.classList.remove("state-iron", "state-not-iron", "state-not-sure", "state-stopped");
  if (label === "IRON / STEEL") {
    statusCard.classList.add("state-iron");
  } else if (label === "NOT IRON") {
    statusCard.classList.add("state-not-iron");
  } else if (label === "NOT SURE") {
    statusCard.classList.add("state-not-sure");
  } else {
    statusCard.classList.add("state-stopped");
  }
}

function showVideoFeed(running) {
  if (running && !streamActive) {
    streamActive = true;
    videoStream.src = `/video_feed?t=${Date.now()}`;
    videoStream.classList.remove("hidden");
    videoPlaceholder.classList.add("hidden");
  } else if (!running && streamActive) {
    streamActive = false;
    videoStream.src = "";
    videoStream.classList.add("hidden");
    videoPlaceholder.classList.remove("hidden");
  }
}

function renderHistory(history) {
  historyCount.textContent = String(history.length);
  const key = history.map((r) => r.filename).join("|");
  if (key === lastHistoryKey) {
    return;
  }
  lastHistoryKey = key;

  historyBody.innerHTML = "";
  if (!history.length) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 5;
    td.className = "empty-row";
    td.textContent = "No confirmed IRON / STEEL snapshots saved yet.";
    tr.appendChild(td);
    historyBody.appendChild(tr);
    return;
  }

  for (const row of history) {
    const tr = document.createElement("tr");

    // Thumbnail cell
    const thumbTd = document.createElement("td");
    const thumbBtn = document.createElement("button");
    thumbBtn.type = "button";
    thumbBtn.className = "thumb-btn";
    thumbBtn.title = "Click to enlarge snapshot";
    const img = document.createElement("img");
    img.className = "thumb-img";
    img.src = row.snapshot_url;
    img.alt = `Snapshot at ${row.time}`;
    thumbBtn.appendChild(img);
    thumbBtn.addEventListener("click", () => {
      modalImage.src = row.snapshot_url;
      modalCaption.textContent = `${row.time} — ${row.result} (${row.score_pct}) — ${row.source}`;
      snapshotModal.classList.remove("hidden");
    });
    thumbTd.appendChild(thumbBtn);

    const timeTd = document.createElement("td");
    timeTd.textContent = row.time;

    const resultTd = document.createElement("td");
    const badge = document.createElement("span");
    badge.className = "result-badge";
    badge.textContent = row.result;
    resultTd.appendChild(badge);

    const scoreTd = document.createElement("td");
    scoreTd.textContent = row.score_pct;

    const sourceTd = document.createElement("td");
    sourceTd.textContent = row.source;

    tr.append(thumbTd, timeTd, resultTd, scoreTd, sourceTd);
    historyBody.appendChild(tr);
  }
}

function updateUI(data) {
  startBtn.disabled = data.running;
  stopBtn.disabled = !data.running;
  sourceInput.disabled = data.running;
  liveDot.classList.toggle("live", Boolean(data.running));

  modelBadge.textContent = `Model: ${data.model_status}`;
  deviceLabel.textContent = data.device || "Unknown";

  resolutionTag.textContent = `Resolution: ${data.resolution || "-"}`;
  sourceTag.textContent = `Source: ${data.camera_source_masked || "-"}`;

  // Alert banner for model errors, camera errors, or RTSP reconnect attempts
  const errorText = data.model_error || data.camera_error;
  if (errorText) {
    alertBanner.textContent = errorText;
    alertBanner.classList.remove("hidden", "warn");
  } else if (data.camera_status && data.camera_status.includes("Reconnecting")) {
    alertBanner.textContent = data.camera_status;
    alertBanner.classList.remove("hidden");
    alertBanner.classList.add("warn");
  } else {
    alertBanner.classList.add("hidden");
  }

  applyStatusCardStyle(data.label);
  statusLabel.textContent = data.label;

  const pct = Math.round((data.score || 0) * 100);
  statusScore.textContent = data.running ? `Model Score: ${pct}%` : "Press Start to begin";
  scoreFill.style.width = data.running ? `${pct}%` : "0%";

  cameraFpsEl.textContent = Number(data.camera_fps || 0).toFixed(1);
  streamFpsEl.textContent = Number(data.stream_fps || 0).toFixed(1);
  modelMsEl.textContent = `${Number(data.model_ms || 0).toFixed(0)} ms`;
  cameraStatusEl.textContent = data.camera_status || "Stopped";

  showVideoFeed(Boolean(data.running));
  renderHistory(data.history || []);
}

async function pollStatus() {
  try {
    const res = await fetch("/api/status", { cache: "no-store" });
    if (res.ok) {
      const data = await res.json();
      updateUI(data);
    }
  } catch {
    // Ignore transient poll errors while server starts/stops.
  }
}

startBtn.addEventListener("click", async () => {
  startBtn.disabled = true;
  try {
    const res = await fetch("/api/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        source: sourceInput.value,
        threshold: parseFloat(thresholdSlider.value),
      }),
    });
    if (!res.ok) {
      const err = await res.json();
      alertBanner.textContent = err.detail || "Could not start camera.";
      alertBanner.classList.remove("hidden", "warn");
      startBtn.disabled = false;
      return;
    }
    const data = await res.json();
    updateUI(data);
  } catch (err) {
    alertBanner.textContent = `Server request failed: ${err}`;
    alertBanner.classList.remove("hidden", "warn");
    startBtn.disabled = false;
  }
});

stopBtn.addEventListener("click", async () => {
  stopBtn.disabled = true;
  try {
    const res = await fetch("/api/stop", { method: "POST" });
    if (res.ok) {
      updateUI(await res.json());
    }
  } finally {
    await pollStatus();
  }
});

thresholdSlider.addEventListener("input", async () => {
  const val = parseFloat(thresholdSlider.value);
  thresholdValue.textContent = val.toFixed(2);
  thresholdMark.style.left = `${Math.round(val * 100)}%`;

  await fetch("/api/settings", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ threshold: val }),
  }).catch(() => {});
});

closeModalBtn.addEventListener("click", () => {
  snapshotModal.classList.add("hidden");
  modalImage.src = "";
});

snapshotModal.addEventListener("click", (ev) => {
  if (ev.target === snapshotModal) {
    snapshotModal.classList.add("hidden");
    modalImage.src = "";
  }
});

// Initial load + 250ms control room status polling
thresholdMark.style.left = `${Math.round(parseFloat(thresholdSlider.value) * 100)}%`;
pollStatus();
setInterval(pollStatus, 250);
