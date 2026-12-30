const startBtn = document.getElementById("startBtn");              // Reference to the green Start button.
const stopBtn = document.getElementById("stopBtn");                // Reference to the red Stop button.
const liveDot = document.getElementById("liveDot");                // Reference to the glowing header status circle.
const modelBadge = document.getElementById("modelBadge");          // Reference to the top-right model status pill.
const alertBanner = document.getElementById("alertBanner");        // Reference to the error/reconnect alert bar.

const videoStream = document.getElementById("videoStream");        // Reference to the <img> element showing MJPEG video.
const videoPlaceholder = document.getElementById("videoPlaceholder");  // Reference to the "CAMERA STOPPED" overlay box.
const resolutionTag = document.getElementById("resolutionTag");    // Reference to the Resolution text tag above video.
const sourceTag = document.getElementById("sourceTag");            // Reference to the masked Source text tag above video.

const statusCard = document.getElementById("statusCard");          // Reference to the big color-coded result card.
const statusLabel = document.getElementById("statusLabel");        // Reference to the huge result headline text.
const statusScore = document.getElementById("statusScore");        // Reference to the "Model Score: XX%" text.
const scoreFill = document.getElementById("scoreFill");            // Reference to the horizontal confidence progress bar.
const thresholdMark = document.getElementById("thresholdMark");    // Reference to the white threshold tick on the bar.

const cameraFpsEl = document.getElementById("cameraFps");          // Reference to the Camera FPS tile value.
const streamFpsEl = document.getElementById("streamFps");          // Reference to the Stream FPS tile value.
const modelMsEl = document.getElementById("modelMs");              // Reference to the Model Check (ms) tile value.
const cameraStatusEl = document.getElementById("cameraStatus");    // Reference to the Camera Status tile text.
const deviceLabel = document.getElementById("deviceLabel");        // Reference to the Compute device (CPU/GPU) text.

const sourceInput = document.getElementById("sourceInput");        // Reference to the Camera Source text input.
const thresholdSlider = document.getElementById("thresholdSlider");  // Reference to the Minimum Score range slider.
const thresholdValue = document.getElementById("thresholdValue");  // Reference to the numeric slider readout.

const historyBody = document.getElementById("historyBody");        // Reference to the <tbody> of the detection history table.
const historyCount = document.getElementById("historyCount");      // Reference to the saved snapshot counter text.

const snapshotModal = document.getElementById("snapshotModal");    // Reference to the full-size snapshot modal backdrop.
const modalImage = document.getElementById("modalImage");          // Reference to the <img> inside the modal popup.
const modalCaption = document.getElementById("modalCaption");      // Reference to the caption text inside the modal popup.
const closeModalBtn = document.getElementById("closeModalBtn");    // Reference to the modal's Close button.

let streamActive = false;  // Tracks whether the browser <img> is currently connected to /video_feed.
let lastHistoryKey = "";   // Stores last rendered snapshot filenames to avoid rebuilding the table unnecessarily.

function applyStatusCardStyle(label) {  // Switches the big status card color theme based on the detection label.
  statusCard.classList.remove("state-iron", "state-not-iron", "state-not-sure", "state-stopped");  // Remove old color class.
  if (label === "IRON / STEEL") {       // When confirmed IRON / STEEL,
    statusCard.classList.add("state-iron");      // Apply green theme.
  } else if (label === "NOT IRON") {    // When confirmed NOT IRON,
    statusCard.classList.add("state-not-iron");  // Apply red theme.
  } else if (label === "NOT SURE") {    // When uncertain or waiting for streak,
    statusCard.classList.add("state-not-sure");  // Apply yellow theme.
  } else {                              // When stopped or idle,
    statusCard.classList.add("state-stopped");   // Apply dark slate theme.
  }                                     // End label color check.
}                                       // End applyStatusCardStyle().

function showVideoFeed(running) {       // Connects or disconnects the browser MJPEG <img> stream cleanly.
  if (running && !streamActive) {       // If backend started running and stream is not connected yet,
    streamActive = true;                // Mark stream active.
    videoStream.src = `/video_feed?t=${Date.now()}`;  // Attach MJPEG URL with timestamp so browser opens a fresh stream.
    videoStream.classList.remove("hidden");           // Reveal the live video image.
    videoPlaceholder.classList.add("hidden");         // Hide the stopped placeholder box.
  } else if (!running && streamActive) {              // If backend stopped while stream was active,
    streamActive = false;               // Mark stream inactive.
    videoStream.src = "";               // Clear src so browser immediately closes the MJPEG HTTP connection.
    videoStream.classList.add("hidden");              // Hide the video element.
    videoPlaceholder.classList.remove("hidden");      // Show the "CAMERA STOPPED" placeholder box.
  }                                     // End running state toggle.
}                                       // End showVideoFeed().

function renderHistory(history) {       // Renders confirmed IRON / STEEL rows and thumbnails into the history table.
  historyCount.textContent = String(history.length);  // Update total count shown in the history header.
  const key = history.map((r) => r.filename).join("|");  // Build quick fingerprint of current snapshot filenames.
  if (key === lastHistoryKey) {         // If no new snapshot was added since last poll,
    return;                             // Skip DOM rebuild so clicks and hovers stay smooth.
  }                                     // End unchanged check.
  lastHistoryKey = key;                 // Save new fingerprint.

  historyBody.innerHTML = "";           // Clear existing table rows before rendering updated list.
  if (!history.length) {                // If zero snapshots exist yet,
    const tr = document.createElement("tr");            // Create empty-state table row.
    const td = document.createElement("td");            // Create single cell.
    td.colSpan = 5;                     // Span across all 5 table columns.
    td.className = "empty-row";         // Apply centered muted styling.
    td.textContent = "No confirmed IRON / STEEL snapshots saved yet.";  // Set empty-state message.
    tr.appendChild(td);                 // Add cell to row.
    historyBody.appendChild(tr);        // Add row to table body.
    return;                             // Exit early.
  }                                     // End empty history check.

  for (const row of history) {          // Loop over every confirmed detection (newest first).
    const tr = document.createElement("tr");            // Create a new table row for this detection.

    const thumbTd = document.createElement("td");       // Create cell for clickable thumbnail image.
    const thumbBtn = document.createElement("button");  // Wrap thumbnail in a button for keyboard/mouse click support.
    thumbBtn.type = "button";           // Prevent accidental form submission behavior.
    thumbBtn.className = "thumb-btn";   // Style thumbnail frame.
    thumbBtn.title = "Click to enlarge snapshot";       // Tooltip shown on hover.
    const img = document.createElement("img");          // Create thumbnail <img> element.
    img.className = "thumb-img";        // Size thumbnail to 96x54.
    img.src = row.snapshot_url;         // Point directly to FastAPI /snapshots/<filename> JPEG route.
    img.alt = `Snapshot at ${row.time}`;                // Accessible alt description.
    thumbBtn.appendChild(img);          // Place <img> inside button.
    thumbBtn.addEventListener("click", () => {          // Open full-size preview modal when thumbnail is clicked.
      modalImage.src = row.snapshot_url;                // Load full-resolution JPEG in modal.
      modalCaption.textContent = `${row.time} — ${row.result} (${row.score_pct}) — ${row.source}`;  // Set modal caption text.
      snapshotModal.classList.remove("hidden");         // Reveal modal popup.
    });                                 // End thumbnail click handler.
    thumbTd.appendChild(thumbBtn);      // Add thumbnail button into first table cell.

    const timeTd = document.createElement("td");        // Create cell for timestamp.
    timeTd.textContent = row.time;      // Insert formatted date and time string.

    const resultTd = document.createElement("td");      // Create cell for confirmed result badge.
    const badge = document.createElement("span");       // Create pill badge element.
    badge.className = "result-badge";   // Apply green badge styling.
    badge.textContent = row.result;     // Insert "IRON / STEEL".
    resultTd.appendChild(badge);        // Add badge into cell.

    const scoreTd = document.createElement("td");       // Create cell for score percentage.
    scoreTd.textContent = row.score_pct;                // Insert formatted score (e.g. "84%").

    const sourceTd = document.createElement("td");      // Create cell for masked camera source.
    sourceTd.textContent = row.source;  // Insert masked source (no RTSP password).

    tr.append(thumbTd, timeTd, resultTd, scoreTd, sourceTd);  // Append all 5 cells into the row.
    historyBody.appendChild(tr);        // Append row into the table body.
  }                                     // End history row loop.
}                                       // End renderHistory().

function updateUI(data) {               // Refreshes every dashboard control, card, metric, and table from /api/status JSON.
  startBtn.disabled = data.running;     // Disable Start while camera is already running.
  stopBtn.disabled = !data.running;     // Disable Stop when camera is already stopped.
  sourceInput.disabled = data.running;  // Lock camera source input while live.
  liveDot.classList.toggle("live", Boolean(data.running));  // Glow header dot green when live.

  modelBadge.textContent = `Model: ${data.model_status}`;   // Update top-right CLIP model status pill.
  deviceLabel.textContent = data.device || "Unknown";       // Display CPU or NVIDIA GPU name.

  resolutionTag.textContent = `Resolution: ${data.resolution || "-"}`;          // Update video resolution tag.
  sourceTag.textContent = `Source: ${data.camera_source_masked || "-"}`;        // Update masked camera source tag.

  const errorText = data.model_error || data.camera_error;  // Check if any fatal model or camera error exists.
  if (errorText) {                      // If there is an error,
    alertBanner.textContent = errorText;                    // Display error message in alert banner.
    alertBanner.classList.remove("hidden", "warn");         // Show red error style.
  } else if (data.camera_status && data.camera_status.includes("Reconnecting")) {  // If RTSP is reconnecting,
    alertBanner.textContent = data.camera_status;           // Display reconnect attempt message.
    alertBanner.classList.remove("hidden");                 // Reveal banner.
    alertBanner.classList.add("warn");                      // Use amber warning style instead of red.
  } else {                              // Otherwise no errors or reconnects,
    alertBanner.classList.add("hidden");                    // Hide alert banner.
  }                                     // End alert banner logic.

  applyStatusCardStyle(data.label);     // Color status card green, red, yellow, or slate.
  statusLabel.textContent = data.label; // Display large result text.

  const pct = Math.round((data.score || 0) * 100);          // Convert 0.0-1.0 score to whole percent.
  statusScore.textContent = data.running ? `Model Score: ${pct}%` : "Press Start to begin";  // Update score text.
  scoreFill.style.width = data.running ? `${pct}%` : "0%";  // Resize progress bar fill width.

  cameraFpsEl.textContent = Number(data.camera_fps || 0).toFixed(1);  // Format Camera FPS to 1 decimal place.
  streamFpsEl.textContent = Number(data.stream_fps || 0).toFixed(1);  // Format Stream FPS to 1 decimal place.
  modelMsEl.textContent = `${Number(data.model_ms || 0).toFixed(0)} ms`;  // Format model check latency in ms.
  cameraStatusEl.textContent = data.camera_status || "Stopped";           // Update Camera Status tile text.

  showVideoFeed(Boolean(data.running)); // Connect or disconnect MJPEG video stream.
  renderHistory(data.history || []);    // Update history table if new snapshots were saved.
}                                       // End updateUI().

async function pollStatus() {           // Fetches latest backend state every 250 ms.
  try {                                 // Catch network hiccups during startup/shutdown silently.
    const res = await fetch("/api/status", { cache: "no-store" });  // Request uncached live status JSON.
    if (res.ok) {                       // If server returned HTTP 200,
      const data = await res.json();    // Parse JSON payload.
      updateUI(data);                   // Refresh dashboard UI.
    }                                   // End status 200 check.
  } catch {                             // Ignore transient errors while server restarts.
  }                                     // End try/catch.
}                                       // End pollStatus().

startBtn.addEventListener("click", async () => {  // Handler when user clicks the green Start button.
  startBtn.disabled = true;             // Prevent double-clicks while request is in flight.
  try {                                 // Send Start request to FastAPI backend.
    const res = await fetch("/api/start", {                 // Call POST /api/start.
      method: "POST",                   // HTTP POST method.
      headers: { "Content-Type": "application/json" },      // Send JSON payload.
      body: JSON.stringify({            // Serialize camera source and minimum score slider value.
        source: sourceInput.value,      // Text from Camera Source input.
        threshold: parseFloat(thresholdSlider.value),       // Numeric threshold from slider.
      }),                               // End JSON body.
    });                                 // End fetch call.
    if (!res.ok) {                      // If backend rejected request (e.g. empty camera source),
      const err = await res.json();     // Parse FastAPI error detail.
      alertBanner.textContent = err.detail || "Could not start camera.";  // Show error banner.
      alertBanner.classList.remove("hidden", "warn");       // Reveal red error styling.
      startBtn.disabled = false;        // Re-enable Start button so user can fix input.
      return;                           // Exit click handler.
    }                                   // End error response check.
    const data = await res.json();      // Parse returned running status JSON.
    updateUI(data);                     // Immediately connect MJPEG stream and update UI.
  } catch (err) {                       // Handle network/server unreachable error.
    alertBanner.textContent = `Server request failed: ${err}`;  // Show network failure message.
    alertBanner.classList.remove("hidden", "warn");         // Reveal red alert banner.
    startBtn.disabled = false;          // Re-enable Start button.
  }                                     // End try/catch.
});                                     // End Start button listener.

stopBtn.addEventListener("click", async () => {   // Handler when user clicks the red Stop button.
  stopBtn.disabled = true;              // Prevent double-clicks while stopping.
  try {                                 // Tell backend to release camera and stop threads.
    const res = await fetch("/api/stop", { method: "POST" });  // Call POST /api/stop.
    if (res.ok) {                       // If server returned HTTP 200,
      updateUI(await res.json());       // Disconnect video stream and reset UI to STOPPED.
    }                                   // End response check.
  } finally {                           // Always sync latest backend state afterward.
    await pollStatus();                 // Fetch fresh status snapshot.
  }                                     // End try/finally.
});                                     // End Stop button listener.

thresholdSlider.addEventListener("input", async () => {  // Runs live whenever user drags Minimum Score slider.
  const val = parseFloat(thresholdSlider.value);         // Read current slider decimal (0.50 to 0.95).
  thresholdValue.textContent = val.toFixed(2);           // Update numeric readout beside slider.
  thresholdMark.style.left = `${Math.round(val * 100)}%`;  // Move white marker tick on status card bar.

  await fetch("/api/settings", {        // Push updated threshold to running backend immediately.
    method: "POST",                     // HTTP POST method.
    headers: { "Content-Type": "application/json" },     // JSON header.
    body: JSON.stringify({ threshold: val }),            // Send only updated threshold value.
  }).catch(() => {});                   // Ignore transient fetch errors while dragging quickly.
});                                     // End slider listener.

closeModalBtn.addEventListener("click", () => {  // Closes full-size snapshot preview when Close button is clicked.
  snapshotModal.classList.add("hidden");         // Hide modal overlay.
  modalImage.src = "";                           // Release modal image URL.
});                                              // End Close button listener.

snapshotModal.addEventListener("click", (ev) => {  // Closes modal when clicking the dark backdrop outside the card.
  if (ev.target === snapshotModal) {    // Check that click was on backdrop itself, not inside modal card.
    snapshotModal.classList.add("hidden");       // Hide modal overlay.
    modalImage.src = "";                         // Release modal image URL.
  }                                     // End backdrop target check.
});                                     // End modal backdrop click listener.

thresholdMark.style.left = `${Math.round(parseFloat(thresholdSlider.value) * 100)}%`;  // Position threshold tick on initial page load.
pollStatus();                           // Immediately fetch initial status when page opens.
setInterval(pollStatus, 250);           // Poll backend every 250 ms (4 times per second) for live updates.
