const startBtn = document.getElementById("startBtn");                // Green Start button.
const stopBtn = document.getElementById("stopBtn");                  // Red Stop button.
const liveDot = document.getElementById("liveDot");                  // Glowing live dot in top bar.
const modelBadge = document.getElementById("modelBadge");            // Model readiness badge in top bar.
const alertBanner = document.getElementById("alertBanner");          // Error and RTSP reconnect banner.

const videoStream = document.getElementById("videoStream");          // MJPEG <img> stream element.
const videoPlaceholder = document.getElementById("videoPlaceholder");  // Stopped placeholder box.
const resolutionTag = document.getElementById("resolutionTag");      // Resolution text above video.
const sourceTag = document.getElementById("sourceTag");              // Masked camera source text above video.

const statusCard = document.getElementById("statusCard");            // Big color-coded inspection card.
const statusLabel = document.getElementById("statusLabel");          // Main status text (CHECK OBJECT / CLEAR / NOT SURE / STOPPED).
const statusObject = document.getElementById("statusObject");        // Object category pill (e.g. GAS CYLINDER, TYRE).
const statusScore = document.getElementById("statusScore");          // Latest CLIP confidence readout.
const scoreFill = document.getElementById("scoreFill");              // Confidence bar fill element.
const thresholdMark = document.getElementById("thresholdMark");      // White vertical marker for Minimum Score.

const operatorBar = document.getElementById("operatorBar");          // Quick Confirm / Dismiss panel for latest pending alert.
const pendingAlertText = document.getElementById("pendingAlertText");  // Text naming the latest pending alert.
const confirmLatestBtn = document.getElementById("confirmLatestBtn");  // Quick Confirm button in status panel.
const dismissLatestBtn = document.getElementById("dismissLatestBtn");  // Quick Dismiss button in status panel.

const cameraFpsEl = document.getElementById("cameraFps");            // Camera FPS metric readout.
const streamFpsEl = document.getElementById("streamFps");            // Stream FPS metric readout.
const modelMsEl = document.getElementById("modelMs");                // Model Check ms metric readout.
const cameraStatusEl = document.getElementById("cameraStatus");      // Camera Status text tile.
const deviceLabel = document.getElementById("deviceLabel");          // Compute hardware label (CPU or GPU).

const sourceInput = document.getElementById("sourceInput");          // Camera Source input field.
const thresholdSlider = document.getElementById("thresholdSlider");  // Minimum Score range slider.
const thresholdValue = document.getElementById("thresholdValue");    // Numeric slider value readout.

const historyBody = document.getElementById("historyBody");          // Alert history table body.
const historyCount = document.getElementById("historyCount");        // Total alert count span.
const pendingCount = document.getElementById("pendingCount");        // Pending review count span.

const snapshotModal = document.getElementById("snapshotModal");      // Full-size snapshot preview backdrop.
const modalImage = document.getElementById("modalImage");            // Full-size snapshot <img> element.
const modalCaption = document.getElementById("modalCaption");        // Caption below enlarged snapshot.
const closeModalBtn = document.getElementById("closeModalBtn");      // Modal Close button.

let streamActive = false;       // Tracks whether browser <img> is currently streaming /video_feed.
let lastHistoryKey = "";        // Fingerprints history rows + operator choices so table updates only when changed.
let latestPendingAlertId = "";  // Stores alert ID currently shown in the quick operator review bar.

function applyStatusCardStyle(status) {  // Applies red, green, yellow, or slate theme to the big status card.
  statusCard.classList.remove("state-check", "state-clear", "state-not-sure", "state-stopped");  // Remove previous state class.
  if (status === "CHECK OBJECT") {       // Hazard object confirmed after 5 matching checks.
    statusCard.classList.add("state-check");     // Red alert card.
  } else if (status === "CLEAR") {       // Normal metal scrap or empty background.
    statusCard.classList.add("state-clear");     // Green clear card.
  } else if (status === "NOT SURE") {    // Below minimum score or waiting for 5-check confirmation.
    statusCard.classList.add("state-not-sure");  // Yellow uncertain card.
  } else {                               // Camera stopped.
    statusCard.classList.add("state-stopped");   // Dark slate stopped card.
  }                                      // End status class check.
}                                        // End applyStatusCardStyle().

function showVideoFeed(running) {        // Connects or disconnects /video_feed MJPEG stream cleanly.
  if (running && !streamActive) {        // Camera started -> open MJPEG stream.
    streamActive = true;                 // Mark active.
    videoStream.src = `/video_feed?t=${Date.now()}`;  // Cache-busted URL ensures a fresh stream connection.
    videoStream.classList.remove("hidden");           // Show live video image.
    videoPlaceholder.classList.add("hidden");         // Hide stopped screen.
  } else if (!running && streamActive) { // Camera stopped -> close MJPEG stream immediately.
    streamActive = false;                // Mark inactive.
    videoStream.src = "";                // Empty src stops browser HTTP streaming immediately.
    videoStream.classList.add("hidden");              // Hide video element.
    videoPlaceholder.classList.remove("hidden");      // Show stopped screen.
  }                                      // End running toggle.
}                                        // End showVideoFeed().

async function submitDecision(alertId, choice) {  // Sends operator Confirm or Dismiss decision to backend.
  if (!alertId) {                        // Guard against empty alert ID.
    return;                              // Exit early.
  }                                      // End guard.
  try {                                  // Call FastAPI decision endpoint.
    const res = await fetch(`/api/alerts/${encodeURIComponent(alertId)}/decision`, {  // POST /api/alerts/{id}/decision.
      method: "POST",                    // HTTP POST method.
      headers: { "Content-Type": "application/json" },  // JSON request body.
      body: JSON.stringify({ choice }),  // Payload: {"choice": "Confirmed"} or {"choice": "Dismissed"}.
    });                                  // End fetch.
    if (res.ok) {                        // Decision saved to disk successfully.
      updateUI(await res.json());        // Immediately refresh UI and table badges.
    }                                    // End response check.
  } catch (err) {                        // Show banner if request fails.
    alertBanner.textContent = `Could not save operator choice: ${err}`;  // Display error text.
    alertBanner.classList.remove("hidden", "warn");  // Reveal red alert banner.
  }                                      // End try/catch.
}                                        // End submitDecision().

function updateOperatorBar(history) {    // Shows quick Confirm/Dismiss bar whenever any alert is still Pending.
  const pendingRow = history.find((r) => (r.operator_choice || "Pending") === "Pending");  // Find newest Pending alert.
  if (!pendingRow) {                     // No alerts awaiting operator review.
    latestPendingAlertId = "";           // Clear pending ID.
    operatorBar.classList.add("hidden"); // Hide quick review bar.
    return;                              // Exit early.
  }                                      // End no-pending check.

  latestPendingAlertId = pendingRow.id;  // Remember ID for Confirm/Dismiss click handlers.
  pendingAlertText.textContent = `${pendingRow.label} (${pendingRow.score_pct}) at ${pendingRow.time}`;  // Show alert summary.
  operatorBar.classList.remove("hidden");  // Show quick review bar.
}                                        // End updateOperatorBar().

function renderHistory(history) {        // Renders alert rows, thumbnails, choices, and Confirm/Dismiss buttons.
  const pendingTotal = history.filter((r) => (r.operator_choice || "Pending") === "Pending").length;  // Count Pending alerts.
  historyCount.textContent = String(history.length);  // Update total alert count.
  pendingCount.textContent = String(pendingTotal);    // Update pending alert count.

  // Include operator_choice in key so clicking Confirm or Dismiss immediately re-renders the row badge.
  const key = history.map((r) => `${r.id}:${r.operator_choice}:${r.decision_time}`).join("|");  // Fingerprint list state.
  if (key === lastHistoryKey) {          // Nothing changed since last poll.
    return;                              // Skip DOM rebuild.
  }                                      // End unchanged check.
  lastHistoryKey = key;                  // Store new fingerprint.

  historyBody.innerHTML = "";            // Clear existing rows.
  if (!history.length) {                 // Show empty message when zero alerts saved.
    const tr = document.createElement("tr");          // Create empty row.
    const td = document.createElement("td");          // Create spanning cell.
    td.colSpan = 7;                      // Span all 7 columns.
    td.className = "empty-row";          // Centered muted text style.
    td.textContent = "No CHECK OBJECT alerts saved yet.";  // Empty-state message.
    tr.appendChild(td);                  // Append cell.
    historyBody.appendChild(tr);         // Append row.
    return;                              // Exit early.
  }                                      // End empty history check.

  for (const row of history) {           // Build one table row per saved alert.
    const tr = document.createElement("tr");          // Create row element.

    const thumbTd = document.createElement("td");     // Column 1: snapshot thumbnail.
    const thumbBtn = document.createElement("button");  // Button wrapper to enlarge snapshot on click.
    thumbBtn.type = "button";            // Non-submit button.
    thumbBtn.className = "thumb-btn";    // Thumbnail frame style.
    thumbBtn.title = "Click to enlarge snapshot";     // Hover tooltip.
    const img = document.createElement("img");        // Thumbnail <img>.
    img.className = "thumb-img";         // 96x54 thumbnail size.
    img.src = row.snapshot_url;          // Fetch JPEG from /snapshots/<filename>.
    img.alt = `${row.label} snapshot at ${row.time}`; // Alt text.
    thumbBtn.appendChild(img);           // Place image inside button.
    thumbBtn.addEventListener("click", () => {        // Open full-size modal on click.
      modalImage.src = row.snapshot_url;              // Load full-resolution snapshot.
      const choiceText = row.operator_choice || "Pending";  // Read current choice.
      modalCaption.textContent = `${row.time} — ${row.label} (${row.score_pct}) — Choice: ${choiceText} — ${row.source}`;  // Set modal caption.
      snapshotModal.classList.remove("hidden");       // Show modal popup.
    });                                  // End thumbnail click listener.
    thumbTd.appendChild(thumbBtn);       // Add thumbnail button to cell.

    const timeTd = document.createElement("td");      // Column 2: alert timestamp.
    timeTd.textContent = row.time;       // Set date/time text.

    const labelTd = document.createElement("td");     // Column 3: alert object label.
    const alertBadge = document.createElement("span");  // Red pill badge.
    alertBadge.className = "alert-badge";             // Red alert badge class.
    alertBadge.textContent = row.label;  // Object name (GAS CYLINDER / TYRE / SEALED CONTAINER).
    labelTd.appendChild(alertBadge);     // Append badge.

    const scoreTd = document.createElement("td");     // Column 4: model score %.
    scoreTd.textContent = row.score_pct; // Set formatted percentage.

    const choiceTd = document.createElement("td");    // Column 5: operator choice badge + time.
    const choice = row.operator_choice || "Pending";  // Default to Pending.
    const choiceBadge = document.createElement("span");  // Choice pill badge.
    choiceBadge.className = `choice-badge choice-${choice.toLowerCase()}`;  // Color class by Pending/Confirmed/Dismissed.
    choiceBadge.textContent = choice;    // Badge text.
    choiceTd.appendChild(choiceBadge);   // Append choice badge.
    if (row.decision_time) {             // Show timestamp if operator already decided.
      const dtSpan = document.createElement("span");  // Small subtitle span.
      dtSpan.className = "choice-time";  // Muted timestamp style.
      dtSpan.textContent = row.decision_time;         // Decision date/time.
      choiceTd.appendChild(dtSpan);      // Append timestamp below badge.
    }                                    // End decision_time check.

    const actionsTd = document.createElement("td");   // Column 6: Confirm and Dismiss buttons.
    const actionWrap = document.createElement("div"); // Flex container for row buttons.
    actionWrap.className = "row-actions";             // Horizontal layout.

    const confirmBtn = document.createElement("button");  // Confirm button for this alert row.
    confirmBtn.type = "button";          // Non-submit button.
    confirmBtn.className = "btn btn-confirm btn-sm";  // Compact green button.
    confirmBtn.textContent = "Confirm";  // Button text.
    confirmBtn.disabled = choice === "Confirmed";     // Disable if already Confirmed.
    confirmBtn.addEventListener("click", () => submitDecision(row.id, "Confirmed"));  // Save Confirmed choice.

    const dismissBtn = document.createElement("button");  // Dismiss button for this alert row.
    dismissBtn.type = "button";          // Non-submit button.
    dismissBtn.className = "btn btn-dismiss btn-sm";  // Compact slate button.
    dismissBtn.textContent = "Dismiss";  // Button text.
    dismissBtn.disabled = choice === "Dismissed";     // Disable if already Dismissed.
    dismissBtn.addEventListener("click", () => submitDecision(row.id, "Dismissed"));  // Save Dismissed choice.

    actionWrap.append(confirmBtn, dismissBtn);        // Add both buttons to container.
    actionsTd.appendChild(actionWrap);   // Add container to Actions cell.

    const sourceTd = document.createElement("td");    // Column 7: masked camera source.
    sourceTd.textContent = row.source;   // Masked camera index or rtsp://*** link.

    tr.append(thumbTd, timeTd, labelTd, scoreTd, choiceTd, actionsTd, sourceTd);  // Append all 7 cells.
    historyBody.appendChild(tr);         // Append row to table body.
  }                                      // End row loop.
}                                        // End renderHistory().

function updateUI(data) {                // Refreshes all UI controls, status card, metrics, and history from backend JSON.
  startBtn.disabled = data.running;      // Disable Start when already live.
  stopBtn.disabled = !data.running;      // Disable Stop when already stopped.
  sourceInput.disabled = data.running;   // Lock camera source input while live.
  liveDot.classList.toggle("live", Boolean(data.running));  // Glow header dot green when running.

  modelBadge.textContent = `Model: ${data.model_status}`;   // Update top-right model status pill.
  deviceLabel.textContent = data.device || "Unknown";       // Update CPU or NVIDIA GPU label.

  resolutionTag.textContent = `Resolution: ${data.resolution || "-"}`;    // Update video resolution tag.
  sourceTag.textContent = `Source: ${data.camera_source_masked || "-"}`;  // Update masked camera source tag.

  const errorText = data.model_error || data.camera_error;  // Check for fatal camera or model errors.
  if (errorText) {                       // Display red error banner.
    alertBanner.textContent = errorText;                    // Set error text.
    alertBanner.classList.remove("hidden", "warn");         // Show red alert styling.
  } else if (data.camera_status && data.camera_status.includes("Reconnecting")) {  // RTSP reconnect in progress.
    alertBanner.textContent = data.camera_status;           // Show reconnect attempt text.
    alertBanner.classList.remove("hidden");                 // Reveal banner.
    alertBanner.classList.add("warn");                      // Use yellow warning style.
  } else {                               // Everything healthy.
    alertBanner.classList.add("hidden");                    // Hide alert banner.
  }                                      // End banner check.

  const currentStatus = data.status || "STOPPED";           // Read high-level status string.
  applyStatusCardStyle(currentStatus);   // Apply red/green/yellow/slate card color.
  statusLabel.textContent = currentStatus;                  // Display CHECK OBJECT / CLEAR / NOT SURE / STOPPED.

  if (data.object_name && (currentStatus === "CHECK OBJECT" || currentStatus === "CLEAR")) {  // Show object name when confirmed.
    statusObject.textContent = data.object_name;            // e.g. GAS CYLINDER or NORMAL METAL SCRAP.
    statusObject.classList.remove("hidden");                // Reveal object pill.
  } else {                               // Hide object pill for NOT SURE or STOPPED.
    statusObject.textContent = "";       // Clear text.
    statusObject.classList.add("hidden");                   // Hide pill.
  }                                      // End object name toggle.

  const pct = Math.round((data.score || 0) * 100);          // Convert score to percentage.
  statusScore.textContent = data.running ? `Model Score: ${pct}%` : "Press Start to begin";  // Update score text.
  scoreFill.style.width = data.running ? `${pct}%` : "0%";  // Update score progress bar width.

  cameraFpsEl.textContent = Number(data.camera_fps || 0).toFixed(1);      // Update Camera FPS tile.
  streamFpsEl.textContent = Number(data.stream_fps || 0).toFixed(1);      // Update Stream FPS tile.
  modelMsEl.textContent = `${Number(data.model_ms || 0).toFixed(0)} ms`;  // Update Model Check ms tile.
  cameraStatusEl.textContent = data.camera_status || "Stopped";           // Update Camera Status tile.

  showVideoFeed(Boolean(data.running));  // Connect or disconnect MJPEG video stream.
  const history = data.history || [];    // Read saved alert history array.
  updateOperatorBar(history);            // Show or hide quick Confirm/Dismiss bar.
  renderHistory(history);                // Update alert history table if changed.
}                                        // End updateUI().

async function pollStatus() {            // Polls backend /api/status every 250 ms.
  try {                                  // Ignore transient errors while server restarts.
    const res = await fetch("/api/status", { cache: "no-store" });  // Request uncached live JSON.
    if (res.ok) {                        // HTTP 200 OK.
      updateUI(await res.json());        // Refresh dashboard UI.
    }                                    // End ok check.
  } catch {                              // Silently ignore network hiccups during polling.
  }                                      // End try/catch.
}                                        // End pollStatus().

startBtn.addEventListener("click", async () => {  // Handles Start button clicks.
  startBtn.disabled = true;              // Prevent double-clicks.
  try {                                  // Send POST /api/start.
    const res = await fetch("/api/start", {                 // Start endpoint.
      method: "POST",                    // HTTP POST.
      headers: { "Content-Type": "application/json" },      // JSON header.
      body: JSON.stringify({             // Send camera source and slider threshold.
        source: sourceInput.value,       // Text from Camera Source input.
        threshold: parseFloat(thresholdSlider.value),       // Current slider value.
      }),                                // End body.
    });                                  // End fetch.
    if (!res.ok) {                       // Validation error (e.g. blank camera source).
      const err = await res.json();      // Parse detail message.
      alertBanner.textContent = err.detail || "Could not start camera.";  // Show error.
      alertBanner.classList.remove("hidden", "warn");       // Red alert styling.
      startBtn.disabled = false;         // Re-enable Start button.
      return;                            // Exit handler.
    }                                    // End error check.
    updateUI(await res.json());          // Start stream and update UI immediately.
  } catch (err) {                        // Server unreachable.
    alertBanner.textContent = `Server request failed: ${err}`;  // Display failure message.
    alertBanner.classList.remove("hidden", "warn");         // Red alert styling.
    startBtn.disabled = false;           // Re-enable Start button.
  }                                      // End try/catch.
});                                      // End Start listener.

stopBtn.addEventListener("click", async () => {   // Handles Stop button clicks.
  stopBtn.disabled = true;               // Prevent double-clicks.
  try {                                  // Send POST /api/stop.
    const res = await fetch("/api/stop", { method: "POST" });  // Stop endpoint.
    if (res.ok) {                        // Stopped cleanly.
      updateUI(await res.json());        // Close video stream and show STOPPED card.
    }                                    // End ok check.
  } finally {                            // Sync final status afterward.
    await pollStatus();                  // Poll fresh backend status.
  }                                      // End try/finally.
});                                      // End Stop listener.

confirmLatestBtn.addEventListener("click", () => submitDecision(latestPendingAlertId, "Confirmed"));  // Quick Confirm button handler.
dismissLatestBtn.addEventListener("click", () => submitDecision(latestPendingAlertId, "Dismissed"));  // Quick Dismiss button handler.

thresholdSlider.addEventListener("input", async () => {  // Updates Minimum Score live while dragging slider.
  const val = parseFloat(thresholdSlider.value);         // Read decimal slider value (0.50-0.95).
  thresholdValue.textContent = val.toFixed(2);           // Update numeric slider label.
  thresholdMark.style.left = `${Math.round(val * 100)}%`;  // Move white marker on status bar.

  await fetch("/api/settings", {         // Send updated threshold to backend.
    method: "POST",                      // HTTP POST.
    headers: { "Content-Type": "application/json" },     // JSON header.
    body: JSON.stringify({ threshold: val }),            // Updated threshold payload.
  }).catch(() => {});                    // Ignore transient drag errors.
});                                      // End slider listener.

closeModalBtn.addEventListener("click", () => {  // Closes snapshot preview modal via Close button.
  snapshotModal.classList.add("hidden");         // Hide modal.
  modalImage.src = "";                           // Clear image src.
});                                              // End Close button listener.

snapshotModal.addEventListener("click", (ev) => {  // Closes modal when clicking outside dialog card.
  if (ev.target === snapshotModal) {     // Clicked directly on dark backdrop.
    snapshotModal.classList.add("hidden");       // Hide modal.
    modalImage.src = "";                         // Clear image src.
  }                                      // End backdrop check.
});                                      // End backdrop listener.

thresholdMark.style.left = `${Math.round(parseFloat(thresholdSlider.value) * 100)}%`;  // Set initial threshold marker position.
pollStatus();                            // Fetch initial backend state right away.
setInterval(pollStatus, 250);            // Poll every 250 ms for live updates.
