const confSlider = document.getElementById("conf-slider");
const iouSlider = document.getElementById("iou-slider");
const confValue = document.getElementById("conf-value");
const iouValue = document.getElementById("iou-value");
const modelBadge = document.getElementById("model-badge");
const engineText = document.getElementById("engine-text");
const viewTitle = document.getElementById("view-title");

const metricLatency = document.getElementById("metric-latency");
const metricFps = document.getElementById("metric-fps");
const metricCount = document.getElementById("metric-count");

const runHistory = [];

const VIEW_TITLES = {
  detection: "Waste Detection",
  history: "Run History",
  guide: "Sorting Guide",
  help: "Help & Resources",
};

// Sidebar navigation
document.querySelectorAll(".nav-item").forEach((item) => {
  item.addEventListener("click", () => {
    const target = item.dataset.view;
    document.querySelectorAll(".nav-item").forEach((n) => n.classList.remove("active"));
    document.querySelectorAll(".view-section").forEach((v) => v.classList.remove("active"));
    item.classList.add("active");
    document.getElementById(`view-${target}`).classList.add("active");
    viewTitle.textContent = VIEW_TITLES[target] || "Waste Detection";

    if (target !== "detection") {
      stopCamera();
    }
  });
});

confSlider.addEventListener("input", () => {
  confValue.textContent = Number(confSlider.value).toFixed(2);
});
iouSlider.addEventListener("input", () => {
  iouValue.textContent = Number(iouSlider.value).toFixed(2);
});

function updateTelemetry(latencyMs, fps, count) {
  metricLatency.textContent = `${Number(latencyMs).toFixed(1)} ms`;
  metricFps.textContent = `${Number(fps).toFixed(1)} FPS`;
  metricCount.textContent = String(count);
}

function recordRun(mode, filename, count, latencyMs, countsMap) {
  runHistory.unshift({
    time: new Date().toLocaleTimeString(),
    mode,
    filename,
    count,
    latencyMs: Number(latencyMs).toFixed(1),
    countsMap: countsMap || {},
  });
  renderHistory();
}

function renderHistory() {
  const listEl = document.getElementById("history-list");
  if (runHistory.length === 0) {
    listEl.className = "guidelines-list empty-state";
    listEl.textContent = "No image or video runs recorded in this session yet.";
    return;
  }
  listEl.className = "guidelines-list";
  listEl.innerHTML = runHistory
    .map((r) => {
      const breakdown = Object.entries(r.countsMap)
        .map(([k, v]) => `${k}: ${v}`)
        .join(", ");
      return `
        <div class="guide-card">
          <div class="guide-head">
            <span>[${r.mode}] ${r.filename}</span>
            <span class="guide-bin">${r.count} items · ${r.latencyMs} ms</span>
          </div>
          <p class="guide-text">${r.time}${breakdown ? " — " + breakdown : ""}</p>
        </div>
      `;
    })
    .join("");
}

document.getElementById("clear-history").addEventListener("click", () => {
  runHistory.length = 0;
  renderHistory();
});

function renderGuidelines(container, guidelines, emptyMessage) {
  if (!guidelines || guidelines.length === 0) {
    container.className = "guidelines-list empty-state";
    container.textContent = emptyMessage;
    return;
  }

  container.className = "guidelines-list";
  container.innerHTML = guidelines
    .map((g) => {
      const qty = g.count ?? g.detections ?? 0;
      return `
        <div class="guide-card" style="border-left-color: ${g.color_hex || "#ddf786"}">
          <div class="guide-head">
            <span>${g.category} (${qty})</span>
            <span class="guide-bin">${g.bin_type}</span>
          </div>
          <p class="guide-text">${g.handling}</p>
        </div>
      `;
    })
    .join("");
}

// Tabs
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => {
      b.classList.remove("active");
      b.setAttribute("aria-selected", "false");
    });
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));

    btn.classList.add("active");
    btn.setAttribute("aria-selected", "true");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");

    if (btn.dataset.tab !== "camera") {
      stopCamera();
    }
  });
});

// Load health & categories
async function initApp() {
  try {
    const [healthRes, catRes] = await Promise.all([
      fetch("/api/health"),
      fetch("/api/categories"),
    ]);
    const health = await healthRes.json();
    engineText.textContent = "Engine online";

    const helpInfo = document.getElementById("help-model-info");
    if (health.model_mode === "custom_6class") {
      modelBadge.className = "badge badge-ok";
      modelBadge.textContent = "Custom 6-Class YOLOv8";
      helpInfo.textContent = `Active weights: ${health.weights_source} (Custom 6-Class mode).`;
    } else {
      modelBadge.className = "badge badge-demo";
      modelBadge.textContent = "YOLOv8n COCO Demo Mode";
      helpInfo.textContent = `Active weights: ${health.weights_source} (COCO Demo Mode).`;
    }

    const catData = await catRes.json();
    const cardsEl = document.getElementById("category-cards");
    cardsEl.innerHTML = catData.classes
      .map((name) => {
        const info = catData.categories[name];
        return `
          <div class="cat-card" style="border-top-color: ${info.color_hex}">
            <h4>${name}</h4>
            <p><strong>Examples:</strong> ${info.examples}</p>
            <p><strong>Handling:</strong> ${info.handling}</p>
          </div>
        `;
      })
      .join("");
  } catch (err) {
    modelBadge.className = "badge badge-neutral";
    modelBadge.textContent = "Backend Offline";
    engineText.textContent = "Engine offline";
  }
}

// --- IMAGE UPLOAD ---
const imageInput = document.getElementById("image-input");
const imageDropzone = document.getElementById("image-dropzone");
const imageResult = document.getElementById("image-result");
const imagePreviewWrap = document.getElementById("image-preview-wrap");
const imageStatus = document.getElementById("image-status");
const imageGuidelines = document.getElementById("image-guidelines");
const imageDetWrap = document.getElementById("image-detections-wrap");
const imageDetBody = document.getElementById("image-det-body");

async function processImageFile(file) {
  if (!file) return;
  imageStatus.textContent = "Running YOLOv8 inference...";
  const form = new FormData();
  form.append("file", file);
  form.append("conf", confSlider.value);
  form.append("iou", iouSlider.value);

  try {
    const res = await fetch("/api/detect/image", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Detection failed");

    imageResult.src = data.annotated_image;
    imagePreviewWrap.classList.remove("hidden");
    updateTelemetry(data.inference_ms, data.fps_estimate, data.summary.total_items);
    imageStatus.textContent = `Processed ${file.name} (${data.image_width}x${data.image_height}) in ${data.inference_ms} ms.`;
    recordRun("Image", file.name, data.summary.total_items, data.inference_ms, data.summary.counts);

    renderGuidelines(
      imageGuidelines,
      data.summary.guidelines,
      "No waste items detected at the current confidence threshold. Try lowering confidence."
    );

    if (data.detections.length > 0) {
      imageDetWrap.classList.remove("hidden");
      imageDetBody.innerHTML = data.detections
        .map(
          (d) => `
          <tr>
            <td><strong style="color:${d.color_hex}">${d.category}</strong></td>
            <td>${(d.confidence * 100).toFixed(1)}%</td>
            <td>${d.bin_type}</td>
          </tr>
        `
        )
        .join("");
    } else {
      imageDetWrap.classList.add("hidden");
    }
  } catch (err) {
    imageStatus.textContent = `Error: ${err.message}`;
  }
}

imageInput.addEventListener("change", (e) => processImageFile(e.target.files[0]));
setupDropzone(imageDropzone, processImageFile);

// --- VIDEO UPLOAD ---
const videoInput = document.getElementById("video-input");
const videoDropzone = document.getElementById("video-dropzone");
const videoStride = document.getElementById("video-stride");
const videoStatus = document.getElementById("video-status");
const videoResultWrap = document.getElementById("video-result-wrap");
const videoPlayer = document.getElementById("video-player");
const videoDownload = document.getElementById("video-download");
const videoGuidelines = document.getElementById("video-guidelines");
const videoStatsGrid = document.getElementById("video-stats-grid");

async function processVideoFile(file) {
  if (!file) return;
  videoStatus.textContent = "Uploading and processing video frames with YOLOv8...";
  videoResultWrap.classList.add("hidden");

  const form = new FormData();
  form.append("file", file);
  form.append("conf", confSlider.value);
  form.append("iou", iouSlider.value);
  form.append("frame_stride", videoStride.value);

  try {
    const res = await fetch("/api/detect/video", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Video processing failed");

    videoPlayer.src = data.video_url;
    videoDownload.href = data.video_url;
    videoResultWrap.classList.remove("hidden");

    updateTelemetry(data.avg_inference_ms, data.processing_fps, data.total_detections);
    videoStatus.textContent = `Processed ${data.processed_frames}/${data.total_frames} frames at ${data.processing_fps} FPS.`;
    recordRun("Video", file.name, data.total_detections, data.avg_inference_ms, data.counts);

    videoStatsGrid.classList.remove("hidden");
    videoStatsGrid.innerHTML = `
      <div class="metric-box"><span class="metric-label">Frames</span><span class="metric-val">${data.processed_frames}/${data.total_frames}</span></div>
      <div class="metric-box"><span class="metric-label">Avg Latency</span><span class="metric-val">${data.avg_inference_ms} ms</span></div>
      <div class="metric-box"><span class="metric-label">Total Hits</span><span class="metric-val">${data.total_detections}</span></div>
    `;

    renderGuidelines(
      videoGuidelines,
      data.guidelines,
      "No waste items detected across the uploaded video."
    );
  } catch (err) {
    videoStatus.textContent = `Error: ${err.message}`;
  }
}

videoInput.addEventListener("change", (e) => processVideoFile(e.target.files[0]));
setupDropzone(videoDropzone, processVideoFile);

// --- LIVE CAMERA ---
const camStartBtn = document.getElementById("cam-start");
const camStopBtn = document.getElementById("cam-stop");
const camVideo = document.getElementById("cam-video");
const camCapture = document.getElementById("cam-capture");
const camOutput = document.getElementById("cam-output");
const camPlaceholder = document.getElementById("cam-placeholder");
const camStatus = document.getElementById("cam-status");
const camGuidelines = document.getElementById("cam-guidelines");

let camStream = null;
let camWs = null;
let camRunning = false;
let awaitingFrame = false;

function sendNextFrame() {
  if (!camRunning || !camWs || camWs.readyState !== WebSocket.OPEN || awaitingFrame) {
    return;
  }
  if (camVideo.videoWidth === 0 || camVideo.videoHeight === 0) {
    requestAnimationFrame(sendNextFrame);
    return;
  }

  const maxW = 640;
  const scale = Math.min(1, maxW / camVideo.videoWidth);
  camCapture.width = Math.round(camVideo.videoWidth * scale);
  camCapture.height = Math.round(camVideo.videoHeight * scale);
  const ctx = camCapture.getContext("2d");
  ctx.drawImage(camVideo, 0, 0, camCapture.width, camCapture.height);

  awaitingFrame = true;
  camWs.send(
    JSON.stringify({
      image: camCapture.toDataURL("image/jpeg", 0.75),
      conf: Number(confSlider.value),
      iou: Number(iouSlider.value),
    })
  );
}

async function startCamera() {
  try {
    camStatus.textContent = "Requesting camera access...";
    camStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "environment", width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });
    camVideo.srcObject = camStream;
    await camVideo.play();

    const wsProto = location.protocol === "https:" ? "wss" : "ws";
    camWs = new WebSocket(`${wsProto}://${location.host}/ws/camera`);

    camWs.onopen = () => {
      camRunning = true;
      awaitingFrame = false;
      camStartBtn.disabled = true;
      camStopBtn.disabled = false;
      camPlaceholder.classList.add("hidden");
      camOutput.classList.remove("hidden");
      camStatus.textContent = "Live YOLOv8 detection active.";
      sendNextFrame();
    };

    camWs.onmessage = (event) => {
      const data = JSON.parse(event.data);
      camOutput.src = data.annotated_image;
      updateTelemetry(data.inference_ms, data.fps_estimate, data.summary.total_items);
      renderGuidelines(
        camGuidelines,
        data.summary.guidelines,
        "No waste items detected in frame."
      );
      awaitingFrame = false;
      if (camRunning) {
        requestAnimationFrame(sendNextFrame);
      }
    };

    camWs.onerror = () => {
      camStatus.textContent = "WebSocket connection error.";
      stopCamera();
    };
  } catch (err) {
    camStatus.textContent = `Camera permission or device error: ${err.message}`;
    stopCamera();
  }
}

function stopCamera() {
  camRunning = false;
  awaitingFrame = false;
  if (camWs) {
    camWs.close();
    camWs = null;
  }
  if (camStream) {
    camStream.getTracks().forEach((t) => t.stop());
    camStream = null;
  }
  camStartBtn.disabled = false;
  camStopBtn.disabled = true;
  camOutput.classList.add("hidden");
  camPlaceholder.classList.remove("hidden");
  if (camStatus.textContent.startsWith("Live")) {
    camStatus.textContent = "Camera stopped.";
  }
}

camStartBtn.addEventListener("click", startCamera);
camStopBtn.addEventListener("click", stopCamera);

function setupDropzone(el, onFile) {
  el.addEventListener("dragover", (e) => {
    e.preventDefault();
    el.classList.add("dragover");
  });
  el.addEventListener("dragleave", () => el.classList.remove("dragover"));
  el.addEventListener("drop", (e) => {
    e.preventDefault();
    el.classList.remove("dragover");
    if (e.dataTransfer.files.length > 0) {
      onFile(e.dataTransfer.files[0]);
    }
  });
}

initApp();
