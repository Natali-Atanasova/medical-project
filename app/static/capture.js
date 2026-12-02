/* Live capture: camera preview, document frame, blur/light/motion checks, auto-capture. */
(function () {
  const $ = (id) => document.getElementById(id);
  const video = $("video");
  const overlay = $("overlay");
  const overlayCtx = overlay ? overlay.getContext("2d") : null;
  const guide = $("guide");
  const cameraEmpty = $("cameraEmpty");
  const statusEl = $("status");
  const startBtn = $("startBtn");
  const stopBtn = $("stopBtn");
  const switchBtn = $("switchBtn");
  const snapBtn = $("snapBtn");
  const autoEl = $("autoCapture");
  const fallback = $("fallbackFile");
  const metrics = { sharp: $("mSharp"), light: $("mLight"), motion: $("mMotion"), page: $("mPage") };

  const W = 320, H = 240;
  const work = document.createElement("canvas");
  work.width = W; work.height = H;
  const wctx = work.getContext("2d", { willReadFrequently: true });

  let stream = null;
  let timer = null;
  let prevGray = null;
  let goodFrames = 0;
  let busy = false;
  let facing = "environment";

  // ÐŸÑ€Ð°Ð³Ð¾Ð²Ðµ (Ð¿Ñ€Ð¸ 320x240). ÐŸÐ¾ÐºÐ°Ð·Ð°Ð½Ð¸ ÑÐ° Ð¸ Ð½Ð° ÐµÐºÑ€Ð°Ð½Ð°; Ð¿Ñ€Ð¸ Ð½ÑƒÐ¶Ð´Ð° ÑÐµ Ð½Ð°ÑÑ‚Ñ€Ð¾Ð¹Ð²Ð°Ñ‚.
  const SHARP_MIN = 42;       // Ð´Ð¸ÑÐ¿ÐµÑ€ÑÐ¸Ñ Ð½Ð° Ð›Ð°Ð¿Ð»Ð°ÑÐ¸Ð°Ð½
  const MOTION_MAX = 7.5;     // ÑÑ€ÐµÐ´Ð½Ð° Ñ€Ð°Ð·Ð»Ð¸ÐºÐ° Ð¼ÐµÐ¶Ð´Ñƒ ÐºÐ°Ð´Ñ€Ð¸Ñ‚Ðµ
  const BRIGHT_MIN = 65, BRIGHT_MAX = 240;
  const CONTRAST_MIN = 24;
  const PAGE_MIN = 0.12;      // Ð´ÑÐ» ÑÐ²ÐµÑ‚Ð»Ð¸ Ð¿Ð¸ÐºÑÐµÐ»Ð¸
  const GOOD_FRAMES = 5;

  function setStatus(text, kind) {
    if (!statusEl) return;
    statusEl.textContent = text;
    statusEl.className = "status " + (kind || "");
  }

  function setMetric(el, value, kind) {
    if (!el) return;
    el.innerHTML = value;
    el.className = "metric " + (kind || "");
  }

  function resizeOverlay() {
    if (!video || !overlay) return;
    const r = video.getBoundingClientRect();
    overlay.width = Math.max(1, Math.round(r.width));
    overlay.height = Math.max(1, Math.round(r.height));
  }

  function stopCamera() {
    if (timer) { clearInterval(timer); timer = null; }
    if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; }
    if (video) video.srcObject = null;
    if (cameraEmpty) cameraEmpty.style.display = "grid";
    if (startBtn) startBtn.disabled = false;
    if (stopBtn) stopBtn.disabled = true;
    if (switchBtn) switchBtn.disabled = true;
    if (snapBtn) snapBtn.disabled = true;
    if (overlayCtx) overlayCtx.clearRect(0, 0, overlay.width, overlay.height);
    if (guide) guide.classList.remove("good");
    setStatus("ÐšÐ°Ð¼ÐµÑ€Ð°Ñ‚Ð° Ðµ ÑÐ¿Ñ€ÑÐ½Ð°.", "");
    prevGray = null; goodFrames = 0;
  }

  async function startCamera() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setStatus("Ð‘Ñ€Ð°ÑƒÐ·ÑŠÑ€ÑŠÑ‚ Ð½Ðµ Ð´Ð°Ð²Ð° Ð´Ð¾ÑÑ‚ÑŠÐ¿ Ð´Ð¾ ÐºÐ°Ð¼ÐµÑ€Ð°. Ð˜Ð·Ð¿Ð¾Ð»Ð·Ð²Ð°Ð¹ â€žÐšÐ°Ñ‡Ð¸ ÑÐ½Ð¸Ð¼ÐºÐ°â€œ Ð¿Ð¾-Ð´Ð¾Ð»Ñƒ.", "bad");
      return;
    }
    stopCamera();
    setStatus("Ð—Ð°ÑÐ²ÐºÐ° Ð·Ð° ÐºÐ°Ð¼ÐµÑ€Ð°...", "");
    try {
      const primary = {
        audio: false,
        video: { facingMode: { ideal: facing }, width: { ideal: 1920 }, height: { ideal: 1080 } }
      };
      try {
        stream = await navigator.mediaDevices.getUserMedia(primary);
      } catch (e) {
        stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: true });
      }
      video.srcObject = stream;
      await video.play();
      if (cameraEmpty) cameraEmpty.style.display = "none";
      if (startBtn) startBtn.disabled = true;
      if (stopBtn) stopBtn.disabled = false;
      if (switchBtn) switchBtn.disabled = false;
      if (snapBtn) snapBtn.disabled = false;
      resizeOverlay();
      setStatus("ÐÐ°ÑÐ¾Ñ‡Ð¸ ÐºÐ°Ð¼ÐµÑ€Ð°Ñ‚Ð° ÐºÑŠÐ¼ Ð»Ð¸ÑÑ‚Ð°.", "");
      timer = setInterval(analyze, 160);
    } catch (e) {
      setStatus("ÐÑÐ¼Ð° Ð´Ð¾ÑÑ‚ÑŠÐ¿ Ð´Ð¾ ÐºÐ°Ð¼ÐµÑ€Ð°Ñ‚Ð°. ÐÐ° localhost/HTTPS Ð»Ð¸ Ðµ ÑÑ‚Ñ€Ð°Ð½Ð¸Ñ†Ð°Ñ‚Ð°? " + (e && e.name ? e.name : e), "bad");
      stopCamera();
    }
  }

  function analyze() {
    if (!video || !stream || busy || !video.videoWidth) return;
    wctx.drawImage(video, 0, 0, W, H);
    let data;
    try { data = wctx.getImageData(0, 0, W, H).data; } catch (e) { return; }

    const gray = new Float32Array(W * H);
    let sum = 0, sum2 = 0, brightCount = 0;
    let minX = W, minY = H, maxX = -1, maxY = -1;
    for (let i = 0, p = 0; i < data.length; i += 4, p++) {
      const r = data[i], g = data[i + 1], b = data[i + 2];
      const y = 0.299 * r + 0.587 * g + 0.114 * b;
      gray[p] = y;
      sum += y; sum2 += y * y;
      const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
      if (y > 150 && mx - mn < 42) {
        brightCount++;
        const x = p % W, yy = (p / W) | 0;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (yy < minY) minY = yy;
        if (yy > maxY) maxY = yy;
      }
    }
    const n = W * H;
    const mean = sum / n;
    const variance = Math.max(0, sum2 / n - mean * mean);

    let lapSum = 0, lapN = 0;
    for (let y = 1; y < H - 1; y++) {
      for (let x = 1; x < W - 1; x++) {
        const i = y * W + x;
        const v = -4 * gray[i] + gray[i - 1] + gray[i + 1] + gray[i - W] + gray[i + W];
        lapSum += v * v; lapN++;
      }
    }
    const lapVar = lapN ? lapSum / lapN : 0;

    let motion = 0;
    if (prevGray) {
      let d = 0;
      for (let i = 0; i < gray.length; i += 2) d += Math.abs(gray[i] - prevGray[i]);
      motion = d / (gray.length / 2);
    }
    prevGray = gray.slice();

    const pageFrac = brightCount / n;
    const bw = Math.max(0, maxX - minX + 1), bh = Math.max(0, maxY - minY + 1);
    const boxOk = brightCount > 0 && bw > W * 0.28 && bh > H * 0.22;
    const pageOk = pageFrac >= PAGE_MIN && boxOk;
    const lightOk = mean >= BRIGHT_MIN && mean <= BRIGHT_MAX && Math.sqrt(variance) >= CONTRAST_MIN;
    const sharpOk = lapVar >= SHARP_MIN;
    const steady = motion <= MOTION_MAX;
    const good = pageOk && lightOk && sharpOk && steady;

    setMetric(metrics.sharp, "ÐžÑÑ‚Ñ€Ð¾Ñ‚Ð° <b>" + Math.round(lapVar) + "</b>", sharpOk ? "ok" : "warn");
    setMetric(metrics.light, "Ð¡Ð²ÐµÑ‚Ð»Ð¸Ð½Ð° <b>" + Math.round(mean) + "</b>", lightOk ? "ok" : "warn");
    setMetric(metrics.motion, "Ð”Ð²Ð¸Ð¶ÐµÐ½Ð¸Ðµ <b>" + motion.toFixed(1) + "</b>", steady ? "ok" : "warn");
    setMetric(metrics.page, "Ð›Ð¸ÑÑ‚ <b>" + Math.round(pageFrac * 100) + "%</b>", pageOk ? "ok" : "warn");

    if (guide) guide.classList.toggle("good", good);
    if (overlayCtx) {
      overlayCtx.clearRect(0, 0, overlay.width, overlay.height);
      if (brightCount > 0) {
        const sx = overlay.width / W, sy = overlay.height / H;
        overlayCtx.strokeStyle = good ? "#2dd4bf" : (pageOk ? "#fbbf24" : "#f87171");
        overlayCtx.lineWidth = 3;
        overlayCtx.setLineDash(good ? [] : [8, 6]);
        overlayCtx.beginPath();
        overlayCtx.rect(minX * sx, minY * sy, bw * sx, bh * sy);
        overlayCtx.stroke();
        overlayCtx.setLineDash([]);
      }
    }

    if (!pageOk) {
      setStatus("ÐÐ°ÑÐ¾Ñ‡Ð¸ ÐºÐ°Ð¼ÐµÑ€Ð°Ñ‚Ð° ÐºÑŠÐ¼ Ð»Ð¸ÑÑ‚Ð° â€” Ñ€Ð°Ð¼ÐºÐ°Ñ‚Ð° Ñ‚Ñ€ÑÐ±Ð²Ð° Ð´Ð° Ðµ Ð²ÑŠÑ€Ñ…Ñƒ Ð´Ð¾ÐºÑƒÐ¼ÐµÐ½Ñ‚Ð°.", "warn");
      goodFrames = 0; return;
    }
    if (!lightOk) {
      setStatus(mean < BRIGHT_MIN ? "Ð¢Ð²ÑŠÑ€Ð´Ðµ Ñ‚ÑŠÐ¼Ð½Ð¾ â€” Ð²ÐºÐ»ÑŽÑ‡Ð¸ Ð»Ð°Ð¼Ð¿Ð° Ð¸Ð»Ð¸ ÑÐµ Ð¿Ñ€Ð¸Ð±Ð»Ð¸Ð¶Ð¸ Ð´Ð¾ ÑÐ²ÐµÑ‚Ð»Ð¸Ð½Ð°."
                : mean > BRIGHT_MAX ? "Ð¢Ð²ÑŠÑ€Ð´Ðµ ÑÐ²ÐµÑ‚Ð»Ð¾ â€” Ð¸Ð·Ð±ÑÐ³Ð²Ð°Ð¹ Ð¿Ñ€ÑÐºÐ° ÑÐ²ÐµÑ‚Ð»Ð¸Ð½Ð°/Ð¾Ñ‚Ð±Ð»ÑÑÑŠÐº."
                : "Ð¡Ð»Ð°Ð± ÐºÐ¾Ð½Ñ‚Ñ€Ð°ÑÑ‚ â€” Ð¿Ð¾ÑÑ‚Ð°Ð²Ð¸ Ð»Ð¸ÑÑ‚Ð° Ð½Ð° Ñ€Ð°Ð²Ð½Ð¾Ð¼ÐµÑ€ÐµÐ½ Ñ„Ð¾Ð½.", "warn");
      goodFrames = 0; return;
    }
    if (!sharpOk) {
      setStatus("Ð Ð°Ð·Ð¼Ð°Ð·Ð°Ð½Ð¾ â€” Ð·Ð°Ð´Ñ€ÑŠÐ¶ Ñ‚ÐµÐ»ÐµÑ„Ð¾Ð½Ð° Ð½ÐµÐ¿Ð¾Ð´Ð²Ð¸Ð¶Ð½Ð¾ Ð¸ Ð½Ð°Ñ‚Ð¸ÑÐ½Ð¸ Ð»ÐµÐºÐ¾ Ð·Ð° Ñ„Ð¾ÐºÑƒÑ.", "warn");
      goodFrames = 0; return;
    }
    if (!steady) {
      setStatus("Ð—Ð°Ð´Ñ€ÑŠÐ¶ Ð½ÐµÐ¿Ð¾Ð´Ð²Ð¸Ð¶Ð½Ð¾ Ð·Ð° Ð¼Ð¾Ð¼ÐµÐ½Ñ‚...", "warn");
      goodFrames = 0; return;
    }

    goodFrames++;
    if (autoEl && autoEl.checked && goodFrames >= GOOD_FRAMES) {
      setStatus("Ð”Ð¾Ð±Ñ€Ðµ â€” Ð·Ð°ÑÐ½ÐµÐ¼Ð°Ð½Ðµ...", "good");
      capture();
      return;
    }
    const left = Math.max(0, GOOD_FRAMES - goodFrames);
    setStatus(left > 0 ? "Ð”Ð¾Ð±Ñ€Ðµ. Ð—Ð°Ð´Ñ€ÑŠÐ¶... (" + left + ")" : "Ð”Ð¾Ð±Ñ€Ðµ â€” Ð¼Ð¾Ð¶ÐµÑˆ Ð´Ð° Ð·Ð°ÑÐ½ÐµÐ¼ÐµÑˆ.", "good");
  }

  function stopAndUpload(dataUrl, filename) {
    if (busy) return;
    busy = true;
    if (snapBtn) snapBtn.disabled = true;
    if (startBtn) startBtn.disabled = true;
    setStatus("ÐšÐ°Ñ‡Ð²Ð°Ð½Ðµ Ð¸ OCR...", "");
    if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; }
    if (timer) { clearInterval(timer); timer = null; }
    const b64 = String(dataUrl).split(",")[1];
    fetch("/upload", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ filename: filename || "capture.jpg", data: b64 })
    }).then((r) => r.json().then((j) => ({ ok: r.ok, j })))
      .then(({ ok, j }) => {
        if (ok && j.id) { location.href = "/documents/" + j.id; return; }
        throw new Error(j.error || "Ð“Ñ€ÐµÑˆÐºÐ° Ð¿Ñ€Ð¸ ÐºÐ°Ñ‡Ð²Ð°Ð½Ðµ");
      })
      .catch((e) => {
        busy = false;
        setStatus("Ð“Ñ€ÐµÑˆÐºÐ°: " + e.message + ". ÐžÐ¿Ð¸Ñ‚Ð°Ð¹ Ð¾Ñ‚Ð½Ð¾Ð²Ð¾.", "bad");
        if (snapBtn) snapBtn.disabled = false;
        if (startBtn) startBtn.disabled = false;
      });
  }

  function capture() {
    if (!video || !stream || busy || !video.videoWidth) return;
    const maxSide = 2200;
    let vw = video.videoWidth, vh = video.videoHeight;
    const scale = Math.min(1, maxSide / Math.max(vw, vh));
    const c = document.createElement("canvas");
    c.width = Math.round(vw * scale); c.height = Math.round(vh * scale);
    c.getContext("2d").drawImage(video, 0, 0, c.width, c.height);
    stopAndUpload(c.toDataURL("image/jpeg", 0.93), "capture.jpg");
  }

  if (startBtn) startBtn.addEventListener("click", startCamera);
  if (stopBtn) stopBtn.addEventListener("click", stopCamera);
  if (snapBtn) snapBtn.addEventListener("click", capture);
  if (switchBtn) switchBtn.addEventListener("click", async () => {
    facing = facing === "environment" ? "user" : "environment";
    await startCamera();
  });
  if (fallback) fallback.addEventListener("change", () => {
    const f = fallback.files[0];
    if (!f) return;
    const r = new FileReader();
    r.onload = () => stopAndUpload(String(r.result), f.name);
    r.readAsDataURL(f);
  });
  window.addEventListener("resize", resizeOverlay);
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && stream) stopCamera();
  });
  setStatus("ÐšÐ°Ð¼ÐµÑ€Ð°Ñ‚Ð° Ðµ ÑÐ¿Ñ€ÑÐ½Ð°. ÐÐ°Ñ‚Ð¸ÑÐ½Ð¸ â€žÐ¡Ñ‚Ð°Ñ€Ñ‚Ð¸Ñ€Ð°Ð¹ ÐºÐ°Ð¼ÐµÑ€Ð°Ñ‚Ð°â€œ.", "");
})();

