/* Общи взаимодействия: мобилна навигация + качване от dashboard. */
(function () {
  const menu = document.getElementById("menuBtn");
  const sidebar = document.getElementById("sidebar");
  if (menu && sidebar) {
    menu.addEventListener("click", () => sidebar.classList.toggle("open"));
    document.addEventListener("click", (e) => {
      if (window.innerWidth <= 860 && sidebar.classList.contains("open") &&
          !sidebar.contains(e.target) && !menu.contains(e.target)) {
        sidebar.classList.remove("open");
      }
    });
  }

  const input = document.getElementById("uploadFile");
  if (!input) return;
  const zone = document.getElementById("dropzone");
  const status = document.getElementById("uploadStatus");
  const btn = document.getElementById("uploadBtn");

  function setStatus(text, kind) {
    if (!status) return;
    status.textContent = text || "";
    status.className = "small " + (kind || "muted");
  }

  async function upload(file) {
    if (!file) return;
    if (btn) { btn.disabled = true; btn.textContent = "Качване..."; }
    setStatus("Качване и OCR... Това може да отнеме няколко секунди.", "muted");
    try {
      const b64 = await new Promise((resolve, reject) => {
        const r = new FileReader();
        r.onload = () => resolve(String(r.result).split(",")[1]);
        r.onerror = reject;
        r.readAsDataURL(file);
      });
      const res = await fetch("/upload", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename: file.name, data: b64 })
      });
      const j = await res.json().catch(() => ({}));
      if (j.id) {
        location.href = "/documents/" + j.id;
      } else {
        setStatus(j.error || "Грешка при качване.", "err");
        if (btn) { btn.disabled = false; btn.textContent = "Качи файл"; }
      }
    } catch (e) {
      setStatus("Грешка при качване: " + e, "err");
      if (btn) { btn.disabled = false; btn.textContent = "Качи файл"; }
    }
  }

  input.addEventListener("change", () => upload(input.files[0]));
  if (zone) {
    zone.addEventListener("click", () => input.click());
    zone.addEventListener("dragover", (e) => { e.preventDefault(); zone.classList.add("drag"); });
    zone.addEventListener("dragleave", () => zone.classList.remove("drag"));
    zone.addEventListener("drop", (e) => {
      e.preventDefault();
      zone.classList.remove("drag");
      if (e.dataTransfer.files && e.dataTransfer.files[0]) upload(e.dataTransfer.files[0]);
    });
  }
  if (btn) btn.addEventListener("click", () => input.click());
})();
