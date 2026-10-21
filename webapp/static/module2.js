/* Module 2 front end: tabs, calibration upload, point picking + measurement,
   validation log with statistics/charts, theory rendering + numerical check.
   All computation happens on the server (cvcore/); this file only handles UI. */
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(+v)) ? "–" : (+v).toFixed(d);
  const sign = (v, d = 2) => (v >= 0 ? "+" : "") + (+v).toFixed(d);
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  async function api(url, opts = {}) {
    const r = await fetch(url, opts);
    let body = null;
    try { body = await r.json(); } catch (_) { /* non-JSON */ }
    if (!r.ok) throw new Error((body && body.error) || `Request failed (${r.status})`);
    return body;
  }
  const postJSON = (url, data) => api(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });

  function msg(el, text, type = "info") {
    el.className = `msg ${type}` + (text ? " show" : "");
    el.textContent = text || "";
  }
  function busy(btn, on) { btn.disabled = on; btn.classList.toggle("busy", on); }

  /* ------------------------------------------------------------------ tabs */
  const TABS = ["calibrate", "measure", "validate", "theory"];
  let theoryLoaded = false;
  function showTab() {
    const t = TABS.includes(location.hash.slice(1)) ? location.hash.slice(1) : "calibrate";
    TABS.forEach((n) => {
      $(`panel-${n}`).classList.toggle("active", n === t);
      document.querySelector(`[data-tab="${n}"]`).setAttribute("aria-current", n === t ? "page" : "false");
    });
    if (t === "theory" && !theoryLoaded) loadTheory();
    if (t === "measure") requestAnimationFrame(layoutCanvas);
    if (t === "validate") loadValidation();
  }
  window.addEventListener("hashchange", showTab);

  /* ----------------------------------------------------- calibration state */
  let calib = null;
  function renderStatus() {
    const el = $("calibStatus");
    if (!calib) {
      el.className = "status none";
      el.textContent = "No camera calibrated yet. Start with step 1.";
      return;
    }
    el.className = "status";
    const cells = [
      ["Image size", `${calib.image_width} × ${calib.image_height}`],
      ["Focal length fx, fy", `${fmt(calib.fx, 1)}, ${fmt(calib.fy, 1)} px`],
      ["Principal point", `${fmt(calib.cx, 1)}, ${fmt(calib.cy, 1)} px`],
      ["Field of view", calib.fov_x_deg ? `${fmt(calib.fov_x_deg, 1)}° × ${fmt(calib.fov_y_deg, 1)}°` : "–"],
      ["Reprojection error", calib.rms_reprojection_error_px != null ? `${fmt(calib.rms_reprojection_error_px, 3)} px` : "–"],
    ];
    el.innerHTML = cells.map(([k, v]) => `<div><span class="k">${k}</span><span class="v">${v}</span></div>`).join("");
  }

  async function loadCalibration() {
    const r = await api("api/calibration");
    calib = r.calibration;
    renderStatus();
    if (calib) renderCalibResult({ calibration: calib });
  }

  /* ---------------------------------------------------- Step 1: calibrate */
  let calibFiles = [];
  const drop = $("calibDrop");
  drop.addEventListener("click", () => $("calibFiles").click());
  drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("calibFiles").click(); } });
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => setCalibFiles(e.dataTransfer.files));
  $("calibFiles").addEventListener("change", (e) => setCalibFiles(e.target.files));
  function setCalibFiles(list) {
    calibFiles = Array.from(list).filter((f) => /image|heic/i.test(f.type) || /\.(jpe?g|png|heic|tiff?|bmp|webp)$/i.test(f.name));
    const mb = calibFiles.reduce((s, f) => s + f.size, 0) / 1e6;
    $("calibCount").textContent = calibFiles.length ? `${calibFiles.length} photos selected (${mb.toFixed(1)} MB)` : "15 to 25 photos from different angles";
  }

  $("calibForm").addEventListener("submit", (e) => {
    e.preventDefault();
    const m = $("calibMsg");
    if (calibFiles.length < 5) return msg(m, "Choose at least 5 photos of the checkerboard (15 to 25 works best).", "error");
    const fd = new FormData();
    calibFiles.forEach((f) => fd.append("images", f, f.name));
    fd.append("cols", $("cols").value);
    fd.append("rows", $("rows").value);
    fd.append("square_mm", $("square").value);
    fd.append("fix_k3", $("fixk3").checked ? "1" : "0");

    const btn = $("calibBtn"), prog = $("calibProg"), bar = prog.firstElementChild;
    busy(btn, true); prog.hidden = false; bar.style.width = "0";
    msg(m, "Uploading photos…", "info");
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "api/calibrate");
    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable) bar.style.width = `${(ev.loaded / ev.total) * 100}%`;
      if (ev.loaded === ev.total) msg(m, `Detecting corners in ${calibFiles.length} photos and solving for the camera…`, "info");
    };
    xhr.onload = () => {
      busy(btn, false); prog.hidden = true;
      let r = null; try { r = JSON.parse(xhr.responseText); } catch (_) { /* ignore */ }
      if (xhr.status !== 200) return msg(m, (r && r.error) || `Calibration failed (${xhr.status}).`, "error");
      calib = r.calibration; renderStatus(); renderCalibResult(r);
      const rej = calib.rejected_images.length;
      msg(m, `Calibrated from ${calib.used_images.length} photos${rej ? `, ${rej} skipped` : ""}. RMS error ${fmt(calib.rms_reprojection_error_px, 3)} px.`,
        calib.rms_reprojection_error_px > 1.5 ? "warn" : "info");
    };
    xhr.onerror = () => { busy(btn, false); prog.hidden = true; msg(m, "Network error while uploading.", "error"); };
    xhr.send(fd);
  });

  $("calibUploadBtn").addEventListener("click", () => $("calibJson").click());
  $("calibJson").addEventListener("change", async (e) => {
    const f = e.target.files[0]; if (!f) return;
    const fd = new FormData(); fd.append("file", f);
    try {
      const r = await api("api/calibration", { method: "POST", body: fd });
      calib = r.calibration; renderStatus(); renderCalibResult(r);
      msg($("calibMsg"), `Loaded ${f.name}.`, "info");
    } catch (err) { msg($("calibMsg"), err.message, "error"); }
    e.target.value = "";
  });

  let viewChart = null;
  function renderCalibResult(r) {
    const c = r.calibration, K = c.camera_matrix, d = c.dist_coeffs || [];
    const matrix = `<table class="matrix">${K.map((row) => `<tr>${row.map((v) => `<td>${fmt(v, 2)}</td>`).join("")}</tr>`).join("")}</table>`;
    const std = c.std_deviation || {};
    const pm = (k) => (std[k] != null ? ` <small>± ${fmt(std[k], 2)}</small>` : "");
    let html = `<div class="sheet"><h2>Calibration result</h2>
      <div class="cols" style="grid-template-columns:auto 1fr;gap:28px">
        <div><h3 style="margin-top:0">Camera matrix K (pixels)</h3>${matrix}</div>
        <div><h3 style="margin-top:0">Distortion [k1, k2, p1, p2, k3]</h3>
          <p style="font-variant-numeric:tabular-nums;margin:4px 0">${d.map((v) => fmt(v, 4)).join(", ")}</p>
          <p class="hint">${c.source ? `Source: ${esc(c.source)}. ` : ""}${c.created ? `Created ${esc(c.created)}.` : ""}
          ${c.square_size_mm ? ` Board ${c.pattern_size_inner_corners.join(" × ")} inner corners, ${c.square_size_mm} mm squares.` : ""}</p></div>
      </div>
      <div class="kv" style="margin-top:12px">
        <div><div class="k">fx</div><div class="v">${fmt(c.fx, 1)}${pm("fx")}</div></div>
        <div><div class="k">fy</div><div class="v">${fmt(c.fy, 1)}${pm("fy")}</div></div>
        <div><div class="k">cx</div><div class="v">${fmt(c.cx, 1)}${pm("cx")}</div></div>
        <div><div class="k">cy</div><div class="v">${fmt(c.cy, 1)}${pm("cy")}</div></div>
        <div><div class="k">RMS reprojection error</div><div class="v">${fmt(c.rms_reprojection_error_px, 3)} <small>px</small></div></div>
        <div><div class="k">Photos used</div><div class="v">${c.used_images ? c.used_images.length : "–"}</div></div>
      </div>`;
    if (c.rejected_images && c.rejected_images.length)
      html += `<p class="hint"><strong>Skipped:</strong> ${c.rejected_images.map(esc).join("; ")}</p>`;
    html += `</div>`;
    if (c.per_view_errors_px && c.per_view_errors_px.length)
      html += `<div class="sheet"><h3 style="margin-top:0">Reprojection error per photo</h3>
        <p class="hint">Photos far above the rest usually have blur or a bent board. Remove them and run again.</p>
        <div class="chart-box" style="height:220px"><canvas id="chViews"></canvas></div></div>`;
    if (r.undistort_preview)
      html += `<div class="sheet"><h3 style="margin-top:0">Distortion correction</h3><img class="full" alt="Original and undistorted photo side by side" src="${r.undistort_preview}"></div>`;
    if (r.detections)
      html += `<div class="sheet"><h3 style="margin-top:0">Detected corners</h3><div class="thumbs">${r.detections.map((t) =>
        `<figure><img src="${t.image}" alt="Corners found in ${esc(t.name)}"><figcaption><span>${esc(t.name)}</span><span>${fmt(t.error_px, 2)} px</span></figcaption></figure>`).join("")}</div></div>`;
    $("calibResult").innerHTML = html;

    if (c.per_view_errors_px && window.Chart) {
      if (viewChart) viewChart.destroy();
      const names = c.used_images || c.per_view_errors_px.map((_, i) => `${i + 1}`);
      viewChart = new Chart($("chViews"), {
        type: "bar",
        data: { labels: names.map((n, i) => `${i + 1}`), datasets: [{ data: c.per_view_errors_px, backgroundColor: "#0e6e6a" }] },
        options: {
          maintainAspectRatio: false, plugins: { legend: { display: false }, tooltip: { callbacks: { title: (it) => names[it[0].dataIndex] } } },
          scales: { y: { title: { display: true, text: "RMS error (px)" }, beginAtZero: true }, x: { title: { display: true, text: "photo" } } },
        },
      });
    }
  }

  /* ------------------------------------------------------ Step 2: measure */
  const cv = $("mcanvas"), ctx = cv.getContext("2d"), loupe = $("loupe"), lctx = loupe.getContext("2d");
  const M = { img: null, id: null, W: 0, H: 0, pts: [], s: 1, drag: -1, mouse: null, result: null };
  const mode = () => document.querySelector('input[name="mode"]:checked').value;
  const need = () => (mode() === "rect" ? 4 : 2);
  const LABELS = { rect: ["TL", "TR", "BR", "BL"], line: ["P1", "P2"] };
  const NAMES = { rect: ["top-left", "top-right", "bottom-right", "bottom-left"], line: ["first end", "second end"] };

  ["mUploadBtn", "mUploadBtn2"].forEach((id) => $(id).addEventListener("click", () => $("mFile").click()));
  $("mFile").addEventListener("change", async (e) => {
    const f = e.target.files[0]; if (!f) return;
    const m = $("mMsg");
    msg(m, "Uploading photo…", "info");
    try {
      const fd = new FormData(); fd.append("image", f);
      const r = await api("api/image", { method: "POST", body: fd });
      const img = new Image();
      img.onload = () => {
        Object.assign(M, { img, id: r.id, W: r.width, H: r.height, pts: [], result: null });
        $("viewerPlaceholder").hidden = true; cv.hidden = false;
        $("mImgInfo").textContent = `${r.name}: ${r.width} × ${r.height} px`;
        layoutCanvas(); updateUI();
        if (r.calibration_error) msg(m, r.calibration_error, "error");
        else if (!calib) msg(m, "No calibration loaded yet. Run step 1 first.", "warn");
        else if (r.calibration_note) msg(m, r.calibration_note, "warn");
        else msg(m, "");
      };
      img.src = r.url;
    } catch (err) { msg(m, err.message, "error"); }
    e.target.value = "";
  });

  function layoutCanvas() {
    if (!M.img) return;
    const box = $("viewer").clientWidth;
    const maxH = Math.max(320, window.innerHeight * 0.72);
    M.s = Math.min(box / M.W, maxH / M.H);
    const dpr = window.devicePixelRatio || 1;
    cv.style.width = `${M.W * M.s}px`; cv.style.height = `${M.H * M.s}px`;
    cv.width = Math.round(M.W * M.s * dpr); cv.height = Math.round(M.H * M.s * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    draw();
  }
  window.addEventListener("resize", layoutCanvas);

  function drawOverlay(c, toScreen, lw) {
    const P = M.pts.map(([x, y]) => toScreen(x, y));
    c.lineWidth = lw; c.strokeStyle = "#3ee08f";
    if (P.length > 1) {
      c.beginPath(); c.moveTo(...P[0]); P.slice(1).forEach((p) => c.lineTo(...p));
      if (mode() === "rect" && P.length === 4) c.closePath();
      c.stroke();
    }
    P.forEach((p, i) => {
      c.beginPath(); c.arc(p[0], p[1], lw * 3.2, 0, Math.PI * 2);
      c.fillStyle = "#e0482b"; c.fill(); c.lineWidth = lw * 0.8; c.strokeStyle = "#fff"; c.stroke();
      c.font = `600 ${lw * 7}px IBM Plex Sans, sans-serif`;
      c.lineWidth = lw * 1.5; c.strokeStyle = "rgba(0,0,0,.7)";
      c.strokeText(LABELS[mode()][i], p[0] + lw * 5, p[1] - lw * 5);
      c.fillStyle = "#fff"; c.fillText(LABELS[mode()][i], p[0] + lw * 5, p[1] - lw * 5);
    });
  }

  function draw() {
    if (!M.img) return;
    const w = M.W * M.s, h = M.H * M.s;
    ctx.clearRect(0, 0, w, h);
    ctx.drawImage(M.img, 0, 0, w, h);
    drawOverlay(ctx, (x, y) => [x * M.s, y * M.s], 2);
    drawLoupe();
  }

  function drawLoupe() {
    if (!M.img || !M.mouse) { loupe.style.display = "none"; return; }
    const [mx, my] = M.mouse;                 // full-res pixel under the cursor
    const Z = 4, S = loupe.width, half = S / (2 * Z);
    lctx.imageSmoothingEnabled = false;
    lctx.fillStyle = "#000"; lctx.fillRect(0, 0, S, S);
    lctx.drawImage(M.img, mx - half, my - half, 2 * half, 2 * half, 0, 0, S, S);
    lctx.save();
    lctx.beginPath(); lctx.arc(S / 2, S / 2, S / 2, 0, Math.PI * 2); lctx.clip();
    M.pts.forEach(([x, y]) => {
      const px = (x - mx) * Z + S / 2, py = (y - my) * Z + S / 2;
      lctx.beginPath(); lctx.arc(px, py, 5, 0, Math.PI * 2); lctx.strokeStyle = "#e0482b"; lctx.lineWidth = 2; lctx.stroke();
    });
    lctx.strokeStyle = "rgba(255,255,255,.9)"; lctx.lineWidth = 1;
    lctx.beginPath(); lctx.moveTo(S / 2, S / 2 - 18); lctx.lineTo(S / 2, S / 2 + 18); lctx.moveTo(S / 2 - 18, S / 2); lctx.lineTo(S / 2 + 18, S / 2); lctx.stroke();
    lctx.restore();
    // keep the magnifier away from the cursor
    const nearRight = mx * M.s > M.W * M.s - 200 && my * M.s < 200;
    loupe.style.right = nearRight ? "auto" : "10px"; loupe.style.left = nearRight ? "10px" : "auto";
    loupe.style.display = "block";
  }

  function toImage(e) {
    const r = cv.getBoundingClientRect();
    return [Math.min(M.W, Math.max(0, (e.clientX - r.left) / M.s)), Math.min(M.H, Math.max(0, (e.clientY - r.top) / M.s))];
  }
  cv.addEventListener("pointerdown", (e) => {
    if (!M.img) return;
    const p = toImage(e);
    const hit = M.pts.findIndex(([x, y]) => Math.hypot((x - p[0]) * M.s, (y - p[1]) * M.s) < 12);
    if (hit >= 0) M.drag = hit;
    else if (M.pts.length < need()) { M.pts.push(p); M.drag = M.pts.length - 1; invalidate(); }
    cv.setPointerCapture(e.pointerId);
    M.mouse = p; draw(); updateUI();
  });
  cv.addEventListener("pointermove", (e) => {
    if (!M.img) return;
    M.mouse = toImage(e);
    if (M.drag >= 0) { M.pts[M.drag] = M.mouse; invalidate(); }
    draw();
  });
  cv.addEventListener("pointerup", () => { M.drag = -1; });
  cv.addEventListener("pointerleave", () => { if (M.drag < 0) { M.mouse = null; draw(); } });

  // arrow keys nudge the last point by 0.5 px for fine adjustment
  document.addEventListener("keydown", (e) => {
    if (!$("panel-measure").classList.contains("active") || !M.pts.length || /INPUT|SELECT|TEXTAREA/.test(document.activeElement.tagName)) return;
    const d = { ArrowLeft: [-0.5, 0], ArrowRight: [0.5, 0], ArrowUp: [0, -0.5], ArrowDown: [0, 0.5] }[e.key];
    if (!d) return;
    e.preventDefault();
    const p = M.pts[M.pts.length - 1]; p[0] += d[0]; p[1] += d[1]; M.mouse = p.slice(); invalidate(); draw();
  });

  function invalidate() { M.result = null; $("mResult").hidden = true; $("logForm").hidden = true; }
  function updateUI() {
    const n = M.pts.length, k = need();
    $("clickHint").innerHTML = !M.img ? "Upload a photo to start."
      : n < k ? `Click the <span class="next-pt">${NAMES[mode()][n]}</span> ${mode() === "rect" ? "corner" : "point"} (${n + 1} of ${k}). Arrow keys nudge the last point.`
        : "All points placed. Drag to adjust, then measure.";
    $("measureBtn").disabled = !(M.img && n === k);
  }
  document.querySelectorAll('input[name="mode"]').forEach((r) => r.addEventListener("change", () => {
    M.pts = M.pts.slice(0, need()); invalidate(); draw(); updateUI();
  }));
  $("undoPt").addEventListener("click", () => { M.pts.pop(); invalidate(); draw(); updateUI(); });
  $("clearPts").addEventListener("click", () => { M.pts = []; invalidate(); draw(); updateUI(); });
  $("dist").addEventListener("input", () => {
    $("distHint").textContent = +$("dist").value <= 2 ? "The assignment asks for distances greater than 2 m." : "";
  });

  $("measureBtn").addEventListener("click", async () => {
    const btn = $("measureBtn"), m = $("mMsg");
    busy(btn, true);
    try {
      const r = await postJSON("api/measure", {
        image_id: M.id, points: M.pts, mode: mode(), distance_m: +$("dist").value, distance_type: $("dtype").value,
        sigma_distance_m: +$("sigZ").value / 100, sigma_px: +$("sigPx").value,
      });
      M.result = r; renderMeasure(r);
      msg(m, r.calibration_note || "", "warn");
    } catch (err) { msg(m, err.message, "error"); }
    busy(btn, false);
  });

  function renderMeasure(r) {
    const el = $("mResult");
    let big, rows;
    if (r.mode === "rect") {
      big = `<div><div class="k">Width</div><div class="v">${fmt(r.width_cm)} <span class="pm">± ${fmt(r.width_sigma_cm)} cm</span></div></div>
             <div><div class="k">Height</div><div class="v">${fmt(r.height_cm)} <span class="pm">± ${fmt(r.height_sigma_cm)} cm</span></div></div>`;
      const e = r.edges_cm;
      rows = `<tr><td>Top / bottom edge</td><td class="num">${fmt(e.top)} / ${fmt(e.bottom)} cm</td></tr>
              <tr><td>Left / right edge</td><td class="num">${fmt(e.left)} / ${fmt(e.right)} cm</td></tr>
              <tr><td>Pixel width × height</td><td class="num">${fmt(r.pixel_width, 1)} × ${fmt(r.pixel_height, 1)} px</td></tr>
              <tr><td>Simple pinhole Z·w/f</td><td class="num">${fmt(r.simple_pinhole_cm.width)} × ${fmt(r.simple_pinhole_cm.height)} cm</td></tr>
              <tr><td>Area</td><td class="num">${fmt(r.area_cm2, 1)} cm²</td></tr>`;
    } else {
      big = `<div><div class="k">Length</div><div class="v">${fmt(r.length_cm)} <span class="pm">± ${fmt(r.length_sigma_cm)} cm</span></div></div>`;
      rows = `<tr><td>Pixel length</td><td class="num">${fmt(r.pixel_length, 1)} px</td></tr>
              <tr><td>Simple pinhole Z·l/f</td><td class="num">${fmt(r.simple_pinhole_cm)} cm</td></tr>`;
    }
    rows = `<tr><td>Depth Z used</td><td class="num">${fmt(r.depth_Z_m, 3)} m</td></tr>
            <tr><td>Focal length fx, fy</td><td class="num">${fmt(r.focal_length_px.fx, 1)}, ${fmt(r.focal_length_px.fy, 1)} px</td></tr>` + rows;
    let warn = "";
    if (r.edge_mismatch_pct && Math.max(r.edge_mismatch_pct.width, r.edge_mismatch_pct.height) > 3)
      warn = `<div class="msg warn show">Opposite edges differ by ${fmt(Math.max(r.edge_mismatch_pct.width, r.edge_mismatch_pct.height), 1)}%. The object face is probably tilted relative to the camera; hold the phone square to it and retake.</div>`;
    el.innerHTML = `<h2>Result</h2><div class="result-big">${big}</div>
      <table class="data">${rows}</table>${warn}
      <p class="hint">X = Z(u − c<sub>x</sub>)/f<sub>x</sub>, Y = Z(v − c<sub>y</sub>)/f<sub>y</sub> after removing lens distortion. ± is one standard deviation from the uncertainty assumptions.</p>`;
    el.hidden = false;

    const dims = r.mode === "rect" ? [["width", "True width (cm)"], ["height", "True height (cm)"]] : [["length", "True length (cm)"]];
    $("truthFields").innerHTML = dims.map(([k, l]) => `<div><label for="truth_${k}">${l}</label><input type="number" id="truth_${k}" data-dim="${k}" step="0.01" min="0" required></div>`).join("");
    $("logForm").hidden = false; msg($("logMsg"), "");
  }

  $("logForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const r = M.result; if (!r) return;
    const records = Array.from(document.querySelectorAll("#truthFields input")).map((inp) => ({
      object: $("objName").value.trim(), dimension: inp.dataset.dim, distance_m: r.distance_m,
      true_cm: +inp.value, measured_cm: +r[`${inp.dataset.dim}_cm`].toFixed(3), image: r.image,
      points: r.points_px, mode: r.mode, notes: r.distance_type,
    }));
    try {
      const v = await postJSON("api/validation", { records });
      const errs = records.map((x) => `${x.dimension} ${sign(((x.measured_cm - x.true_cm) / x.true_cm) * 100)}%`).join(", ");
      msg($("logMsg"), `Added. Error: ${errs}. Log now has ${v.stats.n} of 20 measurements.`, "info");
      validationCache = v;
    } catch (err) { msg($("logMsg"), err.message, "error"); }
  });

  $("saveAnnot").addEventListener("click", () => {
    if (!M.img) return;
    const c = document.createElement("canvas"); c.width = M.W; c.height = M.H;
    const g = c.getContext("2d"); g.drawImage(M.img, 0, 0);
    const lw = Math.max(2, M.W / 800);
    drawOverlay(g, (x, y) => [x, y], lw);
    if (M.result) {
      const r = M.result;
      const lines = r.mode === "rect" ? [`W = ${fmt(r.width_cm)} cm`, `H = ${fmt(r.height_cm)} cm`] : [`L = ${fmt(r.length_cm)} cm`];
      lines.push(`Z = ${fmt(r.depth_Z_m, 3)} m`);
      g.font = `600 ${lw * 14}px sans-serif`;
      lines.forEach((t, i) => {
        const y = lw * 20 * (i + 1.5);
        g.lineWidth = lw * 3; g.strokeStyle = "#000"; g.strokeText(t, lw * 12, y);
        g.fillStyle = "#ffd23f"; g.fillText(t, lw * 12, y);
      });
    }
    const a = document.createElement("a");
    a.download = "measurement_annotated.jpg"; a.href = c.toDataURL("image/jpeg", 0.9); a.click();
  });

  /* ----------------------------------------------------- Step 3: validate */
  let validationCache = null, chS = null, chE = null;
  async function loadValidation() {
    try { validationCache = await api("api/validation"); renderValidation(validationCache); }
    catch (err) { msg($("vMsg"), err.message, "error"); }
  }

  function renderValidation(v) {
    const rows = v.stats.rows, s = v.stats.summary, recs = v.records;
    $("vCount").textContent = v.stats.n;
    $("vCount").classList.toggle("done", v.stats.n >= 20);
    $("vTable").querySelector("tbody").innerHTML = rows.length ? rows.map((r, i) => `
      <tr><td>${r.id}</td><td>${esc(r.object)}</td><td>${esc(r.dimension)}</td>
      <td class="num">${r.distance_m != null ? fmt(r.distance_m, 3) : "–"}</td>
      <td class="num">${fmt(r.true_cm)}</td><td class="num">${fmt(r.measured_cm)}</td>
      <td class="num ${r.error_cm > 0 ? "pos" : "neg"}">${sign(r.error_cm)}</td>
      <td class="num ${r.error_cm > 0 ? "pos" : "neg"}">${sign(r.rel_error_pct)}</td>
      <td><button class="x" title="Delete row" aria-label="Delete row ${r.id}" data-rid="${esc(recs[i] && recs[i].rid)}">×</button></td></tr>`).join("")
      : `<tr><td colspan="9" class="hint" style="padding:16px 8px">No measurements yet. Measure objects in step 2 and add them to the log, or import a CSV.</td></tr>`;

    const far = rows.filter((r) => r.distance_m != null && r.distance_m <= 2).length;
    const synth = recs.some((r) => /SYNTHETIC/i.test(r.notes || ""));
    msg($("vMsg"), synth ? "This log contains synthetic demo data. Clear it and record your own measurements for the assignment."
      : far ? `${far} measurement(s) were taken at 2 m or less; the assignment requires more than 2 m.` : "", "warn");

    if (!s) {
      $("vStats").innerHTML = `<div><span class="k">No measurements yet</span></div>`; $("vFit").textContent = "";
      if (chS) { chS.destroy(); chS = null; } if (chE) { chE.destroy(); chE = null; }
      return;
    }
    const kv = [
      ["Mean error (bias)", `${sign(s.mean_error_cm)} <small>cm</small>`],
      ["95% CI of bias", `<small>[${sign(s.ci95_mean_error_cm[0])}, ${sign(s.ci95_mean_error_cm[1])}] cm</small>`],
      ["Std of error", `${fmt(s.std_error_cm)} <small>cm</small>`],
      ["MAE", `${fmt(s.mae_cm)} <small>cm</small>`],
      ["RMSE", `${fmt(s.rmse_cm)} <small>cm</small>`],
      ["Median |error|", `${fmt(s.median_abs_error_cm)} <small>cm</small>`],
      ["Max |error|", `${fmt(s.max_abs_error_cm)} <small>cm</small>`],
      ["MAPE", `${fmt(s.mape_pct)} <small>%</small>`],
      ["Mean relative error", `${sign(s.mean_rel_error_pct)} <small>%</small>`],
      ["Std relative error", `${fmt(s.std_rel_error_pct)} <small>%</small>`],
      ["Within 2% / 5%", `${s.within_2pct} / ${s.within_5pct} <small>of ${s.n}</small>`],
      ["R²", `${fmt(s.fit_r2, 5)}`],
    ];
    $("vStats").innerHTML = kv.map(([k, val]) => `<div><div class="k">${k}</div><div class="v">${val}</div></div>`).join("");
    $("vFit").textContent = Number.isFinite(s.fit_slope)
      ? `Linear fit: measured = ${fmt(s.fit_slope, 4)} × true ${s.fit_intercept_cm >= 0 ? "+" : "−"} ${fmt(Math.abs(s.fit_intercept_cm), 3)} cm. A slope away from 1 points to a scale error (focal length or distance); an intercept away from 0 points to a constant offset such as clicking outside the edges.`
      : "";

    if (!window.Chart) return;
    const t = rows.map((r) => r.true_cm), m = rows.map((r) => r.measured_cm);
    const step = Math.max(...t, ...m) > 100 ? 20 : 10;
    const lo = Math.max(0, Math.floor((Math.min(...t, ...m) * 0.95) / step) * step), hi = Math.ceil((Math.max(...t, ...m) * 1.05) / step) * step;
    if (chS) chS.destroy();
    chS = new Chart($("chScatter"), {
      type: "scatter",
      data: { datasets: [
        { label: "measurements", data: rows.map((r) => ({ x: r.true_cm, y: r.measured_cm, o: r.object })), backgroundColor: "#0e6e6a", pointRadius: 4 },
        { label: "ideal (y = x)", data: [{ x: lo, y: lo }, { x: hi, y: hi }], type: "line", borderColor: "#8a96a8", borderDash: [5, 4], pointRadius: 0, borderWidth: 1.5 },
      ] },
      options: {
        maintainAspectRatio: false,
        scales: { x: { title: { display: true, text: "true (cm)" }, min: lo, max: hi }, y: { title: { display: true, text: "measured (cm)" }, min: lo, max: hi } },
        plugins: { tooltip: { callbacks: { label: (c) => c.raw.o ? `${c.raw.o}: ${fmt(c.raw.x)} → ${fmt(c.raw.y)} cm` : "" } } },
      },
    });
    if (chE) chE.destroy();
    chE = new Chart($("chErr"), {
      type: "bar",
      data: { labels: rows.map((r) => r.id), datasets: [{ label: "error (%)", data: rows.map((r) => r.rel_error_pct),
        backgroundColor: rows.map((r) => (r.error_cm > 0 ? "#c44536" : "#2a6f97")) }] },
      options: {
        maintainAspectRatio: false, plugins: { legend: { display: false },
          tooltip: { callbacks: { label: (c) => `${rows[c.dataIndex].object} ${rows[c.dataIndex].dimension}: ${sign(c.raw)}% (${sign(rows[c.dataIndex].error_cm)} cm)` } } },
        scales: { y: { title: { display: true, text: "relative error (%)" } }, x: { title: { display: true, text: "measurement #" } } },
      },
    });
  }

  $("vTable").addEventListener("click", async (e) => {
    const b = e.target.closest("button[data-rid]"); if (!b) return;
    validationCache = await api(`api/validation/${encodeURIComponent(b.dataset.rid)}`, { method: "DELETE" });
    renderValidation(validationCache);
  });
  $("vClear").addEventListener("click", async () => {
    if (!confirm("Delete every measurement in the log?")) return;
    renderValidation(validationCache = await api("api/validation", { method: "DELETE" }));
  });
  $("vSample").addEventListener("click", async () => {
    if (!confirm("Replace the log with 20 synthetic measurements generated by the self-test? Use this only to try the page; it is not assignment data.")) return;
    try { renderValidation(validationCache = await api("api/validation/sample", { method: "POST" })); }
    catch (err) { msg($("vMsg"), err.message, "error"); }
  });
  $("vImportBtn").addEventListener("click", () => $("vImport").click());
  $("vImport").addEventListener("change", async (e) => {
    const f = e.target.files[0]; if (!f) return;
    const fd = new FormData(); fd.append("file", f);
    fd.append("replace", confirm("Replace the current log with this file? Cancel appends it instead.") ? "1" : "0");
    try { renderValidation(validationCache = await api("api/validation/import", { method: "POST", body: fd })); }
    catch (err) { msg($("vMsg"), err.message, "error"); }
    e.target.value = "";
  });
  $("manualForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const rec = Object.fromEntries(new FormData(e.target).entries());
    rec.notes = "entered by hand";
    try { renderValidation(validationCache = await postJSON("api/validation", { records: [rec] })); e.target.reset(); }
    catch (err) { msg($("vMsg"), err.message, "error"); }
  });

  /* --------------------------------------------------------------- theory */
  async function loadTheory() {
    theoryLoaded = true;
    const el = $("theoryDoc");
    try {
      const md = await (await fetch("api/theory")).text();
      // protect TeX from the Markdown parser, render Markdown, then restore TeX for MathJax
      const math = [];
      const keep = (s) => `@@MATH${math.push(s) - 1}@@`;
      const prot = md.replace(/\$\$[\s\S]+?\$\$/g, keep).replace(/\$[^$\n]+?\$/g, keep);
      const waitFor = (name) => new Promise((res) => { const t = () => (window[name] ? res() : setTimeout(t, 50)); t(); });
      await waitFor("marked");
      el.innerHTML = marked.parse(prot).replace(/@@MATH(\d+)@@/g, (_, i) => esc(math[+i]));
      await waitFor("MathJax"); await MathJax.startup.promise; await MathJax.typesetPromise([el]);
    } catch (err) { el.innerHTML = `<p class="fail">Could not load the derivation: ${esc(err.message)}</p>`; }
  }

  $("verifyForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const btn = e.target.querySelector("button"), out = $("verifyOut");
    busy(btn, true); msg($("verMsg"), "");
    try {
      const r = await postJSON("api/theory/verify", {
        yaw: +$("yaw").value, pitch: +$("pitch").value, roll: +$("roll").value,
        baseline: [+$("bx").value, +$("by").value, +$("bz").value],
      });
      const names = {
        transfer_max_px: ["Point transfer (eq. 6), pixels", 1e-6],
        depth_Z2_max_m: ["Depth in camera 2 (eq. 5), m", 1e-9],
        epipolar_line_dist_max_px: ["Distance to epipolar line, pixels", 1e-6],
        F_vs_opencv_8point_frobenius: ["F against OpenCV 8-point", 1e-5],
        triangulation_max_m: ["Triangulated P, m", 1e-9],
        pure_rotation_homography_max_px: ["Pure-rotation homography, pixels", 1e-6],
        plane_homography_max_px: ["Plane homography, pixels", 1e-6],
      };
      const rowsH = Object.keys(names).filter((k) => k in r.checks).map((k) => {
        const v = r.checks[k], [lab, tol] = names[k];
        return `<tr><td>${lab}</td><td class="num">${v.toExponential(2)}</td><td class="${v < tol ? "pass" : "fail"}">${v < tol ? "pass" : "fail"}</td></tr>`;
      }).join("");
      const w = r.worked_example, mat = (M) => M.map((row) => row.map((x) => fmt(x, 4).padStart(11)).join(" ")).join("\n");
      out.innerHTML = `<h3 style="margin-top:0">Largest error over ${r.n_points} points</h3>
        <table class="data"><thead><tr><th>Relation</th><th class="num">Max error</th><th></th></tr></thead><tbody>${rowsH}</tbody></table>
        <h3>Rig</h3><pre>baseline |C2| = ${fmt(r.rig.baseline_m, 3)} m
R =
${mat(r.rig.R)}
t = [${r.rig.t.map((x) => fmt(x, 4)).join(", ")}]
F (unit norm) =
${mat(r.rig.F.map((row) => row.map((x) => x * 1e3)))}   (×1e-3)
epipole in image 1 = ${Array.isArray(r.rig.epipole_img1_px) ? r.rig.epipole_img1_px.map((x) => fmt(x, 1)).join(", ") : r.rig.epipole_img1_px}
epipole in image 2 = ${Array.isArray(r.rig.epipole_img2_px) ? r.rig.epipole_img2_px.map((x) => fmt(x, 1)).join(", ") : r.rig.epipole_img2_px}</pre>
        <h3>Worked example (point 1)</h3><pre>P1        = [${w.P1_m.map((x) => fmt(x, 4)).join(", ")}] m
(u1, v1)  = (${fmt(w.u1v1_px[0], 2)}, ${fmt(w.u1v1_px[1], 2)}) px,  Z1 = ${fmt(w.Z1_m, 4)} m
Z1·H∞·x1  = [${w.Z1_H_inf_x1.map((x) => fmt(x, 2)).join(", ")}]
K2·t      = [${w.K2_t.map((x) => fmt(x, 2)).join(", ")}]
sum       = [${w.sum.map((x) => fmt(x, 2)).join(", ")}]  →  Z2 = ${fmt(w.Z2_m, 4)} m
(u2, v2)  = (${fmt(w.u2v2_pred_px[0], 3)}, ${fmt(w.u2v2_pred_px[1], 3)}) px predicted
(u2, v2)  = (${fmt(w.u2v2_true_px[0], 3)}, ${fmt(w.u2v2_true_px[1], 3)}) px by direct projection
x2ᵀ F x1  = ${w.epipolar_x2T_F_x1.toExponential(2)}</pre>`;
      out.hidden = false;
    } catch (err) { msg($("verMsg"), err.message, "error"); }
    busy(btn, false);
  });

  /* ----------------------------------------------------------------- init */
  showTab();
  loadCalibration().catch((err) => msg($("calibMsg"), err.message, "error"));
  updateUI();
})();
