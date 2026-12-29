/* CropCurve frontend. Plain JS + Chart.js, served by the FastAPI backend. */
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const COLORS = { none: "#7a4a2b", today: "#3c6b4a", delay: "#a8792a", limit: "#98a38b", grid: "#e4ddcf", text: "#4d574b" };

  const state = {
    health: null, diseases: [], byId: {}, samples: [],
    file: null, fileUrl: null, coords: null, wmode: "auto",
    result: null, chart: null, specimen: null,
    fileVersion: 0, requestVersion: 0, selectionVersion: 0,
  };

  // ---------- helpers ----------
  const pct = (x) => Math.round(x * 100);
  const healthPct = (s) => Math.round((1 - s) * 1000) / 10;
  const parseDate = (iso) => { const [y, m, d] = iso.split("-").map(Number); return new Date(y, m - 1, d); };
  const shortDay = (iso) => { const d = parseDate(iso); return `${d.toLocaleDateString(undefined, { weekday: "short" })} ${d.getDate()}`; };
  const longDay = (iso) => parseDate(iso).toLocaleDateString(undefined, { weekday: "long", day: "numeric", month: "long" });
  const addDays = (iso, n) => { const d = parseDate(iso); d.setDate(d.getDate() + n);
    return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`; };
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const plural = (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`;
  const fullName = (d) => (d.is_healthy ? `Healthy ${d.crop.toLowerCase()}` : `${d.crop}, ${d.name.charAt(0).toLowerCase()}${d.name.slice(1)}`);

  async function api(path, opts = {}) {
    const res = await fetch(path, opts);
    let body = null;
    try { body = await res.json(); } catch { /* not JSON */ }
    if (!res.ok) {
      let msg = body?.detail;
      if (Array.isArray(msg)) msg = msg.map((d) => d.msg).join("; ");
      throw new Error(msg || (res.status === 413 ? "The photo is too large for the server. Choose a smaller JPG or PNG." : `The server returned an error (${res.status}).`));
    }
    return body;
  }

  // ---------- startup ----------
  async function init() {
    try {
      const [health, diseases, samples] = await Promise.all([
        api("/api/health"), api("/api/diseases"), api("/api/samples").catch(() => []),
      ]);
      state.health = health;
      $("vision-consent-box").hidden = !health.vision_fallback_available;
      if (health.crop_v3_error) showFormError("The local crop model could not load. Please retry later or select a previous model explicitly.");
      state.diseases = diseases;
      state.byId = Object.fromEntries(diseases.map((d) => [d.id, d]));
      state.samples = samples;
      $("demo-note").hidden = health.model_loaded;
      $("delay").max = health.max_spray_delay;
      if (!health.weather_key_configured) {
        setWeatherMode("manual");
        $("locate-status").textContent = "Live forecast isn’t set up on this server yet, so set the weather yourself.";
      }
      if (!health.crop_v5_loaded) $("crop-select").options[0].textContent = health.crop_v3_loaded ? "Detect automatically (field model)" : health.crop_model_loaded ? "Detect automatically (previous field model)" : "Detect automatically (original model)";
      const cropLabels = new Map(diseases.map(d => [d.id.split("_")[0], d.crop]));
      for (const crop of health.crops || [...cropLabels.keys()].sort()) {
        const opt = document.createElement("option"); opt.value = crop;
        opt.textContent = cropLabels.get(crop) || crop; $("crop-select").appendChild(opt);
      }
      renderCatalogue();
      renderSamples();
    } catch {
      showFormError("Can’t reach the CropCurve server. Is the backend running?");
    }
  }

  // ---------- catalogue ("What it recognises") ----------
  function renderCatalogue() {
    const crops = {};
    state.diseases.forEach((d) => (crops[d.crop] ||= { latin: d.crop_scientific, items: [] }).items.push(d));
    const names = Object.keys(crops).sort();
    $("count-crops").textContent = names.length;
    $("count-conditions").textContent = state.diseases.filter((d) => !d.is_healthy).length;
    $("crop-list").innerHTML = names.map((c) => {
      const items = crops[c].items.filter((d) => !d.is_healthy);
      const text = items.length
        ? items.map((d) => (d.has_forecast ? `<span class="has-forecast">${esc(d.name)}</span>` : esc(d.name))).join(", ")
        : "Healthy leaves only";
      return `<div class="crop"><h3>${esc(c)} <em>${esc(crops[c].latin)}</em></h3><p>${text}</p></div>`;
    }).join("");
  }

  // ---------- samples + specimen sheet ----------
  function renderSamples() {
    if (!state.samples.length) return;
    // one sample per condition for the strip, diseased leaves first
    const seen = new Set();
    const picks = state.samples
      .filter((s) => (seen.has(s.id) ? false : seen.add(s.id)))
      .sort((a, b) => Number(a.is_healthy) - Number(b.is_healthy) || Number(b.has_forecast) - Number(a.has_forecast));
    const strip = picks.slice(0, 5);
    $("sample-row").innerHTML = strip.map((s, i) =>
      `<button type="button" data-i="${i}" title="${esc(fullName(s))}" aria-label="Try a ${esc(fullName(s).toLowerCase())} leaf"><img src="${s.url}" alt=""></button>`).join("");
    $("sample-row").querySelectorAll("button").forEach((b) =>
      b.addEventListener("click", () => useSample(strip[Number(b.dataset.i)])));
    $("samples").hidden = false;

    const diseased = picks.filter((s) => !s.is_healthy && s.has_forecast);
    const pool = diseased.length ? diseased : picks;
    showSpecimen(pool[Math.floor(Math.random() * pool.length)]);
  }

  function showSpecimen(s) {
    state.specimen = s;
    const img = $("specimen-img");
    img.src = s.url;
    img.alt = `${fullName(s)} leaf`;
    img.hidden = false;
    $("specimen-drawing").setAttribute("hidden", "");  // SVG elements ignore the .hidden property
    $("specimen-latin").textContent = s.crop_scientific;
    $("specimen-name").textContent = fullName(s);
    $("specimen-note").textContent = "Reference leaf from the training set";
    $("specimen-use").hidden = false;
  }
  $("specimen-use").addEventListener("click", () => state.specimen && useSample(state.specimen));

  async function useSample(s) {
    const selection = ++state.selectionVersion;
    try {
      const blob = await (await fetch(s.url)).blob();
      if (selection !== state.selectionVersion) return;
      setFile(new File([blob], s.file, { type: blob.type || "image/jpeg" }));
      $("upload").scrollIntoView({ behavior: "smooth", block: "center" });
    } catch {
      if (selection === state.selectionVersion) showFormError("Couldn’t load that sample photo.");
    }
  }

  // ---------- photo ----------
  const upload = $("upload");
  $("photo").addEventListener("change", (e) => e.target.files[0] && setFile(e.target.files[0]));
  ["dragenter", "dragover"].forEach((ev) => upload.addEventListener(ev, (e) => { e.preventDefault(); upload.classList.add("dragging"); }));
  ["dragleave", "dragend"].forEach((ev) => upload.addEventListener(ev, () => upload.classList.remove("dragging")));
  upload.addEventListener("drop", (e) => {
    e.preventDefault();
    upload.classList.remove("dragging");
    const f = e.dataTransfer.files[0];
    if (f) setFile(f);
  });

  function setFile(file) {
    ++state.selectionVersion;
    if (!file.type.startsWith("image/")) { showFormError("That file isn’t a photo. Choose a JPG or PNG."); return; }
    ++state.fileVersion; ++state.requestVersion;
    resetResult();
    $("crop-select").value = "";
    if ($("vision-consent")) $("vision-consent").checked = false;
    $("submit").disabled = false;
    $("submit").textContent = "Check this leaf";
    state.file = file;
    if (state.fileUrl) URL.revokeObjectURL(state.fileUrl);
    state.fileUrl = URL.createObjectURL(file);
    $("preview").src = state.fileUrl;
    $("file-name").textContent = file.name;
    $("upload-empty").hidden = true;
    $("upload-filled").hidden = false;
    hideFormError();
  }

  // ---------- weather controls ----------
  function setWeatherMode(mode) {
    state.wmode = mode;
    document.querySelector(`input[name="wmode"][value="${mode}"]`).checked = true;
    $("panel-auto").hidden = mode !== "auto";
    $("panel-manual").hidden = mode !== "manual";
  }
  document.querySelectorAll('input[name="wmode"]').forEach((r) => r.addEventListener("change", () => setWeatherMode(r.value)));

  $("locate").addEventListener("click", () => {
    const status = $("locate-status");
    if (!navigator.geolocation) { status.textContent = "This browser can’t share your location. Type a place name instead."; return; }
    status.className = "hint";
    status.textContent = "Finding your location…";
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        state.coords = { lat: pos.coords.latitude, lon: pos.coords.longitude };
        $("city").value = "";
        status.className = "hint ok";
        status.textContent = `Using your location (${state.coords.lat.toFixed(2)}, ${state.coords.lon.toFixed(2)}).`;
      },
      () => { status.textContent = "Location access was blocked. Type a village or town instead."; },
      { timeout: 10000, maximumAge: 600000 },
    );
  });
  $("city").addEventListener("input", () => { if ($("city").value.trim()) { state.coords = null; $("locate-status").textContent = ""; } });

  const sliders = [["temp", "temp-out", " °C"], ["humidity", "hum-out", "%"], ["rain", "rain-out", " mm"]];
  const syncSliders = () => sliders.forEach(([i, o, u]) => ($(o).textContent = $(i).value + u));
  sliders.forEach(([i]) => $(i).addEventListener("input", () => {
    syncSliders();
    document.querySelectorAll("#presets button").forEach((b) => b.setAttribute("aria-pressed", "false"));
  }));
  document.querySelectorAll("#presets button").forEach((btn) => {
    btn.setAttribute("aria-pressed", "false");
    btn.addEventListener("click", () => {
      $("temp").value = btn.dataset.t; $("humidity").value = btn.dataset.h; $("rain").value = btn.dataset.r;
      syncSliders();
      document.querySelectorAll("#presets button").forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
    });
  });

  // Leave ordinary uploads untouched. Reduce only oversized photos in the
  // browser, below Vercel's 4.5 MB multipart request limit.
  const MAX_PHOTO_UPLOAD_BYTES = 4_000_000;
  async function fitPhotoForUpload(file) {
    if (file.size <= MAX_PHOTO_UPLOAD_BYTES) return file;
    const url = URL.createObjectURL(file);
    try {
      const image = new Image();
      await new Promise((resolve, reject) => {
        image.onload = resolve;
        image.onerror = () => reject(new Error("This large photo cannot be opened. Choose a JPG or PNG."));
        image.src = url;
      });
      if (!image.naturalWidth || !image.naturalHeight) throw new Error("This photo cannot be opened.");
      const canvas = document.createElement("canvas");
      const ctx = canvas.getContext("2d", { alpha: false });
      if (!ctx) throw new Error("Your browser cannot resize this photo. Choose a smaller JPG or PNG.");
      for (const edge of [2048, 1600, 1200]) {
        const scale = Math.min(1, edge / Math.max(image.naturalWidth, image.naturalHeight));
        canvas.width = Math.max(1, Math.round(image.naturalWidth * scale));
        canvas.height = Math.max(1, Math.round(image.naturalHeight * scale));
        ctx.fillStyle = "white";
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
        for (const quality of [0.92, 0.82, 0.72]) {
          const blob = await new Promise(resolve => canvas.toBlob(resolve, "image/jpeg", quality));
          if (blob && blob.size <= MAX_PHOTO_UPLOAD_BYTES) {
            return new File([blob], file.name.replace(/\.[^.]+$/, "") + ".jpg", {type:"image/jpeg"});
          }
        }
      }
      throw new Error("This photo is too large even after resizing. Choose a smaller JPG or PNG.");
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  // ---------- submit ----------
  function showFormError(msg) { const el = $("form-error"); el.textContent = msg; el.hidden = false; }
  function hideFormError() { $("form-error").hidden = true; }

  function resetResult() {
    state.result = null;
    $("results").hidden = true;
    $("check").hidden = false;
    for (const id of ["curve-block", "treat-block", "care-block", "diagnosis-details", "weather-block", "review-crop", "use-suggestion", "candidate-plans-block"]) $(id).hidden = true;
    for (const id of ["dx-latin","dx-crop","dx-name","dx-pathogen","dx-conf","crop-result","verdict-title","verdict-sub"]) $(id).textContent = "";
    $("dx-alt").innerHTML = "";
    $("candidate-plans").innerHTML = "";
    $("candidate-plans-details").open = false;
    $("result-photo").removeAttribute("src");
    if (state.chart) { state.chart.destroy(); state.chart = null; }
  }

  $("check-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    hideFormError();
    if (!state.file) { showFormError("Add a photo of the leaf first."); return; }

    const request = ++state.requestVersion;
    const fileVersion = state.fileVersion;
    resetResult();
    const fd = new FormData();
    const selectedFile = state.file;
    if ($("crop-select").value) fd.append("crop", $("crop-select").value);
    if ($("vision-consent").checked && state.health?.vision_fallback_available) fd.append("vision_consent", "true");
    fd.append("extent", document.querySelector('input[name="extent"]:checked').value);
    fd.append("weather_mode", state.wmode);
    if (state.wmode === "auto") {
      if (state.coords) { fd.append("lat", state.coords.lat); fd.append("lon", state.coords.lon); }
      else if ($("city").value.trim()) fd.append("city", $("city").value.trim());
    }
    fd.append("temp", $("temp").value);       // manual values double as the fallback
    fd.append("humidity", $("humidity").value);
    fd.append("rain_mm", $("rain").value);

    const btn = $("submit");
    btn.disabled = true;
    btn.textContent = "Checking the leaf…";
    try {
      let uploadFile = selectedFile;
      if (selectedFile.size > MAX_PHOTO_UPLOAD_BYTES) {
        btn.textContent = "Preparing the photo.";
        uploadFile = await fitPhotoForUpload(selectedFile);
        if (request !== state.requestVersion || fileVersion !== state.fileVersion) return;
        btn.textContent = "Checking the leaf.";
      }
      fd.append("image", uploadFile, uploadFile.name);
      const result = await api("/api/analyze", { method: "POST", body: fd });
      if (request !== state.requestVersion || fileVersion !== state.fileVersion) return;
      state.result = result;
      render(result, true);
    } catch (err) {
      if (request !== state.requestVersion || fileVersion !== state.fileVersion) return;
      resetResult();
      showFormError(err.message || "Something went wrong showing the result.");
    } finally {
      if (request === state.requestVersion && fileVersion === state.fileVersion) {
        btn.disabled = false;
        btn.textContent = "Check this leaf";
      }
    }
  });

  $("again").addEventListener("click", () => {
    $("results").hidden = true;
    $("check").hidden = false;
    window.scrollTo({ top: 0, behavior: "smooth" });
  });

  async function switchDisease(id) {
    const r = state.result;
    if (!r || r.diagnosis.rejected) return;
    const request = ++state.requestVersion;
    const fileVersion = state.fileVersion;
    try {
      const data = await api("/api/simulate", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ disease_id: id, extent: r.extent, weather_days: r.weather.days }),
      });
      if (request !== state.requestVersion || fileVersion !== state.fileVersion) return;
      state.result = { ...r, ...data, diagnosis: { ...r.diagnosis, chosen: id } };
      render(state.result, false);
    } catch (err) {
      if (request === state.requestVersion && fileVersion === state.fileVersion) alert(err.message);
    }
  }

  $("correct-crop").addEventListener("click", () => {
    $("results").hidden = true; $("check").hidden = false;
    $("crop-select").focus(); $("crop-select").scrollIntoView({behavior:"smooth", block:"center"});
  });
  $("review-crop").addEventListener("click", () => {
    $("results").hidden = true; $("check").hidden = false;
    $("crop-select").focus(); $("crop-select").scrollIntoView({behavior:"smooth", block:"center"});
  });
  $("use-suggestion").addEventListener("click", () => {
    const c=state.result?.diagnosis?.suggested_crop;
    if (c) { $("crop-select").value=c; $("results").hidden=true; $("check").hidden=false; $("crop-select").focus(); }
  });
  // ---------- candidate plans (conditional, no pesticide advice) ----------
  function candidateCurve(sim) {
    const points = sim?.no_action;
    if (!Array.isArray(points) || points.length < 2 || points.some(v => !Number.isFinite(v))) return "";
    const clamp = v => Math.max(0, Math.min(1, v));
    const coords = points.map((v, i) => `${12 + 296*i/(points.length-1)},${10 + 64*clamp(v)}`).join(" ");
    const marker = 10 + 64*clamp(sim.threshold);
    return `<svg class="candidate-curve" viewBox="0 0 320 96" role="img" aria-label="Hypothetical healthy leaf area without treatment">
      <path d="M12 10 V74 H308" fill="none" stroke="var(--rule-strong)"/>
      <line x1="12" y1="${marker}" x2="308" y2="${marker}" stroke="var(--sage)" stroke-dasharray="4 4"/>
      <polyline points="${coords}" fill="none" stroke="var(--soil)" stroke-width="2.5"/>
      <text x="12" y="90" font-size="10" fill="var(--ink-soft)">Today</text>
      <text x="308" y="90" text-anchor="end" font-size="10" fill="var(--ink-soft)">Day ${points.length - 1}</text>
    </svg>`;
  }

  function renderCandidatePlans(data) {
    const plans = (data.candidate_plans || []).filter(p => p.crop_score > 0.15);
    const root = $("candidate-plans");
    root.innerHTML = "";
    $("candidate-plans-block").hidden = !plans.length;
    $("candidate-plans-details").open = false;
    $("candidate-plans-title").textContent = `Explore possible crop plans (${plans.length} above 15%)`;
    for (const plan of plans) {
      const disease = plan.disease;
      const cropLabel = disease?.crop || state.diseases.find(d => d.id.split("_")[0] === plan.crop)?.crop || plan.crop;
      const card = document.createElement("article");
      card.className = "candidate-plan";
      const cropScore = (100*plan.crop_score).toFixed(2);
      const conditionText = !disease ? "Condition not reliably identified" : disease.is_healthy ? "Possible healthy leaf" : "Possible " + disease.name;
      const scoreText = plan.disease_score == null ? "" : ` · ${plan.disease_method === "field_v4" ? "Field disease score" : "Disease model score"}: ${(100*plan.disease_score).toFixed(2)}%`;
      const sim = plan.simulation;
      const projection = sim ? `<p><strong>Hypothetical untreated forecast:</strong> ${pct(sim.action.final_severity_no_action)}% affected by day ${sim.horizon_days} (model estimate, not a field measurement).</p>${candidateCurve(sim)}` :
        !disease ? "" : disease.is_healthy ? "<p>If the leaf is confirmed healthy, no disease treatment is indicated.</p>" : "<p>No weather-based spread model is available for this condition.</p>";
      card.innerHTML = `<h4>${esc(cropLabel)} · ${esc(cropScore)}%</h4>
        <p><strong>${esc(conditionText)}</strong></p>
        <p class="candidate-score">Crop model score: ${esc(cropScore)}%${esc(scoreText)}</p>
        ${disease ? `<p><strong>Compare symptoms:</strong> ${esc(disease.symptoms)}</p>${projection}
          <p><strong>Care only if confirmed:</strong> ${esc(plan.care_if_confirmed || "Ask a local agriculture officer.")}</p>` :
          "<p>Upload a clearer leaf photo or consult an agricultural specialist before choosing any treatment.</p>"}`;
      const confirm = document.createElement("button");
      confirm.type = "button";
      confirm.className = "link";
      confirm.textContent = `Confirm ${cropLabel} and check again`;
      confirm.addEventListener("click", () => {
        $("crop-select").value = plan.crop;
        $("results").hidden = true;
        $("check").hidden = false;
        $("crop-select").focus();
        $("crop-select").scrollIntoView({behavior:"smooth", block:"center"});
      });
      card.appendChild(confirm);
      root.appendChild(card);
    }
  }

  // ---------- results ----------
  function render(data, scroll) {
    $("check").hidden = true;
    $("results").hidden = false;
    $("result-photo").src = state.fileUrl;
    $("diagnosis-details").hidden = !!data.diagnosis.rejected;
    $("weather-block").hidden = !data.weather;
    renderCandidatePlans(data);
    $("review-crop").hidden = !data.diagnosis.crop_review;
    $("use-suggestion").hidden = !data.diagnosis.suggested_crop;
    if (data.diagnosis.rejected) {
      $("verdict").className = "verdict unknown";
      $("verdict-title").textContent = data.diagnosis.condition_review ? "Crop: " + data.diagnosis.crop + ". Condition uncertain" : data.diagnosis.crop_review ? "Confirm the crop" : "No supported crop detected";
      const labels=(data.diagnosis.crop_candidates || []).map(c => state.diseases.find(d => d.id.split("_")[0]===c.crop)?.crop || c.crop);
      $("verdict-sub").textContent = data.diagnosis.reason + (labels.length ? " Possible crops (unconfirmed): "+labels.join(", ")+".":"") + (data.diagnosis.suggested_crop ? " Optional vision suggestion (unconfirmed): "+data.diagnosis.suggested_crop+".":"");
      for (const id of ["curve-block","treat-block","care-block"]) $(id).hidden=true;
      if (data.weather) renderWeather(data.weather);
      if (scroll) window.scrollTo({top:0,behavior:"smooth"});
      return;
    }
    renderDiagnosis(data);
    $("care-block").hidden = !!data.diagnosis.guidance_blocked;
    if (data.diagnosis.guidance_blocked) {
      $("verdict").className = "verdict unknown";
      $("verdict-title").textContent = "Diagnosis needs confirmation";
      $("verdict-sub").textContent = "Confirm the crop, retake a clear close-up, or ask an agricultural professional to verify the condition. No confirmed treatment plan has been generated. See the provisional crop scenarios below when available.";
      $("curve-block").hidden = true; $("treat-block").hidden = true;
      if (state.chart) { state.chart.destroy(); state.chart = null; }
    } else {
      renderVerdict(data); renderCurve(data); renderRecommendation(data);
    }
    renderWeather(data.weather);
    if (scroll) window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function renderDiagnosis(data) {
    const dx = data.diagnosis, d = data.disease;
    const chosen = dx.chosen || dx.disease_id;
    const conf = (dx.top.find((t) => t.disease_id === chosen) || dx.top[0]).confidence;
    $("dx-latin").textContent = d.crop_scientific;
    $("dx-crop").textContent = d.crop;
    $("dx-name").textContent = d.is_healthy ? "Healthy leaf" : d.name;
    $("dx-pathogen").textContent = d.is_healthy ? "No signs of disease." : `Caused by ${d.pathogen}`;
    $("dx-bar").style.width = `${pct(conf)}%`;
    $("dx-conf").textContent = `Disease model score: ${pct(conf)}% (not a guaranteed diagnosis)`;
    if (dx.disease_method === "field_v4") $("dx-conf").textContent = "Field-adapted disease score: " + pct(conf) + "% (not a guaranteed diagnosis)";
    const candidates = (dx.crop_candidates || []).map(c => {
      const match = state.diseases.find(row => row.id.split("_")[0] === c.crop);
      return `${match?.crop || c.crop} (${pct(c.score)}%)`;
    });
    $("crop-result").textContent = dx.crop_method === "user_selected" ? "Crop selected by you" : `${dx.crop_method === "legacy_model" ? "Original model" : dx.crop_method === "field_v5_crop" ? "V5 crop verifier" : "Automatic crop model"} candidates: ${candidates.join(", ")}`;
    if (dx.guidance_blocked) $("dx-name").textContent = `Possible: ${$("dx-name").textContent}`;
    $("dx-symptoms").textContent = d.symptoms;
    $("dx-favoured").textContent = d.favoured_by;
    $("dx-favoured").previousElementSibling.hidden = $("dx-favoured").hidden = d.is_healthy;
    $("dx-warnings").innerHTML = dx.quality_warnings.map((w) => `<li>${esc(w)}</li>`).join("");

    const alt = $("dx-alt");
    alt.innerHTML = "";
    if (dx.low_confidence || dx.guidance_blocked) {
      const others = dx.top.filter((t) => t.disease_id !== chosen && t.confidence >= 0.1).slice(0, 1);
      const box = document.createElement("div");
      box.className = "alt";
      box.innerHTML = "<p>We’re not certain about this one. Compare the photo with the description below, or retake it closer and in daylight.</p>";
      if (!dx.guidance_blocked) others.forEach((o) => {
        const info = state.byId[o.disease_id];
        const b = document.createElement("button");
        b.type = "button"; b.className = "link";
        b.textContent = `See the result for ${info ? fullName(info).toLowerCase() : o.disease_id} instead (${pct(o.confidence)}%)`;
        b.addEventListener("click", () => switchDisease(o.disease_id));
        box.appendChild(b);
      });
      alt.appendChild(box);
    }
  }

  function renderVerdict(data) {
    const { simulation: sim, weather, disease: d } = data;
    const v = $("verdict");
    const days = weather.days;
    let status, title, sub;

    if (d.is_healthy) {
      status = "healthy";
      title = `This ${d.crop.toLowerCase()} leaf looks healthy.`;
      sub = "Nothing to spray. Keep checking your plants twice a week, especially after rain.";
    } else if (!sim) {
      status = "unknown";
      if (d.pathogen_type === "viral") {
        title = "Remove infected plants early.";
        sub = "No spray cures a virus. The steps below slow its spread to healthy plants.";
      } else {
        title = `Treat ${d.name.toLowerCase()} early.`;
        sub = "We haven’t modelled how this condition spreads with the weather yet, so there’s no forecast. The care steps below still apply, and most leaf problems are far easier to control in the first few days.";
      }
    } else {
      const a = sim.action;
      const limit = pct(sim.threshold);
      const maxDelay = Object.keys(sim.treated).length - 1;
      status = a.status;
      switch (a.status) {
        case "low_risk":
          title = "No spray needed yet.";
          sub = `With this weather, damage stays under ${limit}% of the leaf area for the next ${sim.horizon_days} days, even untreated. Check again in three days, or after rain.`;
          break;
        case "act_by":
          if (a.latest_spray_day === 0) {
            title = "Spray today.";
            sub = `Waiting even a day lets damage pass ${limit}% of the leaf area within two weeks.`;
          } else {
            title = `Spray by ${longDay(days[a.latest_spray_day].date)}.`;
            sub = a.latest_spray_day >= maxDelay
              ? `You have at least ${plural(a.latest_spray_day, "day")}, though spraying sooner keeps more of the crop healthy.`
              : `You have ${plural(a.latest_spray_day, "day")}. Spray any later and damage passes ${limit}% of the leaf area.`;
          }
          break;
        case "spread_warning": {
          const k = a.untreated_crosses_threshold_on_day;
          title = `Act before ${longDay(addDays(days[0].date, k))}.`;
          sub = `Untreated, damage passes ${limit}% of the leaf area around then. Treating before that day matters most.`;
          break;
        }
        default:
          title = "Spray today, and remove infected leaves.";
          sub = `Damage will pass ${limit}% of the leaf area even with a spray today. Spraying now still slows it a lot.`;
      }
    }
    v.className = `verdict ${status}`;
    void v.offsetWidth;
    v.classList.add("reveal");
    $("verdict-title").textContent = title;
    $("verdict-sub").textContent = sub;
  }

  function renderCurve(data) {
    const sim = data.simulation;
    $("curve-block").hidden = !sim;
    if (!sim) return;

    const hasTreat = Object.keys(sim.treated).length > 0;
    document.querySelectorAll("[data-treat]").forEach((el) => (el.hidden = !hasTreat));
    const days = data.weather.days;
    const labels = sim.no_action.map((_, i) => (i === 0 ? "Today" : shortDay(addDays(days[0].date, i))));

    let delay = 3;
    if (hasTreat) {
      const maxDelay = Object.keys(sim.treated).length - 1;
      $("delay").max = maxDelay;
      if (sim.action.status === "act_by" && sim.action.latest_spray_day !== null) delay = sim.action.latest_spray_day + 2;
      delay = Math.max(1, Math.min(delay, maxDelay));
      $("delay").value = delay;
    }

    if (!window.Chart) { $("chart-fallback").hidden = false; updateReadout(); return; }
    if (Chart.defaults?.font) Chart.defaults.font.family = getComputedStyle(document.body).fontFamily;

    const datasets = [line("No treatment", sim.no_action.map(healthPct), COLORS.none, { borderWidth: 2.5 })];
    if (hasTreat) {
      datasets.push(line("Spray today", sim.treated["0"].map(healthPct), COLORS.today, { borderWidth: 2.5 }));
      datasets.push(line("Spray later", sim.treated[String(delay)].map(healthPct), COLORS.delay, { borderDash: [6, 5], borderWidth: 2 }));
    }
    datasets.push(line("Damage limit", sim.no_action.map(() => healthPct(sim.threshold)), COLORS.limit,
      { borderDash: [2, 4], borderWidth: 1.5, pointHoverRadius: 0 }));
    const minY = Math.max(0, Math.floor(Math.min(...sim.no_action.map(healthPct)) / 10) * 10 - 10);

    if (state.chart) state.chart.destroy();
    state.chart = new Chart($("chart"), {
      type: "line",
      data: { labels, datasets },
      options: {
        responsive: true, maintainAspectRatio: false,
        animation: matchMedia("(prefers-reduced-motion: reduce)").matches ? false : { duration: 600 },
        interaction: { mode: "index", intersect: false },
        plugins: { legend: { display: false },
          tooltip: { callbacks: { label: (c) => ` ${c.dataset.label}: ${c.parsed.y}% healthy` } } },
        scales: {
          y: { min: minY, max: 100, border: { display: false }, grid: { color: COLORS.grid },
               ticks: { color: COLORS.text, callback: (v) => `${v}%` },
               title: { display: true, text: "Healthy leaf area", color: COLORS.text } },
          x: { grid: { display: false }, border: { color: COLORS.grid },
               ticks: { color: COLORS.text, maxRotation: 0, autoSkipPadding: 14 } },
        },
      },
    });
    updateReadout();
  }

  function line(label, data, color, extra = {}) {
    return { label, data, borderColor: color, backgroundColor: color, tension: .3, pointRadius: 0, pointHoverRadius: 4, fill: false, ...extra };
  }

  $("delay").addEventListener("input", () => {
    const sim = state.result?.simulation;
    if (!sim || !sim.treated["0"]) return;
    if (state.chart) { state.chart.data.datasets[2].data = sim.treated[$("delay").value].map(healthPct); state.chart.update("none"); }
    updateReadout();
  });

  function updateReadout() {
    const { simulation: sim, weather } = state.result;
    const end = (arr) => healthPct(arr[arr.length - 1]);
    if (!sim.treated["0"]) {
      $("readout").innerHTML = `In ${sim.horizon_days} days, about <strong>${end(sim.no_action)}%</strong> of the leaf area is still healthy if nothing is done.`;
      return;
    }
    const d = Number($("delay").value);
    $("delay-out").textContent = plural(d, "day");
    $("key-delay").textContent = `Spray in ${plural(d, "day")}`;
    const when = d === 0 ? "today" : `on ${shortDay(weather.days[d].date)}`;
    $("readout").innerHTML =
      `In ${sim.horizon_days} days the healthy leaf area is <strong>${end(sim.treated["0"])}%</strong> if you spray today, ` +
      `<strong>${end(sim.treated[String(d)])}%</strong> if you spray ${esc(when)}, and <strong>${end(sim.no_action)}%</strong> if you don’t spray.`;
  }

  function renderRecommendation(data) {
    const rec = data.recommendation;
    $("care").textContent = rec.cultural_practices;
    $("treat-block").hidden = data.disease.is_healthy;
    const body = $("rec-body");
    if (!rec.primary) { body.innerHTML = rec.notes.map((n) => `<p class="rec-note">${esc(n)}</p>`).join(""); return; }
    const p = rec.primary;
    const traits = [
      p.mode === "systemic" ? "Absorbed into the leaf" : "Protects the leaf surface",
      `lasts about ${p.protection_days} days`,
      p.rainfast ? "stays on in rain" : "washes off in heavy rain",
      `${p.cost_level} cost`,
      `resistance group ${p.frac_group}`,
    ].join(", ");
    body.innerHTML = `
      <p class="product">${esc(p.product)}</p>
      <p class="rate">Mix <strong>${esc(p.typical_rate)}</strong>.</p>
      <p class="traits">${esc(traits)}.</p>
      ${p.why.length ? `<ul class="why">${p.why.map((w) => `<li>Chosen because ${esc(w)}.</li>`).join("")}</ul>` : ""}
      <p class="rec-note">${esc(p.notes)}</p>
      <ul class="rec-list">${rec.notes.map((n) => `<li>${esc(n)}</li>`).join("")}</ul>
      ${rec.alternatives.length ? `<div class="alts"><p>If you can’t get it:</p>${rec.alternatives
        .map((a) => `<p><strong>${esc(a.product)}</strong>, ${esc(a.typical_rate)}</p>`).join("")}</div>` : ""}`;
  }

  function renderWeather(w) {
    const parts = [];
    if (w.warning) parts.push(w.warning);
    if (w.source === "live") {
      parts.push(`Forecast for ${w.location}.`);
      if (w.live_days < w.days.length) parts.push(`Days in grey italics after day ${w.live_days} repeat the forecast average.`);
    } else {
      parts.push("Conditions you set, applied to every day.");
    }
    $("weather-meta").textContent = parts.join(" ");
    const cls = (d) => (d.extrapolated ? ' class="est"' : "");
    const row = (label, f) => `<tr><td>${label}</td>${w.days.map((d) => `<td${cls(d)}>${f(d)}</td>`).join("")}</tr>`;
    $("days").innerHTML =
      `<thead><tr><th></th>${w.days.map((d) => `<th${cls(d)}>${esc(shortDay(d.date))}</th>`).join("")}</tr></thead><tbody>` +
      row("Temp.", (d) => `${Math.round(d.temp)}°`) +
      row("Humidity", (d) => `${Math.round(d.humidity)}%`) +
      row("Rain", (d) => (d.rain_mm > 0 ? `${d.rain_mm} mm` : "–")) + "</tbody>";
  }

  // Phone menu: open/close the sprout menu.
  const navToggle = document.querySelector(".nav-toggle");
  const siteNav = document.getElementById("site-nav");
  if (navToggle && siteNav) {
    const setMenu = (open) => {
      siteNav.classList.toggle("open", open);
      navToggle.setAttribute("aria-expanded", String(open));
      navToggle.setAttribute("aria-label", open ? "Close menu" : "Open menu");
      navToggle.querySelector(".nav-toggle-label").textContent = open ? "Close" : "Menu";
    };
    navToggle.addEventListener("click", () => setMenu(!siteNav.classList.contains("open")));
    siteNav.addEventListener("click", (e) => { if (e.target.closest("a")) setMenu(false); });
    document.addEventListener("click", (e) => { if (!e.target.closest(".masthead")) setMenu(false); });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && siteNav.classList.contains("open")) { setMenu(false); navToggle.focus(); }
    });
  }

  syncSliders();
  init();
})();
