(() => {
  const $ = (s) => document.querySelector(s);
  const { t } = window.I18N;
  const NAME = (k) => t("name_" + k);
  const pct = (v) => (v * 100).toFixed(1) + "%";
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  const fileInput = $("#file"), drop = $("#drop"), btn = $("#btn"), err = $("#err");
  let file = null, last = null, layer = "overlay", refIdx = 0, model = null;
  $("#pdate").valueAsDate = new Date();

  // ---------- model card ----------
  let modelFailed = false;
  function renderModelCard() {
    let rows;
    if (model) {
      const m = model;
      rows = [[t("m_arch"), m.arch], [t("m_input"), m.image_size + " px"]];
      if (m.macro_auc) {
        rows.push([t("m_macro_auc"), m.macro_auc.toFixed(3) + ` (95% CI ${m.macro_auc_ci95[0].toFixed(3)}–${m.macro_auc_ci95[1].toFixed(3)})`]);
        rows.push([t("m_auc_pneu"), m.per_class.PNEUMONIA.auc.toFixed(3)]);
        rows.push([t("m_auc_les"), m.per_class.LUNG_LESION.auc.toFixed(3)]);
        rows.push([t("m_sens"), pct(m.screening.sensitivity)]);
        rows.push([t("m_spec"), pct(m.screening.specificity)]);
        rows.push([t("m_n_test"), m.n_test.toLocaleString(window.I18N.locale)]);
      }
    } else {
      rows = [[t("m_status"), t(modelFailed ? "m_unavailable" : "model_loading")]];
    }
    $("#model-card").innerHTML = rows.map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${esc(v)}</dd></div>`).join("");
  }
  fetch("/api/model").then((r) => r.json()).then((m) => { model = m; renderModelCard(); })
    .catch(() => { modelFailed = true; renderModelCard(); });

  // ---------- upload ----------
  function setFile(f) {
    file = f || null;
    err.hidden = true;
    btn.disabled = !file;
    $("#fname").textContent = file ? `${file.name} (${(file.size / 1048576).toFixed(1)} MB)` : "";
    const t = $("#thumb");
    if (file && /^image\/(png|jpe?g|bmp)$/.test(file.type)) {
      t.src = URL.createObjectURL(file); t.hidden = false;
    } else { t.hidden = true; }
  }
  fileInput.addEventListener("change", () => setFile(fileInput.files[0]));
  drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); } });
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("drag"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("drag"); }));
  drop.addEventListener("drop", (e) => { if (e.dataTransfer.files[0]) setFile(e.dataTransfer.files[0]); });

  let busy = false, errCode = null, errText = "";
  const setBtnLabel = () => { btn.querySelector(".btn-label").textContent = t(busy ? "btn_analyzing" : "btn_analyze"); };
  function showError() {
    // Server errors carry a code so they can be shown in the current language.
    err.textContent = errCode && window.I18N.has("err_" + errCode) ? t("err_" + errCode) : (errText || t("analysis_failed"));
    err.hidden = false;
  }

  $("#form").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!file) return;
    busy = true; btn.classList.add("loading"); btn.disabled = true; setBtnLabel();
    err.hidden = true; errCode = null;
    try {
      const fd = new FormData(); fd.append("file", file); fd.append("lang", window.I18N.lang);
      const r = await fetch("/api/analyze", { method: "POST", body: fd });
      const data = await r.json().catch(() => ({ code: r.status === 413 ? "too_large" : null }));
      if (!r.ok) { errCode = data.code; throw new Error(data.error || t("analysis_failed")); }
      last = data; render(data);
    } catch (ex) {
      errText = ex.message; showError();
    } finally {
      busy = false; btn.classList.remove("loading"); btn.disabled = !file; setBtnLabel();
    }
  });
  $("#reset").addEventListener("click", () => {
    setFile(null); fileInput.value = ""; $("#result").hidden = true; $("#empty").hidden = false; $("#reset").hidden = true; drop.focus();
  });

  // ---------- view layers ----------
  document.querySelectorAll("[data-layer]").forEach((b) => b.addEventListener("click", () => {
    layer = b.dataset.layer;
    document.querySelectorAll("[data-layer]").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    showLayer();
  }));
  function showLayer() {
    if (!last) return;
    const src = last.images[layer] || last.images.original;
    $("#img-patient").src = src;
    $("#cap-patient").textContent = last.images[layer] ? "" : (layer === "original" ? "" : t("no_area"));
  }
  const nextRef = $("#next-ref");
  if (nextRef) nextRef.addEventListener("click", () => {
    refIdx = (refIdx + 1) % window.REFS.length; $("#img-ref").src = window.REF_BASE + window.REFS[refIdx];
  });

  // ---------- explanation tabs ----------
  const tabs = [["#tab-pat", "#exp-pat"], ["#tab-doc", "#exp-doc"]];
  tabs.forEach(([t, p]) => $(t).addEventListener("click", () => {
    tabs.forEach(([t2, p2]) => { $(t2).setAttribute("aria-selected", String(t2 === t)); $(p2).hidden = t2 !== t; });
  }));
  $("#print").addEventListener("click", () => window.print());

  // ---------- demo mode: /?demo=<file in static/samples> (presentations) ----------
  const demo = new URLSearchParams(location.search).get("demo");
  if (demo && /^[\w.-]+$/.test(demo)) {
    fetch(window.SAMPLE_BASE + demo).then((r) => r.ok ? r.blob() : Promise.reject())
      .then((b) => { setFile(new File([b], demo, { type: b.type || "image/png" })); $("#form").requestSubmit(); })
      .catch(() => {});
  }

  // ---------- render ----------
  function render(d, scroll = true) {
    $("#empty").hidden = true; $("#result").hidden = false; $("#reset").hidden = false;
    const p = d.probabilities;
    const tri = $("#triage");
    let cls, icon, title, sub;
    if (d.uncertain) {
      cls = "warn"; icon = "#i-help"; title = t("unc_title");
      sub = t("unc_sub", pct(d.abnormal_probability));
    } else if (d.flagged) {
      cls = "crit"; icon = "#i-alert"; title = t("flag_title", NAME(d.explained_class));
      sub = t("flag_sub", pct(d.abnormal_probability), pct(d.threshold));
    } else {
      cls = "ok"; icon = "#i-check"; title = t("ok_title");
      sub = t("ok_sub", pct(d.abnormal_probability), pct(d.threshold));
    }
    tri.className = "triage " + cls;
    $("#triage-icon").setAttribute("href", icon);
    $("#triage-title").textContent = title;
    $("#triage-sub").textContent = sub;

    const w = $("#warnings");
    w.innerHTML = d.warnings.map((x) => `<li>${esc(t("warn_" + x))}</li>`).join("");
    w.hidden = !d.warnings.length;

    $("#probs").innerHTML = ["NORMAL", "PNEUMONIA", "LUNG_LESION"].map((k) => `
      <div class="prob-row">
        <div class="prob-top"><span class="prob-name">${NAME(k)}${k === d.prediction ? ` <span class="tag">${t("highest")}</span>` : ""}</span><strong>${pct(p[k])}</strong></div>
        <div class="bar" role="progressbar" aria-label="${esc(NAME(k))}" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${(p[k] * 100).toFixed(1)}"><span class="c-${k}" style="width:${(p[k] * 100).toFixed(1)}%"></span></div>
      </div>`).join("");

    $("#exp-pat").innerHTML = patientText(d);
    $("#exp-doc").innerHTML = doctorText(d);
    const name = $("#pname").value.trim(), date = $("#pdate").value;
    $("#print-patient").textContent = [name && `${t("print_patient")}: ${name}`, date && `${t("print_date")}: ${date}`].filter(Boolean).join("  ·  ");
    showLayer();
    if (scroll) tri.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });
  }

  function patientText(d) {
    const c = d.flagged || d.prediction !== "NORMAL" ? d.explained_class : "NORMAL";
    const unc = d.uncertain ? t("pat_uncertain") : "";
    return t("pat_" + c) + unc + `<p class="next"><strong>${t("next_label")}</strong> ${t("next_" + c)}</p>`;
  }

  function doctorText(d) {
    const p = d.probabilities;
    const loc = model && model.localization;
    const locTxt = loc ? Object.entries(loc).map(([k, v]) => t("doc_loc_item", k, pct(v.pointing_game), pct(v.random_point_baseline))).join("; ") : "n/a";
    const pc = model && model.per_class;
    const perf = pc ? t("doc_perf", pct(pc.PNEUMONIA.sensitivity), pct(pc.PNEUMONIA.specificity),
      pct(pc.LUNG_LESION.sensitivity), pct(pc.LUNG_LESION.specificity)) : "";
    const items = t("doc_items", model ? model.temperature.toFixed(2) : "?", pct(p.NORMAL), pct(p.PNEUMONIA), pct(p.LUNG_LESION),
      pct(d.threshold), perf, locTxt);
    return "<ul>" + items.map((x) => `<li>${x}</li>`).join("") + "</ul>";
  }

  // ---------- language switch: re-render everything already on screen ----------
  window.I18N.onChange(() => {
    renderModelCard();
    setBtnLabel();
    if (!err.hidden) showError();
    if (last) render(last, false);
  });
})();
