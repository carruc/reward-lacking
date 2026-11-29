"use strict";

(() => {
  const C = window.DiagCharts;
  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  const state = {
    catalog: null,
    activeTab: "overview",
    sortCol: "clean_wf1",
    sortAsc: false,
    selectedCurveIds: [],
    curveData: [],
    extData: null,
    extGallerySlice: "worst_overconfident_errors",
    extCellSamples: [],
    testData: null,
    probesMeta: null,
    selectedProbeIds: [],
    probeDetails: [],
    lbItems: [],
    lbIdx: 0,
  };

  function className(id) {
    if (!state.catalog || !state.catalog.classes) return `C${id}`;
    const found = state.catalog.classes[id];
    return found ? found.short_name : `C${id}`;
  }

  function classFullNames() {
    if (!state.catalog || !state.catalog.classes) {
      return Array.from({ length: 10 }, (_, i) => `Class ${i}`);
    }
    return state.catalog.classes.map((c) => c.short_name);
  }

  function fmt(v, digits = 4) {
    if (v === null || v === undefined || !Number.isFinite(Number(v))) return "—";
    return Number(v).toFixed(digits);
  }

  async function apiGet(url) {
    const resp = await fetch(url);
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
    return data;
  }

  async function apiPost(url, body) {
    const resp = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
    return data;
  }

  function showBanner(msg) {
    const b = $("#boot-banner");
    if (!msg) { b.classList.add("hidden"); return; }
    b.textContent = msg;
    b.classList.remove("hidden");
  }

  // ---------- Health & Boot ----------
  async function refreshHealth() {
    const pill = $("#gpu-pill");
    try {
      const h = await apiGet("/api/health");
      if (h.cuda_available && h.gpu_free_mb !== null) {
        const freeGb = (h.gpu_free_mb / 1024).toFixed(1);
        const totGb = (h.gpu_total_mb / 1024).toFixed(1);
        pill.textContent = `GPU: ${freeGb}/${totGb} GB free`;
        pill.className = Number(freeGb) >= 2.5 ? "pill ok" : "pill warn";
      } else {
        pill.textContent = "Server OK (CPU mode)";
        pill.className = "pill ok";
      }
    } catch (err) {
      pill.textContent = "Server offline";
      pill.className = "pill warn";
    }
  }

  async function loadCatalog(refresh = false) {
    try {
      showBanner("");
      const url = refresh ? "/api/catalog?refresh=1" : "/api/catalog";
      const cat = await apiGet(url);
      state.catalog = cat;
      populateSelectors();
      renderOverview();
      if (state.selectedCurveIds.length === 0) applyCurvePreset("overnight28_f0");
      if (state.activeTab === "curves") renderCurvesTab();
      if (state.activeTab === "external") loadExternal();
      if (state.activeTab === "test") loadTestShift();
      if (state.activeTab === "internal") loadProbesTab();
    } catch (err) {
      showBanner(`Failed to load diagnostics catalog: ${err.message}. Run uv run serve-diagnostics.`);
    }
  }

  function populateSelectors() {
    const cat = state.catalog;
    if (!cat) return;
    const runs = cat.runs || [];

    // Overview suite & arch filters
    const suiteSel = $("#filter-suite");
    const curSuite = suiteSel.value;
    suiteSel.innerHTML = `<option value="all">All Suites</option>` +
      (cat.suites || []).map((s) => `<option value="${C.escapeHtml(s)}">${C.escapeHtml(s)}</option>`).join("");
    if (curSuite) suiteSel.value = curSuite;

    const archSel = $("#filter-arch");
    const curArch = archSel.value;
    const archs = Array.from(new Set(runs.map((r) => r.arch).filter(Boolean))).sort();
    archSel.innerHTML = `<option value="all">All Backbones</option>` +
      archs.map((a) => `<option value="${C.escapeHtml(a)}">${C.escapeHtml(a)}</option>`).join("");
    if (curArch) archSel.value = curArch;

    // Training curves add select
    const histRuns = runs.filter((r) => r.has_history);
    $("#curves-add-select").innerHTML = `<option value="">+ Add run to plot...</option>` +
      histRuns.map((r) => `<option value="${C.escapeHtml(r.id)}">${C.escapeHtml(r.id)} (WF1 ${fmt(r.clean_wf1)})</option>`).join("");

    // External diagnostics selector (sorted best clean WF1 first)
    const evalRuns = runs.filter((r) => r.has_clean_eval)
      .slice()
      .sort((a, b) => (b.clean_wf1 || 0) - (a.clean_wf1 || 0));
    const extSel = $("#ext-run-select");
    const prevExt = extSel.value;
    extSel.innerHTML = evalRuns.map((r) =>
      `<option value="${C.escapeHtml(r.id)}">${C.escapeHtml(r.label)} — WF1 ${fmt(r.clean_wf1)}</option>`
    ).join("");
    if (prevExt && evalRuns.some((r) => r.id === prevExt)) {
      extSel.value = prevExt;
    } else if (evalRuns.some((r) => r.id === "ensemble/overnight_281126__hedged_050")) {
      extSel.value = "ensemble/overnight_281126__hedged_050";
    }

    // Public test selectors (runs with test preds + submissions)
    const testRuns = runs.filter((r) => r.has_test_preds)
      .slice()
      .sort((a, b) => (b.clean_wf1 || 0) - (a.clean_wf1 || 0));
    const subItems = (cat.submissions || []).filter((s) => s.has_probs);
    const testOpts = testRuns.map((r) => ({ id: r.id, text: `${r.label}${r.clean_wf1 ? ` (OOF ${fmt(r.clean_wf1)})` : ""}` }))
      .concat(subItems.map((s) => ({ id: s.id, text: `[CSV] ${s.name}` })));

    const selA = $("#test-a-select");
    const selB = $("#test-b-select");
    const prevA = selA.value;
    const prevB = selB.value;
    selA.innerHTML = testOpts.map((o) => `<option value="${C.escapeHtml(o.id)}">${C.escapeHtml(o.text)}</option>`).join("");
    selB.innerHTML = `<option value="">None (single model shift)</option>` +
      testOpts.map((o) => `<option value="${C.escapeHtml(o.id)}">${C.escapeHtml(o.text)}</option>`).join("");

    if (prevA && testOpts.some((o) => o.id === prevA)) selA.value = prevA;
    else if (testOpts.some((o) => o.id === "ensemble/overnight_281126__hedged_050")) selA.value = "ensemble/overnight_281126__hedged_050";

    if (prevB && testOpts.some((o) => o.id === prevB)) selB.value = prevB;
    else if (testOpts.some((o) => o.id === "ensemble/overnight_281126__clean_opt_logit")) selB.value = "ensemble/overnight_281126__clean_opt_logit";

    // Probeable checkpoints selector
    const ckptRuns = runs.filter((r) => r.has_checkpoint)
      .slice()
      .sort((a, b) => (b.clean_wf1 || 0) - (a.clean_wf1 || 0));
    const pSel = $("#probe-target-select");
    const prevP = pSel.value;
    pSel.innerHTML = ckptRuns.map((r) =>
      `<option value="${C.escapeHtml(r.id)}">${C.escapeHtml(r.id)}${r.probe_id ? " [probed]" : ""} — WF1 ${fmt(r.clean_wf1)}</option>`
    ).join("");
    if (prevP && ckptRuns.some((r) => r.id === prevP)) pSel.value = prevP;
  }

  // ---------- TAB 1: OVERVIEW & LB ----------
  function renderOverview() {
    const cat = state.catalog;
    if (!cat) return;
    const runs = cat.runs || [];
    const evalRuns = runs.filter((r) => r.clean_wf1 !== null && r.clean_wf1 !== undefined);
    const bestRun = evalRuns.slice().sort((a, b) => (b.clean_wf1 || 0) - (a.clean_wf1 || 0))[0];
    const lb = cat.leaderboard || [];
    const bestLb = lb.slice().sort((a, b) => (b.public_lb || 0) - (a.public_lb || 0))[0];
    const nCkpts = runs.filter((r) => r.has_checkpoint).length;
    const nProbes = (cat.probes || []).length;

    $("#ov-kpis").innerHTML = [
      { label: "Best Local OOF WF1", val: bestRun ? fmt(bestRun.clean_wf1) : "—", sub: bestRun ? bestRun.label : "" },
      { label: "Best Public LB WF1", val: bestLb ? fmt(bestLb.public_lb) : "—", sub: bestLb ? bestLb.name : "" },
      { label: "Discovered Runs", val: String(runs.length), sub: `${cat.suites.length} suites, ${nCkpts} checkpoints` },
      { label: "Dataset Splits", val: `${cat.dataset.n_clean} / ${cat.dataset.n_overexposed}`, sub: `Clean / OV, ${cat.dataset.n_test} test` },
      { label: "Internal Probes", val: String(nProbes), sub: "Cached layer-wise probes" },
    ].map((k) => `<div class="kpi"><div class="k-label">${C.escapeHtml(k.label)}</div><div class="k-val">${C.escapeHtml(k.val)}</div><div class="k-sub">${C.escapeHtml(k.sub)}</div></div>`).join("");

    C.renderScatterProgression($("#chart-lb-scatter"), lb);

    const lbTbody = $("#lb-table tbody");
    lbTbody.innerHTML = lb.map((e) => {
      const gap = (e.local_cv_wf1 !== null && e.local_cv_wf1 !== undefined)
        ? (e.local_cv_wf1 - e.public_lb)
        : null;
      return `<tr>
        <td><b>${C.escapeHtml(e.name)}</b><div class="hint">${C.escapeHtml(e.notes || "")}</div></td>
        <td>${C.escapeHtml(e.local_cv_scope || "—")}</td>
        <td class="num">${fmt(e.local_cv_wf1)}</td>
        <td class="num"><b>${fmt(e.public_lb)}</b></td>
        <td class="num">${gap === null ? "—" : `${gap >= 0 ? "+" : ""}${gap.toFixed(4)}`}</td>
        <td>${C.escapeHtml(e.date || "—")}</td>
      </tr>`;
    }).join("");

    renderRunsTable();
  }

  function renderRunsTable() {
    if (!state.catalog) return;
    const q = ($("#run-search").value || "").toLowerCase().trim();
    const suite = $("#filter-suite").value;
    const kind = $("#filter-kind").value;
    const arch = $("#filter-arch").value;

    let rows = (state.catalog.runs || []).filter((r) => {
      if (suite !== "all" && r.suite !== suite) return false;
      if (kind !== "all" && r.kind !== kind) return false;
      if (arch !== "all" && r.arch !== arch) return false;
      if (q && !r.id.toLowerCase().includes(q) && !r.arch.toLowerCase().includes(q) && !r.stage.toLowerCase().includes(q)) return false;
      return true;
    });

    const col = state.sortCol;
    const dir = state.sortAsc ? 1 : -1;
    rows.sort((a, b) => {
      const va = a[col];
      const vb = b[col];
      if (va === null || va === undefined) return 1;
      if (vb === null || vb === undefined) return -1;
      if (typeof va === "number" && typeof vb === "number") return (va - vb) * dir;
      return String(va).localeCompare(String(vb)) * dir;
    });

    const tbody = $("#runs-table tbody");
    tbody.innerHTML = rows.map((r) => {
      const checked = state.selectedCurveIds.includes(r.id) ? "checked" : "";
      const ovVal = r.ov_raw_wf1 ?? r.shifted_wf1;
      const ovLabel = r.ov_raw_wf1 !== null && r.ov_raw_wf1 !== undefined
        ? `${fmt(r.ov_raw_wf1)}${r.ov_restored_wf1 ? ` / ${fmt(r.ov_restored_wf1)}` : ""}`
        : (r.shifted_wf1 ? `shift ${fmt(r.shifted_wf1)}` : "—");
      return `<tr>
        <td>${r.has_history ? `<input type="checkbox" class="cmp-chk" data-id="${C.escapeHtml(r.id)}" ${checked}>` : ""}</td>
        <td><code>${C.escapeHtml(r.id)}</code></td>
        <td>${C.escapeHtml(r.suite)}</td>
        <td>${C.escapeHtml(r.arch)}</td>
        <td>${C.escapeHtml(r.stage || r.kind)}</td>
        <td class="num"><b>${fmt(r.clean_wf1)}</b></td>
        <td class="num">${fmt(r.clean_acc)}</td>
        <td class="num">${C.escapeHtml(ovLabel)}</td>
        <td class="num">${r.epochs_ran ?? "—"}</td>
        <td>
          ${r.has_history ? `<button class="btn small act-curves" data-id="${C.escapeHtml(r.id)}">Curves</button>` : ""}
          ${r.has_clean_eval ? `<button class="btn small act-ext" data-id="${C.escapeHtml(r.id)}">External</button>` : ""}
          ${r.has_checkpoint ? `<button class="btn small act-probe" data-id="${C.escapeHtml(r.id)}">${r.probe_id ? "View Probe" : "Probe"}</button>` : ""}
        </td>
      </tr>`;
    }).join("");

    updateCompareBtn();
  }

  function updateCompareBtn() {
    $("#btn-compare-selected").textContent = `Plot Selected Curves (${state.selectedCurveIds.length})`;
  }

  // ---------- TAB 2: TRAINING CURVES ----------
  function applyCurvePreset(name) {
    if (!state.catalog) return;
    const avail = new Set((state.catalog.runs || []).filter((r) => r.has_history).map((r) => r.id));
    const presets = {
      overnight28_f0: [
        "overnight_281126/convnext_large__ce__hedged_gamma/fold0",
        "overnight_281126/convnext_large__ce__clean/fold0",
        "overnight_281126/dinov2_vitl14__ce__clean/fold0",
        "overnight_281126/eva02_large__ce__clean/fold0",
        "overnight_281126/swin_large__ce__clean/fold0",
      ],
      scratch_vs_pt: [
        "fold0_screen/convnext_tiny__scratch__stage0_clean__fold0",
        "fold0_screen/convnext_tiny__pretrained__stage0_clean__fold0",
        "fold0_screen/convnext_tiny__scratch__stage1_geom__fold0",
        "fold0_screen/convnext_tiny__pretrained__stage1_geom__fold0",
      ],
      stage3_recipes: [
        "fold0_stage3/efficientnet_v2_s__pretrained__stage3a_photo__fold0",
        "fold0_stage3/efficientnet_v2_s__pretrained__stage3b_photo_mixup__fold0",
        "fold0_stage3/efficientnet_v2_s__pretrained__stage3d_asinh_mixup__fold0",
        "fold0_stage3/efficientnet_v2_s__pretrained__stage3e_skylevel_photo__fold0",
      ],
    };
    let picked = (presets[name] || []).filter((id) => avail.has(id));
    if (picked.length === 0) {
      picked = Array.from(avail).slice(0, 4);
    }
    state.selectedCurveIds = picked;
    if (state.activeTab === "curves") loadAndRenderCurves();
    renderRunsTable();
  }

  async function loadAndRenderCurves() {
    if (state.selectedCurveIds.length === 0) {
      state.curveData = [];
      renderCurvesTab();
      return;
    }
    try {
      const res = await apiGet(`/api/run/history?ids=${encodeURIComponent(state.selectedCurveIds.join(","))}`);
      state.curveData = res.runs || [];
      renderCurvesTab();
    } catch (err) {
      showBanner(`Error loading training histories: ${err.message}`);
    }
  }

  function renderCurvesTab() {
    const pills = $("#curves-pills");
    pills.innerHTML = state.selectedCurveIds.map((id, i) => {
      const col = C.PALETTE[i % C.PALETTE.length];
      return `<span class="run-pill"><span class="dot" style="background:${col}"></span>${C.escapeHtml(id)}<button type="button" data-remove-curve="${C.escapeHtml(id)}">&times;</button></span>`;
    }).join("");

    const runs = state.curveData || [];
    if (runs.length === 0) {
      ["#chart-curve-loss", "#chart-curve-wf1", "#chart-curve-gap", "#chart-curve-lr"].forEach((s) =>
        C.clearAndEmpty($(s), "Select one or more runs with history.csv to inspect curves.")
      );
      $("#curves-summary-table tbody").innerHTML = "";
      $("#live-internal-section").classList.add("hidden");
      return;
    }

    const lossSeries = [];
    const wf1Series = [];
    const gapSeries = [];
    const lrSeries = [];
    const vLines = [];

    runs.forEach((r, idx) => {
      const col = C.PALETTE[idx % C.PALETTE.length];
      const eps = r.epochs || [];
      lossSeries.push({ name: `${r.label} (val)`, color: col, points: eps.map((e) => ({ x: e.epoch, y: e.val_loss })) });
      lossSeries.push({ name: `${r.label} (train)`, color: col, dash: "4,3", opacity: 0.55, noDots: true, points: eps.map((e) => ({ x: e.epoch, y: e.train_loss })) });
      wf1Series.push({ name: `${r.label}`, color: col, points: eps.map((e) => ({ x: e.epoch, y: e.val_wf1 })) });
      if (eps.some((e) => e.ov_val_wf1 !== null)) {
        wf1Series.push({ name: `${r.label} (OV)`, color: col, dash: "2,3", opacity: 0.75, noDots: true, points: eps.map((e) => ({ x: e.epoch, y: e.ov_val_wf1 })) });
      }
      gapSeries.push({ name: r.label, color: col, points: eps.map((e) => ({ x: e.epoch, y: e.gen_gap })) });
      lrSeries.push({ name: r.label, color: col, points: eps.map((e) => ({ x: e.epoch, y: e.lr_max })) });
      if (idx === 0 && r.summary && r.summary.stage_transitions) {
        for (const t of r.summary.stage_transitions) vLines.push({ value: t - 0.5, label: "Stage 2" });
      }
    });

    C.renderLineChart($("#chart-curve-loss"), lossSeries, { xLabel: "Epoch", vLines });
    C.renderLineChart($("#chart-curve-wf1"), wf1Series, { xLabel: "Epoch", vLines });
    C.renderLineChart($("#chart-curve-gap"), gapSeries, { xLabel: "Epoch", vLines, hLines: [{ value: 0, color: "#64748b" }] });
    C.renderLineChart($("#chart-curve-lr"), lrSeries, { xLabel: "Epoch", logY: $("#curves-log-lr").checked });

    $("#curves-summary-table tbody").innerHTML = runs.map((r) => {
      const s = r.summary || {};
      return `<tr>
        <td><b>${C.escapeHtml(r.label)}</b></td>
        <td class="num">${s.epochs_ran ?? "—"}</td>
        <td class="num">${s.best_wf1_epoch ?? "—"}</td>
        <td class="num"><b>${fmt(s.best_wf1)}</b></td>
        <td class="num">${s.min_val_loss_epoch ?? "—"}</td>
        <td class="num">${s.loss_vs_wf1_divergence_epochs ?? "—"} ep</td>
        <td class="num">${fmt(s.final_gen_gap)}</td>
        <td class="num">${s.convergence_epoch_95pct ?? "—"}</td>
        <td class="num">${s.mean_epoch_sec ? `${s.mean_epoch_sec}s` : "—"}</td>
      </tr>`;
    }).join("");

    // Live internal telemetry if any selected run has diagnostics.jsonl
    const withLive = runs.filter((r) => r.live_internal && r.live_internal.length > 0);
    const liveSec = $("#live-internal-section");
    if (withLive.length === 0) {
      liveSec.classList.add("hidden");
    } else {
      liveSec.classList.remove("hidden");
      const gradSer = [];
      const rankSer = [];
      withLive.forEach((r, idx) => {
        const col = C.PALETTE[idx % C.PALETTE.length];
        gradSer.push({
          name: `${r.label} pre-clip grad mean`,
          color: col,
          points: r.live_internal.map((rec) => ({ x: rec.epoch, y: rec.step_grad_norm?.pre_clip_mean })),
        });
        rankSer.push({
          name: `${r.label} pre-logits eff rank`,
          color: col,
          points: r.live_internal.map((rec) => ({ x: rec.epoch, y: rec.representation?.effective_rank })),
        });
      });
      C.renderLineChart($("#chart-live-gradnorm"), gradSer, { xLabel: "Epoch" });
      C.renderLineChart($("#chart-live-effrank"), rankSer, { xLabel: "Epoch" });
    }
  }

  // ---------- TAB 3: EXTERNAL DIAGNOSTICS ----------
  async function loadExternal() {
    const runId = $("#ext-run-select").value;
    const split = $("#ext-split-select").value;
    if (!runId) return;
    try {
      const data = await apiGet(`/api/run/external?id=${encodeURIComponent(runId)}&split=${encodeURIComponent(split)}`);
      state.extData = data;
      if (state.extGallerySlice === "cell") state.extGallerySlice = "worst_overconfident_errors";
      renderExternalTab();
    } catch (err) {
      if (split === "overexposed") {
        $("#ext-split-select").value = "clean";
        return loadExternal();
      }
      showBanner(`External diagnostics error: ${err.message}`);
    }
  }

  function renderExternalTab() {
    const d = state.extData;
    if (!d) return;
    const pc = d.per_class;
    const cal = d.calibration;
    const dist = d.distribution;

    $("#ext-kpis").innerHTML = [
      { label: "Weighted F1", val: fmt(pc.weighted_f1), sub: `Macro F1 ${fmt(pc.macro_f1)}` },
      { label: "Accuracy", val: fmt(pc.accuracy), sub: `N = ${d.n_samples}` },
      { label: "NLL / Brier", val: `${fmt(cal.nll)} / ${fmt(cal.brier_score)}`, sub: `Scaled NLL ${fmt(cal.scaled_nll)}` },
      { label: "ECE (Raw -> Scaled)", val: `${fmt(cal.ece)} -> ${fmt(cal.scaled_ece)}`, sub: `T* = ${fmt(cal.optimal_temperature, 2)} (${cal.temp_source})` },
      { label: "Mean Confidence", val: fmt(dist.confidence.mean), sub: `Median ${fmt(dist.confidence.median)}` },
      { label: "Mean Entropy (H)", val: fmt(dist.entropy.mean), sub: `Eff. classes ${fmt(dist.effective_classes.mean, 2)}` },
    ].map((k) => `<div class="kpi"><div class="k-label">${C.escapeHtml(k.label)}</div><div class="k-val">${C.escapeHtml(k.val)}</div><div class="k-sub">${C.escapeHtml(k.sub)}</div></div>`).join("");

    C.renderConfusionMatrix($("#chart-ext-cm"), pc.confusion_matrix, classFullNames(), {
      normalize: $("#ext-cm-norm").checked,
      onCellClick: (tCls, pCls) => drillConfusionCell(tCls, pCls),
    });

    C.renderBarChart(
      $("#chart-ext-perclass-f1"),
      pc.per_class_table.map((r) => `C${r.class_id}`),
      [
        { name: "F1", color: "#4f9cf9", values: pc.per_class_table.map((r) => r.f1) },
        { name: "Precision", color: "#34d399", values: pc.per_class_table.map((r) => r.precision) },
        { name: "Recall", color: "#fbbf24", values: pc.per_class_table.map((r) => r.recall) },
      ],
      { yMin: 0, yMax: 1.05 }
    );

    C.renderReliabilityChart($("#chart-ext-reliability"), cal.bins, cal.scaled_bins, {
      ece: cal.ece,
      temp: cal.optimal_temperature,
      scaledEce: cal.scaled_ece,
    });

    const rc = cal.risk_coverage;
    C.renderLineChart(
      $("#chart-ext-riskcov"),
      [
        { name: `By Confidence (AURC=${fmt(rc.aurc_confidence)})`, color: "#4f9cf9", points: rc.by_confidence.map((r) => ({ x: r.coverage, y: r.accuracy })) },
        { name: `By Entropy (AURC=${fmt(rc.aurc_entropy)})`, color: "#a78bfa", dash: "4,3", points: rc.by_entropy.map((r) => ({ x: r.coverage, y: r.accuracy })) },
      ],
      { xLabel: "Coverage (Retained Fraction)" }
    );

    const cw = cal.correct_vs_wrong;
    C.renderHistogramOverlay($("#chart-ext-conf-cw"), [
      { name: `Correct (n=${cw.correct.count})`, color: "#34d399", ...cw.correct.conf_hist },
      { name: `Wrong (n=${cw.wrong.count})`, color: "#fb7185", ...cw.wrong.conf_hist },
    ], { xLabel: "Top-1 Confidence" });

    C.renderHistogramOverlay($("#chart-ext-ent-cw"), [
      { name: `Correct (n=${cw.correct.count})`, color: "#34d399", ...cw.correct.entropy_hist },
      { name: `Wrong (n=${cw.wrong.count})`, color: "#fb7185", ...cw.wrong.entropy_hist },
    ], { xLabel: "Normalized Entropy H / ln(10)" });

    $("#ext-perclass-table tbody").innerHTML = pc.per_class_table.map((r) => {
      const confStr = (r.top_confusions || []).map((t) => `${t.short_name} (${t.count})`).join(", ") || "—";
      return `<tr>
        <td><b>${C.escapeHtml(r.short_name)}</b></td>
        <td class="num">${r.support}</td>
        <td class="num">${r.pred_count}</td>
        <td class="num">${fmt(r.precision)}</td>
        <td class="num">${fmt(r.recall)}</td>
        <td class="num"><b>${fmt(r.f1)}</b></td>
        <td class="num">${fmt(r.mean_entropy, 3)}</td>
        <td>${C.escapeHtml(confStr)}</td>
      </tr>`;
    }).join("");

    const sliceRows = (d.photometric_slices?.sky_slices || []).concat(d.photometric_slices?.std_gray_slices || []);
    $("#ext-slices-table tbody").innerHTML = sliceRows.map((s) => `<tr>
      <td>${C.escapeHtml(s.label)}</td>
      <td class="num">${s.count}</td>
      <td class="num">${fmt(s.accuracy)}</td>
      <td class="num"><b>${fmt(s.weighted_f1)}</b></td>
      <td class="num">${fmt(s.mean_conf)}</td>
      <td class="num">${fmt(s.mean_entropy, 3)}</td>
    </tr>`).join("");

    renderExternalGallery();
  }

  async function drillConfusionCell(trueCls, predCls) {
    try {
      const runId = $("#ext-run-select").value;
      const split = $("#ext-split-select").value;
      const res = await apiGet(`/api/run/cell?id=${encodeURIComponent(runId)}&split=${encodeURIComponent(split)}&true=${trueCls}&pred=${predCls}&limit=48`);
      state.extCellSamples = res.samples || [];
      state.extGallerySlice = "cell";
      $$(".gallery-tab").forEach((b) => b.classList.toggle("on", b.dataset.slice === "cell"));
      $("#btn-cell-tab").textContent = `Cell ${className(trueCls)} -> ${className(predCls)} (${res.count})`;
      renderExternalGallery();
    } catch (err) {
      showBanner(`Cell lookup error: ${err.message}`);
    }
  }

  function renderExternalGallery() {
    if (!state.extData) return;
    const pc = state.extData.per_class;
    const items = state.extGallerySlice === "cell"
      ? state.extCellSamples
      : (pc[state.extGallerySlice] || []);

    $$(".gallery-tab").forEach((b) => b.classList.toggle("on", b.dataset.slice === state.extGallerySlice));
    const grid = $("#ext-gallery");
    if (items.length === 0) {
      grid.innerHTML = `<div class="empty-msg">No samples in this slice.</div>`;
      return;
    }
    grid.innerHTML = items.map((s, idx) => `
      <div class="g-card" data-gal="ext" data-idx="${idx}">
        <img src="${C.escapeHtml(s.image_url)}" loading="lazy" alt="${C.escapeHtml(s.id)}">
        <div class="g-meta">
          <div class="g-id">${C.escapeHtml(s.id)}</div>
          <div class="g-sub">T: <b>${C.escapeHtml(className(s.true))}</b></div>
          <div class="g-sub">P: <b>${C.escapeHtml(className(s.pred))}</b> (${(s.conf * 100).toFixed(1)}%)</div>
          <div class="g-sub">H=${s.entropy.toFixed(2)} | K_eff=${s.effective_classes.toFixed(1)}</div>
        </div>
      </div>
    `).join("");
  }

  // ---------- TAB 4: PUBLIC TEST & SHIFT ----------
  async function loadTestShift() {
    const a = $("#test-a-select").value;
    if (!a) return;
    const b = $("#test-b-select").value;
    const va = $("#test-va-select").value;
    const vb = $("#test-vb-select").value;
    try {
      const data = await apiGet(`/api/compare/test?a=${encodeURIComponent(a)}&b=${encodeURIComponent(b)}&variant_a=${va}&variant_b=${vb}`);
      state.testData = data;
      renderTestTab();
    } catch (err) {
      showBanner(`Public test comparison error: ${err.message}`);
    }
  }

  function renderTestTab() {
    const d = state.testData;
    if (!d) return;
    const td = d.test_distribution;
    const div = d.divergences_vs_oof;
    const cmp = d.comparison;

    $("#test-kpis").innerHTML = [
      { label: "Test Samples", val: String(td.n_samples), sub: d.model_a.label },
      { label: "Test Mean Conf", val: fmt(td.confidence.mean), sub: `Clean OOF ${fmt(d.clean_distribution.confidence.mean)}` },
      { label: "Test Mean Entropy", val: fmt(td.entropy.mean), sub: `Eff. classes ${fmt(td.effective_classes.mean, 2)}` },
      { label: "Shift vs OOF (TV / JS)", val: `${fmt(div.tv_distance)} / ${fmt(div.js_divergence)}`, sub: `Ref: ${d.clean_reference_id || "none"}` },
      { label: "A vs B Agreement", val: cmp ? `${(cmp.agreement_rate * 100).toFixed(2)}%` : "—", sub: cmp ? `${cmp.disagreement_count} diffs | L1 ${fmt(cmp.mean_l1_prob_diff)}` : "Select Model B to compare" },
    ].map((k) => `<div class="kpi"><div class="k-label">${C.escapeHtml(k.label)}</div><div class="k-val">${C.escapeHtml(k.val)}</div><div class="k-sub">${C.escapeHtml(k.sub)}</div></div>`).join("");

    const rows = d.class_shift_table || [];
    C.renderBarChart(
      $("#chart-test-shares"),
      rows.map((r) => `C${r.class_id}`),
      [
        { name: "Clean GT %", color: "#64748b", values: rows.map((r) => 100 * r.clean_gt_share) },
        { name: "Clean OOF %", color: "#4f9cf9", values: rows.map((r) => 100 * r.clean_oof_share) },
        { name: "Public Test %", color: "#f59e0b", values: rows.map((r) => 100 * r.test_pred_share) },
      ]
    );

    const confHists = [
      { name: "Clean OOF", color: "#4f9cf9", ...d.clean_distribution.histograms.confidence },
      { name: "Public Test", color: "#f59e0b", ...td.histograms.confidence },
    ];
    const entHists = [
      { name: "Clean OOF", color: "#4f9cf9", ...d.clean_distribution.histograms.norm_entropy },
      { name: "Public Test", color: "#f59e0b", ...td.histograms.norm_entropy },
    ];
    if (d.overexposed_distribution) {
      confHists.push({ name: "Overexposed OOF", color: "#fb7185", ...d.overexposed_distribution.histograms.confidence });
      entHists.push({ name: "Overexposed OOF", color: "#fb7185", ...d.overexposed_distribution.histograms.norm_entropy });
    }
    C.renderHistogramOverlay($("#chart-test-conf"), confHists, { xLabel: "Top-1 Confidence" });
    C.renderHistogramOverlay($("#chart-test-ent"), entHists, { xLabel: "Normalized Entropy" });

    C.renderBarChart(
      $("#chart-test-clsconf"),
      rows.map((r) => `C${r.class_id}`),
      [{ name: "Mean Test Confidence", color: "#22d3ee", values: rows.map((r) => r.test_mean_conf) }],
      { yMin: 0, yMax: 1.02 }
    );

    $("#test-shift-table tbody").innerHTML = rows.map((r) => `<tr>
      <td><b>${C.escapeHtml(r.short_name)}</b></td>
      <td class="num">${(100 * r.clean_gt_share).toFixed(2)}%</td>
      <td class="num">${(100 * r.clean_oof_share).toFixed(2)}%</td>
      <td class="num"><b>${(100 * r.test_pred_share).toFixed(2)}%</b></td>
      <td class="num">${(100 * r.test_soft_share).toFixed(2)}%</td>
      <td class="num">${r.delta_vs_gt >= 0 ? "+" : ""}${(100 * r.delta_vs_gt).toFixed(2)}%</td>
      <td class="num">${fmt(r.test_mean_conf, 3)}</td>
    </tr>`).join("");

    const disCard = $("#test-disagree-card");
    if (cmp) {
      C.renderConfusionMatrix($("#chart-test-flip"), cmp.flip_matrix, classFullNames(), {
        normalize: false,
        xAxisLabel: `Model B (${d.model_b.label})`,
      });
      disCard.classList.remove("hidden");
      const diffs = cmp.top_disagreements || [];
      $("#test-disagree-gallery").innerHTML = diffs.map((s, idx) => `
        <div class="g-card" data-gal="test" data-idx="${idx}">
          <img src="${C.escapeHtml(s.image_url)}" loading="lazy" alt="${C.escapeHtml(s.id)}">
          <div class="g-meta">
            <div class="g-id">${C.escapeHtml(s.id)}</div>
            <div class="g-sub">A: <b>${C.escapeHtml(className(s.pred_a))}</b> (${(s.conf_a * 100).toFixed(1)}%)</div>
            <div class="g-sub">B: <b>${C.escapeHtml(className(s.pred_b))}</b> (${(s.conf_b * 100).toFixed(1)}%)</div>
            <div class="g-sub">L1 diff: ${s.l1_diff.toFixed(3)}</div>
          </div>
        </div>
      `).join("");
    } else {
      C.clearAndEmpty($("#chart-test-flip"), "Select Model B above to view prediction flips.");
      disCard.classList.add("hidden");
    }
  }

  // ---------- TAB 5: INTERNAL MECHANICS ----------
  async function loadProbesTab() {
    try {
      const meta = await apiGet("/api/probes");
      state.probesMeta = meta;
      const allProbes = meta.probes || [];
      if (state.selectedProbeIds.length === 0 && allProbes.length > 0) {
        state.selectedProbeIds = allProbes.slice(0, 3).map((p) => p.probe_id);
      } else {
        const valid = new Set(allProbes.map((p) => p.probe_id));
        state.selectedProbeIds = state.selectedProbeIds.filter((id) => valid.has(id));
      }
      renderProbePills();
      if (state.selectedProbeIds.length > 0) {
        const cmp = await apiGet(`/api/probes/compare?ids=${encodeURIComponent(state.selectedProbeIds.join(","))}`);
        state.probeDetails = cmp.probes || [];
      } else {
        state.probeDetails = [];
      }
      renderInternalTab();
    } catch (err) {
      showBanner(`Error loading internal probes: ${err.message}`);
    }
  }

  function renderProbePills() {
    const allProbes = state.probesMeta?.probes || [];
    const wrap = $("#probe-compare-pills");
    if (allProbes.length === 0) {
      wrap.innerHTML = `<span class="hint">No cached probes yet. Click "Run Checkpoint Probe" above!</span>`;
      return;
    }
    wrap.innerHTML = allProbes.map((p) => {
      const idx = state.selectedProbeIds.indexOf(p.probe_id);
      const on = idx >= 0;
      const col = on ? C.PALETTE[idx % C.PALETTE.length] : "#475569";
      return `<button type="button" class="btn small probe-toggle ${on ? "on" : ""}" data-probe-id="${C.escapeHtml(p.probe_id)}" style="${on ? `border-color:${col};background:${col}` : ""}">
        ${C.escapeHtml(p.run_id || p.probe_id)} (${fmt(p.clean_acc, 2)})
      </button>`;
    }).join("");
  }

  function renderInternalTab() {
    const probes = state.probeDetails || [];
    if (probes.length === 0) {
      $("#probe-findings").innerHTML = "";
      ["#chart-int-acts", "#chart-int-grads", "#chart-int-spectral", "#chart-int-drift", "#chart-int-svd", "#chart-int-layer-act-hist", "#chart-int-layer-wt-hist"].forEach((s) =>
        C.clearAndEmpty($(s), "Run or select a checkpoint probe to inspect internal activations, gradients, and spectra.")
      );
      $("#int-rep-kpis").innerHTML = "";
      $("#int-layer-select").innerHTML = "";
      return;
    }

    // Findings for primary probe (first selected)
    const primary = probes[0];
    $("#probe-findings").innerHTML = (primary.health_findings || []).map((f) => `
      <div class="finding ${C.escapeHtml(f.severity)}">
        <div class="f-title">[${C.escapeHtml(f.category.toUpperCase())}] ${C.escapeHtml(f.title)}</div>
        <div class="f-detail">${C.escapeHtml(f.detail)}</div>
      </div>
    `).join("");

    const actSer = [];
    const gradSer = [];
    const specSer = [];
    const driftSer = [];
    const svdSer = [];

    probes.forEach((p, idx) => {
      const col = C.PALETTE[idx % C.PALETTE.length];
      const lbl = p.run_id || p.probe_id;
      const acts = p.activations || [];
      if (acts.length > 0) {
        actSer.push({ name: `${lbl} RMS`, color: col, points: acts.map((a, i) => ({ x: i / Math.max(1, acts.length - 1), y: a.rms })) });
        actSer.push({ name: `${lbl} Dead`, color: col, dash: "4,3", opacity: 0.65, noDots: true, points: acts.map((a, i) => ({ x: i / Math.max(1, acts.length - 1), y: a.dead_frac })) });
      }
      const layers = p.layers || [];
      const gPts = layers.map((l, i) => ({ x: i / Math.max(1, layers.length - 1), y: l.grad_rms })).filter((pt) => pt.y && pt.y > 0);
      if (gPts.length > 0) gradSer.push({ name: lbl, color: col, points: gPts });

      const sPts = layers.map((l, i) => ({ x: i / Math.max(1, layers.length - 1), y: l.spectral_norm })).filter((pt) => pt.y && pt.y > 0);
      if (sPts.length > 0) specSer.push({ name: lbl, color: col, points: sPts });

      const drift = p.overexposed_drift || [];
      if (drift.length > 0) {
        driftSer.push({ name: lbl, color: col, points: drift.map((d, i) => ({ x: i / Math.max(1, drift.length - 1), y: d.mean_shift })) });
      }

      const sv = p.representation?.singular_values_norm || [];
      if (sv.length > 0) {
        svdSer.push({ name: `${lbl} (eff_rank=${p.representation.effective_rank})`, color: col, points: sv.map((v, i) => ({ x: i + 1, y: v })) });
      }
    });

    C.renderLineChart($("#chart-int-acts"), actSer, { xLabel: "Normalized Depth (0 -> 1)" });
    C.renderLineChart($("#chart-int-grads"), gradSer, { xLabel: "Normalized Depth", logY: true });
    C.renderLineChart($("#chart-int-spectral"), specSer, { xLabel: "Normalized Depth" });
    C.renderLineChart($("#chart-int-drift"), driftSer, {
      xLabel: "Normalized Depth",
      hLines: [{ value: 0.75, color: "#ef4444" }],
      emptyMsg: "Enable 'Compare Overexposed' when running probe to measure layer drift.",
    });

    const rep = primary.representation || {};
    $("#int-rep-kpis").innerHTML = [
      { label: "Effective Rank", val: `${rep.effective_rank ?? "—"}`, sub: `Ratio ${fmt(rep.effective_rank_ratio, 3)}` },
      { label: "Intra / Inter Cos", val: `${fmt(rep.mean_intra_class_cos, 3)} / ${fmt(rep.mean_inter_class_cos, 3)}`, sub: `Margin ${fmt(rep.separability_margin, 3)}` },
      { label: "Early/Late Grad", val: fmt(primary.param_summary?.early_to_late_grad_ratio, 4), sub: `Global grad L2 ${fmt(primary.param_summary?.global_grad_l2, 3)}` },
    ].map((k) => `<div class="kpi"><div class="k-label">${C.escapeHtml(k.label)}</div><div class="k-val">${C.escapeHtml(k.val)}</div><div class="k-sub">${C.escapeHtml(k.sub)}</div></div>`).join("");

    C.renderLineChart($("#chart-int-svd"), svdSer, { xLabel: "Singular Value Mode Index", logY: true });

    // Layer distribution inspector
    const lSel = $("#int-layer-select");
    const actLayers = (primary.activations || []).map((a) => a.name);
    const prevL = lSel.value;
    lSel.innerHTML = actLayers.map((nm) => `<option value="${C.escapeHtml(nm)}">${C.escapeHtml(nm)}</option>`).join("");
    if (prevL && actLayers.includes(prevL)) lSel.value = prevL;
    else if (actLayers.length > 0) lSel.value = actLayers[Math.floor(actLayers.length / 2)];
    renderLayerHistograms();
  }

  function renderLayerHistograms() {
    const primary = state.probeDetails?.[0];
    if (!primary) return;
    const layerName = $("#int-layer-select").value;
    const act = (primary.activations || []).find((a) => a.name === layerName);
    if (act && act.hist_edges?.length >= 2) {
      C.renderHistogramOverlay($("#chart-int-layer-act-hist"), [{
        name: `Activations (${layerName}, kurt=${act.kurtosis})`,
        color: "#4f9cf9",
        edges: act.hist_edges,
        counts: act.hist_counts,
      }], { xLabel: "Activation Value", useDensity: false });
    } else {
      C.clearAndEmpty($("#chart-int-layer-act-hist"), "No activation histogram for this layer.");
    }

    const wtLayer = (primary.layers || []).find((l) => l.name === layerName || layerName.startsWith(l.name) || l.name.startsWith(layerName));
    if (wtLayer && wtLayer.weight_hist_edges?.length >= 2) {
      C.renderHistogramOverlay($("#chart-int-layer-wt-hist"), [{
        name: `Weights (${wtLayer.name}, std=${wtLayer.param_std})`,
        color: "#34d399",
        edges: wtLayer.weight_hist_edges,
        counts: wtLayer.weight_hist_counts,
      }], { xLabel: "Weight Value", useDensity: false });
    } else {
      C.clearAndEmpty($("#chart-int-layer-wt-hist"), "No parameter weight histogram matched this layer.");
    }
  }

  // ---------- LIGHTBOX ----------
  function openLightbox(source, idx) {
    if (source === "ext") {
      const pc = state.extData?.per_class;
      state.lbItems = state.extGallerySlice === "cell" ? state.extCellSamples : (pc?.[state.extGallerySlice] || []);
    } else {
      state.lbItems = state.testData?.comparison?.top_disagreements || [];
    }
    state.lbIdx = Math.max(0, Math.min(state.lbItems.length - 1, idx));
    renderLightbox();
    $("#diag-lightbox").classList.remove("hidden");
  }

  function renderLightbox() {
    const item = state.lbItems[state.lbIdx];
    if (!item) return;
    $("#lb-img").src = item.image_url;

    const probs = item.probs || item.probs_a || [];
    const probsB = item.probs_b || null;
    let metaHtml = `<div><strong>${C.escapeHtml(item.id)}</strong></div>`;
    if (item.true !== undefined) {
      metaHtml += `<div>True: <b>${C.escapeHtml(className(item.true))}</b> | Pred: <b>${C.escapeHtml(className(item.pred))}</b> (${(item.conf * 100).toFixed(1)}%)</div>`;
      metaHtml += `<div class="hint">p(true)=${(item.p_true * 100).toFixed(1)}% | H=${item.entropy.toFixed(3)} | K_eff=${item.effective_classes.toFixed(2)}</div>`;
    } else {
      metaHtml += `<div>Model A: <b>${C.escapeHtml(className(item.pred_a))}</b> (${(item.conf_a * 100).toFixed(1)}%) vs Model B: <b>${C.escapeHtml(className(item.pred_b))}</b> (${(item.conf_b * 100).toFixed(1)}%)</div>`;
      metaHtml += `<div class="hint">L1 prob diff = ${item.l1_diff.toFixed(4)}</div>`;
    }

    const barsHtml = probs.map((p, c) => {
      const bStr = probsB ? ` / ${(probsB[c] * 100).toFixed(0)}%` : "";
      return `<div class="prob-bar-row">
        <span>${C.escapeHtml(className(c))}</span>
        <div class="prob-bar-track"><div class="prob-bar-fill" style="width:${(p * 100).toFixed(1)}%"></div></div>
        <span>${(p * 100).toFixed(1)}%${bStr}</span>
      </div>`;
    }).join("");

    $("#lb-details").innerHTML = metaHtml + `<div style="margin-top:10px">${barsHtml}</div>`;
  }

  // ---------- NAVIGATION & EVENTS ----------
  function switchTab(tabName) {
    state.activeTab = tabName;
    $$(".tab").forEach((t) => t.classList.toggle("on", t.dataset.tab === tabName));
    $$(".panel-view").forEach((p) => p.classList.toggle("on", p.id === `tab-${tabName}`));

    if (tabName === "overview") renderOverview();
    else if (tabName === "curves") loadAndRenderCurves();
    else if (tabName === "external") loadExternal();
    else if (tabName === "test") loadTestShift();
    else if (tabName === "internal") loadProbesTab();
  }

  function bindEvents() {
    $$(".tab").forEach((btn) => btn.addEventListener("click", () => switchTab(btn.dataset.tab)));
    $("#btn-refresh").addEventListener("click", () => { refreshHealth(); loadCatalog(true); });

    // LB form
    $("#btn-toggle-lb-form").addEventListener("click", () => $("#lb-form").classList.toggle("hidden"));
    $("#btn-cancel-lb").addEventListener("click", () => $("#lb-form").classList.add("hidden"));
    $("#lb-form").addEventListener("submit", async (evt) => {
      evt.preventDefault();
      const msg = $("#lb-form-msg");
      msg.className = "form-msg";
      msg.textContent = "Saving...";
      try {
        await apiPost("/api/leaderboard", {
          name: $("#lb-name").value,
          public_lb: Number($("#lb-score").value),
          local_cv_wf1: $("#lb-cv").value ? Number($("#lb-cv").value) : null,
          local_cv_scope: $("#lb-scope").value,
          commit: $("#lb-commit").value,
          date: $("#lb-date").value,
          notes: $("#lb-notes").value,
        });
        $("#lb-form").classList.add("hidden");
        $("#lb-form").reset();
        msg.textContent = "";
        await loadCatalog(true);
      } catch (err) {
        msg.className = "form-msg err";
        msg.textContent = err.message;
      }
    });

    // Overview filters & sorting
    ["#run-search", "#filter-suite", "#filter-kind", "#filter-arch"].forEach((s) =>
      $(s).addEventListener("input", renderRunsTable)
    );
    $$("#runs-table th.sortable").forEach((th) => {
      th.addEventListener("click", () => {
        const col = th.dataset.sort;
        if (state.sortCol === col) state.sortAsc = !state.sortAsc;
        else { state.sortCol = col; state.sortAsc = col === "id" || col === "suite"; }
        renderRunsTable();
      });
    });

    $("#runs-table tbody").addEventListener("change", (evt) => {
      if (!evt.target.classList.contains("cmp-chk")) return;
      const id = evt.target.dataset.id;
      if (evt.target.checked) {
        if (!state.selectedCurveIds.includes(id)) state.selectedCurveIds.push(id);
      } else {
        state.selectedCurveIds = state.selectedCurveIds.filter((x) => x !== id);
      }
      updateCompareBtn();
    });

    $("#runs-table tbody").addEventListener("click", (evt) => {
      const btn = evt.target.closest("button");
      if (!btn) return;
      const id = btn.dataset.id;
      if (btn.classList.contains("act-curves")) {
        if (!state.selectedCurveIds.includes(id)) state.selectedCurveIds.push(id);
        switchTab("curves");
      } else if (btn.classList.contains("act-ext")) {
        $("#ext-run-select").value = id;
        switchTab("external");
      } else if (btn.classList.contains("act-probe")) {
        $("#probe-target-select").value = id;
        switchTab("internal");
      }
    });

    $("#btn-compare-selected").addEventListener("click", () => switchTab("curves"));

    // Curves tab
    $$(".preset-btn").forEach((b) => b.addEventListener("click", () => applyCurvePreset(b.dataset.preset)));
    $("#curves-add-select").addEventListener("change", (evt) => {
      const id = evt.target.value;
      if (id && !state.selectedCurveIds.includes(id)) {
        state.selectedCurveIds.push(id);
        loadAndRenderCurves();
        renderRunsTable();
      }
      evt.target.value = "";
    });
    $("#curves-pills").addEventListener("click", (evt) => {
      const id = evt.target.dataset?.removeCurve;
      if (!id) return;
      state.selectedCurveIds = state.selectedCurveIds.filter((x) => x !== id);
      loadAndRenderCurves();
      renderRunsTable();
    });
    $("#curves-log-lr").addEventListener("change", renderCurvesTab);

    // External tab
    $("#ext-run-select").addEventListener("change", loadExternal);
    $("#ext-split-select").addEventListener("change", loadExternal);
    $("#ext-cm-norm").addEventListener("change", renderExternalTab);
    $$(".gallery-tab").forEach((b) => b.addEventListener("click", () => {
      state.extGallerySlice = b.dataset.slice;
      renderExternalGallery();
    }));

    // Test shift tab
    ["#test-a-select", "#test-b-select", "#test-va-select", "#test-vb-select"].forEach((s) =>
      $(s).addEventListener("change", loadTestShift)
    );

    // Internal tab
    $("#btn-run-probe").addEventListener("click", async () => {
      const target = $("#probe-target-select").value;
      if (!target) return;
      const btn = $("#btn-run-probe");
      const msg = $("#probe-run-status");
      btn.disabled = true;
      msg.className = "form-msg";
      msg.textContent = `Running forward+backward internal probe for ${target}...`;
      try {
        const res = await apiPost("/api/probe/run", {
          run_id: target,
          device: $("#probe-device-select").value,
          per_class: Number($("#probe-perclass-select").value),
          compare_overexposed: $("#probe-ov-chk").checked,
        });
        const pid = res.probe.probe_id;
        state.selectedProbeIds = [pid].concat(state.selectedProbeIds.filter((x) => x !== pid)).slice(0, 3);
        msg.textContent = `Probe completed in ${res.probe.probe_time_sec}s on ${res.probe.device}.`;
        await loadCatalog(true);
        await loadProbesTab();
      } catch (err) {
        msg.className = "form-msg err";
        msg.textContent = err.message;
      } finally {
        btn.disabled = false;
      }
    });

    $("#probe-compare-pills").addEventListener("click", async (evt) => {
      const btn = evt.target.closest(".probe-toggle");
      if (!btn) return;
      const pid = btn.dataset.probeId;
      if (state.selectedProbeIds.includes(pid)) {
        state.selectedProbeIds = state.selectedProbeIds.filter((x) => x !== pid);
      } else {
        state.selectedProbeIds = state.selectedProbeIds.concat([pid]).slice(-3);
      }
      await loadProbesTab();
    });
    $("#int-layer-select").addEventListener("change", renderLayerHistograms);

    // Lightbox clicks & keys
    document.body.addEventListener("click", (evt) => {
      const card = evt.target.closest(".g-card");
      if (card) openLightbox(card.dataset.gal, Number(card.dataset.idx));
    });
    $("#lb-close").addEventListener("click", () => $("#diag-lightbox").classList.add("hidden"));
    $("#lb-prev").addEventListener("click", () => {
      if (!state.lbItems.length) return;
      state.lbIdx = (state.lbIdx - 1 + state.lbItems.length) % state.lbItems.length;
      renderLightbox();
    });
    $("#lb-next").addEventListener("click", () => {
      if (!state.lbItems.length) return;
      state.lbIdx = (state.lbIdx + 1) % state.lbItems.length;
      renderLightbox();
    });
    document.addEventListener("keydown", (evt) => {
      if ($("#diag-lightbox").classList.contains("hidden")) return;
      if (evt.key === "Escape") $("#diag-lightbox").classList.add("hidden");
      else if (evt.key === "ArrowLeft") $("#lb-prev").click();
      else if (evt.key === "ArrowRight") $("#lb-next").click();
    });

    let resizeTimer = null;
    window.addEventListener("resize", () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(() => {
        if (state.activeTab === "overview") renderOverview();
        else if (state.activeTab === "curves") renderCurvesTab();
        else if (state.activeTab === "external") renderExternalTab();
        else if (state.activeTab === "test") renderTestTab();
        else if (state.activeTab === "internal") renderInternalTab();
      }, 160);
    });
  }

  bindEvents();
  refreshHealth();
  loadCatalog(false);
})();
