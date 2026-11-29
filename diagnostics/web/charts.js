"use strict";

window.DiagCharts = (() => {
  const PALETTE = [
    "#4f9cf9", "#f472b6", "#34d399", "#fbbf24", "#a78bfa",
    "#fb7185", "#22d3ee", "#a3e635", "#f97316", "#60a5fa",
  ];

  const SVG_NS = "http://www.w3.org/2000/svg";

  function el(tag, attrs = {}, text = null) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v !== null && v !== undefined) node.setAttribute(k, String(v));
    }
    if (text !== null) node.textContent = String(text);
    return node;
  }

  function clearAndEmpty(container, message = "No data available.") {
    container.innerHTML = `<div class="empty-msg">${escapeHtml(message)}</div>`;
  }

  function escapeHtml(s) {
    return String(s)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  const tooltip = () => document.getElementById("chart-tooltip");

  function showTip(evt, html) {
    const tip = tooltip();
    if (!tip) return;
    tip.innerHTML = html;
    tip.classList.remove("hidden");
    const pad = 12;
    let x = evt.clientX + pad;
    let y = evt.clientY + pad;
    const rect = tip.getBoundingClientRect();
    if (x + rect.width > window.innerWidth - 8) x = evt.clientX - rect.width - pad;
    if (y + rect.height > window.innerHeight - 8) y = evt.clientY - rect.height - pad;
    tip.style.left = `${Math.max(4, x)}px`;
    tip.style.top = `${Math.max(4, y)}px`;
  }

  function hideTip() {
    const tip = tooltip();
    if (tip) tip.classList.add("hidden");
  }

  function niceTicks(minV, maxV, count = 5) {
    if (!Number.isFinite(minV) || !Number.isFinite(maxV)) return [0, 1];
    if (Math.abs(maxV - minV) < 1e-12) {
      const pad = Math.abs(minV) > 0 ? Math.abs(minV) * 0.1 : 1;
      minV -= pad;
      maxV += pad;
    }
    const span = maxV - minV;
    const rawStep = span / Math.max(1, count - 1);
    const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
    const norm = rawStep / mag;
    let step = mag;
    if (norm > 5) step = 10 * mag;
    else if (norm > 2) step = 5 * mag;
    else if (norm > 1) step = 2 * mag;
    const start = Math.floor(minV / step) * step;
    const end = Math.ceil(maxV / step) * step;
    const ticks = [];
    for (let v = start; v <= end + step * 0.5; v += step) {
      ticks.push(v);
    }
    return ticks;
  }

  function fmtNum(v, decimals = 3) {
    if (v === null || v === undefined || !Number.isFinite(v)) return "—";
    if (Math.abs(v) > 0 && (Math.abs(v) < 1e-3 || Math.abs(v) >= 1e5)) return v.toExponential(1);
    return Number(v.toFixed(decimals)).toString();
  }

  function makeSvg(container, w, h) {
    container.innerHTML = "";
    const svg = el("svg", { viewBox: `0 0 ${w} ${h}`, preserveAspectRatio: "none" });
    svg.style.width = "100%";
    svg.style.height = "100%";
    container.appendChild(svg);
    return svg;
  }

  function renderLineChart(container, seriesList, opts = {}) {
    const W = container.clientWidth || 620;
    const H = container.clientHeight || 280;
    const pad = { l: 54, r: 16, t: 22, b: 34 };
    const pw = Math.max(40, W - pad.l - pad.r);
    const ph = Math.max(40, H - pad.t - pad.b);

    const logY = Boolean(opts.logY);
    const cleanSeries = [];
    let xMin = Infinity, xMax = -Infinity, yMin = Infinity, yMax = -Infinity;

    for (let i = 0; i < (seriesList || []).length; i++) {
      const s = seriesList[i];
      const pts = [];
      for (const p of (s.points || [])) {
        if (p.x === null || p.y === null || !Number.isFinite(p.x) || !Number.isFinite(p.y)) continue;
        if (logY && p.y <= 0) continue;
        const yVal = logY ? Math.log10(p.y) : p.y;
        pts.push({ x: p.x, y: p.y, yPlot: yVal });
        xMin = Math.min(xMin, p.x);
        xMax = Math.max(xMax, p.x);
        yMin = Math.min(yMin, yVal);
        yMax = Math.max(yMax, yVal);
      }
      if (pts.length > 0) {
        cleanSeries.push({ ...s, color: s.color || PALETTE[i % PALETTE.length], pts });
      }
    }

    if (cleanSeries.length === 0) {
      clearAndEmpty(container, opts.emptyMsg || "No series data.");
      return;
    }

    if (opts.yMin !== undefined && opts.yMin !== null) {
      yMin = logY ? Math.log10(Math.max(1e-12, opts.yMin)) : opts.yMin;
    }
    if (opts.yMax !== undefined && opts.yMax !== null) {
      yMax = logY ? Math.log10(Math.max(1e-12, opts.yMax)) : opts.yMax;
    }
    if (Math.abs(xMax - xMin) < 1e-9) { xMin -= 1; xMax += 1; }
    const ySpan = Math.max(1e-9, yMax - yMin);
    if (opts.yMin === undefined) yMin -= ySpan * 0.06;
    if (opts.yMax === undefined) yMax += ySpan * 0.08;

    const mapX = (x) => pad.l + ((x - xMin) / (xMax - xMin)) * pw;
    const mapY = (yp) => pad.t + ph - ((yp - yMin) / (yMax - yMin)) * ph;

    const svg = makeSvg(container, W, H);

    // Grid + Y ticks
    const yTicks = niceTicks(yMin, yMax, 5);
    for (const yt of yTicks) {
      if (yt < yMin - 1e-6 || yt > yMax + 1e-6) continue;
      const py = mapY(yt);
      svg.appendChild(el("line", { x1: pad.l, y1: py, x2: W - pad.r, y2: py, stroke: "#232933", "stroke-width": 1 }));
      const labelVal = logY ? Math.pow(10, yt) : yt;
      svg.appendChild(el("text", { x: pad.l - 6, y: py + 4, fill: "#8b95a3", "font-size": 10.5, "text-anchor": "end" }, fmtNum(labelVal, 3)));
    }

    // X ticks
    const xTicks = niceTicks(xMin, xMax, 6);
    for (const xt of xTicks) {
      if (xt < xMin - 1e-6 || xt > xMax + 1e-6) continue;
      const px = mapX(xt);
      svg.appendChild(el("line", { x1: px, y1: pad.t, x2: px, y2: H - pad.b, stroke: "#1c212a", "stroke-width": 1 }));
      svg.appendChild(el("text", { x: px, y: H - pad.b + 15, fill: "#8b95a3", "font-size": 10.5, "text-anchor": "middle" }, fmtNum(xt, 2)));
    }

    // Axes
    svg.appendChild(el("line", { x1: pad.l, y1: pad.t, x2: pad.l, y2: H - pad.b, stroke: "#3b4351" }));
    svg.appendChild(el("line", { x1: pad.l, y1: H - pad.b, x2: W - pad.r, y2: H - pad.b, stroke: "#3b4351" }));

    if (opts.xLabel) {
      svg.appendChild(el("text", { x: pad.l + pw / 2, y: H - 4, fill: "#8b95a3", "font-size": 10.5, "text-anchor": "middle" }, opts.xLabel));
    }

    // Horizontal & vertical markers
    for (const hl of (opts.hLines || [])) {
      const yVal = logY ? Math.log10(Math.max(1e-12, hl.value)) : hl.value;
      if (yVal >= yMin && yVal <= yMax) {
        const py = mapY(yVal);
        svg.appendChild(el("line", { x1: pad.l, y1: py, x2: W - pad.r, y2: py, stroke: hl.color || "#64748b", "stroke-dasharray": "4,4", "stroke-width": 1.1 }));
      }
    }
    for (const vl of (opts.vLines || [])) {
      if (vl.value >= xMin && vl.value <= xMax) {
        const px = mapX(vl.value);
        svg.appendChild(el("line", { x1: px, y1: pad.t, x2: px, y2: H - pad.b, stroke: vl.color || "#64748b", "stroke-dasharray": "3,4", "stroke-width": 1.1 }));
        if (vl.label) {
          svg.appendChild(el("text", { x: px + 4, y: pad.t + 11, fill: vl.color || "#94a3b8", "font-size": 10 }, vl.label));
        }
      }
    }

    // Series paths + dots
    for (const s of cleanSeries) {
      const d = s.pts.map((p, idx) => `${idx === 0 ? "M" : "L"}${mapX(p.x).toFixed(1)},${mapY(p.yPlot).toFixed(1)}`).join(" ");
      const pathAttrs = {
        d,
        fill: "none",
        stroke: s.color,
        "stroke-width": s.width || 2,
        opacity: s.opacity ?? 0.95,
      };
      if (s.dash) pathAttrs["stroke-dasharray"] = s.dash;
      svg.appendChild(el("path", pathAttrs));

      if (s.pts.length <= 40 && !s.noDots) {
        for (const p of s.pts) {
          svg.appendChild(el("circle", { cx: mapX(p.x), cy: mapY(p.yPlot), r: s.dotRadius || 2.5, fill: s.color, opacity: s.opacity ?? 0.95 }));
        }
      }
    }

    // Compact legend at top
    let lx = pad.l + 6;
    const ly = 12;
    for (const s of cleanSeries.slice(0, 8)) {
      if (lx > W - 90) break;
      svg.appendChild(el("line", { x1: lx, y1: ly - 3, x2: lx + 12, y2: ly - 3, stroke: s.color, "stroke-width": 2.4, "stroke-dasharray": s.dash || "" }));
      const txt = s.name.length > 26 ? `${s.name.slice(0, 24)}..` : s.name;
      svg.appendChild(el("text", { x: lx + 16, y: ly, fill: "#cbd5e1", "font-size": 10.5 }, txt));
      lx += Math.min(200, txt.length * 6.1 + 26);
    }

    // Hover crosshair overlay
    const cross = el("line", { x1: pad.l, y1: pad.t, x2: pad.l, y2: H - pad.b, stroke: "#64748b", "stroke-dasharray": "2,2", visibility: "hidden" });
    svg.appendChild(cross);

    const overlay = el("rect", { x: pad.l, y: pad.t, width: pw, height: ph, fill: "transparent" });
    overlay.addEventListener("mousemove", (evt) => {
      const rect = svg.getBoundingClientRect();
      const mx = ((evt.clientX - rect.left) / Math.max(1, rect.width)) * W;
      const xTarget = xMin + ((mx - pad.l) / pw) * (xMax - xMin);

      let nearestX = null;
      let bestDist = Infinity;
      const rows = [];
      for (const s of cleanSeries) {
        let bestP = s.pts[0];
        let dMin = Math.abs(bestP.x - xTarget);
        for (const p of s.pts) {
          const d = Math.abs(p.x - xTarget);
          if (d < dMin) { dMin = d; bestP = p; }
        }
        if (dMin < bestDist) { bestDist = dMin; nearestX = bestP.x; }
        rows.push({ name: s.name, color: s.color, x: bestP.x, y: bestP.y });
      }
      if (nearestX !== null) {
        const cx = mapX(nearestX);
        cross.setAttribute("x1", cx);
        cross.setAttribute("x2", cx);
        cross.setAttribute("visibility", "visible");
      }
      const html = [`<div><strong>${escapeHtml(opts.xLabel || "x")}: ${fmtNum(nearestX, 3)}</strong></div>`]
        .concat(rows.map((r) => `<div style="color:${r.color}">${escapeHtml(r.name)}: <b>${fmtNum(r.y, 4)}</b></div>`))
        .join("");
      showTip(evt, html);
    });
    overlay.addEventListener("mouseleave", () => {
      cross.setAttribute("visibility", "hidden");
      hideTip();
    });
    svg.appendChild(overlay);
  }

  function renderBarChart(container, categories, seriesList, opts = {}) {
    const W = container.clientWidth || 620;
    const H = container.clientHeight || 280;
    const pad = { l: 50, r: 14, t: 24, b: 48 };
    const pw = Math.max(40, W - pad.l - pad.r);
    const ph = Math.max(40, H - pad.t - pad.b);

    if (!categories || categories.length === 0 || !seriesList || seriesList.length === 0) {
      clearAndEmpty(container, "No bar chart data.");
      return;
    }

    let yMin = opts.yMin !== undefined ? opts.yMin : 0;
    let yMax = opts.yMax !== undefined ? opts.yMax : -Infinity;
    for (const s of seriesList) {
      for (const v of s.values) {
        if (v !== null && v !== undefined && Number.isFinite(v)) {
          yMin = Math.min(yMin, v);
          yMax = Math.max(yMax, v);
        }
      }
    }
    if (!Number.isFinite(yMax) || yMax <= yMin) yMax = yMin + 1;
    if (opts.yMax === undefined) yMax += (yMax - yMin) * 0.1;

    const svg = makeSvg(container, W, H);
    const mapY = (v) => pad.t + ph - ((v - yMin) / (yMax - yMin)) * ph;

    for (const yt of niceTicks(yMin, yMax, 5)) {
      if (yt < yMin - 1e-6 || yt > yMax + 1e-6) continue;
      const py = mapY(yt);
      svg.appendChild(el("line", { x1: pad.l, y1: py, x2: W - pad.r, y2: py, stroke: "#232933" }));
      svg.appendChild(el("text", { x: pad.l - 6, y: py + 4, fill: "#8b95a3", "font-size": 10.5, "text-anchor": "end" }, fmtNum(yt, 2)));
    }
    svg.appendChild(el("line", { x1: pad.l, y1: pad.t, x2: pad.l, y2: H - pad.b, stroke: "#3b4351" }));
    svg.appendChild(el("line", { x1: pad.l, y1: H - pad.b, x2: W - pad.r, y2: H - pad.b, stroke: "#3b4351" }));

    const nCat = categories.length;
    const nSer = seriesList.length;
    const grpW = pw / nCat;
    const barW = Math.max(4, Math.min(28, (grpW * 0.78) / nSer));
    const basePy = mapY(Math.max(yMin, Math.min(yMax, 0)));

    for (let ci = 0; ci < nCat; ci++) {
      const gx = pad.l + ci * grpW + grpW * 0.5;
      const lbl = String(categories[ci]);
      const shortLbl = lbl.length > 10 ? lbl.slice(0, 9) : lbl;
      svg.appendChild(el("text", {
        x: gx,
        y: H - pad.b + 14,
        fill: "#8b95a3",
        "font-size": 10,
        "text-anchor": "middle",
      }, shortLbl));

      const startX = gx - (nSer * barW) / 2;
      for (let si = 0; si < nSer; si++) {
        const s = seriesList[si];
        const v = s.values[ci];
        if (v === null || v === undefined || !Number.isFinite(v)) continue;
        const col = s.color || PALETTE[si % PALETTE.length];
        const py = mapY(v);
        const rectY = Math.min(py, basePy);
        const rectH = Math.max(1, Math.abs(basePy - py));
        const bar = el("rect", {
          x: startX + si * barW,
          y: rectY,
          width: Math.max(2, barW - 1.5),
          height: rectH,
          fill: col,
          opacity: 0.88,
          rx: 2,
        });
        bar.addEventListener("mousemove", (evt) => {
          showTip(evt, `<b>${escapeHtml(lbl)}</b><br>${escapeHtml(s.name)}: <b>${fmtNum(v, 4)}</b>`);
        });
        bar.addEventListener("mouseleave", hideTip);
        svg.appendChild(bar);
      }
    }

    let lx = pad.l + 4;
    for (let si = 0; si < nSer; si++) {
      const s = seriesList[si];
      const col = s.color || PALETTE[si % PALETTE.length];
      svg.appendChild(el("rect", { x: lx, y: 6, width: 10, height: 10, fill: col, rx: 2 }));
      svg.appendChild(el("text", { x: lx + 14, y: 15, fill: "#cbd5e1", "font-size": 10.5 }, s.name));
      lx += s.name.length * 6.2 + 28;
    }
  }

  function renderHistogramOverlay(container, histograms, opts = {}) {
    const valid = (histograms || []).filter((h) => h && h.edges && h.edges.length >= 2);
    if (valid.length === 0) {
      clearAndEmpty(container, opts.emptyMsg || "No histogram data.");
      return;
    }
    const useDensity = opts.useDensity !== false;
    const series = valid.map((h, idx) => {
      const edges = h.edges;
      const vals = useDensity && h.density ? h.density : h.counts;
      const pts = [];
      for (let i = 0; i < vals.length; i++) {
        const cx = 0.5 * (edges[i] + edges[i + 1]);
        pts.push({ x: cx, y: vals[i] });
      }
      return {
        name: h.name,
        color: h.color || PALETTE[idx % PALETTE.length],
        points: pts,
        dotRadius: 2.0,
      };
    });
    renderLineChart(container, series, {
      xLabel: opts.xLabel || "Value",
      yMin: 0,
    });
  }

  function renderReliabilityChart(container, rawBins, scaledBins, opts = {}) {
    const rawPts = (rawBins || [])
      .filter((b) => b.count > 0 && b.accuracy !== null)
      .map((b) => ({ x: b.mean_conf, y: b.accuracy }));
    const sclPts = (scaledBins || [])
      .filter((b) => b.count > 0 && b.accuracy !== null)
      .map((b) => ({ x: b.mean_conf, y: b.accuracy }));

    const series = [
      { name: "Ideal (y=x)", color: "#64748b", dash: "5,4", width: 1.4, noDots: true, points: [{ x: 0, y: 0 }, { x: 1, y: 1 }] },
      { name: `Raw (ECE=${fmtNum(opts.ece, 4)})`, color: "#4f9cf9", width: 2.3, points: rawPts },
    ];
    if (sclPts.length > 0) {
      series.push({
        name: `Temp T*=${fmtNum(opts.temp, 2)} (ECE=${fmtNum(opts.scaledEce, 4)})`,
        color: "#34d399",
        dash: "4,3",
        width: 2.0,
        points: sclPts,
      });
    }
    renderLineChart(container, series, { xLabel: "Predicted Confidence", yMin: 0, yMax: 1.02 });
  }

  function renderConfusionMatrix(container, cm, classNames, opts = {}) {
    if (!cm || cm.length === 0) {
      clearAndEmpty(container, "No matrix available.");
      return;
    }
    const n = cm.length;
    const W = container.clientWidth || 480;
    const H = container.clientHeight || 380;
    const pad = { l: 86, r: 12, t: 28, b: 64 };
    const cellW = Math.max(18, (W - pad.l - pad.r) / n);
    const cellH = Math.max(18, (H - pad.t - pad.b) / n);
    const normalize = opts.normalize !== false;

    const svg = makeSvg(container, W, H);
    const rowSums = cm.map((row) => Math.max(1, row.reduce((a, b) => a + b, 0)));

    for (let i = 0; i < n; i++) {
      const yLbl = classNames[i] ? classNames[i].slice(0, 12) : `C${i}`;
      svg.appendChild(el("text", { x: pad.l - 6, y: pad.t + i * cellH + cellH * 0.62, fill: "#cbd5e1", "font-size": 10, "text-anchor": "end" }, yLbl));
      const xLbl = `C${i}`;
      svg.appendChild(el("text", { x: pad.l + i * cellW + cellW * 0.5, y: pad.t + n * cellH + 15, fill: "#cbd5e1", "font-size": 10, "text-anchor": "middle" }, xLbl));

      for (let j = 0; j < n; j++) {
        const cnt = cm[i][j] || 0;
        const frac = cnt / rowSums[i];
        const intensity = normalize ? frac : Math.min(1, cnt / Math.max(1, Math.max(...cm.flat())));
        const alpha = cnt === 0 ? 0.05 : 0.12 + 0.85 * Math.pow(intensity, 0.72);
        const fill = i === j ? `rgba(52, 211, 153, ${alpha.toFixed(3)})` : `rgba(79, 156, 249, ${alpha.toFixed(3)})`;
        const x = pad.l + j * cellW;
        const y = pad.t + i * cellH;
        const rect = el("rect", {
          x,
          y,
          width: cellW - 1,
          height: cellH - 1,
          fill,
          stroke: "#1f252e",
          "stroke-width": 1,
          style: opts.onCellClick ? "cursor:pointer" : "",
        });
        rect.addEventListener("mousemove", (evt) => {
          const rName = classNames[i] || `C${i}`;
          const cName = classNames[j] || `C${j}`;
          showTip(evt, `<b>${escapeHtml(rName)}</b> &rarr; <b>${escapeHtml(cName)}</b><br>Count: <b>${cnt}</b> (${(frac * 100).toFixed(1)}% of row)`);
        });
        rect.addEventListener("mouseleave", hideTip);
        if (opts.onCellClick) {
          rect.addEventListener("click", () => opts.onCellClick(i, j, cnt));
        }
        svg.appendChild(rect);

        if (cnt > 0) {
          const textVal = normalize ? `${Math.round(frac * 100)}%` : String(cnt);
          svg.appendChild(el("text", {
            x: x + cellW * 0.5,
            y: y + cellH * 0.62,
            fill: intensity > 0.55 ? "#061018" : "#e2e8f0",
            "font-size": cellW > 30 ? 9.5 : 8,
            "font-weight": i === j ? 700 : 500,
            "text-anchor": "middle",
            style: "pointer-events:none",
          }, textVal));
        }
      }
    }

    svg.appendChild(el("text", { x: pad.l + (n * cellW) / 2, y: H - 14, fill: "#8b95a3", "font-size": 10.5, "text-anchor": "middle" }, opts.xAxisLabel || "Predicted Class"));
  }

  function renderScatterProgression(container, points) {
    const pts = (points || []).filter((p) => p.local_cv_wf1 !== null && p.local_cv_wf1 !== undefined && p.public_lb !== null);
    if (pts.length === 0) {
      clearAndEmpty(container, "No CV vs Public LB points available.");
      return;
    }
    const W = container.clientWidth || 620;
    const H = container.clientHeight || 340;
    const pad = { l: 54, r: 22, t: 22, b: 36 };
    const pw = Math.max(40, W - pad.l - pad.r);
    const ph = Math.max(40, H - pad.t - pad.b);

    let lo = Infinity, hi = -Infinity;
    for (const p of pts) {
      lo = Math.min(lo, p.local_cv_wf1, p.public_lb);
      hi = Math.max(hi, p.local_cv_wf1, p.public_lb);
    }
    lo -= 0.008;
    hi += 0.008;

    const mapX = (v) => pad.l + ((v - lo) / (hi - lo)) * pw;
    const mapY = (v) => pad.t + ph - ((v - lo) / (hi - lo)) * ph;

    const svg = makeSvg(container, W, H);
    for (const t of niceTicks(lo, hi, 5)) {
      if (t < lo || t > hi) continue;
      const py = mapY(t);
      const px = mapX(t);
      svg.appendChild(el("line", { x1: pad.l, y1: py, x2: W - pad.r, y2: py, stroke: "#232933" }));
      svg.appendChild(el("line", { x1: px, y1: pad.t, x2: px, y2: H - pad.b, stroke: "#1c212a" }));
      svg.appendChild(el("text", { x: pad.l - 6, y: py + 4, fill: "#8b95a3", "font-size": 10.5, "text-anchor": "end" }, t.toFixed(3)));
      svg.appendChild(el("text", { x: px, y: H - pad.b + 15, fill: "#8b95a3", "font-size": 10.5, "text-anchor": "middle" }, t.toFixed(3)));
    }
    svg.appendChild(el("line", { x1: pad.l, y1: pad.t, x2: pad.l, y2: H - pad.b, stroke: "#3b4351" }));
    svg.appendChild(el("line", { x1: pad.l, y1: H - pad.b, x2: W - pad.r, y2: H - pad.b, stroke: "#3b4351" }));
    svg.appendChild(el("line", { x1: mapX(lo), y1: mapY(lo), x2: mapX(hi), y2: mapY(hi), stroke: "#64748b", "stroke-dasharray": "4,4" }));

    const d = pts.map((p, i) => `${i === 0 ? "M" : "L"}${mapX(p.local_cv_wf1).toFixed(1)},${mapY(p.public_lb).toFixed(1)}`).join(" ");
    svg.appendChild(el("path", { d, fill: "none", stroke: "#4f9cf9", "stroke-width": 1.8, opacity: 0.7 }));

    pts.forEach((p, i) => {
      const cx = mapX(p.local_cv_wf1);
      const cy = mapY(p.public_lb);
      const dot = el("circle", { cx, cy, r: 5.5, fill: "#4f9cf9", stroke: "#0b0d10", "stroke-width": 1.5, style: "cursor:pointer" });
      dot.addEventListener("mousemove", (evt) => {
        const gap = p.local_cv_wf1 - p.public_lb;
        showTip(evt, `<b>${escapeHtml(p.name)}</b><br>Local CV: <b>${p.local_cv_wf1.toFixed(4)}</b><br>Public LB: <b>${p.public_lb.toFixed(4)}</b><br>CV-LB Gap: ${gap >= 0 ? "+" : ""}${gap.toFixed(4)}`);
      });
      dot.addEventListener("mouseleave", hideTip);
      svg.appendChild(dot);
      svg.appendChild(el("text", { x: cx + 8, y: cy + (i === 0 ? 12 : -6), fill: "#cbd5e1", "font-size": 10.5 }, `${i + 1}: ${p.public_lb.toFixed(4)}`));
    });

    svg.appendChild(el("text", { x: pad.l + pw / 2, y: H - 4, fill: "#8b95a3", "font-size": 10.5, "text-anchor": "middle" }, "Local CV Weighted F1"));
  }

  return {
    PALETTE,
    renderLineChart,
    renderBarChart,
    renderHistogramOverlay,
    renderReliabilityChart,
    renderConfusionMatrix,
    renderScatterProgression,
    clearAndEmpty,
    escapeHtml,
    fmtNum,
  };
})();
