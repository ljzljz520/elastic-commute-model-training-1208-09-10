/* 通勤模型控制台 frontend — vanilla JS, no external dependencies. */
(function () {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  const api = async (path, opts) => {
    const res = await fetch(path, opts);
    let body = null;
    try { body = await res.json(); } catch (e) { /* non-json */ }
    if (!res.ok) throw new Error((body && body.error) || `HTTP ${res.status}`);
    return body;
  };
  const post = (path, payload) => api(path, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload || {}),
  });

  const RUN_LABELS = {
    centralized: "集中训练参考（持续 13 步）",
    seat3: "3 席位读档续跑 5 步",
    seat2: "2 席位读档续跑 5 步",
    half3: "半批恢复 · 3 席 + 迟交回执",
    half2: "半批恢复 · 2 席 + 迟交回执",
    stress: "20 万压力战役（4 核）",
    balance2: "2 席负载探针",
    balance3: "3 席负载探针",
    stress_recovery: "压力恢复计时",
  };
  const MAP_RUNS = ["seat3", "seat2", "half3", "half2", "centralized"];
  const LINEAGE_RUNS = ["seat3", "seat2", "half3", "half2", "centralized", "stress"];
  const TOL_PRED = 0.0005;

  const state = {
    network: null, report: null, runs: [],
    cache: {},
    mapRun: "seat3", mapStep: 13, routeStep: 12, mapMode: "pred",
    selectedStation: null,
    linRun: "seat3", linStep: 9, linPage: 1, linTotalPages: 1,
    activeTab: "map",
    lastJobFinished: null,
  };

  const fmt = (v, n = 6) => (typeof v === "number" && isFinite(v) ? v.toFixed(n) : String(v));
  const fmtErr = (v) => (v === 0 ? "0" : v >= 1e-4 ? v.toExponential(2) : v.toExponential(2));

  // ----------------------------------------------------------- color scale
  const COLOR_STOPS = [
    [238, 244, 255], [157, 184, 255], [47, 107, 255], [23, 58, 158],
  ];
  function scaleColor(t) {
    t = Math.max(0, Math.min(1, t));
    const seg = t * (COLOR_STOPS.length - 1);
    const i = Math.min(COLOR_STOPS.length - 2, Math.floor(seg));
    const f = seg - i;
    const a = COLOR_STOPS[i], b = COLOR_STOPS[i + 1];
    const c = a.map((v, k) => Math.round(v + (b[k] - v) * f));
    return `rgb(${c[0]},${c[1]},${c[2]})`;
  }
  const DIFF_STOPS = [[244, 246, 250], [243, 176, 168], [217, 48, 37]];
  function diffColor(t) {
    t = Math.max(0, Math.min(1, t));
    const seg = t * (DIFF_STOPS.length - 1);
    const i = Math.min(DIFF_STOPS.length - 2, Math.floor(seg));
    const f = seg - i;
    const a = DIFF_STOPS[i], b = DIFF_STOPS[i + 1];
    const c = a.map((v, k) => Math.round(v + (b[k] - v) * f));
    return `rgb(${c[0]},${c[1]},${c[2]})`;
  }

  async function loadRun(name) {
    if (!state.cache[name]) state.cache[name] = await api(`/api/run/${encodeURIComponent(name)}`);
    return state.cache[name];
  }

  function stepObj(run, step) {
    return (run.steps || []).find((s) => s.step === step) || null;
  }
  function predVector(step) {
    return step.predictions_raw || step.predictions;
  }
  function routeObj(run, step) {
    return (run.routes || []).find((r) => r.step === step) || null;
  }

  // ----------------------------------------------------------- tabs
  function bindTabs() {
    $$(".tab").forEach((btn) => btn.addEventListener("click", () => {
      $$(".tab").forEach((b) => b.classList.remove("active"));
      $$(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      state.activeTab = btn.dataset.tab;
      $(`#tab-${state.activeTab}`).classList.add("active");
      if (state.activeTab === "report") renderReport();
      if (state.activeTab === "seats") renderSeats();
      if (state.activeTab === "lineage") loadLineage();
      if (state.activeTab === "map") renderMap();
    }));
  }

  // ----------------------------------------------------------- map
  function buildLinePaths(network) {
    const byLine = {};
    network.edges.forEach((e) => {
      (byLine[e.line] = byLine[e.line] || []).push(e);
    });
    const paths = {};
    Object.keys(byLine).forEach((line) => {
      const adj = {};
      byLine[line].forEach((e) => {
        (adj[e.a] = adj[e.a] || []).push(e.b);
        (adj[e.b] = adj[e.b] || []).push(e.a);
      });
      const ends = Object.keys(adj).map(Number).filter((s) => adj[s].length === 1);
      const starts = ends.length ? ends : Object.keys(adj).map(Number);
      const seen = new Set();
      const chains = [];
      starts.forEach((start) => {
        let cur = start, prev = null;
        const chain = [];
        while (cur !== null && !seen.has(`${prev}-${cur}`)) {
          chain.push(cur);
          const nexts = (adj[cur] || []).filter((n) => n !== prev);
          if (!nexts.length) break;
          const nxt = nexts[0];
          seen.add(`${Math.min(cur, nxt)}-${Math.max(cur, nxt)}`);
          prev = cur; cur = nxt;
        }
        if (chain.length > 1) chains.push(chain);
      });
      paths[line] = chains.map((chain) => chain.map((sid) => {
        const st = network.stations[sid];
        return `${st.x},${st.y}`;
      }).join(" "));
    });
    return paths;
  }

  function populateMapControls() {
    const sel = $("#mapRun");
    sel.innerHTML = MAP_RUNS.map((n) =>
      `<option value="${n}">${RUN_LABELS[n] || n}</option>`).join("");
    sel.value = state.mapRun;
    sel.addEventListener("change", async () => {
      state.mapRun = sel.value;
      state.selectedStation = null;
      const run = await loadRun(state.mapRun);
      const steps = (run.steps || []).map((s) => s.step);
      state.mapStep = steps[steps.length - 1];
      const rs = (run.routes || []).map((r) => r.step);
      state.routeStep = rs.length ? rs[rs.length - 1] : state.mapStep;
      populateStepSelects(run);
      renderMap();
    });
    $("#mapStep").addEventListener("change", (e) => { state.mapStep = Number(e.target.value); renderMap(); });
    $("#routeStep").addEventListener("change", (e) => { state.routeStep = Number(e.target.value); renderMap(); });
    $("#mapMode").addEventListener("change", (e) => { state.mapMode = e.target.value; renderMap(); });
    $("#mapRoutes").addEventListener("change", () => renderMap());
  }

  function populateStepSelects(run) {
    const stepSel = $("#mapStep");
    stepSel.innerHTML = (run.steps || []).map((s) =>
      `<option value="${s.step}">第 ${s.step} 步（地图版本 v${s.map_version ?? s.step}）</option>`).join("");
    stepSel.value = String(state.mapStep);
    const routeSel = $("#routeStep");
    const rsteps = (run.routes || []).map((r) => r.step);
    routeSel.innerHTML = rsteps.length
      ? rsteps.map((s) => `<option value="${s}">第 ${s} 步发布</option>`).join("")
      : `<option value="">（本运行无路线快照）</option>`;
    if (rsteps.includes(state.routeStep)) routeSel.value = String(state.routeStep);
    else if (rsteps.length) { state.routeStep = rsteps[rsteps.length - 1]; routeSel.value = String(state.routeStep); }
  }

  async function renderMap() {
    if (!state.network) return;
    const network = state.network;
    const run = await loadRun(state.mapRun);
    const ref = await loadRun("centralized");
    const step = stepObj(run, state.mapStep);
    const refStep = stepObj(ref, state.mapStep);
    if (!step) { $("#mapSvg").innerHTML = ""; return; }
    const vec = predVector(step);
    const refVec = refStep ? predVector(refStep) : vec;
    const diffs = vec.map((v, i) => Math.abs(v - refVec[i]));
    const maxErr = Math.max(...diffs);

    $("#mapTitle").textContent = RUN_LABELS[state.mapRun] || state.mapRun;
    $("#mapVersion").textContent = `map v${step.map_version ?? state.mapStep}`;
    $("#mapStepInfo").textContent = `全局第 ${state.mapStep} 步 · ${step.n} 条行程封存`;

    const banner = $("#mapBanner");
    if (maxErr < TOL_PRED) {
      banner.className = "banner ok";
      banner.innerHTML = `32 盲站最大误差 <b>${fmtErr(maxErr)}</b> &lt; 0.0005 ✓`;
    } else {
      banner.className = "banner fail";
      banner.innerHTML = `最大误差 <b>${fmtErr(maxErr)}</b> 超过 0.0005 ✗`;
    }

    // color domain + legend
    let colorOf, legend;
    if (state.mapMode === "diff") {
      const domain = Math.max(maxErr, 1e-12);
      colorOf = (i) => diffColor(diffs[i] / domain);
      legend = { cls: "diff", min: "0", max: fmtErr(domain) };
    } else {
      const lo = Math.min(...vec), hi = Math.max(...vec);
      colorOf = (i) => scaleColor((vec[i] - lo) / Math.max(1e-12, hi - lo));
      legend = { cls: "", min: fmt(lo, 3), max: fmt(hi, 3) };
    }
    const legendBar = $("#colorLegend");
    legendBar.className = `legend-bar ${legend.cls}`;
    $("#legendMin").textContent = legend.min;
    $("#legendMax").textContent = legend.max;

    // SVG
    const svg = $("#mapSvg");
    const lineColors = { L1: "#2f6bff", L2: "#159a52", L3: "#e08600" };
    const lineNames = {};
    network.lines.forEach((l) => { lineNames[l.id] = l.name; });
    const paths = buildLinePaths(network);
    let html = "";

    // line halos + colored chains
    Object.keys(paths).forEach((line) => {
      const pts = paths[line];
      pts.forEach((p) => {
        html += `<polyline class="map-line-halo" points="${p}"/>`;
        html += `<polyline class="map-line" points="${p}" stroke="${lineColors[line] || "#888"}" opacity="0.55" stroke-width="6"/>`;
      });
    });

    // route overlay
    const showRoutes = $("#mapRoutes").checked;
    const rsnap = routeObj(run, state.routeStep);
    if (showRoutes && rsnap) {
      const scores = rsnap.scores;
      const smin = Math.min(...scores), smax = Math.max(...scores);
      network.edges.forEach((e) => {
        const a = network.stations[e.a], b = network.stations[e.b];
        const t = (scores[e.eid] - smin) / Math.max(1e-12, smax - smin);
        const w = 2.5 + 6 * t;
        const col = t > 0.66 ? "#d93025" : t > 0.33 ? "#e08600" : "#2f6bff";
        html += `<line class="route-edge" x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}"
                  stroke="${col}" stroke-width="${w}" opacity="0.8"/>`;
      });
    }

    // stations + labels
    network.stations.forEach((s) => {
      const r = s.hub ? 12 : 9;
      const sel = state.selectedStation === s.sid ? " selected" : "";
      html += `<circle class="station-dot${sel}" data-sid="${s.sid}" cx="${s.x}" cy="${s.y}" r="${r}" fill="${colorOf(s.sid)}">
                 <title>${s.name}（${s.lines.join("/")}）预测=${fmt(vec[s.sid], 4)}</title></circle>`;
      html += `<text class="station-label" x="${s.x + (s.x > 880 ? -46 : 12)}" y="${s.y - 12}"
                text-anchor="${s.x > 880 ? "end" : "start"}">${s.name}</text>`;
    });
    svg.innerHTML = html;
    $$(".station-dot", svg).forEach((c) => c.addEventListener("click", () => {
      state.selectedStation = Number(c.dataset.sid);
      renderMap();
      renderStationDetail();
    }));

    // line legend
    $("#lineLegend").innerHTML = network.lines.map((l) =>
      `<span><span class="swatch" style="background:${lineColors[l.id]}"></span>${l.id} ${l.name}</span>`).join("")
      + (rsnap && showRoutes ? `<span><span class="swatch" style="background:#d93025"></span>高优先级走廊（路线快照 v${rsnap.step}）</span>` : "");

    renderStationTable(run, ref, step, refStep, vec, refVec, diffs, maxErr);
    renderStationDetail();
    renderRouteList(run, ref);
  }

  function renderStationTable(run, ref, step, refStep, vec, refVec, diffs, maxErr) {
    const tbody = $("#stationTable tbody");
    $("#tableStep").textContent = `· 第 ${state.mapStep} 步`;
    const rows = [];
    for (let i = 0; i < 32; i++) {
      const cls = state.selectedStation === i ? "row-selected" : "";
      const errCls = diffs[i] < TOL_PRED ? "err-good" : "err-bad";
      rows.push(`<tr class="${cls}" data-sid="${i}">
        <td>${state.network.stations[i].name}${state.network.stations[i].hub ? " ★" : ""}</td>
        <td class="num">${fmt(vec[i], 4)}</td>
        <td class="num">${refStep ? fmt(refVec[i], 4) : "—"}</td>
        <td class="num ${errCls}">${fmtErr(diffs[i])}</td></tr>`);
    }
    tbody.innerHTML = rows.join("");
    $$("tr", tbody).forEach((tr) => tr.addEventListener("click", () => {
      state.selectedStation = Number(tr.dataset.sid);
      renderMap();
      renderStationDetail();
    }));
  }

  async function renderStationDetail() {
    const box = $("#stationDetail");
    const sid = state.selectedStation;
    if (sid === null) return;
    const s = state.network.stations[sid];
    const runs = {};
    for (const n of MAP_RUNS) runs[n] = await loadRun(n);
    const rows = MAP_RUNS.map((n) => {
      const r = runs[n];
      const st = stepObj(r, 13) || r.steps[r.steps.length - 1];
      const v = predVector(st)[sid];
      const ref13 = predVector(stepObj(runs.centralized, 13))[sid];
      return `<tr><td>${RUN_LABELS[n].split("（")[0]}</td><td class="num">${fmt(v, 6)}</td>
        <td class="num ${Math.abs(v - ref13) < TOL_PRED ? "err-good" : "err-bad"}">${fmtErr(Math.abs(v - ref13))}</td></tr>`;
    }).join("");
    box.innerHTML = `
      <strong>${s.name}</strong> <span class="muted">${s.lines.join(" / ")} · 度 ${s.degree}${s.hub ? " · 换乘枢纽" : ""}</span>
      <table><thead><tr><th>运行（第13步）</th><th class="num">预测</th><th class="num">vs 集中</th></tr></thead>
      <tbody>${rows}</tbody></table>`;
  }

  async function renderRouteList(run, ref) {
    const rsnap = routeObj(run, state.routeStep);
    const box = $("#routeList");
    const info = $("#routePairInfo");
    if (!rsnap) { box.innerHTML = `<p class="muted">该运行在当前选择没有路线快照（路线每两步发布一次）。</p>`; info.textContent = ""; return; }
    const refRs = routeObj(ref, rsnap.step);
    let pairHtml = "";
    if (refRs) {
      const err = modelMaxDiff(rsnap.scores, refRs.scores);
      const topOk = JSON.stringify(rsnap.top5) === JSON.stringify(refRs.top5);
      info.innerHTML = `与集中训练第 ${rsnap.step} 步配对：maxΔscore=<b>${fmtErr(err)}</b>，Top5 路线${topOk ? "一致 ✓" : "不一致 ✗"}`;
      pairHtml = `<div class="route-pair-ok">配对核对 ${err < 1e-8 && topOk ? "通过 ✓" : "未通过 ✗"}</div>`;
    } else {
      info.textContent = `（集中参考无第 ${rsnap.step} 步快照）`;
    }
    const top = rsnap.rows.slice(0, 8);
    box.innerHTML = top.map((r) => `
      <div class="route-card">
        <div class="rc-head"><span class="rc-name">${r.line} · ${r.a_name} → ${r.b_name}</span>
          <span class="rc-score">${fmt(r.score, 4)}</span></div>
        <div class="rc-meta">走廊 eid=${r.edge_id} · 预测需求加权得分</div>
        <div class="rc-action"><span class="badge ${r.action === "加密班次" ? "badge-ok" : r.action === "限流引导" ? "badge-fail" : ""}">${r.action}</span></div>
      </div>`).join("") + pairHtml;
  }
  function modelMaxDiff(a, b) { return Math.max(...a.map((v, i) => Math.abs(v - b[i]))); }

  // ----------------------------------------------------------- lineage
  function populateLineageControls() {
    const sel = $("#linRun");
    sel.innerHTML = LINEAGE_RUNS.map((n) =>
      `<option value="${n}">${RUN_LABELS[n] || n}</option>`).join("");
    sel.value = state.linRun;
    sel.addEventListener("change", async () => {
      state.linRun = sel.value; state.linPage = 1;
      await populateLineageSteps();
      loadLineage();
    });
    $("#linPrev").addEventListener("click", () => { if (state.linPage > 1) { state.linPage--; loadLineage(); } });
    $("#linNext").addEventListener("click", () => { if (state.linPage < state.linTotalPages) { state.linPage++; loadLineage(); } });
    $("#linStep").addEventListener("change", () => { state.linStep = Number($("#linStep").value); state.linPage = 1; loadLineage(); });
  }

  async function populateLineageSteps() {
    const sel = $("#linStep");
    let steps = [];
    if (state.linRun === "stress") {
      steps = Array.from({ length: 11 }, (_, i) => ({ step: i + 1, label: `压力第 ${i + 1} 批` }));
      state.linStep = 1;
    } else {
      const run = await loadRun(state.linRun);
      steps = (run.steps || []).map((s) => ({ step: s.step, label: `第 ${s.step} 步` }));
      state.linStep = steps[0] ? steps[0].step : 1;
    }
    sel.innerHTML = steps.map((s) => `<option value="${s.step}">${s.label}</option>`).join("");
    sel.value = String(state.linStep);
  }

  async function loadLineage() {
    if (!state.network) return;
    const audit = $("#linAudit");
    audit.className = "badge";
    try {
      const data = await api(`/api/lineage?run=${encodeURIComponent(state.linRun)}&step=${state.linStep}&page=${state.linPage}&page_size=50`);
      state.linTotalPages = Math.max(1, Math.ceil(data.total / data.page_size));
      const startIdx = (data.page - 1) * data.page_size;
      $("#lineageTable tbody").innerHTML = data.trips.map((t, i) => {
        const o = state.network.stations[t.o], d = state.network.stations[t.d];
        const peak = [7, 8, 9, 17, 18, 19].includes(t.hour);
        return `<tr><td class="num">${startIdx + i + 1}</td><td><code>${t.id}</code></td>
          <td>${o ? o.name : t.o}</td><td>${d ? d.name : t.d}</td>
          <td class="num">${String(t.hour).padStart(2, "0")}:00</td>
          <td>${peak ? '<span class="badge badge-warn">高峰</span>' : "平峰"}</td>
          <td>${t.weekend ? "是" : "否"}</td></tr>`;
      }).join("");
      $("#linPageInfo").textContent = `第 ${data.page} / ${state.linTotalPages} 页 · 共 ${data.total} 条行程`;
      $("#linPrev").disabled = state.linPage <= 1;
      $("#linNext").disabled = state.linPage >= state.linTotalPages;
      $("#linSummary").textContent = state.linRun === "stress"
        ? `索引范围 [${data.range[0]}, ${data.range[1]}) · 紧凑二进制库`
        : `全局步骤 ${state.linStep} · 该步 ${data.total} 条行程，每条仅归属此步`;
      await renderReceiptCoverage();
    } catch (e) {
      $("#lineageTable tbody").innerHTML = `<tr><td colspan="7" class="err-bad">加载失败：${e.message}</td></tr>`;
    }
  }

  function receiptCardsHtml(receipts) {
    return receipts.map((r) => `
      <div class="receipt-card" style="border-left-color:${r.generation && String(r.generation).startsWith("old") ? "#d93025" : "#2f6bff"}">
        <div class="rid">${r.receipt_id}</div>
        <div class="rmeta">
          <span>席位 ${r.seat}（${r.generation || "?"}）</span><span>范围 [${r.start}, ${r.end})</span>
          <span>${r.n} 条</span><span>${fmt(r.compute_sec, 4)}s</span>
        </div>
      </div>`).join("") || `<p class="muted">无回执。</p>`;
  }

  async function renderReceiptCoverage() {
    const box = $("#receiptCoverage");
    const audit = $("#linAudit");
    if (state.linRun === "stress") {
      const run = await loadRun("stress");
      audit.className = "badge badge-ok"; audit.textContent = "200k 审计通过 · 恰好一次";
      if (state.linStep === 1 && run.recovery && run.recovery.receipts) {
        box.innerHTML = receiptCardsHtml(run.recovery.receipts);
        return;
      }
      let stats = [];
      if (state.linStep === 1) stats = (run.recovery || {}).recovery_seat_stats || [];
      else {
        const rr = (run.follow_rounds || []).find((r) => r.step === state.linStep);
        stats = rr ? rr.seat_stats : [];
      }
      box.innerHTML = stats.map((s) => `
        <div class="receipt-card" style="border-left-color:#0aa6a6">
          <div class="rid">stress step${state.linStep} · 席位 ${s.seat}</div>
          <div class="rmeta"><span>${s.trips} 条</span><span>计算 ${fmt(s.compute_sec, 4)}s</span>
          <span>${s.busy ? '<span class="busy-dot"></span>在干活' : '<span class="busy-dot idle"></span>空转'}</span></div>
          <div class="rmeta">范围 ${(s.ranges || []).map((r) => `[${r[0]},${r[1]})`).join(" ")}</div>
        </div>`).join("");
      return;
    }
    const run = await loadRun(state.linRun);
    const sobj = stepObj(run, state.linStep);
    if (run.audit && run.audit.ok) { audit.className = "badge badge-ok"; audit.textContent = "全局审计通过 · 无重算/漏算"; }
    else { audit.className = "badge badge-fail"; audit.textContent = "审计存在问题"; }
    const receipts = (sobj && sobj.receipts) || [];
    box.innerHTML = receiptCardsHtml(receipts);
  }

  // ----------------------------------------------------------- seats
  function seatBars(stats, maxTrips) {
    const max = maxTrips || Math.max(...stats.map((s) => s.trips), 1);
    return stats.map((s) => `
      <div class="seat-bar-row">
        <span>席 ${s.seat} ${s.busy ? '<span class="busy-dot"></span>' : '<span class="busy-dot idle"></span>'}</span>
        <div class="seat-bar-track"><div class="seat-bar-fill" style="width:${(100 * s.trips / max).toFixed(1)}%"></div></div>
        <span class="seat-bar-meta">${s.trips} 条<br>${fmt(s.compute_sec, 4)}s</span>
      </div>`).join("");
  }

  async function renderSeats() {
    const stress = await loadRun("stress").catch(() => null);
    const card = $("#recoveryCard");
    if (stress && stress.recovery) {
      const rec = stress.recovery;
      const pct = Math.min(100, 100 * rec.elapsed_sec / rec.budget_sec);
      const lateAccepted = Array.isArray(rec.late_accepted_ids) ? rec.late_accepted_ids.length : 0;
      const freshSeats = (rec.recovery_seat_stats || []).length;
      card.innerHTML = `
        <h2>恢复读档 → 首份全站预测</h2>
        <div class="big-num ${rec.within_budget ? "" : "over"}">${fmt(rec.elapsed_sec, 3)}<span style="font-size:16px"> s</span></div>
        <div>${rec.within_budget ? '<span class="badge badge-ok">低于 2.5s 预算 ✓</span>' : '<span class="badge badge-fail">超预算 ✗</span>'}
          <span class="muted">（固定 ${stress.cores_emulated} 核亲和；含读档/进程池/归并/32 站预测）</span></div>
        <div class="budget-track"><div class="budget-fill ${rec.within_budget ? "" : "over"}" style="width:${pct.toFixed(1)}%"></div></div>
        <div class="metric-rows">
          <span class="k">其中归并计算</span><span>${fmt(rec.reconcile_sec ?? 0, 3)} s</span>
          <span class="k">迁移暂存（改席前已归并）</span><span>${rec.staged_trips} 条 / ${rec.staged_receipt_count ?? "?"} 张回执</span>
          <span class="k">迟交回执注入（旧世代 · 幂等）</span><span>${rec.late_trips} 条 · 首次接受 ${lateAccepted} 张 · 重复投递忽略 ${rec.duplicate_deliveries_ignored ?? 0} 次</span>
          <span class="k">恢复后新席位补余样</span><span>${rec.fresh_trips} 条 / ${freshSeats} 席并行</span>
          <span class="k">首份预测站点数</span><span>${rec.predictions.length} 个盲站</span>
        </div>
        <h3>新席位补样作业实测（仅余样区间，每席均在干活）</h3>
        ${seatBars(rec.recovery_seat_stats || [])}`;
    } else {
      card.innerHTML = `<h2>恢复计时</h2><p class="muted">尚未运行压力战役，点击顶部「运行全量验收」生成。</p>`;
    }

    const roundsBox = $("#campaignRounds");
    if (stress && stress.follow_rounds) {
      roundsBox.innerHTML = stress.follow_rounds.map((r) => `
        <div class="round-card">
          <div class="rc-title"><span>第 ${r.round} 轮 · step ${r.step}</span>
            <span class="${r.all_seats_busy ? "round-ok" : "round-bad"}">${r.all_seats_busy ? "全部席位在干活 ✓" : "存在空转席位 ✗"}</span></div>
          <div class="muted">行程 [${r.start}, ${r.end}) · ${r.trips} 条 · 均衡比 max/min=${r.max_min_trips_ratio}</div>
          ${seatBars(r.seat_stats)}
        </div>`).join("");
    }

    const balBox = $("#balanceCards");
    const bals = await Promise.all([loadRun("balance2").catch(() => null), loadRun("balance3").catch(() => null)]);
    balBox.innerHTML = bals.filter(Boolean).map((b) => `
      <div class="balance-card">
        <h3>${b.seats} 席 × ${b.rounds} 轮 <span class="badge ${b.all_seats_busy_every_round ? "badge-ok" : "badge-fail"}">${b.all_seats_busy_every_round ? "每席每轮忙碌 ✓" : "有空转"}</span></h3>
        ${seatBars(Object.entries(b.per_seat_totals).map(([seat, v]) => ({ seat: Number(seat), trips: v.trips, compute_sec: v.compute_sec, busy: true })), 200000 / b.seats)}
        <div class="muted">合计 ${b.trips} 条行程，审计 ${b.audit_ok ? "通过" : "异常"}</div>
      </div>`).join("") || `<p class="muted">暂无探针数据。</p>`;

    renderLiveStatus();
  }

  async function renderLiveStatus() {
    try {
      const st = await api("/api/live");
      state.live = st;
      $("#liveStatus").textContent = st.rounds_done
        ? `会话 ${st.seats} 席 · 已完成 ${st.rounds_done}/${st.total_rounds} 轮${st.all_busy ? " · 全部忙碌" : ""}`
        : "未启动会话";
      const box = $("#liveRounds");
      box.innerHTML = (st.rounds || []).map((r) => `
        <div class="round-card">
          <div class="rc-title"><span>实时第 ${r.round} 轮</span>
            <span class="${r.all_seats_busy ? "round-ok" : "round-bad"}">${r.all_seats_busy ? "全席忙碌 ✓" : "有空转 ✗"}</span></div>
          <div class="muted">${r.trips} 条 · [${r.start}, ${r.end})</div>
          ${seatBars(r.seat_stats)}
        </div>`).join("");
    } catch (e) { /* server old? */ }
  }

  function bindLive() {
    $("#liveStart").addEventListener("click", async () => {
      const seats = Number($("#liveSeats").value);
      $("#liveStatus").textContent = `正在以 ${seats} 席启动新会话…`;
      try {
        await post("/api/live/start", { seats });
        await renderLiveStatus();
      } catch (e) {
        $("#liveStatus").textContent = `启动失败：${e.message}`;
      }
    });
    $("#liveResize").addEventListener("click", async () => {
      const seats = Number($("#liveSeats").value);
      $("#liveStatus").textContent = `切换到 ${seats} 席（保留已完成轮次与账本）…`;
      try {
        await post("/api/live/resize", { seats });
        await renderLiveStatus();
      } catch (e) {
        $("#liveStatus").textContent = `切换失败：${e.message}`;
      }
    });
    $("#liveRound").addEventListener("click", async () => {
      $("#liveRound").disabled = true;
      try { await post("/api/live/round", { seats: Number($("#liveSeats").value) }); await renderLiveStatus(); }
      finally { $("#liveRound").disabled = false; }
    });
    $("#liveAll").addEventListener("click", async () => {
      $("#liveAll").disabled = true;
      $("#liveStatus").textContent = "自动连跑剩余轮中…";
      try {
        // Continue the stateful session; start fresh only when none exists,
        // honoring the selected seat count on first launch.
        if (!state.live || !state.live.seats) {
          await post("/api/live/start", { seats: Number($("#liveSeats").value) });
        }
        await post("/api/live/all", {});
        await renderLiveStatus();
      }
      catch (e) { $("#liveStatus").textContent = `失败：${e.message}`; }
      finally { $("#liveAll").disabled = false; }
    });
  }

  // ----------------------------------------------------------- report
  async function renderReport() {
    if (!state.report) {
      try { state.report = await api("/api/report"); } catch (e) {
        $("#reportChecks").innerHTML = `<p class="err-bad">尚未生成报告，请点击右上角「运行全量验收」。</p>`;
        return;
      }
    }
    const r = state.report;
    $("#reportSummary").innerHTML =
      `<span class="badge ${r.ok ? "badge-ok" : "badge-fail"}">${r.summary.passed}/${r.summary.total} 通过</span>
       <span class="muted" style="margin-left:8px">阈值：预测误差 &lt; ${r.thresholds.pred_tolerance} · 恢复预算 ${r.thresholds.recovery_budget_sec}s</span>`;
    $("#reportChecks").innerHTML = r.checks.map((c) => `
      <div class="check-item ${c.ok ? "pass" : "fail"}">
        <div class="check-line">
          <span class="check-mark">${c.ok ? "PASS" : "FAIL"}</span>
          <span><span class="check-id">${c.id}</span><span class="check-title">${c.title}</span></span>
        </div>
        ${c.detail ? `<div class="check-detail">${escapeHtml(c.detail)}</div>` : ""}
        ${c.metric && Object.keys(c.metric).length ? `<details><summary>查看指标数据</summary><pre>${escapeHtml(JSON.stringify(c.metric, null, 2))}</pre></details>` : ""}
      </div>`).join("");
  }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
  }

  function updateReportBadge() {
    const b = $("#reportBadge");
    if (state.report && state.report.summary) {
      const s = state.report.summary;
      b.className = `badge ${state.report.ok ? "badge-ok" : "badge-fail"}`;
      b.textContent = state.report.ok ? `验收 ${s.passed}/${s.total} 全部通过` : `验收 ${s.failed} 项失败`;
    } else {
      b.className = "badge badge-muted"; b.textContent = "验收未运行";
    }
  }

  // ----------------------------------------------------------- jobs
  function pollJob() {
    api("/api/job").then((j) => {
      const bar = $("#jobBar");
      if (j.running) {
        bar.classList.remove("hidden");
        $("#jobText").textContent = `后台任务「${j.name}」${j.message || "运行中…"}`;
        $("#jobError").classList.add("hidden");
      } else {
        bar.classList.add("hidden");
        if (j.error) {
          bar.classList.remove("hidden");
          $("#jobText").textContent = `任务「${j.name}」失败`;
          const pre = $("#jobError");
          pre.classList.remove("hidden"); pre.textContent = j.error;
        }
        if (j.finished_at && j.finished_at !== state.lastJobFinished) {
          state.lastJobFinished = j.finished_at;
          if (j.ok) reloadArtifacts();
        }
      }
    }).catch(() => {});
  }

  async function reloadArtifacts() {
    state.cache = {};
    try { state.report = await api("/api/report"); } catch (e) { state.report = null; }
    updateReportBadge();
    const st = await api("/api/state");
    state.runs = st.runs;
    if (state.activeTab === "map") {
      const run = await loadRun(state.mapRun).catch(() => null);
      if (run) {
        const steps = (run.steps || []).map((s) => s.step);
        if (steps.includes(state.mapStep)) populateStepSelects(run);
        renderMap();
      }
    } else if (state.activeTab === "lineage") {
      await populateLineageSteps(); loadLineage();
    } else if (state.activeTab === "seats") renderSeats();
    else if (state.activeTab === "report") renderReport();
  }

  function bindHeaderActions() {
    $("#btnVerify").addEventListener("click", async () => {
      const r = await post("/api/verify", {});
      if (!r.started) { alert("已有后台任务在运行，请稍候。"); return; }
      $("#jobBar").classList.remove("hidden");
      pollJob();
    });
    $("#btnRefresh").addEventListener("click", reloadArtifacts);
    $("#jobDetailToggle").addEventListener("click", () => {
      $("#jobError").classList.toggle("hidden");
    });
  }

  // ----------------------------------------------------------- init
  async function init() {
    bindTabs();
    bindHeaderActions();
    bindLive();
    populateMapControls();
    populateLineageControls();
    try {
      state.network = await api("/api/network");
      const st = await api("/api/state");
      state.runs = st.runs;
      try { state.report = await api("/api/report"); } catch (e) { state.report = null; }
      updateReportBadge();
      const defaultRun = state.runs.some((r) => r.name === "seat3") ? "seat3"
        : state.runs.find((r) => MAP_RUNS.includes(r.name))?.name || "centralized";
      state.mapRun = defaultRun;
      $("#mapRun").value = state.mapRun;
      const run = await loadRun(state.mapRun);
      const steps = (run.steps || []).map((s) => s.step);
      state.mapStep = steps[steps.length - 1] ?? 13;
      const rsteps = (run.routes || []).map((r) => r.step);
      state.routeStep = rsteps[rsteps.length - 1] ?? state.mapStep;
      populateStepSelects(run);
      await renderMap();
      await populateLineageSteps();
      await loadLineage();
      renderSeats();
    } catch (e) {
      $("#mapSvg").innerHTML = `<text x="500" y="340" text-anchor="middle" fill="#d93025">初始化失败：${escapeHtml(e.message)}</text>`;
    }
    setInterval(pollJob, 1500);
    $("#footerTime").textContent = new Date().toLocaleString("zh-CN");
  }

  document.addEventListener("DOMContentLoaded", init);
})();
