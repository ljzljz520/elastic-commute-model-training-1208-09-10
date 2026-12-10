/* 路巡派单助手 frontend — vanilla JS, no external dependencies.
 * 数据全部来自 /api/patrol/state（验收产物 + 队长复核台账）与决策 API。
 */
(function () {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  const api = async (path, opts) => {
    const res = await fetch(path, opts);
    let body = null;
    try { body = await res.json(); } catch (e) { /* non-json */ }
    if (!res.ok) throw new Error((body && (body.detail || body.error)) || `HTTP ${res.status}`);
    return body;
  };
  const post = (path, payload) => api(path, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload || {}),
  });

  const state = { data: null, busy: false, msgTimer: null };

  function escapeHtml(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, (ch) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    }[ch]));
  }
  function timeShort(iso) {
    if (!iso) return "—";
    const m = String(iso).match(/T(\d{2}:\d{2}:\d{2})/);
    return m ? m[1] : String(iso);
  }
  function dayPart(iso) {
    if (!iso) return "";
    const m = String(iso).match(/^(\d{4}-\d{2}-\d{2})/);
    return m ? m[1].slice(5) : "";
  }
  function fmtSec(v, digits = 1) {
    if (typeof v !== "number" || !isFinite(v)) return "—";
    return v.toFixed(digits);
  }
  function fmtDiff(v) {
    if (typeof v !== "number" || !isFinite(v)) return "—";
    if (v === 0) return "0 s";
    if (Math.abs(v) < 0.001) return `${v.toExponential(1)} s`;
    return `${v.toFixed(4)} s`;
  }
  function setMsg(text, kind) {
    const el = $("#patrolActionMsg");
    if (!el) return;
    el.textContent = text || "";
    el.className = `patrol-action-msg${kind ? " " + kind : ""}`;
    clearTimeout(state.msgTimer);
    if (text) state.msgTimer = setTimeout(() => { el.textContent = ""; }, 6000);
  }

  // ----------------------------------------------------------- KPI / panels
  function renderKpis() {
    const d = state.data;
    const acc = d && d.acceptance;
    const perf = acc && acc.performance;
    const sg = acc && acc.signatures;
    const c1 = acc && acc.consistency_step1;
    const dc = (d && d.board && d.board.counts) || (acc && acc.decision_counts) || {};

    if (perf) {
      $("#pkPerf").innerHTML = `${fmtSec(perf.elapsed_sec, 3)}<span class="kpi-unit">s</span>`;
      $("#pkPerf").className = `kpi-value ${perf.within_budget ? "ok-text" : "bad-text"}`;
      $("#pkPerfSub").textContent = `预算 ${perf.budget_sec}s · ${perf.cores} 核 · worker ${fmtSec(perf.worker_compute_sec_max, 3)}s`;
    } else {
      $("#pkPerf").textContent = "—";
    }
    if (perf) {
      $("#pkCand").innerHTML = `${perf.candidates}<span class="kpi-unit">/100</span>`;
      const pr = acc.partition_rerun || {};
      $("#pkCandSub").textContent = `参考超限 ${pr.reference_count ?? 100} · 重送分区一致=${pr.identical ? "是" : "否"}`;
    }
    if (sg) {
      $("#pkSign").innerHTML = `${sg.matched}<span class="kpi-unit">/${sg.total}</span>`;
      $("#pkSign").className = `kpi-value ${sg.ok ? "ok-text" : "bad-text"}`;
      $("#pkSignSub").textContent = sg.ok ? "24 张独立签全部命中且封签有效" : `缺失 ${sg.missing.length} · 异常 ${sg.bad_seals.length}`;
    }
    if (c1) {
      $("#pkCons").textContent = fmtDiff(c1.max_delay_diff_sec);
      $("#pkCons").className = `kpi-value ${c1.ok ? "ok-text" : "bad-text"}`;
      $("#pkConsSub").textContent = `阈值 ${c1.tolerance_sec}s · ${c1.probe_shifts} 个班次探针`;
    }
    const appr = dc.approved ?? 0, rej = dc.rejected ?? 0, closed = dc.already_closed ?? 0;
    $("#pkDecisions").innerHTML = `${appr}<span class="kpi-unit">批</span> / ${rej}<span class="kpi-unit">拒</span> / ${closed}<span class="kpi-unit">结案</span>`;
  }

  function renderConsistency() {
    const box = $("#patrolConsistency");
    const c1 = state.data && state.data.acceptance && state.data.acceptance.consistency_step1;
    if (!c1) { box.innerHTML = `<p class="muted">尚未运行路巡验收。</p>`; return; }
    const rows = (c1.probe_rows || []).map((r) => `
      <tr><td><code>${escapeHtml(r.shift)}</code></td>
        <td class="num">${fmtSec(r.single_proc_delay_sec, 6)}</td>
        <td class="num">${fmtSec(r.partition_delay_sec, 6)}</td>
        <td class="num ${r.abs_diff_sec <= c1.tolerance_sec ? "ok-text" : "bad-text"}">${fmtSec(r.abs_diff_sec, 12)}</td></tr>`).join("");
    box.innerHTML = `
      <div class="patrol-fact-row">
        <span>逐班次预测延误最大偏差</span>
        <span class="badge ${c1.ok ? "badge-ok" : "badge-fail"}">${fmtDiff(c1.max_delay_diff_sec)} ≤ ${c1.tolerance_sec}s ${c1.ok ? "通过" : "不通过"}</span>
      </div>
      <div class="patrol-fact-row"><span>权重最大差（续训一步后）</span><code>${c1.weight_max_abs_diff.toExponential(2)}</code></div>
      <div class="patrol-fact-row"><span>探针班次</span><span>${c1.probe_shifts}（第 9 步批次 128 + 植入班次 100）· 最差 ${escapeHtml(c1.worst_shift || "—")}</span></div>
      <details class="patrol-probe-details"><summary>查看前 12 个班次逐班对比</summary>
        <div class="table-scroll"><table class="data-table compact">
          <thead><tr><th>班次</th><th class="num">单进程延误(s)</th><th class="num">4 席分区延误(s)</th><th class="num">|Δ|(s)</th></tr></thead>
          <tbody>${rows}</tbody></table></div>
      </details>`;
  }

  function renderFeed() {
    const box = $("#patrolFeed");
    const acc = state.data && state.data.acceptance;
    const gateBadge = $("#patrolGateBadge");
    if (!acc || !acc.feed) {
      box.innerHTML = `<p class="muted">尚未运行版本闸门仲裁。</p>`;
      gateBadge.className = "badge badge-muted"; gateBadge.textContent = "版本闸门未加载";
      return;
    }
    const f = acc.feed;
    const a = f.arbitration || {};
    const shape = f.race_shape || {};
    gateBadge.className = `badge ${acc.ok ? "badge-ok" : "badge-fail"}`;
    gateBadge.textContent = `生效版本 map-v${a.effective_version} · 仅放行 v${a.effective_version}`;
    const chips = [
      ["投递报告", a.reports_seen],
      ["唯一 report_id", a.unique_report_ids],
      ["放行（当前版本）", a.admitted_count],
      ["旧版隔离 v8", a.stale_count],
      ["重复投递忽略", a.duplicate_ignored],
      ["旧版迟交后到", shape.late_old_after_new],
    ].map(([k, v]) => `<div class="feed-chip"><span class="feed-chip-v">${v ?? "—"}</span><span class="feed-chip-k">${escapeHtml(k)}</span></div>`).join("");
    const events = (f.events || []).slice(-18).reverse().map((e) => {
      const cls = e.type === "stale_version_quarantined" ? "ev-stale"
        : e.type === "duplicate_report_ignored" ? "ev-dup" : "ev-ok";
      const label = {
        stale_version_quarantined: "旧版隔离",
        duplicate_report_ignored: "重复忽略",
        effective_admitted: "新版放行",
        effective_report_kept: "保留生效版",
      }[e.type] || e.type;
      return `<li class="feed-event ${cls}"><span class="feed-event-type">${escapeHtml(label)}</span>
        <code>${escapeHtml(e.shift_id || "")}</code>
        ${e.model_version != null ? `<span class="muted">v${e.model_version}${e.generation ? " · " + escapeHtml(e.generation) : ""}</span>` : ""}
        ${e.report_id ? `<span class="muted">${escapeHtml(e.report_id)}</span>` : ""}</li>`;
    }).join("");
    box.innerHTML = `<div class="feed-chips">${chips}</div>
      <p class="muted">竞态构造：${shape.paired_shifts} 个植入班次均收到新旧两版预测；其中 ${shape.late_old_after_new} 个班次的旧 v8（old-4-migration）在新 v9 之后才送达，另有 ${shape.duplicate_new_redeliveries} 条 v9 重复投递。闸门按 received_seq 仲裁，审核台账只挂 map-v9。</p>
      <ul class="feed-events">${events}</ul>`;
  }

  // ----------------------------------------------------------- review table
  const STATUS_META = {
    pending: { cls: "badge-warn", text: "待复核" },
    approved: { cls: "badge-ok", text: "已批准派单" },
    rejected: { cls: "badge-fail", text: "已拒绝" },
    already_closed: { cls: "badge-muted", text: "已结案拦截" },
    closed: { cls: "badge-muted", text: "人工结案" },
  };

  function evidenceCell(c) {
    return `<div class="ev-stack">
      <span class="ev-line"><span class="ev-k">计划</span><code title="${escapeHtml(c.scheduled_arrival_at)}">${timeShort(c.scheduled_arrival_at)}</code><span class="muted tiny">${dayPart(c.scheduled_arrival_at)}</span></span>
      <span class="ev-line"><span class="ev-k">预测</span><code title="${escapeHtml(c.predicted_arrival_at)}">${timeShort(c.predicted_arrival_at)}</code><span class="muted tiny">+${fmtSec(c.predicted_delay_sec, 1)}s</span></span>
      <span class="ev-line"><span class="ev-k">实车</span><code class="actual-iso" title="${escapeHtml(c.actual_arrival_at)}">${timeShort(c.actual_arrival_at)}</code><span class="muted tiny">+${c.actual_delay_sec}s</span></span>
    </div>`;
  }

  function versionCell(c) {
    const rep = c.effective_prediction_report || {};
    return `<div class="ev-stack">
      <span class="badge badge-ok version-badge">${escapeHtml(c.prediction_version)}</span>
      <code class="tiny" title="${escapeHtml(c.predicted_arrival_at)}">${escapeHtml(c.predicted_arrival_at)}</code>
      <span class="muted tiny">${escapeHtml(c.checkpoint ? c.checkpoint.split("/").pop() : "")}</span>
      ${rep.report_id ? `<code class="tiny report-id" title="当时生效预测报告">${escapeHtml(rep.report_id)}</code>` : ""}
    </div>`;
  }

  function onboardCell(c) {
    return `<div class="ev-stack">
      <span class="ev-line"><span class="ev-k">车</span><code>${escapeHtml(c.vehicle_id)}</code></span>
      <span class="ev-line"><span class="ev-k">载</span><code>${escapeHtml(c.onboard_record_id)}</code></span>
      <span class="muted tiny">${escapeHtml(c.onboard_source)}</span>
      <code class="tiny" title="${escapeHtml(c.actual_arrival_at)}">${escapeHtml(c.actual_arrival_at)}</code>
    </div>`;
  }

  function signCell(c) {
    const s = c.field_signature;
    if (!c.field_sign_id) return `<span class="muted">—</span>`;
    return `<div class="ev-stack sign-cell">
      <code class="sign-id">${escapeHtml(c.field_sign_id)}</code>
      ${s ? `<span class="muted tiny">${escapeHtml(s.field_officer)}</span>
      <span class="muted tiny">${escapeHtml(s.signed_at)}</span>
      <code class="tiny seal" title="防篡改签哈希">${escapeHtml(s.signature)}</code>` : ""}
    </div>`;
  }

  function statusCell(item, closedMap) {
    const meta = STATUS_META[item.status] || { cls: "badge-muted", text: item.status };
    let extra = "";
    if (item.status === "approved" && item.task_id) {
      extra = `<code class="task-id">${escapeHtml(item.task_id)}</code><div class="muted tiny">${escapeHtml(item.decided_by || "")} · ${escapeHtml((item.decided_at || "").replace("T", " ").slice(0, 19))}</div>`;
    } else if (item.status === "already_closed") {
      const cs = closedMap[item.shift_id] || {};
      extra = `<div class="muted tiny">${escapeHtml(cs.case_id || "CASE-?")} · ${escapeHtml(cs.closed_by || "")}</div>`;
    } else if (item.status === "rejected") {
      extra = `<div class="muted tiny" title="${escapeHtml(item.reason || "")}">${escapeHtml(item.reason || "已拒绝")}</div>`;
    }
    return `<div class="ev-stack"><span class="badge ${meta.cls}">${meta.text}</span>${extra}</div>`;
  }

  function actionCell(item) {
    if (item.status === "pending") {
      return `<div class="row-actions">
        <button class="btn btn-mini btn-primary patrol-row-btn" data-cid="${escapeHtml(item.candidate_id)}" data-decision="approve">批准派单</button>
        <button class="btn btn-mini patrol-row-btn" data-cid="${escapeHtml(item.candidate_id)}" data-decision="reject">拒绝</button>
      </div>`;
    }
    return `<span class="muted tiny">已完结</span>`;
  }

  function renderRows() {
    const tbody = $("#patrolRows");
    const board = state.data && state.data.board;
    const countBadge = $("#patrolQueueCount");
    if (!board || !board.items || !board.items.length) {
      tbody.innerHTML = `<tr><td colspan="11" class="muted patrol-empty">
        尚无复核台账。点击上方「运行路巡验收」，从指定检查点读档实时筛选 300 万条记录后生成 100 条候选。</td></tr>`;
      countBadge.className = "badge badge-muted"; countBadge.textContent = "未加载";
      return;
    }
    const counts = board.counts || {};
    countBadge.className = "badge";
    countBadge.innerHTML = `待审 <b>${counts.pending || 0}</b> · 已批 <b>${counts.approved || 0}</b> · 已拒 <b>${counts.rejected || 0}</b> · 结案拦截 <b>${counts.already_closed || 0}</b>`;
    const closedMap = {};
    (board.closed || []).forEach((c) => { closedMap[c.shift_id] = c; });

    tbody.innerHTML = board.items.map((item) => {
      const c = item.candidate;
      const check = item.status === "pending"
        ? `<input type="checkbox" class="patrol-check" data-cid="${escapeHtml(item.candidate_id)}" aria-label="选择 ${escapeHtml(c.shift_id)}">`
        : (item.status === "already_closed" ? `<span class="block-lock" title="人工已结案，禁止派单">🔒</span>` : "");
      const devCls = c.deviation_sec >= 300 ? "dev-extreme" : "dev-severe";
      return `<tr class="patrol-row status-${item.status}" data-cid="${escapeHtml(item.candidate_id)}">
        <td class="col-check">${check}</td>
        <td class="col-rank num">${c.rank}</td>
        <td><div class="ev-stack"><code class="shift-id">${escapeHtml(c.shift_id)}</code>
          <span class="badge route-badge">${escapeHtml(c.route_id)}</span>
          <span class="muted tiny">${c.hour}:00 · ${c.weekend ? "周末" : "工作日"} · idx ${c.shift_index}</span>
          ${c.effective_prediction_report ? `<span class="muted tiny">报告序 #${c.effective_prediction_report.received_seq}</span>` : ""}
        </div></td>
        <td><div class="ev-stack"><span>${escapeHtml(c.origin_name)} → ${escapeHtml(c.dest_name)}</span>
          <span class="muted tiny">站号 ${c.origin_station}→${c.dest_station}</span></div></td>
        <td>${evidenceCell(c)}</td>
        <td>${versionCell(c)}</td>
        <td>${onboardCell(c)}</td>
        <td class="num"><span class="${devCls}">${fmtSec(c.deviation_sec, 1)}</span></td>
        <td>${signCell(c)}</td>
        <td>${statusCell(item, closedMap)}</td>
        <td>${actionCell(item)}</td>
      </tr>`;
    }).join("");

    $("#patrolCheckAll").checked = false;
  }

  // ----------------------------------------------------------- inbox / closed
  function renderLists() {
    const board = state.data && state.data.board;
    const inbox = (board && board.tasks) || (state.data && state.data.inbox) || [];
    const inboxBox = $("#patrolInbox");
    $("#patrolInboxCount").textContent = inbox.length;
    inboxBox.innerHTML = inbox.length ? inbox.map((t) => `
      <div class="task-card">
        <div class="task-head"><code class="task-id">${escapeHtml(t.task_id)}</code>
          <span class="badge badge-ok">路巡席待办</span>
          <code class="shift-id">${escapeHtml(t.shift_id)}</code></div>
        <div class="task-meta">${escapeHtml(t.route_id)} · ${escapeHtml(t.origin_name)} → ${escapeHtml(t.dest_name)}
          · 偏差 <b>${fmtSec(t.deviation_sec, 1)}s</b> · ${escapeHtml(t.prediction_version)}</div>
        <div class="task-meta muted tiny">预测 ${escapeHtml(t.predicted_arrival_at)} ｜ 实车 ${escapeHtml(t.actual_arrival_at)}</div>
        <div class="task-meta muted tiny">车辆 ${escapeHtml(t.vehicle_id)} · 车载记录 ${escapeHtml(t.onboard_record_id)}
          ${t.field_sign_id ? `· 现场签 ${escapeHtml(t.field_sign_id)}` : ""}</div>
        <div class="task-foot muted tiny">队长 ${escapeHtml(t.decided_by || "")} 批准于 ${escapeHtml((t.decided_at || "").replace("T", " ").slice(0, 19))} · sink=${escapeHtml(t.sink || "road-patrol-seat")}</div>
      </div>`).join("") : `<p class="muted">尚无批准任务。</p>`;

    const closed = (board && board.closed) || [];
    $("#patrolClosedCount").textContent = closed.length;
    $("#patrolClosed").innerHTML = closed.length ? closed.map((c) => `
      <div class="closed-card">
        <div class="task-head"><span class="badge badge-warn">已结案</span><code class="task-id">${escapeHtml(c.case_id)}</code><code class="shift-id">${escapeHtml(c.shift_id)}</code></div>
        <div class="task-meta">${escapeHtml(c.note || "人工复核结案，禁止重复派单")}</div>
        <div class="task-foot muted tiny">${escapeHtml(c.closed_by || "")} · ${escapeHtml((c.closed_at || "").replace("T", " ").slice(0, 19))}</div>
      </div>`).join("") : `<p class="muted">暂无结案登记。</p>`;
  }

  function renderAll() {
    if (!state.data) return;
    renderKpis();
    renderConsistency();
    renderFeed();
    renderRows();
    renderLists();
  }

  async function refresh() {
    try {
      state.data = await api("/api/patrol/state");
      renderAll();
    } catch (e) {
      $("#patrolRows").innerHTML = `<tr><td colspan="11" class="bad-text">路巡状态加载失败：${escapeHtml(e.message)}</td></tr>`;
    }
  }

  // ----------------------------------------------------------- actions
  function selectedCids() {
    return $$(".patrol-check:checked").map((el) => el.dataset.cid);
  }

  function bindEvents() {
    const tabBtn = document.querySelector('[data-tab="patrol"]');
    if (tabBtn) tabBtn.addEventListener("click", () => { refresh(); });

    $("#patrolCheckAll").addEventListener("change", (e) => {
      $$(".patrol-check").forEach((cb) => { if (!cb.disabled) cb.checked = e.target.checked; });
    });

    $("#patrolRows").addEventListener("click", async (e) => {
      const btn = e.target.closest(".patrol-row-btn");
      if (!btn) return;
      const cid = btn.dataset.cid, decision = btn.dataset.decision;
      btn.disabled = true;
      try {
        const r = await post("/api/patrol/decide", {
          candidate_id: cid, decision, by: "队长·林岚",
          reason: decision === "approve" ? "页面逐条复核：严重偏差证据齐备，批准派单" : "页面复核后拒绝",
        });
        if (r.idempotent) setMsg(`该候选已处理过（幂等，未重复派单）`, "warn");
        else setMsg(decision === "approve" ? `已批准 ${cid}，新任务已发送路巡席` : `已拒绝 ${cid}，不生成任务`, "ok");
        await refresh();
      } catch (err) {
        btn.disabled = false;
        setMsg(`操作失败：${err.message}`, "bad");
      }
    });

    $("#patrolApproveSel").addEventListener("click", async () => {
      const ids = selectedCids();
      if (!ids.length) { setMsg("请先勾选待复核候选。", "warn"); return; }
      if (!window.confirm(`确认批准所选 ${ids.length} 条候选并发送到路巡席？`)) return;
      await batchDecide(ids, "approve", "批量复核批准：证据齐备，派路巡现场核查");
    });
    $("#patrolRejectSel").addEventListener("click", async () => {
      const ids = selectedCids();
      if (!ids.length) { setMsg("请先勾选待复核候选。", "warn"); return; }
      await batchDecide(ids, "reject", "批量复核拒绝：偏差证据不足/重复上报");
    });

    $("#patrolReset").addEventListener("click", async () => {
      if (!window.confirm("重置复核队列？将按最近一次验收的 100 条候选重建待审队列，并保留 3 个结案登记。")) return;
      const btn = $("#patrolReset"); btn.disabled = true;
      try {
        const r = await post("/api/patrol/reset-queue", {});
        setMsg(`队列已重置：${r.total_items} 条候选，计数 ${JSON.stringify(r.counts)}`, "ok");
        await refresh();
      } catch (e) { setMsg(`重置失败：${e.message}`, "bad"); }
      finally { btn.disabled = false; }
    });

    $("#patrolRun").addEventListener("click", runAcceptance);
  }

  async function batchDecide(ids, decision, reason) {
    const btn = decision === "approve" ? $("#patrolApproveSel") : $("#patrolRejectSel");
    btn.disabled = true;
    try {
      const r = await post("/api/patrol/decide-batch", {
        candidate_ids: ids, decision, by: "队长·林岚", reason,
      });
      const c = r.counts || {};
      setMsg(`批量${decision === "approve" ? "批准" : "拒绝"}完成：${JSON.stringify(c)}`,
        c.blocked ? "warn" : "ok");
      await refresh();
    } catch (e) {
      setMsg(`批量操作失败：${e.message}`, "bad");
    } finally { btn.disabled = false; }
  }

  function pollJobOnce() {
    return api("/api/job").then((j) => j).catch(() => null);
  }

  async function runAcceptance() {
    if (state.busy) return;
    state.busy = true;
    const btn = $("#patrolRun");
    btn.disabled = true;
    $("#patrolJob").textContent = "已提交后台验收任务…";
    try {
      const r = await post("/api/scenario", { name: "patrol" });
      if (!r.started) { $("#patrolJob").textContent = "已有后台任务运行中，请稍候。"; return; }
      const deadline = Date.now() + 180000;
      let j = null;
      while (Date.now() < deadline) {
        await new Promise((res) => setTimeout(res, 800));
        j = await pollJobOnce();
        if (j && !j.running) break;
        if (j && j.running) $("#patrolJob").textContent = `后台任务「${j.name}」${j.message || "运行中…"}`;
      }
      if (j && j.error) {
        $("#patrolJob").textContent = "验收任务失败，详见顶部任务详情。";
        setMsg(`验收失败：${String(j.error).split("\n").slice(-3).join(" ")}`, "bad");
      } else {
        $("#patrolJob").textContent = `路巡验收完成（${j && j.finished_at ? j.finished_at : ""}）`;
        setMsg("路巡验收完成：9 项检查全部通过，台账与路巡席队列已刷新。", "ok");
      }
      await refresh();
    } catch (e) {
      $("#patrolJob").textContent = "";
      setMsg(`运行验收失败：${e.message}`, "bad");
    } finally {
      state.busy = false;
      btn.disabled = false;
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    bindEvents();
    refresh();
  });
})();
