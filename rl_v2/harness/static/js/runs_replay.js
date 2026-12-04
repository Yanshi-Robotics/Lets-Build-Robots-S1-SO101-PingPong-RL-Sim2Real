/** Run ledger table, H.264 video replay modal, and synchronized 4-channel SVG telemetry curves. */
import { escHtml, fetchRunTelemetry, fetchRuns, saveRunNote, showAlert } from "./api.js";

let cachedRuns = [];
let lastRunsDigest = "";
let activeReplayData = null;
let activeStream = "wrist";
let activeFilter = "all";
let activeSpeed = 1.0;
let rafHandle = null;

const CHART_SPECS = [
  {
    key: "dist_mm",
    title: "球距中心 dist_mm",
    unit: "mm",
    color: "#2563eb",
    minY: 0,
    maxY: 78,
    refs: [
      { y: 60, color: "#059669", label: "60mm" },
      { y: 68, color: "#dc2626", label: "68mm" },
    ],
  },
  {
    key: "min_voltage_v",
    title: "5V 最低电压",
    unit: "V",
    color: "#059669",
    minY: 4.1,
    maxY: 5.2,
    refs: [
      { y: 4.5, color: "#d97706", label: "4.5V" },
      { y: 4.4, color: "#dc2626", label: "4.4V" },
    ],
  },
  {
    key: "elbow_load_pct",
    title: "肘部负载 |load|",
    unit: "%",
    color: "#7c3aed",
    minY: 0,
    maxY: 105,
    refs: [
      { y: 65, color: "#d97706", label: "65%" },
      { y: 85, color: "#dc2626", label: "85%" },
    ],
  },
  {
    key: "max_temp_c",
    title: "最高舵机温度",
    unit: "°C",
    color: "#d9381e",
    minY: 22,
    maxY: 62,
    refs: [
      { y: 52, color: "#d97706", label: "52°C" },
      { y: 55, color: "#dc2626", label: "55°C" },
    ],
  },
];

export function resetRunsCache() {
  lastRunsDigest = "";
  cachedRuns = [];
}

export function getRunsCount() {
  return cachedRuns.length;
}

function findNearestIndex(ts, targetT) {
  if (!ts || !ts.length) return -1;
  let lo = 0;
  let hi = ts.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (ts[mid] < targetT) lo = mid + 1;
    else hi = mid;
  }
  if (lo > 0 && Math.abs(ts[lo - 1] - targetT) < Math.abs(ts[lo] - targetT)) return lo - 1;
  return lo;
}

function updatePlayhead(tSec) {
  if (!activeReplayData) return;
  const series = activeReplayData.series || {};
  const ts = series.t_s || [];
  const tMax = ts.length ? Math.max(0.1, ts[ts.length - 1]) : 1.0;
  const clamped = Math.max(0, Math.min(tMax, Number(tSec || 0)));
  const frac = clamped / tMax;
  const xPx = 38 + frac * (520 - 46);

  document.getElementById("replayTimeCursor").textContent = `t = ${clamped.toFixed(2)} s / ${tMax.toFixed(2)} s`;
  document.querySelectorAll(".chart-playhead").forEach((line) => {
    line.setAttribute("x1", xPx.toFixed(1));
    line.setAttribute("x2", xPx.toFixed(1));
    line.setAttribute("visibility", "visible");
  });

  const idx = findNearestIndex(ts, clamped);
  if (idx >= 0) {
    const d = (series.dist_mm || [])[idx];
    const v = (series.min_voltage_v || [])[idx];
    const l = (series.elbow_load_pct || [])[idx];
    const tc = (series.max_temp_c || [])[idx];
    document.getElementById("replayCursorReadout").textContent =
      `t=${ts[idx].toFixed(2)}s | 球距 ${d != null ? d.toFixed(1) : "--"} mm | 5V ${v != null ? v.toFixed(2) : "--"} V | 肘负载 ${l != null ? l.toFixed(1) : "--"}% | 温度 ${tc != null ? tc.toFixed(1) : "--"} °C`;
    CHART_SPECS.forEach((sp) => {
      const valEl = document.getElementById("chartVal_" + sp.key);
      const arr = series[sp.key] || [];
      if (valEl && idx < arr.length) {
        valEl.textContent = `${Number(arr[idx]).toFixed(sp.key === "min_voltage_v" ? 2 : 1)} ${sp.unit}`;
      }
    });
  }
}

function renderCharts(data) {
  const wrap = document.getElementById("replayCharts");
  const series = data.series || {};
  const ts = series.t_s || [];
  if (!ts.length) {
    wrap.innerHTML = `<div class="chart-card" style="text-align:center;color:var(--ink-muted);padding:18px">该 Run 无逐帧 NPZ 曲线记录</div>`;
    return;
  }

  const tMax = Math.max(0.1, ts[ts.length - 1]);
  const W = 520;
  const H = 84;
  const padL = 38;
  const padR = 8;
  const padT = 8;
  const padB = 14;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  wrap.innerHTML = CHART_SPECS.map((sp) => {
    const vals = series[sp.key] || [];
    const dataMin = vals.length ? Math.min(...vals) : sp.minY;
    const dataMax = vals.length ? Math.max(...vals) : sp.maxY;
    const yLo = Math.min(sp.minY, dataMin);
    const yHi = Math.max(sp.maxY, dataMax);
    const ySpan = Math.max(1e-3, yHi - yLo);
    const mapX = (t) => padL + (t / tMax) * plotW;
    const mapY = (y) => padT + (1 - (y - yLo) / ySpan) * plotH;

    const pts = vals.map((y, i) => `${mapX(ts[i]).toFixed(1)},${mapY(y).toFixed(1)}`).join(" ");
    const refsSvg = (sp.refs || [])
      .map((r) => {
        const ry = mapY(r.y);
        if (ry < padT || ry > H - padB) return "";
        return `<line x1="${padL}" y1="${ry.toFixed(1)}" x2="${W - padR}" y2="${ry.toFixed(1)}" stroke="${r.color}" stroke-dasharray="3,3" stroke-width="1" opacity="0.7"/>
          <text x="${W - padR - 2}" y="${(ry - 2).toFixed(1)}" text-anchor="end" fill="${r.color}" font-size="8.5" font-weight="700">${r.label}</text>`;
      })
      .join("");

    const statTxt = vals.length
      ? `min ${Math.min(...vals).toFixed(sp.key === "min_voltage_v" ? 2 : 1)} / max ${Math.max(...vals).toFixed(sp.key === "min_voltage_v" ? 2 : 1)} ${sp.unit}`
      : "--";

    return `<div class="chart-card" data-chart-key="${sp.key}">
      <div class="chart-head">
        <span>${sp.title}</span>
        <span id="chartVal_${sp.key}" class="val">${statTxt}</span>
      </div>
      <svg class="chart-svg" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">
        <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="var(--border-strong)" stroke-width="1"/>
        <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="var(--border-strong)" stroke-width="1"/>
        <text x="${padL - 4}" y="${padT + 6}" text-anchor="end" fill="var(--ink-muted)" font-size="8.5">${yHi.toFixed(sp.key === "min_voltage_v" ? 1 : 0)}</text>
        <text x="${padL - 4}" y="${H - padB}" text-anchor="end" fill="var(--ink-muted)" font-size="8.5">${yLo.toFixed(sp.key === "min_voltage_v" ? 1 : 0)}</text>
        ${refsSvg}
        <polyline fill="none" stroke="${sp.color}" stroke-width="1.8" stroke-linejoin="round" points="${pts}"/>
        <line class="chart-playhead" x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="var(--ink)" stroke-width="1.5" stroke-dasharray="2,2" visibility="hidden"/>
      </svg>
    </div>`;
  }).join("");

  // Click anywhere on any chart to seek the synchronized video
  wrap.querySelectorAll(".chart-card").forEach((card) => {
    card.addEventListener("click", (e) => {
      const svg = card.querySelector("svg");
      if (!svg) return;
      const r = svg.getBoundingClientRect();
      const sx = ((e.clientX - r.left) / Math.max(1, r.width)) * W;
      const frac = Math.max(0, Math.min(1, (sx - padL) / plotW));
      const targetT = frac * tMax;
      const video = document.getElementById("replayVideo");
      if (video && video.style.display !== "none" && isFinite(video.duration) && video.duration > 0) {
        video.currentTime = Math.min(video.duration, targetT);
      }
      updatePlayhead(targetT);
    });
  });
}

function loadVideoStream(runId, stream, hasWrist, hasTop) {
  activeStream = stream;
  const btnW = document.getElementById("btnReplayWrist");
  const btnT = document.getElementById("btnReplayTop");
  btnW.classList.toggle("active", stream === "wrist");
  btnT.classList.toggle("active", stream === "top");
  btnT.style.display = hasTop ? "inline-block" : "none";

  const video = document.getElementById("replayVideo");
  const noVid = document.getElementById("replayNoVideo");
  const hasCur = stream === "wrist" ? hasWrist : hasTop;
  if (hasCur) {
    noVid.style.display = "none";
    video.style.display = "block";
    video.src = `/api/runs/${encodeURIComponent(runId)}/video/${stream}?t=${Date.now()}`;
    video.load();
    video.playbackRate = activeSpeed;
  } else {
    video.pause();
    video.removeAttribute("src");
    video.style.display = "none";
    noVid.style.display = "grid";
  }
}

export async function openRunReplay(runId) {
  const modal = document.getElementById("runReplayModal");
  modal.style.display = "flex";

  const sel = document.getElementById("replayRunSelect");
  sel.innerHTML = cachedRuns
    .slice()
    .reverse()
    .map((r) => `<option value="${r.run_id}">Run #${r.run_id} · ${r.outcome} · ${Number(r.balance_s).toFixed(2)}s</option>`)
    .join("");
  sel.value = String(runId);

  try {
    const data = await fetchRunTelemetry(runId);
    activeReplayData = data;
    const sum = data.summary || {};
    const cls = sum.outcome === "PASS_10S" ? "tag-pass" : sum.outcome === "DROP" ? "tag-drop" : "tag-stop";
    document.getElementById("replayKpis").innerHTML = `
      <span class="tag ${cls}">${escHtml(sum.outcome || "--")}</span>
      <span class="replay-kpi-pill">稳球 ${Number(sum.balance_s || 0).toFixed(2)} s</span>
      <span class="replay-kpi-pill">终距 ${Number(sum.final_dist_mm || 0).toFixed(1)} mm</span>
      <span class="replay-kpi-pill">最低5V ${Number(sum.min_voltage_v || 0).toFixed(2)} V</span>
      <span class="replay-kpi-pill">肘负载 ${Number(sum.peak_elbow_load_pct || 0).toFixed(1)}%</span>
      <span class="replay-kpi-pill">最高温 ${Number(sum.max_temp_c || 0).toFixed(1)} °C</span>
      <span class="replay-kpi-pill">视觉 ${escHtml((sum.mapper_type || "--").toUpperCase())}</span>
      ${sum.note ? `<span class="replay-kpi-pill">备注：${escHtml(sum.note)}</span>` : ""}
    `;
    document.getElementById("replayReason").textContent =
      `结束原因：${sum.reason || "--"} · 帧数：${data.frames || sum.frames || 0}`;

    renderCharts(data);
    loadVideoStream(runId, "wrist", !!data.has_wrist_mp4, !!data.has_top_mp4);
    updatePlayhead(0);
  } catch (e) {
    showAlert(`加载 Run #${runId} 回放数据失败：${e}`);
  }
}

export function initRunsReplay() {
  const modal = document.getElementById("runReplayModal");
  const video = document.getElementById("replayVideo");

  const stopRaf = () => {
    if (rafHandle != null) {
      cancelAnimationFrame(rafHandle);
      rafHandle = null;
    }
  };

  const closeModal = () => {
    stopRaf();
    video.pause();
    modal.style.display = "none";
  };

  document.getElementById("btnCloseReplay").addEventListener("click", closeModal);
  modal.addEventListener("click", (e) => {
    if (e.target === modal) closeModal();
  });

  document.getElementById("replayRunSelect").addEventListener("change", (e) => {
    const rid = parseInt(e.target.value, 10);
    if (rid > 0) openRunReplay(rid);
  });

  document.getElementById("btnReplayWrist").addEventListener("click", () => {
    if (activeReplayData) {
      loadVideoStream(activeReplayData.run_id, "wrist", activeReplayData.has_wrist_mp4, activeReplayData.has_top_mp4);
    }
  });
  document.getElementById("btnReplayTop").addEventListener("click", () => {
    if (activeReplayData) {
      loadVideoStream(activeReplayData.run_id, "top", activeReplayData.has_wrist_mp4, activeReplayData.has_top_mp4);
    }
  });

  document.querySelectorAll("#replaySpeedBar button[data-speed]").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeSpeed = parseFloat(btn.dataset.speed || "1") || 1.0;
      video.playbackRate = activeSpeed;
      document.querySelectorAll("#replaySpeedBar button[data-speed]").forEach((b) => {
        b.classList.toggle("active", b === btn);
      });
    });
  });

  document.querySelectorAll("#ledgerFilterBar button[data-run-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeFilter = btn.dataset.runFilter || "all";
      document.querySelectorAll("#ledgerFilterBar button[data-run-filter]").forEach((b) => {
        b.classList.toggle("active", b === btn);
      });
      renderRunsTable();
    });
  });

  const syncLoop = () => {
    if (!video.paused && !video.ended) {
      updatePlayhead(video.currentTime);
      rafHandle = requestAnimationFrame(syncLoop);
    }
  };
  video.addEventListener("play", () => {
    stopRaf();
    rafHandle = requestAnimationFrame(syncLoop);
  });
  video.addEventListener("pause", stopRaf);
  video.addEventListener("ended", stopRaf);
  video.addEventListener("timeupdate", () => updatePlayhead(video.currentTime));
  video.addEventListener("seeked", () => updatePlayhead(video.currentTime));
}

function renderRunsTable() {
  const runs = cachedRuns || [];
  const elTot = document.getElementById("sumTotalRuns");
  const elPass = document.getElementById("sumPassRate");
  const elBest = document.getElementById("sumBestSec");
  if (elTot) elTot.textContent = String(runs.length);
  if (elPass) {
    if (!runs.length) elPass.textContent = "--";
    else {
      const pCnt = runs.filter((x) => x.outcome === "PASS_10S" || Number(x.balance_s) >= 10).length;
      elPass.textContent = `${Math.round((pCnt / runs.length) * 100)}% (${pCnt}/${runs.length})`;
    }
  }
  if (elBest) {
    elBest.textContent = runs.length ? `${Math.max(...runs.map((x) => Number(x.balance_s || 0))).toFixed(1)} s` : "--";
  }

  const tbody = document.getElementById("runsBody");
  if (!runs.length) {
    tbody.innerHTML =
      '<tr><td colspan="12" style="text-align:center;color:var(--ink-muted);padding:18px">尚无测试记录 — 持拍且 5 项准入全绿后点击「开启 RL 模式」并放上白球即可自动建档。</td></tr>';
    return;
  }

  const filtered = runs.filter((x) => {
    if (activeFilter === "pass") return x.outcome === "PASS_10S" || Number(x.balance_s) >= 10;
    if (activeFilter === "drop") return x.outcome === "DROP";
    if (activeFilter === "sim") return String(x.mode || "").toLowerCase() === "sim";
    if (activeFilter === "real") return String(x.mode || "").toLowerCase() === "real";
    return true;
  });

  if (!filtered.length) {
    tbody.innerHTML =
      '<tr><td colspan="12" style="text-align:center;color:var(--ink-muted);padding:18px">当前筛选条件下暂无 Run 记录（点击 All 查看全部）。</td></tr>';
    return;
  }

  tbody.innerHTML = filtered
    .slice()
    .reverse()
    .map((x) => {
      const cls = x.outcome === "PASS_10S" ? "tag-pass" : x.outcome === "DROP" ? "tag-drop" : "tag-stop";
      return `<tr class="run-row" data-run-id="${x.run_id}">
        <td><strong>#${x.run_id}</strong></td>
        <td style="font-family:var(--mono);color:var(--ink-secondary)">${escHtml((x.timestamp || "").slice(11))}</td>
        <td>${escHtml(String(x.mode || "").toUpperCase())} · ${escHtml(x.mapper_type)}</td>
        <td style="font-family:var(--mono)"><strong>${Number(x.balance_s).toFixed(2)} s</strong></td>
        <td><span class="tag ${cls}">${escHtml(x.outcome)}</span></td>
        <td style="font-family:var(--mono)">${Number(x.final_dist_mm).toFixed(1)} mm</td>
        <td style="font-family:var(--mono)">${Number(x.min_voltage_v).toFixed(2)} V</td>
        <td style="font-family:var(--mono)">${Number(x.peak_current_ma).toFixed(0)} mA</td>
        <td style="font-family:var(--mono)">${Number(x.peak_elbow_load_pct).toFixed(1)}%</td>
        <td style="font-family:var(--mono)">${Number(x.max_temp_c).toFixed(1)} °C</td>
        <td><input class="note-input" data-note-run="${x.run_id}" type="text" value="${escHtml(x.note || "")}" placeholder="写备注回车" /></td>
        <td><button class="btn btn-xs btn-violet" data-replay-run="${x.run_id}">▶ 回放</button></td>
      </tr>`;
    })
    .join("");

  tbody.querySelectorAll("input[data-note-run]").forEach((inp) => {
    inp.addEventListener("click", (e) => e.stopPropagation());
    inp.addEventListener("change", () => {
      const rid = parseInt(inp.dataset.noteRun, 10);
      if (rid > 0) saveRunNote(rid, inp.value);
    });
  });
  tbody.querySelectorAll("button[data-replay-run]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const rid = parseInt(btn.dataset.replayRun, 10);
      if (rid > 0) openRunReplay(rid);
    });
  });
  tbody.querySelectorAll("tr.run-row").forEach((tr) => {
    tr.addEventListener("click", () => {
      const rid = parseInt(tr.dataset.runId, 10);
      if (rid > 0) openRunReplay(rid);
    });
  });
}

export async function pollRuns() {
  try {
    const r = await fetchRuns();
    document.getElementById("sessionPath").textContent = r.session_dir || "";
    const runs = r.runs || [];
    cachedRuns = runs;
    const digest = runs.map((x) => `${x.run_id}:${x.note || ""}:${x.has_wrist_mp4 ? 1 : 0}`).join("|");
    if (digest === lastRunsDigest) return;
    lastRunsDigest = digest;
    renderRunsTable();
  } catch (_) {}
}
