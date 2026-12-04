/** Pure backend-driven state renderer (zero duplicated business gating rules). */
import { JOINT_SHORT, escHtml, fmtMMSS, sendCmd, showAlert } from "./api.js";
import { t } from "./i18n.js";
import { syncSessionGateUI } from "./preflight_ui.js";
import { renderVisionDiagnostics } from "./vision_panel.js";

let simSlidersInitialized = false;
let activeFineTab = "cart";

export function resetSimSliders() {
  simSlidersInitialized = false;
  const box = document.getElementById("simSliders");
  if (box) box.innerHTML = "";
}

export function switchFineTab(tab) {
  activeFineTab = tab;
  const panes = {
    cart: document.getElementById("tabCart"),
    telem: document.getElementById("tabTelem"),
    sim: document.getElementById("tabSim"),
  };
  const btns = {
    cart: document.getElementById("tabCartBtn"),
    telem: document.getElementById("tabTelemBtn"),
    sim: document.getElementById("tabSimBtn"),
  };
  for (const k of Object.keys(panes)) {
    if (panes[k]) panes[k].style.display = k === tab ? "block" : "none";
    if (btns[k]) btns[k].classList.toggle("active", k === tab);
  }
}

function initSimSliders(qDeg, gripPct = 70) {
  if (simSlidersInitialized) return;
  simSlidersInitialized = true;
  const box = document.getElementById("simSliders");
  if (!box) return;
  const ranges = [
    [-110, 110],
    [-101, 60],
    [-95, 96],
    [-85, 85],
    [-160, 160],
  ];
  for (let i = 0; i < 5; i++) {
    const row = document.createElement("div");
    row.className = "slider-row";
    row.innerHTML = `<span style="color:var(--ink-secondary);font-weight:600">${JOINT_SHORT[i]}</span>
      <input type="range" id="sl_${i}" min="${ranges[i][0]}" max="${ranges[i][1]}" step="0.5" value="${Number(qDeg[i] || 0)}" />
      <span id="slv_${i}" style="font-family:var(--mono);text-align:right">${Number(qDeg[i] || 0).toFixed(1)}°</span>`;
    box.appendChild(row);
    row.querySelector("input").addEventListener("input", () => {
      const vals = [0, 1, 2, 3, 4].map((k) => {
        const v = parseFloat(document.getElementById("sl_" + k).value);
        document.getElementById("slv_" + k).textContent = v.toFixed(1) + "°";
        return v;
      });
      sendCmd("sim_teleop_pose", { q_deg: vals });
    });
  }
  const gRow = document.createElement("div");
  gRow.className = "slider-row";
  gRow.innerHTML = `<span style="color:var(--ink-secondary);font-weight:600">${JOINT_SHORT[5]}</span>
    <input type="range" id="sl_grip" min="0" max="100" step="1" value="${Number(gripPct || 70)}" />
    <span id="slv_grip" style="font-family:var(--mono);text-align:right">${Number(gripPct || 70).toFixed(0)}%</span>`;
  box.appendChild(gRow);
  gRow.querySelector("input").addEventListener("input", () => {
    const gv = parseFloat(document.getElementById("sl_grip").value);
    document.getElementById("slv_grip").textContent = gv.toFixed(0) + "%";
    sendCmd("sim_teleop_pose", { grip_pct: gv });
  });
}

function renderRlReadiness(s) {
  const box = document.getElementById("rlReadinessBox");
  const listEl = document.getElementById("rlReadinessList");
  const countEl = document.getElementById("rlGateCount");
  const hintEl = document.getElementById("rlBlockerHint");
  const checks = Array.isArray(s.rl_readiness_checks) ? s.rl_readiness_checks : [];
  const blockers = Array.isArray(s.rl_blockers) ? s.rl_blockers : [];
  const canRl = !!s.can_run_rl;

  const passed = checks.filter((c) => c.ok).length;
  box.classList.toggle("ready", canRl);
  countEl.textContent = canRl ? `✓ ${passed}/${checks.length} 全部就绪` : `${passed}/${checks.length} 就绪`;

  listEl.innerHTML = checks
    .map((c) => {
      const cls = c.ok ? "ok" : "fail";
      const icon = c.ok ? "✓" : "✕";
      return `<div class="rl-check-row ${cls}">
        <span class="rl-check-lhs"><span class="rl-check-icon">${icon}</span>${escHtml(c.label)}</span>
        <span class="rl-check-detail" title="${escHtml(c.detail)}">${escHtml(c.detail)}</span>
      </div>`;
    })
    .join("");

  if (!canRl && blockers.length > 0 && s.connected && s.mode !== "RL_ARMED" && s.mode !== "RL_ACTIVE") {
    hintEl.style.display = "block";
    hintEl.textContent = "未满足项：" + blockers[0];
  } else {
    hintEl.style.display = "none";
    hintEl.textContent = "";
  }
}

function renderFkReadout(s) {
  const frameTag = document.getElementById("fkFrameTag");
  const xyzEl = document.getElementById("fkXyz");
  const pitchEl = document.getElementById("fkPitch");
  const rollEl = document.getElementById("fkRoll");
  const levelPill = document.getElementById("fkLevelPill");
  const levelLabel = document.getElementById("levelLabel");
  const levelReadout = document.getElementById("levelReadout");

  if (!s.connected) {
    frameTag.textContent = "待机未连接";
    frameTag.className = "fk-frame-tag";
    xyzEl.textContent = "XYZ: --";
    pitchEl.textContent = "Pitch: --";
    rollEl.textContent = "Roll: --";
    levelPill.textContent = "未连接";
    levelPill.className = "badge badge-idle";
    levelLabel.textContent = "当前拍面水平度";
    levelReadout.textContent = "待机中 — 请先在右侧连接模式";
    return;
  }

  if (s.fk_frame === "blade" && s.blade_fk) {
    const fk = s.blade_fk;
    const tilt = Number(fk.total_tilt_deg || 0);
    frameTag.textContent = "已持拍 · 拍面中心位姿";
    frameTag.className = "fk-frame-tag blade";
    xyzEl.textContent = `XYZ (${fk.x_mm}, ${fk.y_mm}, ${fk.z_mm}) mm`;
    pitchEl.textContent = `Pitch ${fk.pitch_deg >= 0 ? "+" : ""}${fk.pitch_deg}°`;
    rollEl.textContent = `Roll ${fk.roll_deg >= 0 ? "+" : ""}${fk.roll_deg}°`;
    levelPill.textContent = tilt < 2.5 ? `✓ 拍面水平 (${tilt.toFixed(1)}°)` : `拍面倾斜 ${tilt.toFixed(1)}°`;
    levelPill.className = "badge " + (tilt < 2.5 ? "badge-active" : tilt <= 15.0 ? "badge-hold" : "badge-real");
    levelLabel.textContent = "当前拍面水平度";
    levelReadout.textContent = `Pitch ${fk.pitch_deg}° · Roll ${fk.roll_deg}° (合倾角 ${tilt.toFixed(1)}°)`;
  } else {
    const gf = s.gripper_fk || { x_mm: 0, y_mm: 0, z_mm: 0, pitch_deg: 0, roll_deg: 0 };
    frameTag.textContent = "未持拍（当前显示夹爪末端位姿）";
    frameTag.className = "fk-frame-tag";
    xyzEl.textContent = `夹爪 XYZ (${gf.x_mm}, ${gf.y_mm}, ${gf.z_mm}) mm`;
    pitchEl.textContent = `末端俯仰 ${gf.pitch_deg >= 0 ? "+" : ""}${gf.pitch_deg}°`;
    rollEl.textContent = `末端横滚 ${gf.roll_deg >= 0 ? "+" : ""}${gf.roll_deg}°`;
    levelPill.textContent = "未持拍 · 无拍面倾角";
    levelPill.className = "badge badge-idle";
    levelLabel.textContent = "拍面调平状态";
    levelReadout.textContent = "未持拍 — 请先抓取球拍或点「🏓 快捷持拍」";
  }
}

export function renderState(s, lastRunsCount) {
  const connected = !!s.connected;
  const isStandby = !connected || s.backend === "standby";
  const isSim = connected && s.backend === "sim";
  const isReal = connected && s.backend === "real";

  // Sync Step 0 card (mode picker lock, inline preflight, disconnect button)
  syncSessionGateUI(s);

  // Downstream right-sidebar greyed-out lock when in STANDBY!
  const downstream = document.getElementById("downstreamControls");
  downstream.classList.toggle("standby-locked", isStandby);
  document.getElementById("paddleStage").classList.toggle("stage-standby", isStandby);
  document.getElementById("btnEstop").disabled = isStandby || !!s.dry_run || !!(s.hw_health && s.hw_health.hw_fault);
  document.getElementById("btnToggleVisionDiag").disabled = isStandby;
  document.getElementById("segPoly2").disabled = isStandby;
  document.getElementById("segMlp").disabled = isStandby;
  document.getElementById("chkAuto10").disabled = isStandby;
  document.getElementById("tabCartBtn").disabled = isStandby;
  const tabTelemBtn = document.getElementById("tabTelemBtn");
  if (tabTelemBtn) tabTelemBtn.disabled = isStandby;
  document.getElementById("tabSimBtn").disabled = !isSim;
  document.querySelectorAll("#camPresetBar button").forEach((b) => {
    b.disabled = isStandby;
  });
  document.getElementById("btnSimTabRest").disabled = !isSim || s.mode === "RL_ACTIVE";
  document.getElementById("btnSimTabReady").disabled = !isSim || s.mode === "RL_ACTIVE";
  document.getElementById("btnSimTabRand").disabled = !isSim || s.mode === "RL_ACTIVE";

  // Topbar read-only backend & mode badges
  const bp = document.getElementById("backendPill");
  if (isStandby) {
    bp.className = "badge badge-idle";
    bp.innerHTML = '<span class="dot"></span>STANDBY 待机';
  } else if (isSim) {
    bp.className = "badge badge-sim";
    bp.innerHTML = '<span class="dot"></span>SIM 仿真';
  } else if (s.dry_run) {
    bp.className = "badge badge-dry";
    bp.innerHTML = '<span class="dot"></span>REAL 体检';
  } else {
    bp.className = "badge badge-real";
    bp.innerHTML = '<span class="dot"></span>REAL 真机';
  }

  const mp = document.getElementById("modePill");
  const modeCls =
    {
      STANDBY: "badge-idle",
      IDLE: "badge-idle",
      TELEOP: "badge-teleop",
      HOLD: "badge-hold",
      RL_ARMED: "badge-armed",
      RL_ACTIVE: "badge-active",
    }[s.mode] || "badge-idle";
  mp.className = "badge " + modeCls;
  mp.innerHTML = `<span class="dot"></span>${escHtml(s.mode)}`;

  // Left-stage panels by connection state
  const standbyArena = document.getElementById("standbyArenaPanel");
  const activeArenaGrid = document.getElementById("activeArenaGrid");
  const simDock = document.getElementById("simDockPanel");
  const realTop = document.getElementById("realTopPanel");
  const gbSim = document.getElementById("simGraspBar");

  if (isStandby) {
    standbyArena.style.display = "flex";
    if (activeArenaGrid) activeArenaGrid.style.display = "none";
    simDock.style.display = "none";
    realTop.style.display = "none";
    gbSim.style.display = "none";
    document.getElementById("tabSimBtn").style.display = "none";
    if (activeFineTab === "sim") switchFineTab("cart");
    document.getElementById("arenaTitle").textContent = t("arenaStandbyTitle");
    document.getElementById("simDrMeta").textContent = "待机未连接（零串口 / 零相机）";
    document.getElementById("orbitHint").textContent = "连接后可拖拽旋转 · 滚轮缩放";
  } else if (isSim) {
    standbyArena.style.display = "none";
    if (activeArenaGrid) activeArenaGrid.style.display = "grid";
    simDock.style.display = "flex";
    realTop.style.display = "none";
    document.getElementById("tabSimBtn").style.display = "inline-block";
    document.getElementById("arenaTitle").textContent = t("arenaSimTitle");
    document.getElementById("simDrMeta").textContent =
      `HD 960×720 4×MSAA · ${s.sim_paddle_grasped ? "已夹紧球拍" : "桌面自由球拍"} · 5V限幅 ${s.sim_torque_cap_nm} Nm`;
    document.getElementById("orbitHint").textContent = "拖拽旋转 · 滚轮缩放 · 双击重置";

    const gs = s.sim_grasp_state || {};
    gbSim.style.display = "flex";
    let gCls = "";
    if (gs.status === "grasped" || s.sim_paddle_grasped) gCls = " grasped";
    else if (gs.status === "reversed" || gs.status === "crooked") gCls = " bad";
    else if (gs.status === "ready") gCls = " near";
    gbSim.className = "grasp-coach" + gCls;
    document.getElementById("simGraspHint").textContent = gs.hint_zh || s.sim_grasp_hint || "";

    initSimSliders(s.q_deg, s.grip_pct);
    if (Array.isArray(s.leader_deg)) {
      for (let i = 0; i < 5; i++) {
        const sl = document.getElementById("sl_" + i);
        if (sl && document.activeElement !== sl) {
          sl.value = Number(s.leader_deg[i]).toFixed(1);
          document.getElementById("slv_" + i).textContent = Number(s.leader_deg[i]).toFixed(1) + "°";
        }
      }
    }
    const slg = document.getElementById("sl_grip");
    if (slg && document.activeElement !== slg) {
      slg.value = Number(s.grip_pct || 0).toFixed(0);
      document.getElementById("slv_grip").textContent = Number(s.grip_pct || 0).toFixed(0) + "%";
    }
  } else {
    standbyArena.style.display = "none";
    if (activeArenaGrid) activeArenaGrid.style.display = "grid";
    simDock.style.display = "none";
    gbSim.style.display = "none";
    realTop.style.display = "block";
    document.getElementById("tabSimBtn").style.display = "none";
    if (activeFineTab === "sim") switchFineTab("cart");
    document.getElementById("arenaTitle").textContent = t("arenaRealTitle");
    document.getElementById("simDrMeta").textContent = s.dry_run ? "只读体检（零力矩写入）" : "5V 真机实时闭环 · 4 层护机激活";
    document.getElementById("orbitHint").textContent = "拖拽旋转 · 滚轮缩放 · 双击重置";
  }

  // Active Mode Rings & Backend-Driven Button Enables
  const btnHold = document.getElementById("btnHold");
  const btnTeleop = document.getElementById("btnTeleop");
  btnHold.classList.toggle("is-active", connected && s.mode === "HOLD");
  btnTeleop.classList.toggle("is-active", connected && s.mode === "TELEOP");
  btnHold.disabled = isStandby || !!s.dry_run || !!(s.hw_health && s.hw_health.hw_fault);

  btnTeleop.disabled = isStandby || !s.can_teleop;
  const teleopBlockers = Array.isArray(s.teleop_blockers) ? s.teleop_blockers : [];
  btnTeleop.title = !isStandby && s.can_teleop ? "主从已对齐，可切换遥操" : teleopBlockers.join("；");

  // Status dot
  const hwFault = !!(s.hw_health && s.hw_health.hw_fault);
  document.getElementById("statusDot").className =
    "status-dot" + (hwFault ? " fault" : isStandby ? " standby" : "");

  // Leader-Follower Alignment Gate Bar
  const alignBox = document.getElementById("leaderAlignBox");
  const alignTxt = document.getElementById("leaderAlignText");
  const alignDeg = document.getElementById("leaderAlignDeg");
  const srcSub = document.getElementById("leaderSrcSub");
  const jPills = document.getElementById("leaderJointPills");
  const limDeg = Number(s.teleop_align_limit_deg || 15.0);
  const meterFill = document.getElementById("leaderAlignMeterFill");
  const isPhys = s.leader_source === "physical";
  const srcTag = isPhys ? "🦾 实体主臂" : "🎚️ 虚拟主臂";

  if (isStandby) {
    alignBox.className = "align-box";
    alignTxt.textContent = "待机未连接（零串口占用）";
    alignDeg.textContent = "STANDBY";
    if (meterFill) { meterFill.style.width = "0%"; meterFill.className = "align-meter-fill"; }
    srcSub.style.display = "none";
    jPills.style.display = "none";
  } else if (!s.leader_connected) {
    alignBox.className = "align-box warn";
    alignTxt.textContent = s.leader_status_msg || "未检测到主臂 (Leader Arm)";
    alignDeg.textContent = "离线";
    if (meterFill) { meterFill.style.width = "0%"; meterFill.className = "align-meter-fill warn"; }
    srcSub.style.display = "none";
    jPills.style.display = "none";
  } else if (s.leader_aligned) {
    const dVal = Number(s.leader_max_diff_deg || 0);
    const pct = Math.min(100, Math.max(4, (dVal / Math.max(1, limDeg)) * 100));
    alignBox.className = "align-box ok";
    alignTxt.textContent = `✓ ${srcTag}已对齐 · 允许切换 TELEOP`;
    alignDeg.textContent = `Δ ${dVal.toFixed(1)}° / ${limDeg.toFixed(0)}°`;
    if (meterFill) { meterFill.style.width = `${pct.toFixed(0)}%`; meterFill.className = "align-meter-fill"; }
    srcSub.style.display = isSim ? "block" : "none";
    srcSub.textContent = isPhys
      ? `${s.phys_leader_msg || "实体主臂在线"} · 切到 TELEOP 后直接扳主臂即可带动仿真臂`
      : `${s.phys_leader_msg || "使用网页虚拟滑块"}`;
    jPills.style.display = "none";
  } else {
    const dVal = Number(s.leader_max_diff_deg || 0);
    alignBox.className = "align-box bad";
    alignTxt.textContent = `⛔ ${srcTag}偏差过大 · 拒绝切 TELEOP`;
    alignDeg.textContent = `Δ ${dVal.toFixed(1)}° > ${limDeg.toFixed(0)}°`;
    if (meterFill) { meterFill.style.width = "100%"; meterFill.className = "align-meter-fill bad"; }
    srcSub.style.display = "block";
    srcSub.textContent =
      isPhys && isSim
        ? "请手扳实体主臂对齐下方红色关节，或点击「🧲 同步仿真臂到主臂」一键对齐！"
        : `最大超差：${s.leader_worst_joint || "关节"}，请先对齐后再切换遥操。`;
    const diffs = Array.isArray(s.leader_joint_diffs_deg) ? s.leader_joint_diffs_deg : [];
    if (diffs.length === 5) {
      const jShort = ["肩转", "肩抬", "肘屈", "腕俯", "腕转"];
      jPills.style.display = "flex";
      jPills.innerHTML = diffs
        .map((d, i) => {
          const cls = Number(d) > limDeg ? "over" : "ok";
          return `<span class="align-jchip ${cls}">${jShort[i]} ${Number(d).toFixed(1)}°</span>`;
        })
        .join("");
    } else {
      jPills.style.display = "none";
    }
  }

  document.getElementById("simLeaderSrcSeg").style.display = isSim ? "inline-flex" : "none";
  document.getElementById("btnSrcPhys").classList.toggle("active", isPhys);
  document.getElementById("btnSrcVirt").classList.toggle("active", !isPhys);
  document.getElementById("btnCheckLeader").style.display = !isStandby && !s.phys_leader_connected ? "inline-flex" : "none";
  document.getElementById("btnSimSnapLeader").style.display = isSim && isPhys ? "inline-flex" : "none";
  document.getElementById("btnSimReady").style.display = isSim && isPhys ? "inline-flex" : "none";
  document.getElementById("btnSimAlign").style.display = isSim && !isPhys ? "inline-flex" : "none";
  document.getElementById("btnSimOffset").style.display = isSim && !isPhys ? "inline-flex" : "none";
  document.getElementById("btnSimOffset").disabled = !isSim || s.mode !== "HOLD";
  document.getElementById("btnSimSnapLeader").disabled = !isSim || s.mode === "RL_ACTIVE";
  document.getElementById("btnSimReady").disabled = !isSim || s.mode === "RL_ACTIVE";

  // Strictly backend-driven Cartesian & Leveling Gates
  const canCart = connected && !!s.can_cartesian;
  const canLevel = connected && !!s.can_level;
  const cartBlockers = Array.isArray(s.cartesian_blockers) ? s.cartesian_blockers : [];
  const levelBlockers = Array.isArray(s.level_blockers) ? s.level_blockers : [];

  const gateBar = document.getElementById("cartGateBar");
  const gateTxt = document.getElementById("cartGateText");
  gateBar.className = "cart-gate " + (canLevel ? "unlocked" : "locked");
  if (isStandby) {
    gateTxt.textContent = "🔒 待机未连接 · 请先在右侧选择并连接 SIM 或 REAL";
  } else if (canLevel) {
    gateTxt.textContent = "✓ HOLD 定住且已持拍 · XYZ 微调与拍面一键调平全部解锁";
  } else if (canCart) {
    gateTxt.textContent = "🔒 未持拍：仅夹爪 XYZ 微调可用 · 调平/倾角按钮已锁定";
  } else {
    gateTxt.textContent = "🔒 " + (cartBlockers[0] || `当前为 ${s.mode}，笛卡尔微调已锁定`);
  }

  const btnLevel = document.getElementById("btnLevelPaddle");
  btnLevel.disabled = !canLevel;
  btnLevel.title = canLevel ? "平滑调平拍面至水平 (≤0.35 rad/s)" : levelBlockers.join("；");

  document.querySelectorAll("#cartNudgePad button").forEach((b) => {
    const isTilt = b.dataset.cartKind === "tilt";
    b.disabled = isTilt ? !canLevel : !canCart;
    b.title = isTilt ? (canLevel ? "" : levelBlockers[0] || "") : canCart ? "" : cartBlockers[0] || "";
  });

  // Strictly backend-driven RL Readiness Checklist & RUN RL button
  renderRlReadiness(s);
  const btnRunRl = document.getElementById("btnRunRl");
  const rlBlockers = Array.isArray(s.rl_blockers) ? s.rl_blockers : [];
  btnRunRl.disabled = isStandby || !s.can_run_rl;
  btnRunRl.title = !isStandby && s.can_run_rl ? "5 项准入全部达标，点击开启 RL 等待放球" : rlBlockers.join("；");

  // Header Stepper Highlight
  document.getElementById("st0").className = "step-chip" + (isStandby ? " active" : "");
  document.getElementById("st1").className = "step-chip" + (connected && s.mode === "HOLD" ? " active" : "");
  document.getElementById("st2").className = "step-chip" + (connected && s.mode === "TELEOP" ? " active" : "");
  document.getElementById("st3").className =
    "step-chip" + (connected && (s.mode === "RL_ARMED" || s.mode === "RL_ACTIVE") ? " active-rl" : "");

  // Stopwatch & Header Metrics
  const tb = document.getElementById("timerBox");
  tb.textContent = `${Number(s.balance_s || 0).toFixed(1)} s` + (s.passed_10s_live ? " ★" : "");
  tb.className = "stopwatch" + (s.passed_10s_live ? " pass" : "");
  document.getElementById("hzBadge").textContent = `${Number(s.loop_hz || 0).toFixed(1)} Hz`;
  document.getElementById("eventMsg").textContent = s.event_msg || "";

  // RL progress indicator & ball dock pulse
  const progWrap = document.getElementById("rlProgressWrap");
  const tray = document.getElementById("ballTray");
  const dockBallEl = document.getElementById("dockBall");
  dockBallEl.classList.toggle("on-paddle", !!s.sim_has_ball);

  if (connected && s.mode === "RL_ARMED") {
    progWrap.style.display = "block";
    if (s.sag_cal_progress < 1) {
      const pct = Math.round(s.sag_cal_progress * 100);
      document.getElementById("rlProgressLabel").textContent = "静态重力下垂校准中（请勿碰球拍）...";
      document.getElementById("rlProgressPct").textContent = pct + "%";
      document.getElementById("rlProgressFill").style.width = pct + "%";
      document.getElementById("armedInfo").textContent = `下垂校准 ${pct}%`;
      tray.classList.remove("pulse-ready");
    } else {
      const pct = Math.round((s.arm_consec_count / Math.max(1, s.arm_consec_target)) * 100);
      document.getElementById("rlProgressLabel").textContent = "✨ 已就绪！请拖放白球到红胶皮上";
      document.getElementById("rlProgressPct").textContent = `${s.arm_consec_count}/${s.arm_consec_target} 帧`;
      document.getElementById("rlProgressFill").style.width = pct + "%";
      document.getElementById("armedInfo").textContent = `等待放球 (${s.arm_consec_count}/${s.arm_consec_target})`;
      tray.classList.add("pulse-ready");
    }
    document.getElementById("btnRunRlLabel").textContent = "RL 已开启 · 等待白球上拍...";
  } else if (connected && s.mode === "RL_ACTIVE") {
    progWrap.style.display = "none";
    tray.classList.remove("pulse-ready");
    document.getElementById("armedInfo").textContent = `平衡中 · 丢帧 ${s.lost_consec_count}/${s.lost_drop_target}`;
    document.getElementById("btnRunRlLabel").textContent = `RL 平衡中 (${Number(s.balance_s).toFixed(1)} s)`;
  } else {
    progWrap.style.display = "none";
    tray.classList.remove("pulse-ready");
    document.getElementById("armedInfo").textContent = "";
    document.getElementById("btnRunRlLabel").textContent = isStandby
      ? "开启 RL 平衡模式（等待连接）"
      : s.can_run_rl
        ? "开启 RL 平衡模式（等待放球）"
        : "开启 RL 平衡模式（准入未达标）";
  }

  document.getElementById("segPoly2").classList.toggle("active", s.mapper_type === "poly2");
  document.getElementById("segMlp").classList.toggle("active", s.mapper_type === "mlp");
  document.getElementById("chkAuto10").checked = !!s.auto_stop_at_10s;
  document.getElementById("btnTorqueOff").disabled = isStandby || !!s.dry_run;

  // FK Readout & Vision Diagnostics Panel
  renderFkReadout(s);
  if (isStandby) {
    document.getElementById("visionDiagBox").style.display = "none";
  } else {
    renderVisionDiagnostics(s);
  }

  // Interactive 2D Paddle Ball Radar
  const radarBallGroup = document.getElementById("radarBallGroup");
  if (isStandby) {
    radarBallGroup.setAttribute("visibility", "hidden");
    document.getElementById("radarTrail").setAttribute("points", "");
    document.getElementById("ballReadout").textContent = "待机中";
    document.getElementById("wristDistPill").textContent = "STANDBY";
  } else {
    const showBall = s.ball_visible || (isSim && s.sim_has_ball);
    const uw = s.ball_visible ? s.ball_uw_mm : s.sim_ball_gt_uw_mm || [0, 0];
    const distNow = s.ball_visible ? s.dist_mm : Math.hypot(uw[0], uw[1]);
    if (showBall) {
      radarBallGroup.setAttribute("visibility", "visible");
      radarBallGroup.setAttribute("transform", `translate(${(-uw[0]).toFixed(1)}, ${(-uw[1]).toFixed(1)})`);
      document.getElementById("ballReadout").textContent = `u=${uw[0] >= 0 ? "+" : ""}${Number(uw[0]).toFixed(1)} mm · w=${uw[1] >= 0 ? "+" : ""}${Number(uw[1]).toFixed(1)} mm · 距中心 ${Number(distNow).toFixed(1)} mm`;
      document.getElementById("wristDistPill").textContent = `dist ${Number(distNow).toFixed(1)} mm`;
    } else {
      radarBallGroup.setAttribute("visibility", "hidden");
      document.getElementById("ballReadout").textContent = s.blade_visible ? "红胶皮已锁定 · 拍面无球" : "未检测到红胶皮";
      document.getElementById("wristDistPill").textContent = s.blade_visible ? "NO BALL" : "NO BLADE";
    }
    const pts = showBall ? (s.trail_mm || []).map((p) => `${(-p[0]).toFixed(1)},${(-p[1]).toFixed(1)}`).join(" ") : "";
    document.getElementById("radarTrail").setAttribute("points", pts);
  }

  // 5V Telemetry KPIs, Always-Visible Mini Health Strip & Per-Joint Load Bars
  const kv = document.getElementById("kpiVolt");
  const kt = document.getElementById("kpiTemp");
  const kl = document.getElementById("kpiLoad");
  const kd = document.getElementById("kpiDuty");
  const mv = document.getElementById("miniVolt");
  const mt = document.getElementById("miniTemp");
  const ml = document.getElementById("miniLoad");
  const md = document.getElementById("miniDuty");
  const gb = document.getElementById("gripLockBadge");

  if (isStandby) {
    kv.textContent = "-- V";
    kv.className = "val";
    kt.textContent = "-- °C";
    kt.className = "val";
    kl.textContent = "-- %";
    kl.className = "val";
    kd.textContent = "00:00";
    kd.className = "val";
    if (mv) { mv.textContent = "-- V"; mv.className = "mini-h-val"; }
    if (mt) { mt.textContent = "-- °C"; mt.className = "mini-h-val"; }
    if (ml) { ml.textContent = "Load --%"; ml.className = "mini-h-val"; }
    if (md) { md.textContent = "00:00"; md.className = "mini-h-val"; }
    gb.textContent = "F6 待机";
    gb.className = "badge badge-idle";
    document.getElementById("jointList").innerHTML = "";
    return;
  }

  const vCls = s.min_voltage_v <= 4.4 ? "c-bad" : s.min_voltage_v < 4.75 ? "c-warn" : "c-ok";
  const tCls = s.max_temp_c >= 55 ? "c-bad" : s.max_temp_c >= 52 ? "c-warn" : "c-ok";
  const elbowLoad = Math.abs((s.load_pct || [0, 0, 0])[2] || 0);
  const lCls = elbowLoad >= 85 ? "c-bad" : elbowLoad >= 60 ? "c-warn" : "";
  const dCls = s.cooldown_warn ? "c-warn" : "";
  const dutyStr = fmtMMSS(s.torque_duty_s || 0);

  kv.textContent = `${Number(s.min_voltage_v || 0).toFixed(2)} V`;
  kv.className = "val " + vCls;
  kt.textContent = `${Number(s.max_temp_c || 0).toFixed(1)} °C`;
  kt.className = "val " + tCls;
  kl.textContent = `${elbowLoad.toFixed(1)} %`;
  kl.className = "val " + lCls;
  kd.textContent = dutyStr;
  kd.className = "val " + dCls;

  if (mv) { mv.textContent = `${Number(s.min_voltage_v || 0).toFixed(2)} V`; mv.className = "mini-h-val " + vCls; }
  if (mt) { mt.textContent = `${Number(s.max_temp_c || 0).toFixed(1)} °C`; mt.className = "mini-h-val " + tCls; }
  if (ml) { ml.textContent = `Load ${elbowLoad.toFixed(0)}%`; ml.className = "mini-h-val " + lCls; }
  if (md) { md.textContent = dutyStr; md.className = "mini-h-val " + dCls; }

  gb.textContent = s.gripper_locked ? "F6 咬合锁定" : "F6 自由态";
  gb.className = "badge " + (s.gripper_locked ? "badge-active" : "badge-idle");

  if (s.safety_alerts && s.safety_alerts.length) showAlert(s.safety_alerts.join(" | "));
  else if (s.cooldown_warn) showAlert("连续通电已超 4 分钟：建议本轮结束后手托球拍安全卸力冷却至 < 45 °C。");

  const jHtml = [];
  for (let i = 0; i < 6; i++) {
    const valStr = i < 5 ? `${Number((s.q_deg || [])[i] || 0).toFixed(1)}°` : `${Number(s.grip_pct || 0).toFixed(0)}%`;
    const ld = Math.min(100, Math.abs(Number((s.load_pct || [])[i] || 0)));
    const barCls = ld >= 85 ? "load-fill high" : ld >= 60 ? "load-fill warn" : "load-fill";
    const tp = Number((s.temp_c || [])[i] || 0).toFixed(0);
    jHtml.push(`<div class="joint-row">
      <span class="joint-name">${JOINT_SHORT[i]}</span>
      <span style="text-align:right">${valStr}</span>
      <div class="load-track"><div class="${barCls}" style="width:${ld.toFixed(0)}%"></div></div>
      <span style="text-align:right;color:var(--ink-secondary)">${ld.toFixed(0)}%</span>
      <span style="text-align:right;color:var(--ink-muted)">${tp}°C</span>
    </div>`);
  }
  document.getElementById("jointList").innerHTML = jHtml.join("");
}
