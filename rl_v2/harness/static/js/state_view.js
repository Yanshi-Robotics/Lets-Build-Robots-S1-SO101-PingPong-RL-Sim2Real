/** Pure backend-driven Workbench UI v3 state renderer (strict 3-stage sidebar + Vision-Only Radar). */
import { JOINT_SHORT, escHtml, fmtMMSS, sendCmd } from "./api.js";
import { syncSessionGateUI } from "./preflight_ui.js";
import { renderVisionDiagnostics } from "./vision_panel.js";

let simSlidersInitialized = false;
let activePrepTab = "cart";
let prevEstopActive = false;

export function resetSimSliders() {
  simSlidersInitialized = false;
  const box = document.getElementById("simSliders");
  if (box) box.innerHTML = "";
}

export function switchPrepTab(tab) {
  activePrepTab = tab;
  const cartPane = document.getElementById("prepTabCart");
  const simPane = document.getElementById("prepTabSim");
  const cartBtn = document.getElementById("prepTabCartBtn");
  const simBtn = document.getElementById("prepTabSimBtn");
  if (cartPane) cartPane.style.display = tab === "cart" ? "flex" : "none";
  if (simPane) simPane.style.display = tab === "sim" ? "flex" : "none";
  if (cartBtn) cartBtn.classList.toggle("active", tab === "cart");
  if (simBtn) simBtn.classList.toggle("active", tab === "sim");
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
      <span id="slv_${i}" class="mono" style="text-align:right">${Number(qDeg[i] || 0).toFixed(1)}°</span>`;
    box.appendChild(row);
    row.querySelector("input").addEventListener("input", () => {
      const vals = [0, 1, 2, 3, 4].map((k) => {
        const v = parseFloat(document.getElementById("sl_" + k).value);
        document.getElementById("slv_" + k).textContent = v.toFixed(1) + "°";
        return v;
      });
      sendCmd("sim_teleop_pose", { q_deg: vals }, { silent: true });
    });
  }
  const gRow = document.createElement("div");
  gRow.className = "slider-row";
  gRow.innerHTML = `<span style="color:var(--ink-secondary);font-weight:600">${JOINT_SHORT[5]}</span>
    <input type="range" id="sl_grip" min="0" max="100" step="1" value="${Number(gripPct || 70)}" />
    <span id="slv_grip" class="mono" style="text-align:right">${Number(gripPct || 70).toFixed(0)}%</span>`;
  box.appendChild(gRow);
  gRow.querySelector("input").addEventListener("input", () => {
    const gv = parseFloat(document.getElementById("sl_grip").value);
    document.getElementById("slv_grip").textContent = gv.toFixed(0) + "%";
    sendCmd("sim_teleop_pose", { grip_pct: gv }, { silent: true });
  });
}

function renderWorkflowRail(stage) {
  const s1 = document.getElementById("wfStep1");
  const s2 = document.getElementById("wfStep2");
  const s3 = document.getElementById("wfStep3");
  if (!s1 || !s2 || !s3) return;
  s1.className = "wf-step" + (stage === "select_mode" ? " active" : " done");
  s2.className = "wf-step" + (stage === "prepare" ? " active" : stage === "rl" ? " done" : "");
  s3.className = "wf-step" + (stage === "rl" ? " active-rl" : "");
}

function renderVisionOnlyRadar(s, isStandby) {
  const svg = document.getElementById("paddleStage");
  const grp = document.getElementById("radarBallGroup");
  const trail = document.getElementById("radarTrail");
  const readout = document.getElementById("ballReadout");
  const distPill = document.getElementById("wristDistPill");
  const srcPill = document.getElementById("radarSourcePill");

  if (svg) svg.classList.toggle("stage-standby", isStandby);
  if (srcPill) {
    srcPill.textContent = isStandby ? "VISION" : `VISION · ${(s.mapper_type || "poly2").toUpperCase()}`;
  }

  if (isStandby) {
    if (grp) grp.setAttribute("visibility", "hidden");
    if (trail) trail.setAttribute("points", "");
    if (readout) readout.textContent = "待机未连接";
    if (distPill) distPill.textContent = "STANDBY";
    return;
  }

  // STRICT SEPARATION: Radar displays ONLY live vision model output (s.ball_visible & s.ball_uw_mm).
  // NEVER falls back to MuJoCo ground-truth sim_ball_gt_uw_mm!
  if (s.ball_visible) {
    const uw = Array.isArray(s.ball_uw_mm) ? s.ball_uw_mm : [0, 0];
    const dist = Number(s.dist_mm || Math.hypot(uw[0], uw[1]));
    if (grp) {
      grp.setAttribute("visibility", "visible");
      grp.setAttribute("transform", `translate(${(-uw[0]).toFixed(1)}, ${(-uw[1]).toFixed(1)})`);
    }
    const pts = (s.trail_mm || []).map((p) => `${(-p[0]).toFixed(1)},${(-p[1]).toFixed(1)}`).join(" ");
    if (trail) trail.setAttribute("points", pts);
    if (readout) {
      readout.textContent = `u=${uw[0] >= 0 ? "+" : ""}${Number(uw[0]).toFixed(1)} · w=${uw[1] >= 0 ? "+" : ""}${Number(uw[1]).toFixed(1)} · r=${dist.toFixed(1)}mm`;
    }
    if (distPill) distPill.textContent = `dist ${dist.toFixed(1)} mm`;
  } else {
    if (grp) grp.setAttribute("visibility", "hidden");
    if (trail) trail.setAttribute("points", "");
    if (readout) {
      readout.textContent = s.blade_visible ? "红胶皮已识别 · 拍面无球" : "视觉未检测到红胶皮";
    }
    if (distPill) distPill.textContent = s.blade_visible ? "NO BALL" : "NO BLADE";
  }
}

function renderMotorDashboard(s, isStandby) {
  const kv = document.getElementById("kpiVolt");
  const kt = document.getElementById("kpiTemp");
  const kl = document.getElementById("kpiLoad");
  const kd = document.getElementById("kpiDuty");
  const gb = document.getElementById("gripLockBadge");
  const fp = document.getElementById("fkLevelPill");
  const jList = document.getElementById("jointList");
  const fTag = document.getElementById("fkFrameTag");
  const fXyz = document.getElementById("fkXyz");
  const fAng = document.getElementById("fkAngles");
  const alertPill = document.getElementById("motorAlertPill");

  if (isStandby) {
    kv.textContent = "-- V";
    kv.className = "kpi-val";
    kt.textContent = "-- °C";
    kt.className = "kpi-val";
    kl.textContent = "-- %";
    kl.className = "kpi-val";
    kd.textContent = "00:00";
    kd.className = "kpi-val";
    gb.textContent = "F6 待机";
    gb.className = "mini-pill";
    fp.textContent = "未连接";
    fp.className = "mini-pill";
    fTag.textContent = "待机未连接";
    fTag.className = "fk-tag";
    fXyz.textContent = "XYZ: --";
    fAng.textContent = "Pitch -- · Roll --";
    if (alertPill) alertPill.style.display = "none";
    jList.innerHTML = JOINT_SHORT.map(
      (n) => `<div class="joint-row"><span class="joint-name">${n}</span><span style="text-align:right">--</span><div class="load-track"><div class="load-fill" style="width:0%"></div></div><span style="text-align:right;color:var(--ink-muted)">0%</span><span style="text-align:right;color:var(--ink-muted)">--°C</span></div>`
    ).join("");
    return;
  }

  const vCls = s.min_voltage_v <= 4.4 ? "c-bad" : s.min_voltage_v < 4.75 ? "c-warn" : "c-ok";
  const tCls = s.max_temp_c >= 55 ? "c-bad" : s.max_temp_c >= 52 ? "c-warn" : "c-ok";
  const elbowLoad = Math.abs((s.load_pct || [0, 0, 0])[2] || 0);
  const lCls = elbowLoad >= 85 ? "c-bad" : elbowLoad >= 60 ? "c-warn" : "";
  const dCls = s.cooldown_warn ? "c-warn" : "";

  kv.textContent = `${Number(s.min_voltage_v || 0).toFixed(2)} V`;
  kv.className = "kpi-val " + vCls;
  kt.textContent = `${Number(s.max_temp_c || 0).toFixed(1)} °C`;
  kt.className = "kpi-val " + tCls;
  kl.textContent = `${elbowLoad.toFixed(1)} %`;
  kl.className = "kpi-val " + lCls;
  kd.textContent = fmtMMSS(s.torque_duty_s || 0);
  kd.className = "kpi-val " + dCls;

  gb.textContent = s.gripper_locked ? "F6 锁定" : "F6 自由";
  gb.className = "mini-pill " + (s.gripper_locked ? "ok" : "");

  if (s.fk_frame === "blade" && s.blade_fk) {
    const fk = s.blade_fk;
    const tilt = Number(fk.total_tilt_deg || 0);
    fTag.textContent = "已持拍 · 拍面";
    fTag.className = "fk-tag blade";
    fXyz.textContent = `XYZ (${fk.x_mm}, ${fk.y_mm}, ${fk.z_mm})mm`;
    fAng.textContent = `P ${fk.pitch_deg >= 0 ? "+" : ""}${fk.pitch_deg}° · R ${fk.roll_deg >= 0 ? "+" : ""}${fk.roll_deg}°`;
    fp.textContent = tilt <= 6.0 ? `✓ 水平 ${tilt.toFixed(1)}°` : `倾角 ${tilt.toFixed(1)}°`;
    fp.className = "mini-pill " + (tilt <= 6.0 ? "ok" : "warn");
  } else {
    const gf = s.gripper_fk || { x_mm: 0, y_mm: 0, z_mm: 0, pitch_deg: 0, roll_deg: 0 };
    fTag.textContent = "未持拍 · 夹爪";
    fTag.className = "fk-tag";
    fXyz.textContent = `XYZ (${gf.x_mm}, ${gf.y_mm}, ${gf.z_mm})mm`;
    fAng.textContent = `P ${gf.pitch_deg >= 0 ? "+" : ""}${gf.pitch_deg}° · R ${gf.roll_deg >= 0 ? "+" : ""}${gf.roll_deg}°`;
    fp.textContent = "未持拍";
    fp.className = "mini-pill";
  }

  const alerts = [];
  if (s.hw_health && s.hw_health.hw_fault) alerts.push(s.hw_health.fault_msg || "硬件通信故障");
  if (Array.isArray(s.safety_alerts) && s.safety_alerts.length) alerts.push(s.safety_alerts[0]);
  else if (s.cooldown_warn) alerts.push("已通电 >4 分钟，建议散热");
  if (alertPill) {
    if (alerts.length) {
      alertPill.style.display = "inline-block";
      alertPill.textContent = "⚠️ " + alerts[0];
    } else {
      alertPill.style.display = "none";
    }
  }

  const rows = [];
  for (let i = 0; i < 6; i++) {
    const valStr = i < 5 ? `${Number((s.q_deg || [])[i] || 0).toFixed(1)}°` : `${Number(s.grip_pct || 0).toFixed(0)}%`;
    const ld = Math.min(100, Math.abs(Number((s.load_pct || [])[i] || 0)));
    const barCls = ld >= 85 ? "load-fill high" : ld >= 60 ? "load-fill warn" : "load-fill";
    const tp = Number((s.temp_c || [])[i] || 0).toFixed(0);
    rows.push(`<div class="joint-row">
      <span class="joint-name">${JOINT_SHORT[i]}</span>
      <span style="text-align:right">${valStr}</span>
      <div class="load-track"><div class="${barCls}" style="width:${ld.toFixed(0)}%"></div></div>
      <span style="text-align:right;color:var(--ink-secondary)">${ld.toFixed(0)}%</span>
      <span style="text-align:right;color:var(--ink-muted)">${tp}°C</span>
    </div>`);
  }
  jList.innerHTML = rows.join("");
}

function renderPreparePanel(s, isSim) {
  const prepTitle = document.getElementById("prepBackendTitle");
  if (prepTitle) {
    prepTitle.textContent = isSim ? "Prepare · SIM 持拍与定位" : s.dry_run ? "Prepare · REAL 只读体检" : "Prepare · REAL 真机持拍";
  }
  const mp = document.getElementById("prepModePill");
  if (mp) {
    const cls = s.mode === "TELEOP" ? "badge-teleop" : s.mode === "HOLD" ? "badge-hold" : "badge-idle";
    mp.className = "badge " + cls;
    mp.innerHTML = `<span class="dot"></span>${escHtml(s.mode)}`;
  }

  // Retract progress banner
  const ret = s.retract_state || {};
  const retBanner = document.getElementById("retractBanner");
  if (retBanner) {
    retBanner.style.display = ret.active ? "flex" : "none";
    if (ret.active) {
      document.getElementById("retractMsg").textContent = ret.msg || "正在平滑回 REST...";
      const pct = Math.round(Number(ret.progress || 0) * 100);
      document.getElementById("retractPct").textContent = pct + "%";
      document.getElementById("retractFill").style.width = pct + "%";
    }
  }

  // E-stop banner
  const estopBanner = document.getElementById("estopBannerPrep");
  if (estopBanner) estopBanner.style.display = s.estop_active ? "flex" : "none";

  // HOLD & TELEOP mode buttons
  const btnHold = document.getElementById("btnHold");
  const btnTeleop = document.getElementById("btnTeleop");
  const hwFault = !!(s.hw_health && s.hw_health.hw_fault);
  btnHold.classList.toggle("is-active", s.mode === "HOLD");
  btnTeleop.classList.toggle("is-active", s.mode === "TELEOP");
  btnHold.disabled = !!s.dry_run || hwFault || !!s.estop_active;
  btnTeleop.disabled = !s.can_teleop;
  btnTeleop.title = s.can_teleop ? "切入遥操抓起球拍" : (s.teleop_blockers || []).join("；");

  // Alignment bar
  const alignBox = document.getElementById("leaderAlignBox");
  const alignTxt = document.getElementById("leaderAlignText");
  const alignDeg = document.getElementById("leaderAlignDeg");
  const meterFill = document.getElementById("leaderAlignMeterFill");
  const jPills = document.getElementById("leaderJointPills");
  const limDeg = Number(s.teleop_align_limit_deg || 15.0);
  const isPhys = s.leader_source === "physical";
  const srcTag = isPhys ? "实体主臂" : "虚拟主臂";

  if (!s.leader_connected) {
    alignBox.className = "align-card warn";
    alignTxt.textContent = s.leader_status_msg || "未检测到主臂";
    alignDeg.textContent = "离线";
    meterFill.style.width = "0%";
    meterFill.className = "align-meter-fill warn";
    jPills.style.display = "none";
  } else if (s.leader_aligned) {
    const dVal = Number(s.leader_max_diff_deg || 0);
    alignBox.className = "align-card ok";
    alignTxt.textContent = `✓ ${srcTag}已对齐`;
    alignDeg.textContent = `Δ ${dVal.toFixed(1)}° / ${limDeg.toFixed(0)}°`;
    meterFill.style.width = `${Math.min(100, Math.max(6, (dVal / Math.max(1, limDeg)) * 100)).toFixed(0)}%`;
    meterFill.className = "align-meter-fill";
    jPills.style.display = "none";
  } else {
    const dVal = Number(s.leader_max_diff_deg || 0);
    alignBox.className = "align-card bad";
    alignTxt.textContent = `⛔ ${srcTag}偏差过大`;
    alignDeg.textContent = `Δ ${dVal.toFixed(1)}° > ${limDeg.toFixed(0)}°`;
    meterFill.style.width = "100%";
    meterFill.className = "align-meter-fill bad";
    const diffs = Array.isArray(s.leader_joint_diffs_deg) ? s.leader_joint_diffs_deg : [];
    if (diffs.length === 5) {
      const js = ["肩转", "肩抬", "肘屈", "腕俯", "腕转"];
      jPills.style.display = "flex";
      jPills.innerHTML = diffs
        .map((d, i) => `<span class="align-jchip ${Number(d) > limDeg ? "over" : ""}">${js[i]} ${Number(d).toFixed(0)}°</span>`)
        .join("");
    }
  }

  // SIM leader / quick-grasp tools
  const simSrcSeg = document.getElementById("simLeaderSrcSeg");
  const btnCheckLeader = document.getElementById("btnCheckLeader");
  const btnSnap = document.getElementById("btnSimSnapLeader");
  const btnAlign = document.getElementById("btnSimAlign");
  const btnQuick = document.getElementById("btnSimQuickReady");
  const btnRest = document.getElementById("btnSimRestDesk");
  const busyLock = !!s.estop_active || !!ret.active;

  simSrcSeg.style.display = isSim ? "inline-flex" : "none";
  document.getElementById("btnSrcPhys").classList.toggle("active", isPhys);
  document.getElementById("btnSrcVirt").classList.toggle("active", !isPhys);
  btnCheckLeader.style.display = !s.phys_leader_connected ? "inline-flex" : "none";
  btnSnap.style.display = isSim && isPhys ? "inline-flex" : "none";
  btnAlign.style.display = isSim && !isPhys && !s.leader_aligned ? "inline-flex" : "none";
  btnQuick.style.display = isSim ? "inline-flex" : "none";
  btnRest.style.display = isSim ? "inline-flex" : "none";
  btnSnap.disabled = busyLock;
  btnAlign.disabled = busyLock;
  btnQuick.disabled = busyLock;
  btnRest.disabled = busyLock;

  // SIM grasp hint strip
  const gbSim = document.getElementById("simGraspBar");
  if (isSim) {
    const gs = s.sim_grasp_state || {};
    gbSim.style.display = "block";
    let gCls = "";
    if (gs.status === "grasped" || s.sim_paddle_grasped) gCls = " grasped";
    else if (gs.status === "reversed" || gs.status === "crooked") gCls = " bad";
    gbSim.className = "grasp-strip" + gCls;
    document.getElementById("simGraspHint").textContent = gs.hint_zh || s.sim_grasp_hint || "";
  } else {
    gbSim.style.display = "none";
  }

  // Prepare Sub-tabs (hide Virtual Sliders tab in REAL)
  const simTabBtn = document.getElementById("prepTabSimBtn");
  if (simTabBtn) simTabBtn.style.display = isSim ? "block" : "none";
  if (!isSim && activePrepTab === "sim") switchPrepTab("cart");

  if (isSim) {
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
  }

  // Cartesian & Auto-Level controls
  const canCart = !!s.can_cartesian;
  const canLevel = !!s.can_level;
  document.getElementById("cartGateText").textContent = canLevel
    ? "✓ 已持拍定住 · XYZ 与调平解锁"
    : canCart
      ? "未持拍 · 仅夹爪 XYZ 可用"
      : (s.cartesian_blockers && s.cartesian_blockers[0]) || "HOLD 态可微调";

  const btnLevel = document.getElementById("btnLevelPaddle");
  btnLevel.disabled = !canLevel;
  btnLevel.title = canLevel ? "平滑调平拍面（补偿重力下垂）" : (s.level_blockers || []).join("；");

  document.querySelectorAll("#cartNudgePad button").forEach((b) => {
    const isTilt = b.dataset.cartKind === "tilt";
    b.disabled = isTilt ? !canLevel : !canCart;
  });

  // 5-Item Auto-RL Transition Checklist & Steady-Hold Progress Bar
  const checks = Array.isArray(s.rl_readiness_checks) ? s.rl_readiness_checks : [];
  const passed = checks.filter((c) => c.ok).length;
  const autoProg = Math.round(Number(s.prepare_auto_rl_progress || 0) * 100);
  const card = document.getElementById("autoRlCard");
  card.classList.toggle("ready", autoProg > 0 || passed === checks.length);
  const cnt = document.getElementById("rlGateCount");
  cnt.textContent = `${passed}/${checks.length}`;
  cnt.className = "mini-pill " + (passed === checks.length ? "ok" : "");

  document.getElementById("rlReadinessList").innerHTML = checks
    .map(
      (c) => `<div class="rl-check-row ${c.ok ? "ok" : "fail"}">
        <span class="rl-check-lhs"><span>${c.ok ? "✓" : "✕"}</span>${escHtml(c.label)}</span>
        <span class="rl-check-detail" title="${escHtml(c.detail)}">${escHtml(c.detail)}</span>
      </div>`
    )
    .join("");

  const holdS = Number(s.prepare_auto_rl_hold_s || 0.8).toFixed(1);
  const hint = document.getElementById("autoRlHint");
  if (s.dry_run) {
    hint.textContent = "只读体检模式 (Dry-Run) 不会自动进入 RL";
  } else if (autoProg > 0) {
    hint.textContent = `✨ 5 项已达标！保持稳定即将自动进入 RL Mode...`;
  } else {
    const firstFail = checks.find((c) => !c.ok);
    hint.textContent = firstFail ? `待完成：${firstFail.label}（稳持 ${holdS}s 自动切 RL）` : `保持机械臂静止 ${holdS}s 自动切 RL Mode`;
  }
  document.getElementById("autoRlPct").textContent = autoProg + "%";
  document.getElementById("autoRlFill").style.width = autoProg + "%";
}

function renderRlPanel(s, isSim) {
  const estopBanner = document.getElementById("estopBannerRl");
  if (estopBanner) estopBanner.style.display = s.estop_active ? "flex" : "none";

  const sub = s.rl_substate || (s.mode === "RL_ACTIVE" ? "active" : s.mode === "RL_ARMED" ? "armed" : "cooldown_hold");
  const pill = document.getElementById("rlSubstatePill");
  const hero = document.getElementById("rlHeroCard");
  const timer = document.getElementById("rlTimerBig");
  const passBadge = document.getElementById("rlPassBadge");
  const desc = document.getElementById("rlStateDesc");
  const barWrap = document.getElementById("rlBarWrap");
  const barLbl = document.getElementById("rlBarLabel");
  const barVal = document.getElementById("rlBarVal");
  const barFill = document.getElementById("rlBarFill");
  const btnManualRearm = document.getElementById("btnManualRearm");
  const simDock = document.getElementById("simRlBallDock");
  const realNote = document.getElementById("realRlNotice");
  const dockBallEl = document.getElementById("dockBall3d");

  timer.textContent = `${Number(s.balance_s || 0).toFixed(1)} s` + (s.passed_10s_live ? " ★" : "");
  timer.className = "rl-timer" + (s.passed_10s_live ? " pass" : "");
  passBadge.textContent = s.passed_10s_live ? "✓ 10s PASS" : "目标 ≥10.0 s";
  passBadge.className = "mini-pill " + (s.passed_10s_live ? "ok" : "");

  if (simDock) simDock.style.display = isSim ? "flex" : "none";
  if (realNote) realNote.style.display = isSim ? "none" : "block";
  if (dockBallEl) dockBallEl.classList.toggle("on-paddle", !!s.sim_has_ball);

  const subMeta = {
    sag_cal: { cls: "badge-armed", txt: "重力校准" },
    armed: { cls: "badge-armed", txt: "待球就绪" },
    active: { cls: "badge-active", txt: "RL 平衡中" },
    cooldown_hold: { cls: "badge-hold", txt: "已定住 · 冷却" },
    safety_locked: { cls: "badge-real", txt: "安全定住" },
  }[sub] || { cls: "badge-hold", txt: s.mode };

  pill.className = "badge " + (s.estop_active ? "badge-real" : subMeta.cls);
  pill.innerHTML = `<span class="dot"></span>${s.estop_active ? "E-STOP 定住" : subMeta.txt}`;

  hero.className = "rl-hero" + (sub === "active" ? " active" : sub === "cooldown_hold" ? " cooldown" : "");
  if (simDock) simDock.classList.toggle("pulse-ready", sub === "armed" && !s.estop_active);
  btnManualRearm.style.display = sub === "safety_locked" && !s.estop_active ? "inline-flex" : "none";

  if (s.estop_active) {
    desc.textContent = "🛑 急停已激活：机械臂原地定住，请点击「恢复」或「断开并卸力」。";
    barWrap.style.display = "none";
  } else if (sub === "sag_cal") {
    const pct = Math.round(Number(s.sag_cal_progress || 0) * 100);
    desc.textContent = "正在执行静态重力下垂校准（约 0.5 s，请勿碰拍面）...";
    barWrap.style.display = "flex";
    barLbl.textContent = "重力校准";
    barVal.textContent = pct + "%";
    barFill.className = "prog-fill blue";
    barFill.style.width = pct + "%";
  } else if (sub === "armed") {
    const c = Number(s.arm_consec_count || 0);
    const tgt = Math.max(1, Number(s.arm_consec_target || 5));
    desc.textContent = isSim
      ? "✨ 已就绪！将下方白球拖到左侧 3D 红胶皮拍面上即启动平衡"
      : "✨ 已就绪！请将实体白球轻放到真机红胶皮拍面上";
    barWrap.style.display = "flex";
    barLbl.textContent = "视觉连续识别入拍";
    barVal.textContent = `${c}/${tgt} 帧`;
    barFill.className = "prog-fill emerald";
    barFill.style.width = `${Math.round((c / tgt) * 100)}%`;
  } else if (sub === "active") {
    const lc = Number(s.lost_consec_count || 0);
    const lt = Math.max(1, Number(s.lost_drop_target || 5));
    desc.textContent = `⚡ 30 Hz RL 实时控球中 · 视觉球距 ${Number(s.dist_mm || 0).toFixed(1)} mm`;
    barWrap.style.display = "flex";
    barLbl.textContent = "视觉追踪稳定（落球立刻定住）";
    barVal.textContent = lc > 0 ? `丢帧 ${lc}/${lt}` : "锁定中";
    barFill.className = "prog-fill " + (lc > 0 ? "amber" : "emerald");
    barFill.style.width = `${Math.max(10, Math.round(((lt - lc) / lt) * 100))}%`;
  } else if (sub === "cooldown_hold") {
    const pct = Math.round(Number(s.rl_rearm_progress || 0) * 100);
    const cd = Number(s.rl_rearm_cooldown_s || 1.5).toFixed(1);
    desc.textContent = `⏸ 球已离开拍面，机械臂已原地定住；确认空拍 ${cd}s 后自动恢复待球`;
    barWrap.style.display = "flex";
    barLbl.textContent = "自动恢复待球冷却";
    barVal.textContent = pct + "%";
    barFill.className = "prog-fill amber";
    barFill.style.width = pct + "%";
  } else {
    desc.textContent = "⚠️ 触发温控/电压/视觉保护已安全定住，请排查后手动重新待球或停止结束。";
    barWrap.style.display = "none";
  }

  // Mapper & Auto-10s options
  document.getElementById("segPoly2").classList.toggle("active", s.mapper_type === "poly2");
  document.getElementById("segMlp").classList.toggle("active", s.mapper_type === "mlp");
  document.getElementById("chkAuto10").checked = !!s.auto_stop_at_10s;
}

export function renderState(s, { onEstopActivated } = {}) {
  const connected = !!s.connected;
  const isStandby = !connected || s.backend === "standby";
  const isSim = connected && s.backend === "sim";
  const stage = isStandby ? "select_mode" : s.workflow_stage || "prepare";

  // 1. Minimal Topbar status pill & Hz
  const topPill = document.getElementById("topStatusPill");
  const topHz = document.getElementById("topHzPill");
  if (topHz) topHz.textContent = `${Number(s.loop_hz || 0).toFixed(1)} Hz`;
  if (topPill) {
    if (isStandby) {
      topPill.className = "badge badge-idle";
      topPill.innerHTML = '<span class="dot"></span>SELECT MODE';
    } else if (s.estop_active) {
      topPill.className = "badge badge-real";
      topPill.innerHTML = '<span class="dot"></span>E-STOP 定住';
    } else if (stage === "rl") {
      topPill.className = "badge " + (s.mode === "RL_ACTIVE" ? "badge-active" : "badge-armed");
      topPill.innerHTML = `<span class="dot"></span>${isSim ? "SIM" : "REAL"} · RL (${escHtml(s.mode)})`;
    } else {
      topPill.className = "badge " + (isSim ? "badge-sim" : s.dry_run ? "badge-dry" : "badge-real");
      topPill.innerHTML = `<span class="dot"></span>${isSim ? "SIM" : s.dry_run ? "REAL DRY" : "REAL"} · PREPARE`;
    }
  }

  // 2. Left Viewports overlays
  const mjBadge = document.getElementById("mujocoModeBadge");
  const mjHint = document.getElementById("mujocoHintPill");
  const wBadge = document.getElementById("wristCamBadge");
  const wEvt = document.getElementById("wristEventPill");
  document.querySelectorAll("#camPresetBar button").forEach((b) => {
    b.disabled = isStandby;
  });
  const btnVD = document.getElementById("btnToggleVisionDiag");
  if (btnVD) btnVD.disabled = isStandby;

  if (isStandby) {
    if (mjBadge) mjBadge.textContent = "STANDBY";
    if (mjHint) mjHint.textContent = "请先在右侧选择 SIM 或 REAL 模式";
    if (wBadge) wBadge.textContent = "WRIST CAM";
    if (wEvt) wEvt.textContent = s.event_msg || "系统待机中";
  } else if (isSim) {
    if (mjBadge) mjBadge.textContent = s.sim_paddle_grasped ? "SIM · 已持拍" : "SIM · 桌面待抓";
    if (mjHint) {
      mjHint.textContent =
        stage === "rl"
          ? "拖白球到红胶皮放球 · 空白拖拽旋转 · 滚轮缩放"
          : "空白拖拽旋转 · 滚轮缩放 · 双击重置视角";
    }
    if (wBadge) wBadge.textContent = "SIM WRIST";
    if (wEvt) wEvt.textContent = s.event_msg || "";
  } else {
    if (mjBadge) mjBadge.textContent = "REAL · 3D 数字孪生";
    if (mjHint) mjHint.textContent = "真机实时镜像（不支持模拟放球）· 拖拽旋转";
    if (wBadge) wBadge.textContent = "REAL WRIST";
    if (wEvt) wEvt.textContent = s.event_msg || "";
  }

  // 3. Left Bottom Row: Vision-Only Radar + 5V Motor Dashboard
  renderVisionOnlyRadar(s, isStandby);
  renderMotorDashboard(s, isStandby);
  if (!isStandby) renderVisionDiagnostics(s);

  // 4. Right Sidebar Top: 3-Step Workflow Rail
  renderWorkflowRail(stage);

  // 5. Right Sidebar Middle: STRICT Stage-Exclusive Panels!
  const pSelect = document.getElementById("panelSelectMode");
  const pPrep = document.getElementById("panelPrepareMode");
  const pRl = document.getElementById("panelRlMode");
  if (pSelect) pSelect.style.display = stage === "select_mode" ? "flex" : "none";
  if (pPrep) pPrep.style.display = stage === "prepare" ? "flex" : "none";
  if (pRl) pRl.style.display = stage === "rl" ? "flex" : "none";

  if (stage === "select_mode") {
    syncSessionGateUI(s);
  } else if (stage === "prepare") {
    renderPreparePanel(s, isSim);
  } else if (stage === "rl") {
    renderRlPanel(s, isSim);
  }

  // 6. Right Sidebar Bottom (ALWAYS visible in every mode): E-Stop + Stop & Finish
  const btnEstop = document.getElementById("btnEstopFooter");
  const btnStopEnd = document.getElementById("btnStopEndFooter");
  if (btnEstop) btnEstop.disabled = isStandby;
  if (btnStopEnd) btnStopEnd.disabled = isStandby;

  // Auto-surface E-stop decision modal when estop_active flips false -> true
  if (s.estop_active && !prevEstopActive && typeof onEstopActivated === "function") {
    onEstopActivated(s);
  }
  prevEstopActive = !!s.estop_active;
}
