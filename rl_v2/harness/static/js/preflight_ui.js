/** Right-sidebar Step 0: SIM / REAL selector, inline system preflight check, Connect & Disconnect-first lock. */
import { escHtml, hideAlert, reconnectStreams, showAlert, showToast } from "./api.js";

let selectedTarget = null; // "sim" | "real" | null (while in standby)
let preflightInFlight = false;
let lastPreflight = null;
let hwCfgLoaded = false;

export function syncSessionGateUI(s) {
  const connected = !!s.connected;
  const backend = s.backend || "standby";
  const pickerWrap = document.getElementById("modePickerWrap");
  const btnPickSim = document.getElementById("btnPickSim");
  const btnPickReal = document.getElementById("btnPickReal");
  const connBadge = document.getElementById("connStatusBadge");
  const connBanner = document.getElementById("connectedBanner");
  const idleHint = document.getElementById("sysCheckIdleHint");
  const checkPanel = document.getElementById("sysCheckPanel");

  if (connected) {
    // Running: collapse mode picker cleanly (saving ~280px!) while keeping both buttons locked!
    if (pickerWrap) pickerWrap.style.display = "none";
    btnPickSim.disabled = true;
    btnPickReal.disabled = true;
    btnPickSim.className = "mode-pick-btn" + (backend === "sim" ? " selected-sim" : "");
    btnPickReal.className = "mode-pick-btn" + (backend === "real" ? " selected-real" : "");
    btnPickSim.title = "运行中禁止直接切换，请先点击「断开连接」";
    btnPickReal.title = "运行中禁止直接切换，请先点击「断开连接」";

    idleHint.style.display = "none";
    checkPanel.style.display = "none";
    connBanner.style.display = "block";

    if (backend === "sim") {
      connBadge.className = "badge badge-sim";
      connBadge.innerHTML = '<span class="dot"></span>SIM 已连接';
      connBanner.className = "connected-banner connected-banner-compact";
      document.getElementById("connectedModeText").textContent = "✓ SIM 仿真已连接";
      document.getElementById("connectedSubText").textContent =
        "已锁定跨模式切换 · 切至 REAL 前请先点击「断开连接」返回待机态。";
    } else if (s.dry_run) {
      connBadge.className = "badge badge-dry";
      connBadge.innerHTML = '<span class="dot"></span>REAL 体检已连接';
      connBanner.className = "connected-banner connected-banner-compact real-dry";
      document.getElementById("connectedModeText").textContent = "✓ REAL 只读体检";
      document.getElementById("connectedSubText").textContent =
        "零力矩只读体检中 · 切换模式前请先点击「断开连接」。";
    } else {
      connBadge.className = "badge badge-real";
      connBadge.innerHTML = '<span class="dot"></span>REAL 真机已连接';
      connBanner.className = "connected-banner connected-banner-compact real-live";
      document.getElementById("connectedModeText").textContent = "✓ REAL 5V 真机已连接";
      document.getElementById("connectedSubText").textContent =
        "已锁定跨模式切换 · 切回 SIM 前请先点击「断开连接」。";
    }
    const disBtn = document.getElementById("btnDisconnect");
    disBtn.disabled = !s.can_disconnect;
  } else {
    // STANDBY: expand & unlock SIM / REAL selection!
    if (pickerWrap) pickerWrap.style.display = "grid";
    btnPickSim.disabled = preflightInFlight;
    btnPickReal.disabled = preflightInFlight;
    btnPickSim.className = "mode-pick-btn" + (selectedTarget === "sim" ? " selected-sim" : "");
    btnPickReal.className = "mode-pick-btn" + (selectedTarget === "real" ? " selected-real" : "");
    btnPickSim.title = "选择 MuJoCo 物理仿真沙盒并执行系统检测";
    btnPickReal.title = "选择 SO-101 5V 真机并执行只读硬件预检";

    connBadge.className = "badge badge-idle";
    connBadge.innerHTML = '<span class="dot"></span>待机 · 请选模式';
    connBanner.style.display = "none";
    if (!selectedTarget) {
      idleHint.style.display = "block";
      checkPanel.style.display = "none";
    } else {
      idleHint.style.display = "none";
      checkPanel.style.display = "flex";
    }
  }
}

export function initPreflightUI({ getLastState, onSessionChanged }) {
  const readConfig = () => ({
    follower_port: document.getElementById("cfgFollowerPort").value.trim(),
    leader_port: document.getElementById("cfgLeaderPort").value.trim(),
    follower_calibration_dir: document.getElementById("cfgFollowerCal").value.trim(),
    leader_calibration_dir: document.getElementById("cfgLeaderCal").value.trim(),
    cameras_json: document.getElementById("cfgCamerasJson").value.trim(),
  });

  const fillConfig = (cfg, ports) => {
    if (cfg) {
      if (!hwCfgLoaded || !document.getElementById("cfgFollowerPort").value)
        document.getElementById("cfgFollowerPort").value = cfg.follower_port || "";
      if (!hwCfgLoaded || !document.getElementById("cfgLeaderPort").value)
        document.getElementById("cfgLeaderPort").value = cfg.leader_port || "";
      if (!hwCfgLoaded || !document.getElementById("cfgFollowerCal").value)
        document.getElementById("cfgFollowerCal").value = cfg.follower_calibration_dir || "";
      if (!hwCfgLoaded || !document.getElementById("cfgLeaderCal").value)
        document.getElementById("cfgLeaderCal").value = cfg.leader_calibration_dir || "";
      if (!hwCfgLoaded || !document.getElementById("cfgCamerasJson").value)
        document.getElementById("cfgCamerasJson").value = cfg.cameras_json || "";
      hwCfgLoaded = true;
    }
    if (Array.isArray(ports)) {
      document.getElementById("serialPortList").innerHTML = ports
        .map((p) => `<option value="${escHtml(p.path)}">${escHtml(p.label)}</option>`)
        .join("");
    }
  };

  const renderReport = (pf) => {
    lastPreflight = pf;
    const tgt = pf.target || selectedTarget || "sim";
    const pass = !!(pf.can_connect ?? pf.can_enter_sim ?? pf.can_enter_real);

    const badge = document.getElementById("pfVerdictBadge");
    badge.className = "badge " + (pass ? "badge-active" : "badge-real");
    badge.innerHTML = pass ? '<span class="dot"></span>PASS · 可连接' : '<span class="dot"></span>SHALL NOT PASS';

    const sum = document.getElementById("pfSummary");
    sum.className = "pf-summary " + (pass ? "pass" : "fail");
    sum.textContent = (pf.summary || "") + (pf.checked_at ? `（${pf.checked_at}）` : "");

    if (tgt === "real") {
      fillConfig(pf.resolved_config, pf.discovered_ports);
    }

    document.getElementById("pfList").innerHTML = (pf.items || [])
      .map((it) => {
        const isOk = !!it.ok;
        const isReq = !!it.required;
        const rowCls = isOk ? "ok" : isReq ? "fail" : "";
        const iconCls = isOk ? "ok" : isReq ? "fail" : "opt";
        const iconTxt = isOk ? "✓" : isReq ? "✕" : "!";
        const tagTxt = isReq ? "必检" : "可选";
        return `<div class="pf-item ${rowCls}">
          <div class="pf-icon ${iconCls}">${iconTxt}</div>
          <div class="pf-body">
            <div class="pf-row-top">
              <span class="pf-label">${escHtml(it.label)}</span>
              <span class="pf-tag">${tagTxt}</span>
            </div>
            <div class="pf-val">${escHtml(it.current_value || "")}</div>
            ${!isOk && it.fix_hint_zh ? `<div class="pf-hint">修复建议：${escHtml(it.fix_hint_zh)}</div>` : ""}
          </div>
        </div>`;
      })
      .join("");

    const btnPri = document.getElementById("btnConnectPrimary");
    const btnDry = document.getElementById("btnConnectDryRun");
    btnPri.disabled = !pass;
    if (tgt === "sim") {
      btnPri.textContent = pass ? "▶ 检测通过 · 启动 SIM 仿真" : "未通过必检 · 无法启动 SIM";
      btnDry.style.display = "none";
      btnDry.disabled = true;
    } else {
      btnPri.textContent = pass ? "✅ 连接真机并原地定住 (HOLD)" : "未通过必检 · 无法连接真机";
      btnDry.style.display = "inline-flex";
      btnDry.disabled = !pass;
    }
  };

  const runSystemCheck = async (target, useEditedInputs = false) => {
    const st = getLastState();
    if (st && st.connected) {
      showAlert("当前已处于运行连接态，请先点击「断开连接」后再切换模式！");
      return;
    }
    if (preflightInFlight) return;
    selectedTarget = target;
    preflightInFlight = true;

    document.getElementById("sysCheckIdleHint").style.display = "none";
    document.getElementById("sysCheckPanel").style.display = "flex";
    document.getElementById("hwConfigBox").style.display = target === "real" ? "block" : "none";
    document.getElementById("pfTargetLabel").textContent =
      target === "sim" ? "SIM 仿真系统检测清单" : "REAL 真机硬件预检清单（只读 · 零力矩）";
    document.getElementById("btnPickSim").className = "mode-pick-btn" + (target === "sim" ? " selected-sim" : "");
    document.getElementById("btnPickReal").className = "mode-pick-btn" + (target === "real" ? " selected-real" : "");

    const badge = document.getElementById("pfVerdictBadge");
    badge.className = "badge badge-armed";
    badge.innerHTML = '<span class="dot"></span>正在检测...';
    const sum = document.getElementById("pfSummary");
    sum.className = "pf-summary";
    sum.textContent =
      target === "sim"
        ? "正在检测冻结 RL 权重、MuJoCo 场景资产与可选实体主臂..."
        : "正在执行 Alice 式只读硬件预检（6 舵机 5V 总线 + EEPROM 防反插 + V4L2 双摄活流）...";

    document.getElementById("btnConnectPrimary").disabled = true;
    document.getElementById("btnConnectDryRun").disabled = true;
    document.getElementById("btnReprobe").disabled = true;
    document.getElementById("btnPickSim").disabled = true;
    document.getElementById("btnPickReal").disabled = true;

    try {
      const body = { target, deep_probe: true };
      if (target === "real" && useEditedInputs) body.config = readConfig();
      const res = await fetch("/api/preflight", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const pf = await res.json();
      renderReport(pf);
    } catch (e) {
      sum.className = "pf-summary fail";
      sum.textContent = "系统检测请求失败：" + e;
    } finally {
      preflightInFlight = false;
      document.getElementById("btnReprobe").disabled = false;
      const curSt = getLastState();
      if (!curSt || !curSt.connected) {
        document.getElementById("btnPickSim").disabled = false;
        document.getElementById("btnPickReal").disabled = false;
      }
    }
  };

  const connectSelected = async (dryRun = false) => {
    if (!selectedTarget) return;
    const btn = dryRun ? document.getElementById("btnConnectDryRun") : document.getElementById("btnConnectPrimary");
    const origTxt = btn.textContent;
    btn.disabled = true;
    btn.textContent =
      selectedTarget === "sim"
        ? "正在启动 MuJoCo 仿真..."
        : dryRun
          ? "正在进入只读体检..."
          : "正在连接真机并上电定住...";
    try {
      const payload = { mode: selectedTarget, dry_run: !!dryRun };
      if (selectedTarget === "real") payload.config = readConfig();
      const res = await fetch("/api/connect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (data.preflight) renderReport(data.preflight);
      if (data.ok) {
        hideAlert();
        reconnectStreams();
        showToast(selectedTarget === "sim" ? "✓ SIM 仿真沙盒已连接" : "✓ REAL 真机已连接", "ok");
        await onSessionChanged(selectedTarget);
      } else {
        showAlert(data.msg || "连接启动失败");
      }
    } catch (e) {
      showAlert("连接请求异常：" + e);
    } finally {
      btn.textContent = origTxt;
      const canGo = !!(lastPreflight && (lastPreflight.can_connect ?? lastPreflight.can_enter_real ?? lastPreflight.can_enter_sim));
      btn.disabled = !canGo;
    }
  };

  const performDisconnect = async () => {
    const disBtn = document.getElementById("btnDisconnect");
    const origTxt = disBtn.textContent;
    disBtn.disabled = true;
    disBtn.textContent = "正在安全断开并释放资源...";
    try {
      const res = await fetch("/api/disconnect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      });
      const data = await res.json();
      if (data.ok) {
        hideAlert();
        selectedTarget = null;
        lastPreflight = null;
        reconnectStreams();
        showToast("⏏ 已安全断开，返回 STANDBY 待机态");
        await onSessionChanged("standby");
      } else {
        showAlert(data.msg || "断开连接失败");
      }
    } catch (e) {
      showAlert("断开连接通信异常：" + e);
    } finally {
      disBtn.textContent = origTxt;
    }
  };

  // Bind buttons
  document.getElementById("btnPickSim").addEventListener("click", () => runSystemCheck("sim", false));
  document.getElementById("btnPickReal").addEventListener("click", () => runSystemCheck("real", hwCfgLoaded));
  document.getElementById("btnReprobe").addEventListener("click", () => {
    if (selectedTarget) runSystemCheck(selectedTarget, selectedTarget === "real");
  });
  document.getElementById("btnConnectPrimary").addEventListener("click", () => connectSelected(false));
  document.getElementById("btnConnectDryRun").addEventListener("click", () => connectSelected(true));

  const disModal = document.getElementById("disconnectModal");
  document.getElementById("btnDisconnect").addEventListener("click", () => {
    const st = getLastState();
    if (st && st.backend === "real" && st.torque_enabled && !st.dry_run) {
      disModal.style.display = "flex";
    } else {
      performDisconnect();
    }
  });
  document.getElementById("btnCancelDisconnect").addEventListener("click", () => {
    disModal.style.display = "none";
  });
  document.getElementById("btnConfirmDisconnect").addEventListener("click", async () => {
    disModal.style.display = "none";
    await performDisconnect();
  });
}
