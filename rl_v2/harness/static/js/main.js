/** Workbench UI v3 bootstrap: binds 3-step workflow, E-Stop / Stop&Finish modals, Help modal, and polling. */
import { disconnectTorqueOff, fetchState, reconnectStreams, sendCmd, showAlert, showToast } from "./api.js";
import { applyStaticTranslations, toggleLang } from "./i18n.js";
import { initPaddleArena } from "./paddle_arena.js";
import { initPreflightUI, resetPreflightSelection } from "./preflight_ui.js";
import { initRunsReplay, pollRuns, resetRunsCache } from "./runs_replay.js";
import { renderState, resetSimSliders, switchPrepTab } from "./state_view.js";
import { initVisionPanel, resetVisionPanelPreference } from "./vision_panel.js";

const THEME_KEY = "so101_harness_theme";
let lastState = null;

function openEstopModal(s) {
  const modal = document.getElementById("estopModal");
  if (!modal) return;
  const isRealLive = !!(s && s.backend === "real" && s.torque_enabled && !s.dry_run);
  const chkWrap = document.getElementById("estopRealHandChkWrap");
  const chk = document.getElementById("chkEstopHandSupport");
  if (chkWrap) chkWrap.style.display = isRealLive ? "flex" : "none";
  if (chk) chk.checked = false;
  modal.style.display = "flex";
}

function openStopEndModal(s) {
  const modal = document.getElementById("stopEndModal");
  if (!modal) return;
  const isReal = !!(s && s.backend === "real");
  const isRealLive = !!(isReal && s.torque_enabled && !s.dry_run);
  const paddleWrap = document.getElementById("stopEndPaddleChkWrap");
  const handWrap = document.getElementById("stopEndHandChkWrap");
  const chkPaddle = document.getElementById("chkStopEndPaddleRemoved");
  const chkHand = document.getElementById("chkStopEndHandSupport");
  const btnRest = document.getElementById("btnStopReturnRest");
  if (paddleWrap) paddleWrap.style.display = isReal && s.paddle_grasped && !s.dry_run ? "flex" : "none";
  if (handWrap) handWrap.style.display = isRealLive ? "flex" : "none";
  if (chkPaddle) chkPaddle.checked = false;
  if (chkHand) chkHand.checked = false;
  if (btnRest) btnRest.disabled = !!(s && (s.dry_run || (s.hw_health && s.hw_health.hw_fault)));
  modal.style.display = "flex";
}

async function pollStateOnce() {
  try {
    const s = await fetchState();
    lastState = s;
    renderState(s, {
      onEstopActivated: (st) => openEstopModal(st),
    });
  } catch (_) {}
}

function applyTheme(theme) {
  const next = theme === "dark" ? "dark" : "light";
  document.documentElement.setAttribute("data-theme", next);
  const btn = document.getElementById("themeBtn");
  if (btn) btn.textContent = next === "dark" ? "☀️ 浅色" : "🌙 深色";
  try {
    localStorage.setItem(THEME_KEY, next);
  } catch (_) {}
}

function initTheme() {
  let saved = null;
  try {
    saved = localStorage.getItem(THEME_KEY);
  } catch (_) {}
  applyTheme(saved === "dark" ? "dark" : "light");
}

function toggleTheme() {
  const cur = document.documentElement.getAttribute("data-theme");
  applyTheme(cur === "dark" ? "light" : "dark");
}

function closeAllModals() {
  ["helpModal", "stopEndModal", "visionDiagModal", "runReplayModal"].forEach((id) => {
    const el = document.getElementById(id);
    if (el && el.style.display === "flex") {
      if (id === "runReplayModal") {
        const v = document.getElementById("replayVideo");
        if (v) v.pause();
      }
      el.style.display = "none";
    }
  });
}

async function handleDisconnectTorqueOff(handSupported) {
  const res = await disconnectTorqueOff(handSupported);
  if (res && res.ok) {
    const em = document.getElementById("estopModal");
    const sm = document.getElementById("stopEndModal");
    if (em) em.style.display = "none";
    if (sm) sm.style.display = "none";
    resetPreflightSelection();
    resetSimSliders();
    resetRunsCache();
    resetVisionPanelPreference();
    reconnectStreams();
    await pollStateOnce();
    await pollRuns();
  }
}

function bindControls() {
  // Help (?) Modal + Inline Theme & Language Controls
  const helpModal = document.getElementById("helpModal");
  document.getElementById("btnHelp").addEventListener("click", () => {
    helpModal.style.display = helpModal.style.display === "flex" ? "none" : "flex";
  });
  document.getElementById("btnCloseHelp").addEventListener("click", () => {
    helpModal.style.display = "none";
  });
  helpModal.addEventListener("click", (e) => {
    if (e.target === helpModal) helpModal.style.display = "none";
  });

  document.getElementById("themeBtn").addEventListener("click", toggleTheme);
  document.getElementById("langBtn").addEventListener("click", () => {
    const next = toggleLang();
    if (lastState) renderState(lastState);
    showToast(next === "en" ? "Switched UI to English" : "已切换为中文界面");
  });

  // Prepare Mode Controls
  document.getElementById("btnHold").addEventListener("click", () => sendCmd("hold", {}, { toast: true }));
  document.getElementById("btnTeleop").addEventListener("click", () => sendCmd("teleop", {}, { toast: true }));
  document.getElementById("btnSrcPhys").addEventListener("click", () => sendCmd("set_sim_leader_source", { source: "physical" }, { toast: true }));
  document.getElementById("btnSrcVirt").addEventListener("click", () => sendCmd("set_sim_leader_source", { source: "virtual" }, { toast: true }));
  document.getElementById("btnCheckLeader").addEventListener("click", () => sendCmd("check_leader", {}, { toast: true }));
  document.getElementById("btnSimSnapLeader").addEventListener("click", () => sendCmd("sim_snap_to_leader", {}, { toast: true }));
  document.getElementById("btnSimAlign").addEventListener("click", () => sendCmd("sim_align_leader", {}, { toast: true }));
  document.getElementById("btnSimQuickReady").addEventListener("click", () => sendCmd("sim_quick_grasp_ready", {}, { toast: true }));
  document.getElementById("btnSimRestDesk").addEventListener("click", () => sendCmd("sim_reset_rest", {}, { toast: true }));

  document.getElementById("prepTabCartBtn").addEventListener("click", () => switchPrepTab("cart"));
  document.getElementById("prepTabSimBtn").addEventListener("click", () => switchPrepTab("sim"));
  document.getElementById("btnLevelPaddle").addEventListener("click", () => sendCmd("level_paddle", {}, { toast: true }));
  document.querySelectorAll("#cartNudgePad button[data-nudge]").forEach((btn) => {
    btn.addEventListener("click", () => {
      try {
        const payload = JSON.parse(btn.dataset.nudge || "{}");
        sendCmd("cartesian_nudge", payload);
      } catch (_) {}
    });
  });

  // RL Mode Controls
  document.getElementById("segPoly2").addEventListener("click", () => sendCmd("set_mapper", { mapper_type: "poly2" }, { toast: true }));
  document.getElementById("segMlp").addEventListener("click", () => sendCmd("set_mapper", { mapper_type: "mlp" }, { toast: true }));
  document.getElementById("chkAuto10").addEventListener("change", (e) => {
    sendCmd("set_options", { auto_stop_at_10s: !!e.target.checked });
  });
  document.getElementById("btnManualRearm").addEventListener("click", () => sendCmd("rl_rearm", {}, { toast: true }));

  // Inline "处理急停" banners
  document.querySelectorAll("[data-open-estop]").forEach((btn) => {
    btn.addEventListener("click", () => openEstopModal(lastState));
  });

  // Always-Visible Bottom Safety Footer: Emergency Stop
  const triggerEstop = async () => {
    if (!lastState || !lastState.connected) return;
    await sendCmd("estop", {});
    await pollStateOnce();
    openEstopModal(lastState);
  };

  document.getElementById("btnEstopFooter").addEventListener("click", triggerEstop);
  document.getElementById("btnEstopResume").addEventListener("click", async () => {
    const res = await sendCmd("estop_resume", {}, { toast: true });
    if (res && res.ok) {
      document.getElementById("estopModal").style.display = "none";
      await pollStateOnce();
    }
  });
  document.getElementById("btnEstopDisconnect").addEventListener("click", async () => {
    const isRealLive = !!(lastState && lastState.backend === "real" && lastState.torque_enabled && !lastState.dry_run);
    const handOk = !isRealLive || !!document.getElementById("chkEstopHandSupport").checked;
    if (isRealLive && !handOk) {
      showAlert("真机上电中：请先单手托稳机械臂与球拍并勾选确认框后再断开卸力！");
      return;
    }
    await handleDisconnectTorqueOff(handOk);
  });

  // Always-Visible Bottom Safety Footer: Stop & Finish
  const stopEndModal = document.getElementById("stopEndModal");
  document.getElementById("btnStopEndFooter").addEventListener("click", () => {
    if (!lastState || !lastState.connected) return;
    openStopEndModal(lastState);
  });
  document.getElementById("btnCloseStopEnd").addEventListener("click", () => {
    stopEndModal.style.display = "none";
  });
  document.getElementById("btnCancelStopEnd").addEventListener("click", () => {
    stopEndModal.style.display = "none";
  });
  stopEndModal.addEventListener("click", (e) => {
    if (e.target === stopEndModal) stopEndModal.style.display = "none";
  });

  document.getElementById("btnStopReturnRest").addEventListener("click", async () => {
    const isRealGrasped = !!(lastState && lastState.backend === "real" && lastState.paddle_grasped && !lastState.dry_run);
    const paddleRemoved = !isRealGrasped || !!document.getElementById("chkStopEndPaddleRemoved").checked;
    if (isRealGrasped && !paddleRemoved) {
      showAlert("真机当前仍夹持球拍，请先单手取下球拍并勾选确认框后再回 REST！");
      return;
    }
    const res = await sendCmd("return_to_rest", { paddle_removed: paddleRemoved, torque_off_on_done: true }, { toast: true });
    if (res && res.ok) {
      stopEndModal.style.display = "none";
      await pollStateOnce();
    }
  });

  document.getElementById("btnStopDisconnectOff").addEventListener("click", async () => {
    const isRealLive = !!(lastState && lastState.backend === "real" && lastState.torque_enabled && !lastState.dry_run);
    const handOk = !isRealLive || !!document.getElementById("chkStopEndHandSupport").checked;
    if (isRealLive && !handOk) {
      showAlert("真机上电中：请先用手托稳机械臂与球拍并勾选确认框后再断开卸力！");
      return;
    }
    await handleDisconnectTorqueOff(handOk);
  });

  // Global Keyboard Shortcuts
  window.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA" || e.target.tagName === "SELECT") return;
    if (e.key === "Escape") {
      closeAllModals();
      return;
    }
    if (e.key === "?") {
      e.preventDefault();
      helpModal.style.display = helpModal.style.display === "flex" ? "none" : "flex";
      return;
    }
    if (e.key === "l" || e.key === "L") {
      toggleLang();
      if (lastState) renderState(lastState);
      return;
    }
    if (e.key === "t" || e.key === "T") {
      toggleTheme();
      return;
    }
    if (e.code === "Space" && lastState && lastState.connected) {
      e.preventDefault();
      triggerEstop();
    }
  });
}

function bootstrap() {
  initTheme();
  applyStaticTranslations();
  bindControls();
  initVisionPanel();
  initPaddleArena({ getLastState: () => lastState });
  initRunsReplay();
  initPreflightUI({
    getLastState: () => lastState,
    onSessionChanged: async () => {
      resetSimSliders();
      resetRunsCache();
      resetVisionPanelPreference();
      switchPrepTab("cart");
      await pollStateOnce();
      await pollRuns();
    },
  });

  pollStateOnce();
  pollRuns();
  setInterval(pollStateOnce, 140);
  setInterval(pollRuns, 800);
}

bootstrap();
