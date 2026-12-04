/** Application bootstrap: binds DOM events, theme & i18n persistence, shortcuts, and polling. */
import { fetchState, sendCmd, showToast } from "./api.js";
import { applyStaticTranslations, toggleLang } from "./i18n.js";
import { initPaddleArena } from "./paddle_arena.js";
import { initPreflightUI } from "./preflight_ui.js";
import { getRunsCount, initRunsReplay, pollRuns, resetRunsCache } from "./runs_replay.js";
import { renderState, resetSimSliders, switchFineTab } from "./state_view.js";
import { initVisionPanel, resetVisionPanelPreference } from "./vision_panel.js";

const THEME_KEY = "so101_harness_theme";
let lastState = null;

async function pollStateOnce() {
  try {
    const s = await fetchState();
    lastState = s;
    renderState(s, getRunsCount());
  } catch (_) {}
}

function applyTheme(theme) {
  const next = theme === "dark" ? "dark" : "light";
  document.documentElement.setAttribute("data-theme", next);
  const btn = document.getElementById("themeBtn");
  if (btn) btn.textContent = next === "dark" ? "☀️" : "🌙";
  try {
    localStorage.setItem(THEME_KEY, next);
  } catch (_) {}
}

function initTheme() {
  let saved = null;
  try {
    saved = localStorage.getItem(THEME_KEY);
  } catch (_) {}
  if (saved === "dark" || saved === "light") {
    applyTheme(saved);
  } else {
    applyTheme("light");
  }
}

function toggleTheme() {
  const cur = document.documentElement.getAttribute("data-theme");
  applyTheme(cur === "dark" ? "light" : "dark");
}

function closeAllModals() {
  ["shortcutsModal", "runReplayModal", "disconnectModal", "torqueModal"].forEach((id) => {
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

function bindControls() {
  document.getElementById("themeBtn").addEventListener("click", toggleTheme);
  document.getElementById("langBtn").addEventListener("click", () => {
    const next = toggleLang();
    if (lastState) renderState(lastState, getRunsCount());
    showToast(next === "en" ? "Switched UI to English" : "已切换为中文界面");
  });

  const scModal = document.getElementById("shortcutsModal");
  document.getElementById("btnShortcuts").addEventListener("click", () => {
    scModal.style.display = scModal.style.display === "flex" ? "none" : "flex";
  });
  document.getElementById("btnCloseShortcuts").addEventListener("click", () => {
    scModal.style.display = "none";
  });
  scModal.addEventListener("click", (e) => {
    if (e.target === scModal) scModal.style.display = "none";
  });

  document.getElementById("btnEstop").addEventListener("click", () => sendCmd("hold", {}, { toast: true }));
  document.getElementById("btnHold").addEventListener("click", () => sendCmd("hold", {}, { toast: true }));
  document.getElementById("btnTeleop").addEventListener("click", () => sendCmd("teleop", {}, { toast: true }));
  document.getElementById("btnRunRl").addEventListener("click", () => sendCmd("run_rl", {}, { toast: true }));

  // Leader source & alignment actions
  document.getElementById("btnSrcPhys").addEventListener("click", () => sendCmd("set_sim_leader_source", { source: "physical" }, { toast: true }));
  document.getElementById("btnSrcVirt").addEventListener("click", () => sendCmd("set_sim_leader_source", { source: "virtual" }, { toast: true }));
  document.getElementById("btnCheckLeader").addEventListener("click", () => sendCmd("check_leader", {}, { toast: true }));
  document.getElementById("btnSimSnapLeader").addEventListener("click", () => sendCmd("sim_snap_to_leader", {}, { toast: true }));
  document.getElementById("btnSimReady").addEventListener("click", () => sendCmd("sim_quick_grasp_ready", {}, { toast: true }));
  document.getElementById("btnSimAlign").addEventListener("click", () => sendCmd("sim_align_leader", {}, { toast: true }));
  document.getElementById("btnSimOffset").addEventListener("click", () => sendCmd("sim_offset_leader", { offset_deg: 24 }, { toast: true }));

  // Sim quick grasp / rest helpers
  document.getElementById("btnSimRestDesk").addEventListener("click", () => sendCmd("sim_reset_rest", {}, { toast: true }));
  document.getElementById("btnSimQuickReady").addEventListener("click", () => sendCmd("sim_quick_grasp_ready", {}, { toast: true }));
  document.getElementById("btnSimTabRest").addEventListener("click", () => sendCmd("sim_reset_rest", {}, { toast: true }));
  document.getElementById("btnSimTabReady").addEventListener("click", () => sendCmd("sim_quick_grasp_ready", {}, { toast: true }));
  document.getElementById("btnSimTabRand").addEventListener("click", () => sendCmd("sim_randomize_grasp", {}, { toast: true }));

  // Vision mapper & options
  document.getElementById("segPoly2").addEventListener("click", () => sendCmd("set_mapper", { mapper_type: "poly2" }, { toast: true }));
  document.getElementById("segMlp").addEventListener("click", () => sendCmd("set_mapper", { mapper_type: "mlp" }, { toast: true }));
  document.getElementById("chkAuto10").addEventListener("change", (e) => {
    sendCmd("set_options", { auto_stop_at_10s: !!e.target.checked });
  });

  // 3-Tab Engineering Toolbox & Cartesian Nudge Pad
  document.getElementById("tabCartBtn").addEventListener("click", () => switchFineTab("cart"));
  document.getElementById("tabTelemBtn").addEventListener("click", () => switchFineTab("telem"));
  document.getElementById("tabSimBtn").addEventListener("click", () => switchFineTab("sim"));
  document.getElementById("btnLevelPaddle").addEventListener("click", () => sendCmd("level_paddle", {}, { toast: true }));
  document.querySelectorAll("#cartNudgePad button[data-nudge]").forEach((btn) => {
    btn.addEventListener("click", () => {
      try {
        const payload = JSON.parse(btn.dataset.nudge || "{}");
        sendCmd("cartesian_nudge", payload);
      } catch (_) {}
    });
  });

  // Two-step safe torque-off confirmation modal
  const torqueModal = document.getElementById("torqueModal");
  document.getElementById("btnTorqueOff").addEventListener("click", () => {
    torqueModal.style.display = "flex";
  });
  document.getElementById("btnCancelTorque").addEventListener("click", () => {
    torqueModal.style.display = "none";
  });
  document.getElementById("btnConfirmTorque").addEventListener("click", async () => {
    torqueModal.style.display = "none";
    await sendCmd("torque_off", { hand_supported: true }, { toast: true });
  });

  // Global keyboard shortcuts
  window.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA" || e.target.tagName === "SELECT") return;
    if (e.key === "Escape") {
      closeAllModals();
      return;
    }
    if (e.key === "?") {
      e.preventDefault();
      scModal.style.display = scModal.style.display === "flex" ? "none" : "flex";
      return;
    }
    if (e.key === "l" || e.key === "L") {
      toggleLang();
      if (lastState) renderState(lastState, getRunsCount());
      return;
    }
    if (e.key === "t" || e.key === "T") {
      toggleTheme();
      return;
    }
    if (!lastState || !lastState.connected) return;
    if (e.code === "Space") {
      e.preventDefault();
      sendCmd("hold", {}, { toast: true });
    } else if (e.key === "h" || e.key === "H") {
      sendCmd("hold", {}, { toast: true });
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
      switchFineTab("cart");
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
