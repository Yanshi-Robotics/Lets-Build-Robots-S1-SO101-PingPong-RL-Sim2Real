/** MuJoCo 3D Viewport direct raycast ball drag-and-drop & 3D orbit controls (Radar stays strictly Vision-Only). */
import { sendCmd, showAlert } from "./api.js";

export function initPaddleArena({ getLastState }) {
  const vpMujoco = document.getElementById("vpMujoco");
  const imgMujoco = document.getElementById("imgMujoco");
  const dockBall = document.getElementById("dockBall3d");
  const dragGhost = document.getElementById("dragGhost");
  const dragTooltip = document.getElementById("dragTooltip");
  const dropSlider = document.getElementById("dropHeightSlider");
  const dropVal = document.getElementById("dropHeightVal");

  const getDropHeight = () => parseFloat(dropSlider ? dropSlider.value || "8" : "8");

  if (dropSlider && dropVal) {
    dropSlider.addEventListener("input", () => {
      dropVal.textContent = dropSlider.value + " mm";
    });
  }

  // Quick RL SIM Ball Buttons
  const btnQuickDrop = document.getElementById("btnQuickDrop");
  const btnRandomNudge = document.getElementById("btnRandomNudge");
  const btnRemoveBall = document.getElementById("btnRemoveBall");
  if (btnQuickDrop) {
    btnQuickDrop.addEventListener("click", () => {
      sendCmd("sim_drop_ball", { u_mm: 0, w_mm: 0, height_mm: getDropHeight() }, { toast: true });
    });
  }
  if (btnRandomNudge) {
    btnRandomNudge.addEventListener("click", () => {
      sendCmd("sim_nudge_ball", { dv_mps: 0.14 }, { toast: true });
    });
  }
  if (btnRemoveBall) {
    btnRemoveBall.addEventListener("click", () => {
      sendCmd("sim_remove_ball", {}, { toast: true });
    });
  }

  // 3D Camera Quick Presets
  document.querySelectorAll("#camPresetBar button[data-cam-preset]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const preset = btn.dataset.camPreset || "default";
      document.querySelectorAll("#camPresetBar button[data-cam-preset]").forEach((b) => {
        b.classList.toggle("active", b === btn);
      });
      sendCmd("sim_camera_preset", { preset });
    });
  });

  /** Exact letterbox mapping from client viewport coords to normalized [0,1]x[0,1] on the 960x720 MuJoCo render. */
  function clientToMujocoNorm(clientX, clientY) {
    if (!imgMujoco) return null;
    const r = imgMujoco.getBoundingClientRect();
    if (r.width < 10 || r.height < 10) return null;
    const natW = imgMujoco.naturalWidth || 960;
    const natH = imgMujoco.naturalHeight || 720;
    const boxAspect = r.width / r.height;
    const imgAspect = natW / natH;
    let drawW = r.width;
    let drawH = r.height;
    let offX = 0;
    let offY = 0;
    if (boxAspect > imgAspect) {
      drawW = r.height * imgAspect;
      offX = (r.width - drawW) * 0.5;
    } else {
      drawH = r.width / imgAspect;
      offY = (r.height - drawH) * 0.5;
    }
    const lx = clientX - (r.left + offX);
    const ly = clientY - (r.top + offY);
    if (lx < 0 || lx > drawW || ly < 0 || ly > drawH) return null;
    return { nx: lx / drawW, ny: ly / drawH };
  }

  let draggingBall = false;
  let lastDragSentMs = 0;
  let lastDragPt = null;
  let dragMoveInFlight = false;

  async function sendDragMove(nx, ny) {
    if (dragMoveInFlight) return;
    dragMoveInFlight = true;
    try {
      const res = await sendCmd(
        "sim_drag_ball_3d",
        { action: "move", nx, ny, height_mm: Math.max(12, getDropHeight() + 6) },
        { silent: true }
      );
      if (draggingBall && res && res.ok) {
        if (res.on_blade) {
          dragTooltip.textContent = `松手放球至 3D 拍面 (${res.u_mm >= 0 ? "+" : ""}${res.u_mm}, ${res.w_mm >= 0 ? "+" : ""}${res.w_mm}) mm`;
        } else {
          dragTooltip.textContent = "在红胶皮外松手将移走白球";
        }
      }
    } finally {
      dragMoveInFlight = false;
    }
  }

  function startBallDrag(clientX, clientY, showGhost = true) {
    draggingBall = true;
    lastDragPt = null;
    if (vpMujoco) vpMujoco.classList.add("dragging-ball");
    if (showGhost && dragGhost) dragGhost.style.display = "block";
    if (dragTooltip) {
      dragTooltip.style.display = "block";
      dragTooltip.textContent = "拖到左侧 MuJoCo 3D 红胶皮拍面上松手放球";
    }
    updateBallDrag(clientX, clientY);
  }

  function updateBallDrag(clientX, clientY) {
    if (!draggingBall) return;
    if (dragGhost) {
      dragGhost.style.left = clientX + "px";
      dragGhost.style.top = clientY + "px";
    }
    if (dragTooltip) {
      dragTooltip.style.left = clientX + "px";
      dragTooltip.style.top = clientY + "px";
    }
    const pt = clientToMujocoNorm(clientX, clientY);
    if (vpMujoco) vpMujoco.classList.toggle("drop-hover", !!pt);
    if (pt) {
      lastDragPt = pt;
      const now = performance.now();
      if (now - lastDragSentMs >= 45) {
        lastDragSentMs = now;
        sendDragMove(pt.nx, pt.ny);
      }
    } else {
      lastDragPt = null;
      if (dragTooltip) dragTooltip.textContent = "拖到左侧 MuJoCo 3D 拍面上松手放球";
    }
  }

  async function finishBallDrag(clientX, clientY) {
    if (!draggingBall) return;
    draggingBall = false;
    if (vpMujoco) vpMujoco.classList.remove("dragging-ball", "drop-hover");
    if (dragGhost) dragGhost.style.display = "none";
    if (dragTooltip) dragTooltip.style.display = "none";

    const pt = clientToMujocoNorm(clientX, clientY) || lastDragPt;
    if (pt) {
      await sendCmd(
        "sim_drag_ball_3d",
        { action: "drop", nx: pt.nx, ny: pt.ny, drop_height_mm: getDropHeight() },
        { toast: true }
      );
    } else {
      await sendCmd("sim_drag_ball_3d", { action: "cancel" }, { silent: true });
    }
  }

  if (dockBall) {
    dockBall.addEventListener("pointerdown", (e) => {
      const s = getLastState();
      if (!s || s.backend !== "sim") return;
      if (!s.sim_paddle_grasped) {
        showAlert("尚未持拍，无法放球。");
        return;
      }
      e.preventDefault();
      startBallDrag(e.clientX, e.clientY, true);
    });
  }

  // MuJoCo 3D Viewport: Direct 3D ball pick-and-drag (SIM) OR Camera Orbit (empty space / REAL)
  let orbiting = false;
  let lastOx = 0;
  let lastOy = 0;
  let orbitLastSent = 0;

  if (vpMujoco) {
    vpMujoco.addEventListener("pointerdown", async (e) => {
      if (e.target.closest("button")) return;
      const s = getLastState();
      if (!s || !s.connected) return;
      e.preventDefault();

      // In SIM while holding paddle and ball is on scene, try picking the 3D ball directly!
      if (s.backend === "sim" && s.sim_paddle_grasped && s.sim_has_ball) {
        const pt = clientToMujocoNorm(e.clientX, e.clientY);
        if (pt) {
          const hitRes = await sendCmd("sim_pick_ball_3d", { nx: pt.nx, ny: pt.ny }, { silent: true });
          if (hitRes && hitRes.ok && hitRes.hit) {
            startBallDrag(e.clientX, e.clientY, false);
            return;
          }
        }
      }

      orbiting = true;
      lastOx = e.clientX;
      lastOy = e.clientY;
    });

    vpMujoco.addEventListener("dblclick", (e) => {
      if (e.target.closest("button")) return;
      const s = getLastState();
      if (s && s.connected) sendCmd("sim_camera_orbit", { reset: true });
    });

    vpMujoco.addEventListener(
      "wheel",
      (e) => {
        const s = getLastState();
        if (!s || !s.connected) return;
        e.preventDefault();
        sendCmd("sim_camera_orbit", { d_distance: e.deltaY > 0 ? 0.05 : -0.05 }, { silent: true });
      },
      { passive: false }
    );
  }

  window.addEventListener("pointermove", (e) => {
    if (draggingBall) {
      updateBallDrag(e.clientX, e.clientY);
      return;
    }
    if (!orbiting) return;
    const now = performance.now();
    if (now - orbitLastSent < 55) return;
    const dx = e.clientX - lastOx;
    const dy = e.clientY - lastOy;
    lastOx = e.clientX;
    lastOy = e.clientY;
    orbitLastSent = now;
    sendCmd("sim_camera_orbit", { d_azimuth: -dx * 0.45, d_elevation: -dy * 0.35 }, { silent: true });
  });

  window.addEventListener("pointerup", (e) => {
    if (draggingBall) {
      finishBallDrag(e.clientX, e.clientY);
    }
    orbiting = false;
  });

  window.addEventListener("pointercancel", () => {
    if (draggingBall) {
      draggingBall = false;
      if (vpMujoco) vpMujoco.classList.remove("dragging-ball", "drop-hover");
      if (dragGhost) dragGhost.style.display = "none";
      if (dragTooltip) dragTooltip.style.display = "none";
      sendCmd("sim_drag_ball_3d", { action: "cancel" }, { silent: true });
    }
    orbiting = false;
  });
}
