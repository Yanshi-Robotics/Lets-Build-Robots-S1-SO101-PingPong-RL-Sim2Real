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

  // Default 50 mm low vertical drop height; user can scroll wheel while dragging to dial 8..180 mm!
  let dragHeightMm = 50;
  const getDropHeight = () => {
    if (dropSlider) return parseFloat(dropSlider.value || String(dragHeightMm));
    return dragHeightMm;
  };

  if (dropSlider && dropVal) {
    dropSlider.addEventListener("input", () => {
      dragHeightMm = parseFloat(dropSlider.value || "50");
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
      const hMm = getDropHeight();
      const res = await sendCmd(
        "sim_drag_ball_3d",
        { action: "move", nx, ny, height_mm: hMm },
        { silent: true }
      );
      if (draggingBall && res && res.ok) {
        const gMm = Math.round(Number(res.drop_gap_mm ?? hMm));
        if (res.on_blade) {
          dragTooltip.textContent = `松手自由落体 · 拍面上方 ${gMm} mm (${res.u_mm >= 0 ? "+" : ""}${res.u_mm}, ${res.w_mm >= 0 ? "+" : ""}${res.w_mm}) · 滚轮调落高`;
        } else {
          dragTooltip.textContent = `松手将自由掉落到桌面 · 高度 ${gMm} mm · 滚轮调落高`;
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
      dragTooltip.textContent = `拖入左侧 3D 空间松手自然掉落（当前落高 ${Math.round(getDropHeight())} mm · 滚轮可调）`;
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
      if (dragTooltip) dragTooltip.textContent = `拖入左侧 MuJoCo 3D 空间松手自由落体（滚轮调落高）`;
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
        { action: "drop", nx: pt.nx, ny: pt.ny, height_mm: getDropHeight() },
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
      e.preventDefault();
      startBallDrag(e.clientX, e.clientY, true);
    });
  }

  // MuJoCo 3D Viewport: Direct 3D rigid-body ball pick-and-drag (paddle OR desk) OR Camera Orbit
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

      // In SIM whenever the physical ball is live in the scene (on paddle OR desk), pick it directly in 3D!
      if (s.backend === "sim" && s.sim_has_ball) {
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
        if (draggingBall) {
          dragHeightMm = Math.max(8, Math.min(180, dragHeightMm + (e.deltaY < 0 ? 12 : -12)));
          if (dropSlider) dropSlider.value = String(dragHeightMm);
          if (dropVal) dropVal.textContent = dragHeightMm + " mm";
          if (lastDragPt) sendDragMove(lastDragPt.nx, lastDragPt.ny);
          return;
        }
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
