/** Interactive 2D SVG drag-and-drop ball arena, flick perturbation, and MuJoCo 3D viewport orbit. */
import { sendCmd, showAlert } from "./api.js";

export function initPaddleArena({ getLastState }) {
  const paddleSvg = document.getElementById("paddleStage");
  const dockBall = document.getElementById("dockBall");
  const vpWrist = document.getElementById("vpWrist");
  const dragGhost = document.getElementById("dragGhost");
  const dragTooltip = document.getElementById("dragTooltip");
  const dropPreview = document.getElementById("dropPreview");
  const dropRing = document.getElementById("dropRing");
  const dropDot = document.getElementById("dropDot");
  const flickLine = document.getElementById("flickLine");
  const radarBallGroup = document.getElementById("radarBallGroup");
  const dropSlider = document.getElementById("dropHeightSlider");
  const dropVal = document.getElementById("dropHeightVal");

  const getDropHeight = () => parseFloat(dropSlider ? dropSlider.value || "6" : "6");

  if (dropSlider && dropVal) {
    dropSlider.addEventListener("input", () => {
      dropVal.textContent = dropSlider.value + " mm";
    });
  }

  document.getElementById("btnQuickDrop").addEventListener("click", () => {
    sendCmd("sim_drop_ball", { u_mm: 0, w_mm: 0, height_mm: getDropHeight() }, { toast: true });
  });
  const btnEdge = document.getElementById("btnEdgeDrop");
  if (btnEdge) {
    btnEdge.addEventListener("click", () => {
      sendCmd("sim_drop_ball", { u_mm: 34, w_mm: 24, height_mm: getDropHeight() }, { toast: true });
    });
  }
  document.getElementById("btnRandomNudge").addEventListener("click", () => {
    sendCmd("sim_nudge_ball", { dv_mps: 0.14 }, { toast: true });
  });
  document.getElementById("btnRemoveBall").addEventListener("click", () => {
    sendCmd("sim_remove_ball", {}, { toast: true });
  });

  // 3D Camera Quick Presets
  document.querySelectorAll("#camPresetBar button[data-cam-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const preset = btn.dataset.camPreset || "default";
      document.querySelectorAll("#camPresetBar button[data-cam-preset]").forEach((b) => {
        b.classList.toggle("active", b === btn);
      });
      sendCmd("sim_camera_preset", { preset });
    });
  });

  let dragKind = null;
  let flickOriginMm = [0, 0];

  function clientToPaddleMm(clientX, clientY) {
    const r = paddleSvg.getBoundingClientRect();
    if (clientX < r.left || clientX > r.right || clientY < r.top || clientY > r.bottom) return null;
    const sx = -100 + ((clientX - r.left) / r.width) * 200;
    const sy = -100 + ((clientY - r.top) / r.height) * 218;
    return { u_mm: -sx, w_mm: -sy, sx, sy, dist: Math.hypot(sx, sy) };
  }

  function clientToWristDropMm(clientX, clientY) {
    const r = vpWrist.getBoundingClientRect();
    if (clientX < r.left || clientX > r.right || clientY < r.top || clientY > r.bottom) return null;
    const nx = (clientX - r.left) / r.width;
    const ny = (clientY - r.top) / r.height;
    const u_mm = Math.max(-55, Math.min(55, (0.5 - nx) * 145));
    const w_mm = Math.max(-55, Math.min(55, (0.24 - ny) * 185));
    return { u_mm, w_mm };
  }

  function updateDrag(cx, cy) {
    if (!dragKind) return;
    dragGhost.style.left = cx + "px";
    dragGhost.style.top = cy + "px";
    dragTooltip.style.left = cx + "px";
    dragTooltip.style.top = cy + "px";

    const p = clientToPaddleMm(cx, cy);
    const wDrop = clientToWristDropMm(cx, cy);

    if (dragKind === "dock") {
      vpWrist.classList.toggle("drop-hover", !!wDrop && !p);
      if (p && p.dist <= 74) {
        paddleSvg.classList.add("drop-active");
        dropPreview.setAttribute("visibility", "visible");
        dropRing.setAttribute("cx", p.sx.toFixed(1));
        dropRing.setAttribute("cy", p.sy.toFixed(1));
        dropDot.setAttribute("cx", p.sx.toFixed(1));
        dropDot.setAttribute("cy", p.sy.toFixed(1));
        dragTooltip.textContent = `松手放球 u=${p.u_mm >= 0 ? "+" : ""}${p.u_mm.toFixed(0)}mm, w=${p.w_mm >= 0 ? "+" : ""}${p.w_mm.toFixed(0)}mm`;
      } else if (wDrop) {
        paddleSvg.classList.remove("drop-active");
        dropPreview.setAttribute("visibility", "hidden");
        dragTooltip.textContent = `松手放球至腕摄拍面 (${wDrop.u_mm.toFixed(0)}, ${wDrop.w_mm.toFixed(0)}) mm`;
      } else {
        paddleSvg.classList.remove("drop-active");
        dropPreview.setAttribute("visibility", "hidden");
        dragTooltip.textContent = "拖到红色拍面上松手放球";
      }
    } else if (dragKind === "flick") {
      if (p && p.dist <= 82) {
        paddleSvg.classList.remove("drop-remove");
        paddleSvg.classList.add("drop-active");
        flickLine.setAttribute("visibility", "visible");
        flickLine.setAttribute("x1", (-flickOriginMm[0]).toFixed(1));
        flickLine.setAttribute("y1", (-flickOriginMm[1]).toFixed(1));
        flickLine.setAttribute("x2", p.sx.toFixed(1));
        flickLine.setAttribute("y2", p.sy.toFixed(1));
        const dvU = Math.max(-0.3, Math.min(0.3, (p.u_mm - flickOriginMm[0]) * 0.004));
        const dvW = Math.max(-0.3, Math.min(0.3, (p.w_mm - flickOriginMm[1]) * 0.004));
        dragTooltip.textContent = `松手弹拨 (${dvU >= 0 ? "+" : ""}${dvU.toFixed(2)}, ${dvW >= 0 ? "+" : ""}${dvW.toFixed(2)}) m/s`;
      } else {
        paddleSvg.classList.remove("drop-active");
        paddleSvg.classList.add("drop-remove");
        flickLine.setAttribute("visibility", "hidden");
        dragTooltip.textContent = "松手将球移出拍面（测落球即定住）";
      }
    }
  }

  dockBall.addEventListener("pointerdown", (e) => {
    const s = getLastState();
    if (!s || s.backend !== "sim") return;
    if (!s.sim_paddle_grasped) {
      showAlert("尚未持拍，请先抓取桌面球拍（或点击「🏓 快捷持拍」）再拖白球上拍。");
      return;
    }
    e.preventDefault();
    dragKind = "dock";
    dragGhost.style.display = "block";
    dragTooltip.style.display = "block";
    updateDrag(e.clientX, e.clientY);
  });

  radarBallGroup.addEventListener("pointerdown", (e) => {
    const s = getLastState();
    if (!s || s.backend !== "sim") return;
    e.preventDefault();
    e.stopPropagation();
    const bPos = s.ball_visible ? s.ball_uw_mm : s.sim_ball_gt_uw_mm;
    dragKind = "flick";
    flickOriginMm = [Number(bPos[0] || 0), Number(bPos[1] || 0)];
    dragTooltip.style.display = "block";
    updateDrag(e.clientX, e.clientY);
  });

  paddleSvg.addEventListener("pointerdown", (e) => {
    const s = getLastState();
    if (!s || s.backend !== "sim") return;
    const pt = clientToPaddleMm(e.clientX, e.clientY);
    if (!pt) return;
    e.preventDefault();
    const bPos = s.sim_has_ball ? (s.ball_visible ? s.ball_uw_mm : s.sim_ball_gt_uw_mm) : null;
    if (bPos && Math.hypot(pt.u_mm - bPos[0], pt.w_mm - bPos[1]) <= 28) {
      dragKind = "flick";
      flickOriginMm = [bPos[0], bPos[1]];
      dragTooltip.style.display = "block";
    } else {
      if (!s.sim_paddle_grasped) {
        showAlert("尚未持拍，请先抓取桌面球拍（或点击「🏓 快捷持拍」）再放白球。");
        return;
      }
      dragKind = "dock";
      dragGhost.style.display = "block";
      dragTooltip.style.display = "block";
    }
    updateDrag(e.clientX, e.clientY);
  });

  window.addEventListener("pointermove", (e) => {
    if (dragKind) updateDrag(e.clientX, e.clientY);
  });

  window.addEventListener("pointerup", (e) => {
    if (!dragKind) return;
    const kind = dragKind;
    dragKind = null;
    dragGhost.style.display = "none";
    dragTooltip.style.display = "none";
    dropPreview.setAttribute("visibility", "hidden");
    flickLine.setAttribute("visibility", "hidden");
    paddleSvg.classList.remove("drop-active", "drop-remove");
    vpWrist.classList.remove("drop-hover");

    const p = clientToPaddleMm(e.clientX, e.clientY);
    const wDrop = clientToWristDropMm(e.clientX, e.clientY);
    if (kind === "dock") {
      if (p && p.dist <= 76) {
        sendCmd("sim_drop_ball", { u_mm: p.u_mm, w_mm: p.w_mm, height_mm: getDropHeight() });
      } else if (wDrop) {
        sendCmd("sim_drop_ball", { u_mm: wDrop.u_mm, w_mm: wDrop.w_mm, height_mm: getDropHeight() });
      }
    } else if (kind === "flick") {
      if (p && p.dist <= 82) {
        const dvU = (p.u_mm - flickOriginMm[0]) * 0.004;
        const dvW = (p.w_mm - flickOriginMm[1]) * 0.004;
        if (Math.hypot(dvU, dvW) > 0.015) {
          sendCmd("sim_nudge_ball", { dv_u_mps: dvU, dv_w_mps: dvW });
        }
      } else {
        sendCmd("sim_remove_ball", {});
      }
    }
  });

  // MuJoCo 3D Viewport Orbit Controls (works in both SIM and REAL 3D Twin)
  const vpMujoco = document.getElementById("vpMujoco");
  let orbiting = false;
  let lastOx = 0;
  let lastOy = 0;
  let orbitLastSent = 0;

  vpMujoco.addEventListener("pointerdown", (e) => {
    const s = getLastState();
    if (!s || !s.connected) return;
    orbiting = true;
    lastOx = e.clientX;
    lastOy = e.clientY;
    vpMujoco.setPointerCapture(e.pointerId);
  });
  vpMujoco.addEventListener("pointermove", (e) => {
    if (!orbiting) return;
    const now = performance.now();
    if (now - orbitLastSent < 55) return;
    const dx = e.clientX - lastOx;
    const dy = e.clientY - lastOy;
    lastOx = e.clientX;
    lastOy = e.clientY;
    orbitLastSent = now;
    sendCmd("sim_camera_orbit", { d_azimuth: -dx * 0.45, d_elevation: -dy * 0.35 });
  });
  vpMujoco.addEventListener("pointerup", () => {
    orbiting = false;
  });
  vpMujoco.addEventListener("dblclick", () => {
    const s = getLastState();
    if (s && s.connected) sendCmd("sim_camera_orbit", { reset: true });
  });
  vpMujoco.addEventListener(
    "wheel",
    (e) => {
      const s = getLastState();
      if (!s || !s.connected) return;
      e.preventDefault();
      sendCmd("sim_camera_orbit", { d_distance: e.deltaY > 0 ? 0.05 : -0.05 });
    },
    { passive: false }
  );
}
