/** Wrist-camera real-time vision diagnostics modal (zero page height growth). */

const STATUS_META = {
  ok: { text: "光照良好", cls: "badge-active", hintCls: "" },
  no_blade: { text: "未见红胶皮", cls: "badge-idle", hintCls: "" },
  glare_risk: { text: "胶皮高光风险", cls: "badge-hold", hintCls: "warn" },
  underexposed: { text: "画面偏暗", cls: "badge-hold", hintCls: "warn" },
  overexposed: { text: "局部过曝告警", cls: "badge-real", hintCls: "bad" },
  offline: { text: "腕摄离线", cls: "badge-real", hintCls: "bad" },
};

export function initVisionPanel() {
  const btn = document.getElementById("btnToggleVisionDiag");
  const modal = document.getElementById("visionDiagModal");
  const closeBtn = document.getElementById("btnCloseVisionDiag");
  if (!btn || !modal) return;
  btn.addEventListener("click", () => {
    modal.style.display = modal.style.display === "flex" ? "none" : "flex";
  });
  if (closeBtn) {
    closeBtn.addEventListener("click", () => {
      modal.style.display = "none";
    });
  }
  modal.addEventListener("click", (e) => {
    if (e.target === modal) modal.style.display = "none";
  });
}

export function resetVisionPanelPreference() {
  const modal = document.getElementById("visionDiagModal");
  if (modal) modal.style.display = "none";
}

export function renderVisionDiagnostics(s) {
  const vd = s.vision_diag || {};
  const stKey = vd.exposure_status || "offline";
  const meta = STATUS_META[stKey] || STATUS_META.offline;

  const badge = document.getElementById("vdStatusBadge");
  if (badge) {
    badge.className = "badge " + meta.cls;
    badge.innerHTML = `<span class="dot"></span>${meta.text}`;
  }

  const redPct = Number(vd.red_mask_pct || 0).toFixed(1);
  const redPx = Number(vd.red_mask_px || 0);
  const consec = Number(vd.blade_visible_consec ?? s.blade_visible_consec ?? 0);
  const redEl = document.getElementById("vdRedPct");
  if (redEl) redEl.textContent = `${redPct}% (${redPx}px · ${consec}帧)`;

  const rPx = Number(vd.ball_radius_px || 0);
  const bScore = Number(vd.ball_score || 0);
  const ballEl = document.getElementById("vdBallStat");
  if (ballEl) {
    ballEl.textContent = rPx > 0 ? `r=${rPx.toFixed(1)}px · ${bScore.toFixed(2)}` : "未检测到白球";
  }

  const hsvEl = document.getElementById("vdBallHsv");
  if (hsvEl) {
    hsvEl.textContent =
      Array.isArray(vd.ball_hsv_mean) && vd.ball_hsv_mean.length === 3
        ? `H:${vd.ball_hsv_mean[0]} S:${vd.ball_hsv_mean[1]} V:${vd.ball_hsv_mean[2]}`
        : "--";
  }

  const expEl = document.getElementById("vdExposure");
  if (expEl) {
    const mv = Number(vd.frame_brightness_mean || 0).toFixed(0);
    const ov = Number(vd.overexposed_pct || 0).toFixed(1);
    const un = Number(vd.underexposed_pct || 0).toFixed(1);
    expEl.textContent = `V=${mv} · 过曝${ov}% · 暗${un}%`;
  }

  const hintEl = document.getElementById("vdHint");
  if (hintEl) {
    hintEl.className = "vd-hint" + (meta.hintCls ? " " + meta.hintCls : "");
    hintEl.textContent = vd.exposure_hint_zh || "等待腕部摄像头画面...";
  }
}
