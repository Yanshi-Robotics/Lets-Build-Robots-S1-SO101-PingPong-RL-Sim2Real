/** Real-time wrist-camera vision diagnostics panel (auto-open in REAL / Dry-Run, toggleable in SIM). */

let userExplicitToggle = null;

const STATUS_META = {
  ok: { text: "光照良好", cls: "badge-active", hintCls: "" },
  no_blade: { text: "未见红胶皮", cls: "badge-idle", hintCls: "" },
  glare_risk: { text: "胶皮高光风险", cls: "badge-hold", hintCls: "warn" },
  underexposed: { text: "画面偏暗", cls: "badge-hold", hintCls: "warn" },
  overexposed: { text: "局部过曝告警", cls: "badge-real", hintCls: "bad" },
  offline: { text: "腕摄离线/断流", cls: "badge-real", hintCls: "bad" },
};

export function initVisionPanel() {
  const btn = document.getElementById("btnToggleVisionDiag");
  if (!btn) return;
  btn.addEventListener("click", () => {
    const box = document.getElementById("visionDiagBox");
    if (!box) return;
    const nextOpen = box.style.display === "none";
    userExplicitToggle = nextOpen;
    box.style.display = nextOpen ? "block" : "none";
  });
}

export function resetVisionPanelPreference() {
  userExplicitToggle = null;
}

export function renderVisionDiagnostics(s) {
  const box = document.getElementById("visionDiagBox");
  if (!box) return;

  const isReal = s.backend === "real";
  const shouldShow = userExplicitToggle !== null ? userExplicitToggle : isReal;
  box.style.display = shouldShow ? "block" : "none";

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
  if (redEl) {
    redEl.textContent = `${redPct}% (${redPx}px · 连续${consec}帧)`;
  }

  const rPx = Number(vd.ball_radius_px || 0);
  const bScore = Number(vd.ball_score || 0);
  const ballEl = document.getElementById("vdBallStat");
  if (ballEl) {
    ballEl.textContent = rPx > 0 ? `r=${rPx.toFixed(1)}px · score ${bScore.toFixed(2)}` : "未检测到白球";
  }

  const hsvEl = document.getElementById("vdBallHsv");
  if (hsvEl) {
    if (Array.isArray(vd.ball_hsv_mean) && vd.ball_hsv_mean.length === 3) {
      hsvEl.textContent = `H:${vd.ball_hsv_mean[0]} S:${vd.ball_hsv_mean[1]} V:${vd.ball_hsv_mean[2]}`;
    } else {
      hsvEl.textContent = "--";
    }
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
    hintEl.className = "vision-diag-hint" + (meta.hintCls ? " " + meta.hintCls : "");
    hintEl.textContent = vd.exposure_hint_zh || "等待腕部摄像头画面...";
  }
}
