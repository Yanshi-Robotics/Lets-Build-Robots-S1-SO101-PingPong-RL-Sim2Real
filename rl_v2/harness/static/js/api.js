/** Shared HTTP client, command dispatch, alert banner, toast feedback, and formatting utilities. */

export const JOINT_SHORT = ["肩转 Pan", "肩抬 Lift", "肘屈 Elbow", "腕俯 Wrist", "腕转 Roll", "夹爪 Grip"];

export function escHtml(s) {
  return String(s == null ? "" : s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

export function fmtMMSS(sec) {
  const sTot = Math.max(0, Number(sec || 0));
  const m = Math.floor(sTot / 60);
  const s = Math.floor(sTot % 60);
  return String(m).padStart(2, "0") + ":" + String(s).padStart(2, "0");
}

export function showAlert(msg) {
  const b = document.getElementById("alertBar");
  if (!b) return;
  b.textContent = "⚠️ " + msg;
  b.style.display = "block";
}

export function hideAlert() {
  const b = document.getElementById("alertBar");
  if (!b) return;
  b.style.display = "none";
}

export function showToast(msg, kind = "info") {
  const stack = document.getElementById("toastStack");
  if (!stack || !msg) return;
  const el = document.createElement("div");
  el.className = `toast-item toast-${kind}`;
  el.textContent = msg;
  stack.appendChild(el);
  while (stack.children.length > 3) {
    stack.removeChild(stack.firstChild);
  }
  setTimeout(() => {
    el.classList.add("fade-out");
    setTimeout(() => el.remove(), 220);
  }, 2400);
}

export async function sendCmd(cmd, extra = {}, { toast = false } = {}) {
  try {
    const res = await fetch("/api/cmd", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ cmd, ...extra }),
    });
    const data = await res.json();
    if (!data.ok) {
      showAlert(data.msg || "命令被后端门控拒绝");
    } else {
      hideAlert();
      if (toast && data.msg) showToast(data.msg, "ok");
    }
    return data;
  } catch (e) {
    showAlert("通信异常: " + e);
    return { ok: false };
  }
}

export async function fetchState() {
  const res = await fetch("/api/state");
  return res.json();
}

export async function fetchRuns() {
  const res = await fetch("/api/runs");
  return res.json();
}

export async function fetchRunTelemetry(runId) {
  const res = await fetch(`/api/runs/${encodeURIComponent(runId)}/telemetry`);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

export async function saveRunNote(runId, note) {
  await fetch("/api/runs/note", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ run_id: runId, note }),
  });
}

export function reconnectStreams() {
  const ts = Date.now();
  const w = document.getElementById("imgWrist");
  const m = document.getElementById("imgMujoco");
  const t = document.getElementById("imgTop");
  if (w) w.src = "/stream/wrist?t=" + ts;
  if (m) m.src = "/stream/mujoco?t=" + ts;
  if (t) t.src = "/stream/top?t=" + ts;
}
