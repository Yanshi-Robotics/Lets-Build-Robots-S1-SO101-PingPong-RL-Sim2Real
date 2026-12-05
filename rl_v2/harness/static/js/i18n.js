/** Zero-dependency bilingual (zh / en) UI translator persisted in localStorage. */

const STORAGE_KEY = "so101_harness_lang";

const DICT = {
  zh: {
    camDefault: "标准",
    camTop: "俯视",
    camSide: "侧视",
    visionDiagBtn: "🔬 视觉体检",
    visionDiagTitle: "🔬 腕部视觉实时体检",
    vdRedLbl: "红胶皮占比",
    vdBallLbl: "白球半径 / 分数",
    vdHsvLbl: "白球 HSV 均值",
    vdExpLbl: "亮度 / 过曝 / 暗部",
    radarTitle: "视觉球位雷达",
    motorDashTitle: "5V 电机遥测与位姿监控",
    kpiVoltLbl: "5V 最低电压",
    kpiTempLbl: "最高舵机温度",
    kpiLoadLbl: "肘部实时负载",
    kpiDutyLbl: "连续通电",
    wfSelect: "Select Mode",
    wfPrepare: "Prepare Mode",
    wfRl: "RL Mode",
    step0Title: "选择运行模式",
    simPickTitle: "SIM 仿真",
    simPickSub: "MuJoCo 3D + 模拟腕摄",
    realPickTitle: "REAL 真机",
    realPickSub: "5V 真机 + 实体腕摄",
    syscheckIdle: "请选择 SIM 或 REAL。系统将先执行只读自检，全部 PASS 并连接后自动进入 Prepare Mode。",
    btnReprobe: "🔄 重新检测",
    btnDryRun: "👁️ 只读体检",
    btnHoldTxt: "原地定住 HOLD",
    btnTeleopTxt: "启动遥操 TELEOP",
    btnQuickReady: "🏓 快捷持拍",
    btnRestDesk: "↺ REST",
    tabCart: "笛卡尔微调 & 调平",
    tabSim: "虚拟主臂滑块",
    btnLevel: "⚖️ 一键调平",
    autoRlTitle: "自动进入 RL 准入条件",
    rlPanelTitle: "RL 平衡模式（已锁定姿态）",
    dock3dTitle: "按住白球拖到左侧 3D 拍面",
    dock3dSub: "也可直接在 3D 视图中拖起已放出的白球；放球与视觉识别完全独立",
    dropHeightLbl: "放球高度",
    btnQuickDrop: "⚪ 居中放球",
    btnRandomNudge: "💨 施加扰动",
    btnRemoveBall: "✕ 移走球",
    mapperLbl: "视觉识别映射器",
    auto10Lbl: "满 10.0 s 达标后自动定住",
    btnEstopFooter: "紧急停止",
    btnStopEndFooter: "停止并结束",
    helpTitle: "❓ 使用说明与界面设置",
    replayTitle: "🎬 实验 Run 回放与 5V 遥测曲线",
  },
  en: {
    camDefault: "Std",
    camTop: "Top",
    camSide: "Side",
    visionDiagBtn: "🔬 Vision Diag",
    visionDiagTitle: "🔬 Live Wrist Vision Diagnostics",
    vdRedLbl: "Red Rubber %",
    vdBallLbl: "Ball R / Score",
    vdHsvLbl: "Ball HSV Mean",
    vdExpLbl: "Luma / Over / Dark",
    radarTitle: "Vision Ball Radar",
    motorDashTitle: "5V Motor Telemetry & Pose",
    kpiVoltLbl: "Min 5V Bus",
    kpiTempLbl: "Max Temp",
    kpiLoadLbl: "Elbow Load",
    kpiDutyLbl: "Duty Time",
    wfSelect: "Select Mode",
    wfPrepare: "Prepare Mode",
    wfRl: "RL Mode",
    step0Title: "Select Runtime Mode",
    simPickTitle: "SIM Sandbox",
    simPickSub: "MuJoCo 3D + Sim Wrist",
    realPickTitle: "REAL Robot",
    realPickSub: "5V Arm + Real Wrist",
    syscheckIdle: "Choose SIM or REAL. Read-only system preflight runs first; connecting enters Prepare Mode automatically.",
    btnReprobe: "🔄 Re-check",
    btnDryRun: "👁️ Dry-Run",
    btnHoldTxt: "HOLD Position",
    btnTeleopTxt: "Start TELEOP",
    btnQuickReady: "🏓 Quick Grasp",
    btnRestDesk: "↺ REST",
    tabCart: "Cartesian & Level",
    tabSim: "Virtual Sliders",
    btnLevel: "⚖️ Auto-Level",
    autoRlTitle: "Auto-Enter RL Readiness",
    rlPanelTitle: "RL Balance Mode (Pose Locked)",
    dock3dTitle: "Drag Ball onto Left 3D Paddle",
    dock3dSub: "Or drag the ball directly in 3D view; vision model tracks independently",
    dropHeightLbl: "Drop Height",
    btnQuickDrop: "⚪ Center Drop",
    btnRandomNudge: "💨 Perturb",
    btnRemoveBall: "✕ Remove",
    mapperLbl: "Vision Mapper",
    auto10Lbl: "Auto-HOLD at 10.0 s PASS",
    btnEstopFooter: "Emergency Stop",
    btnStopEndFooter: "Stop & Finish",
    helpTitle: "❓ Usage Guide & Settings",
    replayTitle: "🎬 Run Replay & 5V Telemetry Curves",
  },
};

let currentLang = "zh";
try {
  const saved = localStorage.getItem(STORAGE_KEY);
  if (saved === "zh" || saved === "en") currentLang = saved;
} catch (_) {}

export function getLang() {
  return currentLang;
}

export function t(key) {
  return (DICT[currentLang] && DICT[currentLang][key]) || DICT.zh[key] || key;
}

export function applyStaticTranslations() {
  document.documentElement.lang = currentLang === "en" ? "en" : "zh-CN";
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const k = el.getAttribute("data-i18n");
    if (k) el.textContent = t(k);
  });
  const langBtn = document.getElementById("langBtn");
  if (langBtn) langBtn.textContent = currentLang === "zh" ? "EN" : "中文";
}

export function toggleLang() {
  currentLang = currentLang === "zh" ? "en" : "zh";
  try {
    localStorage.setItem(STORAGE_KEY, currentLang);
  } catch (_) {}
  applyStaticTranslations();
  return currentLang;
}
