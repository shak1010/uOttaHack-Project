import React, { useEffect, useMemo, useRef, useState } from "react";

// Simple className helper to avoid red squiggles from template literals
function cn(...classes) {
  return classes.filter(Boolean).join(" ");
}

/**
 * Ultimate Posture Watcher (single-file React page)
 * - Webcam posture detection using MediaPipe Pose Landmarker (in-browser WASM)
 * - Computes angles (neck/torso) + simple heuristics to flag bad posture
 * - Beeps with a user-configurable cooldown delay
 * - Optional hook to call a Gemini-backed API endpoint (server-side proxy) with angle + pose summary
 *
 * IMPORTANT NOTES
 * 1) This runs entirely in the browser (no installs) BUT it needs HTTPS (or localhost) for camera permissions.
 * 2) Do NOT put your Gemini API key in the browser. Use the server proxy snippet at the bottom.
 * 3) MediaPipe model files are fetched from a CDN; ensure your environment can access them.
 */

// ---------- Math helpers ----------
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));

function dist(a, b) {
  if (!a || !b) return 0;
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  return Math.hypot(dx, dy);
}

function angleAtPoint(a, b, c) {
  // angle ABC in degrees at b
  if (!a || !b || !c) return 0;
  const abx = a.x - b.x;
  const aby = a.y - b.y;
  const cbx = c.x - b.x;
  const cby = c.y - b.y;
  const dot = abx * cbx + aby * cby;
  const mag1 = Math.hypot(abx, aby);
  const mag2 = Math.hypot(cbx, cby);
  if (mag1 === 0 || mag2 === 0) return 0;
  const cos = clamp(dot / (mag1 * mag2), -1, 1);
  return (Math.acos(cos) * 180) / Math.PI;
}

function vecAngleDeg(vx, vy) {
  // angle of vector relative to +x axis in degrees
  return (Math.atan2(vy, vx) * 180) / Math.PI;
}

function format(n, digits = 1) {
  if (Number.isNaN(n)) return "--";
  return n.toFixed(digits);
}

// ---------- Audio beep ----------
function useBeep() {
  const ctxRef = useRef(null);

  const beep = (frequency = 880, durationMs = 120, volume = 0.08) => {
    try {
      if (!ctxRef.current) {
        const AC = window.AudioContext || window.webkitAudioContext;
        ctxRef.current = new AC();
      }
      const ctx = ctxRef.current;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "sine";
      osc.frequency.value = frequency;
      gain.gain.value = volume;
      osc.connect(gain);
      gain.connect(ctx.destination);
      const now = ctx.currentTime;
      osc.start(now);
      osc.stop(now + durationMs / 1000);
    } catch {
      // Some browsers block audio until user gesture; UI includes a Test Beep button.
    }
  };

  return { beep };
}

// ---------- MediaPipe PoseLandmarker loader ----------
async function loadPoseLandmarker() {
  // Lazy-import MediaPipe Tasks Vision from CDN.
  // If you prefer npm, replace this with: import { FilesetResolver, PoseLandmarker } from '@mediapipe/tasks-vision'
  const mod = await import("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14");
  const { FilesetResolver, PoseLandmarker } = mod;

  const fileset = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
  );

  const landmarker = await PoseLandmarker.createFromOptions(fileset, {
    baseOptions: {
      // Full model = better accuracy but heavier. For posture, full is worth it.
      modelAssetPath:
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
      delegate: "GPU",
    },
    runningMode: "VIDEO",
    numPoses: 1,
  });

  return landmarker;
}

// Landmark indices (MediaPipe Pose)
const LM = {
  NOSE: 0,
  LEFT_SHOULDER: 11,
  RIGHT_SHOULDER: 12,
  LEFT_ELBOW: 13,
  RIGHT_ELBOW: 14,
  LEFT_WRIST: 15,
  RIGHT_WRIST: 16,
  LEFT_HIP: 23,
  RIGHT_HIP: 24,
};

function pickSide(landmarks) {
  // Choose the side that is more visible (higher average visibility).
  // MediaPipe tasks gives visibility per landmark.
  const ls = landmarks[LM.LEFT_SHOULDER];
  const rs = landmarks[LM.RIGHT_SHOULDER];
  const lh = landmarks[LM.LEFT_HIP];
  const rh = landmarks[LM.RIGHT_HIP];
  const leftScore = (ls?.visibility ?? 0) + (lh?.visibility ?? 0);
  const rightScore = (rs?.visibility ?? 0) + (rh?.visibility ?? 0);
  return leftScore >= rightScore ? "left" : "right";
}

function postureMetrics(landmarks) {
  // Return a compact set of metrics for posture.
  // We use normalized coordinates (0..1). Convert to a coordinate system where y grows down.

  if (!landmarks || landmarks.length < 25) {
    return {
      ok: false,
      reason: "No pose",
      neckAngle: 0,
      torsoLean: 0,
      headForwardRatio: 0,
      torsoLen: 0,
      side: "left",
      confidence: 0,
    };
  }

  const side = pickSide(landmarks);

  const shoulder = side === "left" ? landmarks[LM.LEFT_SHOULDER] : landmarks[LM.RIGHT_SHOULDER];
  const hip = side === "left" ? landmarks[LM.LEFT_HIP] : landmarks[LM.RIGHT_HIP];
  const nose = landmarks[LM.NOSE];
  const otherShoulder = side === "left" ? landmarks[LM.RIGHT_SHOULDER] : landmarks[LM.LEFT_SHOULDER];

  const conf = Math.min(
    shoulder?.visibility ?? 0,
    hip?.visibility ?? 0,
    nose?.visibility ?? 0,
    otherShoulder?.visibility ?? 0
  );

  // Neck line: shoulder -> nose. Angle relative to vertical (up direction).
  // Vertical reference vector is (0, -1) (up). Our vector is from shoulder to nose.
  const vx = (nose.x - shoulder.x);
  const vy = (nose.y - shoulder.y);
  // angle vs vertical: angle between v and (0,-1)
  const neckAngle = (() => {
    const dot = vx * 0 + vy * -1;
    const mag = Math.hypot(vx, vy);
    if (!mag) return 0;
    const cos = clamp(dot / mag, -1, 1);
    return (Math.acos(cos) * 180) / Math.PI; // 0 = perfectly vertical (nose above shoulder), larger = forward head / slouch
  })();

  // Torso lean: hip -> shoulder angle vs vertical.
  const tvx = (shoulder.x - hip.x);
  const tvy = (shoulder.y - hip.y);
  const torsoLean = (() => {
    const dot = tvx * 0 + tvy * -1;
    const mag = Math.hypot(tvx, tvy);
    if (!mag) return 0;
    const cos = clamp(dot / mag, -1, 1);
    return (Math.acos(cos) * 180) / Math.PI; // 0 = upright, larger = leaning forward
  })();

  // Head forward ratio: horizontal offset of nose relative to shoulder, normalized by shoulder-hip length.
  const torsoLen = Math.max(1e-6, dist(shoulder, hip));
  const shoulderSpan = Math.max(1e-6, dist(landmarks[LM.LEFT_SHOULDER], landmarks[LM.RIGHT_SHOULDER]));
  const headForwardRatio = Math.abs(nose.x - shoulder.x) / torsoLen;

  return {
    ok: true,
    reason: "ok",
    neckAngle,
    torsoLean,
    headForwardRatio,
    torsoLen,
    shoulderSpan,
    side,
    confidence: conf,
  };
}

function getThresholds(cfg) {
  return {
    neck: cfg.neckAngleDeg,
    torso: cfg.torsoLeanDeg,
    head: cfg.headForwardRatio,
  };
}

function classifyPosture(m, cfg) {
  // Heuristic posture classifier.
  // - neckAngle: 0 = head stacked; > threshold means forward head
  // - torsoLean: 0 = upright; > threshold means slouch/lean
  // - headForwardRatio adds robustness across camera distance.
  if (!m.ok) return { isBad: false, label: "No pose", score: 0 };
  if (m.confidence < cfg.lowConfidenceThreshold) {
    return { isBad: false, label: "Low confidence", score: 0 };
  }
  if (m.confidence < cfg.minConfidence) {
    return { isBad: false, label: "Tracking", score: 0 };
  }

  const thresholds = getThresholds(cfg);

  const neckBad = m.neckAngle > thresholds.neck;
  const torsoBad = cfg.useTorsoLean ? m.torsoLean > thresholds.torso : false;
  const headBad = m.headForwardRatio > thresholds.head;

  const score =
    (neckBad ? 0.45 : 0) +
    (torsoBad ? 0.35 : 0) +
    (headBad ? 0.2 : 0);

  const isBad = score >= cfg.badScoreThreshold;

  let label = "Good posture";
  if (isBad) {
    const parts = [];
    if (neckBad) parts.push("Forward head");
    if (torsoBad) parts.push("Leaning/slouching");
    if (headBad) parts.push("Head offset");
    label = parts.length ? parts.join(" + ") : "Bad posture";
  }

  return { isBad, label, score };
}

function isInTargetPosture(m, cfg) {
  if (!m.ok || m.confidence < cfg.minConfidence) return false;
  const thresholds = getThresholds(cfg);
  return (
    m.neckAngle <= thresholds.neck &&
    (cfg.useTorsoLean ? m.torsoLean <= thresholds.torso : true) &&
    m.headForwardRatio <= thresholds.head
  );
}

async function callGeminiProxy({ endpoint, apiKey, angles, postureLabel, rawPoseSummary }) {
  const res = await fetch(endpoint, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...(apiKey ? { "Authorization": `Bearer ${apiKey}` } : {}),
    },
    body: JSON.stringify({
      angles,
      postureLabel,
      rawPoseSummary,
      ts: Date.now(),
    }),
  });

  if (!res.ok) {
    let details = "";
    try {
      details = await res.text();
    } catch {}
    throw new Error(`Gemini proxy failed: ${res.status}${details ? " - " + details : ""}`);
  }

  return await res.json();
}

export default function PostureWatcherApp() {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const rafRef = useRef(null);
  const landmarkerRef = useRef(null);
  const lastBeepAtRef = useRef(0);
  const lastGeminiAtRef = useRef(0);
  const lastGoodAtRef = useRef(0);
  const configRef = useRef(null);

  const { beep } = useBeep();

  const [status, setStatus] = useState("Idle");
  const [running, setRunning] = useState(false);
  const [useOverlay, setUseOverlay] = useState(true);
  const [mirror, setMirror] = useState(true);

  const [metrics, setMetrics] = useState({
    ok: false,
    reason: "Idle",
    neckAngle: 0,
    torsoLean: 0,
    headForwardRatio: 0,
    torsoLen: 0,
    shoulderSpan: 0,
    side: "left",
    confidence: 0,
  });

  const [posture, setPosture] = useState({ isBad: false, label: "Idle", score: 0 });

  const [cfg, setCfg] = useState({
    // detection thresholds
    neckAngleDeg: 28,
    torsoLeanDeg: 16,
    headForwardRatio: 0.5,
    badScoreThreshold: 0.45,
    minConfidence: 0,
    lowConfidenceThreshold: 0,
    minShoulderSpan: 0.1,
    maxShoulderSpan: 0.5,
    useTorsoLean: false,

    // beeps
    beepEnabled: true,
    beepCooldownMs: 2200,
    beepFrequency: 880,
    beepDurationMs: 140,
    badHoldMs: 450,
    beepOnLowConfidence: true,

    // gemini hook
    geminiEnabled: false,
    geminiEndpoint: "/api/gemini",
    geminiCooldownMs: 6000,
    geminiApiKey: "",

  });

  const [geminiReply, setGeminiReply] = useState(null);
  const [log, setLog] = useState([]);

  const config = useMemo(() => cfg, [cfg]);

  useEffect(() => {
    configRef.current = config;
  }, [config]);


  const pushLog = (msg) => {
    setLog((prev) => {
      const next = [{ t: new Date().toLocaleTimeString(), msg }, ...prev];
      return next.slice(0, 12);
    });
  };

  // Start camera
  const startCamera = async () => {
    setStatus("Requesting camera...");
    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: "user",
        width: { ideal: 1280 },
        height: { ideal: 720 },
      },
      audio: false,
    });
    if (!videoRef.current) return;
    videoRef.current.srcObject = stream;
    await videoRef.current.play();
    setStatus("Camera ready");
  };

  const stopCamera = () => {
    const v = videoRef.current;
    if (!v) return;
    const s = v.srcObject;
    if (s && typeof s.getTracks === "function") {
      s.getTracks().forEach((t) => t.stop());
    }
    v.srcObject = null;
  };

  const drawOverlay = (landmarks) => {
    const c = canvasRef.current;
    const v = videoRef.current;
    if (!c || !v) return;

    const ctx = c.getContext("2d");
    if (!ctx) return;

    // match canvas to video dimensions
    const w = v.videoWidth;
    const h = v.videoHeight;
    if (!w || !h) return;
    if (c.width !== w) c.width = w;
    if (c.height !== h) c.height = h;

    ctx.clearRect(0, 0, w, h);
    if (!useOverlay || !landmarks) return;

    // Helper to map normalized coords -> pixels
    const px = (p) => ({ x: p.x * w, y: p.y * h });

    const pts = {
      nose: landmarks[LM.NOSE],
      ls: landmarks[LM.LEFT_SHOULDER],
      rs: landmarks[LM.RIGHT_SHOULDER],
      lh: landmarks[LM.LEFT_HIP],
      rh: landmarks[LM.RIGHT_HIP],
    };

    // Shrink the torso box horizontally so it feels tighter while sitting.
    const boxScaleX = 0.65;
    const shoulderMid = {
      x: (pts.ls?.x ?? 0) * 0.5 + (pts.rs?.x ?? 0) * 0.5,
      y: (pts.ls?.y ?? 0) * 0.5 + (pts.rs?.y ?? 0) * 0.5,
    };
    const hipMid = {
      x: (pts.lh?.x ?? 0) * 0.5 + (pts.rh?.x ?? 0) * 0.5,
      y: (pts.lh?.y ?? 0) * 0.5 + (pts.rh?.y ?? 0) * 0.5,
    };
    const shrinkX = (p, mid) =>
      p ? { ...p, x: mid.x + (p.x - mid.x) * boxScaleX } : p;
    pts.ls = shrinkX(pts.ls, shoulderMid);
    pts.rs = shrinkX(pts.rs, shoulderMid);
    pts.lh = shrinkX(pts.lh, hipMid);
    pts.rh = shrinkX(pts.rh, hipMid);

    // Clamp the bottom of the box to chest-to-mid-stomach (upper body only).
    const stomachY = shoulderMid.y + (hipMid.y - shoulderMid.y) * 0.55;
    if (pts.lh) pts.lh = { ...pts.lh, y: stomachY };
    if (pts.rh) pts.rh = { ...pts.rh, y: stomachY };

    // Draw key points
    const drawPoint = (p) => {
      if (!p) return;
      const { x, y } = px(p);
      ctx.beginPath();
      ctx.arc(x, y, 5, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(255,255,255,0.9)";
      ctx.fill();
    };

    const drawLine = (a, b) => {
      if (!a || !b) return;
      const A = px(a);
      const B = px(b);
      ctx.beginPath();
      ctx.moveTo(A.x, A.y);
      ctx.lineTo(B.x, B.y);
      ctx.lineWidth = 3;
      ctx.strokeStyle = "rgba(255,255,255,0.8)";
      ctx.stroke();
    };

    drawLine(pts.ls, pts.rs);
    drawLine(pts.lh, pts.rh);
    drawLine(pts.ls, pts.lh);
    drawLine(pts.rs, pts.rh);
    drawLine(pts.nose, pts.ls);
    drawLine(pts.nose, pts.rs);

    Object.values(pts).forEach(drawPoint);

    // Heads-up text
    ctx.font = "16px ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto";
    ctx.fillStyle = "rgba(0,0,0,0.55)";
    ctx.fillRect(10, 10, 310, 86);
    ctx.fillStyle = "white";
    ctx.fillText(`Neck angle: ${format(metrics.neckAngle)} deg`, 20, 34);
    ctx.fillText(`Torso lean: ${format(metrics.torsoLean)} deg`, 20, 56);
    ctx.fillText(`Head offset: ${format(metrics.headForwardRatio, 2)}`, 20, 78);
  };

  const tick = async () => {
    const v = videoRef.current;
    const landmarker = landmarkerRef.current;
    if (!v || !landmarker) return;

    const w = v.videoWidth;
    const h = v.videoHeight;
    if (!w || !h) {
      rafRef.current = requestAnimationFrame(tick);
      return;
    }

    const nowMs = performance.now();

    const result = landmarker.detectForVideo(v, nowMs);
    const landmarks = result?.landmarks?.[0] || null;

    const m = postureMetrics(landmarks);
    const runtimeConfig = configRef.current || config;
    const cls = classifyPosture(m, runtimeConfig);

    setMetrics(m);
    setPosture(cls);
    drawOverlay(landmarks);

    // Beep logic with cooldown + grace period
    const now = Date.now();
    const inTarget = isInTargetPosture(m, runtimeConfig);
    const outOfPosture = m.ok && (inTarget ? false : m.confidence >= runtimeConfig.minConfidence || runtimeConfig.beepOnLowConfidence);

    if (!outOfPosture) {
      lastGoodAtRef.current = now;
    }

    const stableBad = outOfPosture && now - lastGoodAtRef.current > runtimeConfig.badHoldMs;

    if (stableBad && runtimeConfig.beepEnabled) {
      if (now - lastBeepAtRef.current > runtimeConfig.beepCooldownMs) {
        lastBeepAtRef.current = now;
        beep(runtimeConfig.beepFrequency, runtimeConfig.beepDurationMs);
        pushLog(`Beep: ${cls.label} (score ${format(cls.score, 2)})`);
      }
    }

    // Gemini hook (optional)
    if (stableBad && runtimeConfig.geminiEnabled) {
      if (now - lastGeminiAtRef.current > runtimeConfig.geminiCooldownMs) {
        lastGeminiAtRef.current = now;
        const angles = {
          neckAngleDeg: m.neckAngle,
          torsoLeanDeg: m.torsoLean,
          headForwardRatio: m.headForwardRatio,
          confidence: m.confidence,
          side: m.side,
        };

        // Keep this minimal + privacy-friendly: do NOT send images/video by default.
        const rawPoseSummary = {
          note: "Numeric posture summary only (no video frames).",
          camera: {
            mirrored: mirror,
            resolution: { w, h },
          },
        };

        try {
          setStatus("Calling Gemini...");
          const reply = await callGeminiProxy({
            endpoint: runtimeConfig.geminiEndpoint,
            apiKey: runtimeConfig.geminiApiKey,
            angles,
            postureLabel: cls.label,
            rawPoseSummary,
          });
          setGeminiReply(reply);
          pushLog("Gemini: received response");
          setStatus("Running");
        } catch (e) {
          pushLog(`Gemini error: ${String(e?.message || e)}`);
          setStatus("Running");
        }
      }
    }

    rafRef.current = requestAnimationFrame(tick);
  };

  const start = async () => {
    try {
      if (!cfg.geminiApiKey) {
        const inputKey = window.prompt("Enter your Gemini API key (optional). Leave blank to skip.");
        if (inputKey && inputKey.trim()) {
          setCfg((c) => ({ ...c, geminiApiKey: inputKey.trim(), geminiEnabled: true }));
          pushLog("Gemini key set for this session");
        }
      }

      setStatus("Loading pose model...");
      pushLog("Loading MediaPipe PoseLandmarker...");
      const landmarker = await loadPoseLandmarker();
      landmarkerRef.current = landmarker;
      pushLog("PoseLandmarker loaded");

      await startCamera();

      setRunning(true);
      setStatus("Running");
      lastBeepAtRef.current = 0;
      lastGeminiAtRef.current = 0;
      lastGoodAtRef.current = Date.now();

      rafRef.current = requestAnimationFrame(tick);
    } catch (e) {
      setStatus(`Error: ${String(e?.message || e)}`);
      pushLog(`Start error: ${String(e?.message || e)}`);
    }
  };

  const stop = () => {
    setRunning(false);
    setStatus("Stopped");
    if (rafRef.current) cancelAnimationFrame(rafRef.current);
    rafRef.current = null;
    drawOverlay(null);
    stopCamera();
  };

  useEffect(() => {
    return () => {
      try {
        stop();
        landmarkerRef.current?.close?.();
      } catch {
        // ignore
      }
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const thresholds = getThresholds(cfg);
  const isInTarget = isInTargetPosture(metrics, cfg);
  const distanceHint = (() => {
    if (!metrics.ok) return "No pose";
    if (metrics.confidence < cfg.lowConfidenceThreshold) return "Low confidence";
    if (metrics.confidence < cfg.minConfidence) return "Tracking unstable";
    if (metrics.shoulderSpan < cfg.minShoulderSpan) return "Move closer";
    if (metrics.shoulderSpan > cfg.maxShoulderSpan) return "Move farther";
    return "Distance good";
  })();
  const guidanceText = (() => {
    if (!metrics.ok) return "No pose detected. Face the camera and keep your shoulders visible.";
    if (metrics.confidence < cfg.lowConfidenceThreshold) {
      return "Low confidence. Improve lighting, face the camera, and keep your shoulders visible.";
    }
    if (metrics.confidence < cfg.minConfidence) {
      return "Tracking unstable. Hold still or improve lighting for better measurements.";
    }
    if (metrics.shoulderSpan < cfg.minShoulderSpan) {
      return "Move closer so your shoulders fill more of the frame.";
    }
    if (metrics.shoulderSpan > cfg.maxShoulderSpan) {
      return "Move farther so your shoulders fit in the frame.";
    }
    if (!isInTarget) return "Adjust posture: stack head over shoulders and sit tall.";
    return "";
  })();
  const postureColor = isInTarget ? "bg-teal-500" : "bg-rose-500";

  return (
    <div className="min-h-screen text-slate-100">
      <div className="mx-auto max-w-6xl px-5 py-10">
        <div className="glass noise rounded-[28px] p-6 sm:p-8">
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <p className="text-xs uppercase tracking-[0.3em] text-teal-200/80">Live posture coach</p>
              <h1 className="mt-2 text-3xl font-semibold tracking-tight sm:text-4xl">
                Ultimate <span className="font-accent text-teal-200">Posture Watcher</span>
              </h1>
              <p className="mt-2 max-w-xl text-sm text-slate-300">
                Webcam posture detection with angle tracking, audible cues, and optional Gemini coaching. Video never leaves
                your device.
              </p>
            </div>
            <div className="flex flex-wrap gap-2">
              {!running ? (
                <button
                  onClick={start}
                  className="rounded-full bg-teal-300 px-5 py-2 text-sm font-semibold text-slate-950 shadow-glow transition hover:translate-y-[-1px]"
                >
                  Start session
                </button>
              ) : (
                <button
                  onClick={stop}
                  className="rounded-full bg-slate-800 px-5 py-2 text-sm font-semibold text-white transition hover:bg-slate-700"
                >
                  Stop session
                </button>
              )}
              <button
                onClick={() => beep(cfg.beepFrequency, cfg.beepDurationMs)}
                className="rounded-full border border-slate-600/70 px-5 py-2 text-sm font-semibold text-white transition hover:border-teal-200/80 hover:text-teal-100"
                title="Browsers often require a user gesture before audio can play"
              >
                Test beep
              </button>
            </div>
          </div>

          <div className="mt-4 flex flex-wrap items-center gap-3 text-xs text-slate-300">
            <div className="flex items-center gap-2">
              <span className={`inline-flex h-2.5 w-2.5 rounded-full ${running ? "bg-teal-400" : "bg-slate-500"}`} />
              <span>{status}</span>
            </div>
            <div
              className={cn(
                "rounded-full border px-3 py-1",
                isInTarget ? "border-teal-400/60 text-teal-200" : "border-rose-400/60 text-rose-200"
              )}
            >
              {isInTarget ? "On target posture" : "Out of posture"}
            </div>
            <div className="rounded-full border border-slate-600/60 px-3 py-1 text-slate-200">
              {distanceHint}
            </div>
          </div>
          {guidanceText ? (
            <div className="mt-3 rounded-2xl border border-rose-400/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-100">
              {guidanceText}
            </div>
          ) : null}
        </div>

        <div className="mt-6 grid grid-cols-1 gap-4 lg:grid-cols-3">
          {/* Video card */}
          <div className="lg:col-span-2">
            <div className="glass noise rounded-[28px] p-4 shadow-lg sm:p-6">
              <div className="flex items-center justify-between gap-3">
                <div className="flex items-center gap-2">
                  <span className={`inline-flex h-3 w-3 rounded-full ${running ? "bg-teal-400" : "bg-slate-500"}`} />
                  <span className="text-sm text-slate-200">{status}</span>
                </div>
                <div className="flex items-center gap-3 text-xs text-slate-200">
                  <label className="flex items-center gap-2">
                    <input type="checkbox" checked={useOverlay} onChange={(e) => setUseOverlay(e.target.checked)} />
                    Overlay
                  </label>
                  <label className="flex items-center gap-2">
                    <input type="checkbox" checked={mirror} onChange={(e) => setMirror(e.target.checked)} />
                    Mirror
                  </label>
                </div>
              </div>

              <div
                className={cn(
                  "mt-4 relative overflow-hidden rounded-2xl bg-slate-950 ring-2 transition",
                  isInTarget ? "ring-teal-400/70 shadow-glow" : "ring-rose-400/70"
                )}
              >
                <video
                  ref={videoRef}
                  className={`block w-full ${mirror ? "-scale-x-100" : ""}`}
                  playsInline
                  muted
                  autoPlay
                />
                <canvas
                  ref={canvasRef}
                  className={`pointer-events-none absolute inset-0 h-full w-full ${mirror ? "-scale-x-100" : ""}`}
                />

                <div className="absolute left-3 top-3">
                  <span className={`inline-flex items-center rounded-full px-3 py-1 text-xs font-medium ${postureColor}`}>
                    {posture.label}
                  </span>
                </div>
              </div>

              <div className="mt-4 grid grid-cols-3 gap-2">
                <Stat
                  label="Neck angle"
                  value={`${format(metrics.neckAngle)} deg`}
                  sub={`Target <= ${format(thresholds.neck)} deg`}
                />
                <Stat
                  label="Torso lean"
                  value={`${format(metrics.torsoLean)} deg`}
                  sub={`Target <= ${format(thresholds.torso)} deg`}
                />
                <Stat
                  label="Head offset"
                  value={format(metrics.headForwardRatio, 2)}
                  sub={`Target <= ${format(thresholds.head, 2)}`}
                />
              </div>
            </div>
          </div>

          {/* Controls card */}
          <div className="lg:col-span-1">
            <div className="glass noise rounded-[28px] p-4 shadow-lg sm:p-6">
              <h2 className="text-sm font-semibold text-slate-200">Controls</h2>

              <div className="mt-3 space-y-4">
                <Section title="Posture thresholds (universal)">
                  <Slider
                    label="Neck angle (deg)"
                    value={cfg.neckAngleDeg}
                    min={5}
                    max={40}
                    step={1}
                    onChange={(v) => setCfg((c) => ({ ...c, neckAngleDeg: v }))}
                  />
                  <Slider
                    label="Torso lean (deg)"
                    value={cfg.torsoLeanDeg}
                    min={5}
                    max={35}
                    step={1}
                    onChange={(v) => setCfg((c) => ({ ...c, torsoLeanDeg: v }))}
                  />
                  <Slider
                    label="Head offset ratio"
                    value={cfg.headForwardRatio}
                    min={0.15}
                    max={0.8}
                    step={0.01}
                    onChange={(v) => setCfg((c) => ({ ...c, headForwardRatio: v }))}
                  />
                  <Slider
                    label="Min confidence"
                    value={cfg.minConfidence}
                    min={0.2}
                    max={0.95}
                    step={0.01}
                    onChange={(v) => setCfg((c) => ({ ...c, minConfidence: v }))}
                  />
                </Section>

                <Section title="Beeps">
                  <Toggle
                    label="Enable beeps"
                    checked={cfg.beepEnabled}
                    onChange={(x) => setCfg((c) => ({ ...c, beepEnabled: x }))}
                  />
                  <Toggle
                    label="Beep on low confidence"
                    checked={cfg.beepOnLowConfidence}
                    onChange={(x) => setCfg((c) => ({ ...c, beepOnLowConfidence: x }))}
                  />
                  <Slider
                    label="Bad posture hold (ms)"
                    value={cfg.badHoldMs}
                    min={150}
                    max={1500}
                    step={50}
                    onChange={(v) => setCfg((c) => ({ ...c, badHoldMs: v }))}
                  />
                  <Slider
                    label="Beep delay (ms)"
                    value={cfg.beepCooldownMs}
                    min={300}
                    max={15000}
                    step={100}
                    onChange={(v) => setCfg((c) => ({ ...c, beepCooldownMs: v }))}
                  />
                  <Slider
                    label="Frequency (Hz)"
                    value={cfg.beepFrequency}
                    min={220}
                    max={1400}
                    step={10}
                    onChange={(v) => setCfg((c) => ({ ...c, beepFrequency: v }))}
                  />
                  <Slider
                    label="Duration (ms)"
                    value={cfg.beepDurationMs}
                    min={40}
                    max={400}
                    step={10}
                    onChange={(v) => setCfg((c) => ({ ...c, beepDurationMs: v }))}
                  />
                </Section>

                <Section title="Gemini API hook (optional)">
                  <Toggle
                    label="Enable Gemini calls"
                    checked={cfg.geminiEnabled}
                    onChange={(x) => setCfg((c) => ({ ...c, geminiEnabled: x }))}
                  />
                  <div className="space-y-2">
                    <label className="block text-xs text-slate-400">Proxy endpoint</label>
                    <input
                      value={cfg.geminiEndpoint}
                      onChange={(e) => setCfg((c) => ({ ...c, geminiEndpoint: e.target.value }))}
                      className="w-full rounded-xl bg-slate-950 px-3 py-2 text-sm text-slate-100 outline-none ring-1 ring-white/10 focus:ring-2 focus:ring-teal-300/50"
                      placeholder="/api/gemini"
                    />
                    <Slider
                      label="Gemini cooldown (ms)"
                      value={cfg.geminiCooldownMs}
                      min={1000}
                      max={60000}
                      step={500}
                      onChange={(v) => setCfg((c) => ({ ...c, geminiCooldownMs: v }))}
                    />
                    <p className="text-xs text-slate-400">
                      This demo only sends numeric posture data (angles + confidence). If you want Gemini to analyze images,
                      do it carefully and ask for explicit permission.
                    </p>
                  </div>

                  {geminiReply ? (
                    <div className="mt-2 rounded-2xl border border-white/10 bg-slate-950 p-3 text-xs text-slate-200">
                      <div className="font-semibold text-slate-300">Last Gemini response</div>
                      <pre className="mt-2 whitespace-pre-wrap break-words text-slate-200">
                        {JSON.stringify(geminiReply, null, 2)}
                      </pre>
                    </div>
                  ) : null}
                </Section>

                <Section title="Log">
                  <div className="rounded-2xl border border-white/10 bg-slate-950/70 p-3">
                    <div className="space-y-2">
                      {log.length === 0 ? (
                        <div className="text-xs text-slate-400">No events yet.</div>
                      ) : (
                        log.map((x, i) => (
                          <div key={i} className="text-xs text-slate-300">
                            <span className="text-slate-500">[{x.t}]</span> {x.msg}
                          </div>
                        ))
                      )}
                    </div>
                  </div>
                </Section>
              </div>
            </div>
          </div>
        </div>

        <div className="glass noise mt-6 rounded-[28px] p-4 text-sm text-slate-200 shadow-lg sm:p-6">
          <h3 className="font-semibold text-slate-100">How the detection works (so it stays stable)</h3>
          <ul className="mt-2 list-disc space-y-1 pl-5 text-slate-200">
            <li>
              We compute <b>neck angle</b> (shoulder -> nose vs vertical) + <b>torso lean</b> (hip -> shoulder vs vertical).
            </li>
            <li>
              We also compute a <b>head offset ratio</b> so it still works when you sit closer/farther from the camera.
            </li>
            <li>
              We require a minimum landmark confidence and a short stability window before beeping to avoid false alarms.
            </li>
          </ul>
        </div>

        <div className="glass noise mt-6 rounded-[28px] p-4 text-sm text-slate-200 shadow-lg sm:p-6">
          <h3 className="font-semibold text-slate-100">Server proxy (Gemini) - paste into your backend</h3>
          <p className="mt-2 text-slate-200">
            Don't put your Gemini key in the browser. Use a tiny server endpoint that receives the posture angles and calls
            Gemini securely.
          </p>
          <pre className="mt-3 overflow-auto rounded-2xl bg-slate-950 p-3 text-xs text-slate-100 ring-1 ring-white/10">
{`// Node/Express example (server.js)
// npm i express cors
import express from 'express';

const app = express();
app.use(express.json({ limit: '1mb' }));

// Put your key in an environment variable (never commit it)
const GEMINI_API_KEY = process.env.GEMINI_API_KEY;

// This route is what the front-end calls (cfg.geminiEndpoint)
app.post('/api/gemini', async (req, res) => {
  try {
    const { angles, postureLabel } = req.body;

    // Build a simple prompt (numeric posture only)
    const prompt = 'You are a posture coach. Based on these metrics, give 1 short tip.\\n\\n' +
      'Label: ' + postureLabel + '\\n' +
      'NeckAngleDeg: ' + angles?.neckAngleDeg + '\\n' +
      'TorsoLeanDeg: ' + angles?.torsoLeanDeg + '\\n' +
      'HeadForwardRatio: ' + angles?.headForwardRatio + '\\n' +
      'Confidence: ' + angles?.confidence + '\\n';

    // Example Gemini call (adjust URL/model to your setup)
    // Use your provider SDK or REST call. This is a generic REST example:
    const r = await fetch(
      'https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key=' + GEMINI_API_KEY,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          contents: [{ role: 'user', parts: [{ text: prompt }] }]
        })
      }
    );

    const data = await r.json();

    // Return a small, useful shape to the client
    const text = data?.candidates?.[0]?.content?.parts?.[0]?.text ?? 'No response';
    res.json({ tip: text });
  } catch (e) {
    res.status(500).json({ error: String(e?.message || e) });
  }
});

app.listen(3001, () => console.log('Server on http://localhost:3001'));
`}
          </pre>
          <p className="mt-2 text-xs text-slate-400">
            If you're using Next.js, put this in an API route instead (e.g., /pages/api/gemini.js or /app/api/gemini/route.js).
          </p>
        </div>
      </div>
    </div>
  );
}

function Section({ title, children }) {
  return (
    <div className="rounded-2xl border border-white/10 bg-slate-950/70 p-3">
      <div className="text-xs font-semibold text-slate-300">{title}</div>
      <div className="mt-3 space-y-3">{children}</div>
    </div>
  );
}

function Stat({ label, value, sub }) {
  return (
    <div className="rounded-2xl border border-white/10 bg-slate-950/60 p-3">
      <div className="text-xs text-slate-400">{label}</div>
      <div className="mt-1 text-lg font-semibold text-slate-100">{value}</div>
      <div className="mt-1 text-xs text-slate-400">{sub}</div>
    </div>
  );
}

function Toggle({ label, checked, onChange }) {
  const trackClass = cn(
    "relative h-7 w-12 rounded-full ring-1 ring-white/10 transition",
    checked ? "bg-teal-500" : "bg-slate-800"
  );
  const knobClass = cn(
    "absolute top-1 h-5 w-5 rounded-full bg-white transition",
    checked ? "left-6" : "left-1"
  );

  return (
    <label className="flex items-center justify-between gap-3">
      <span className="text-sm text-slate-200">{label}</span>
      <button
        onClick={() => onChange(!checked)}
        type="button"
        className={trackClass}
        aria-pressed={checked}
      >
        <span className={knobClass} />
      </button>
    </label>
  );
}

function Slider({ label, value, min, max, step, onChange }) {
  return (
    <div>
      <div className="flex items-center justify-between gap-3">
        <div className="text-sm text-slate-200">{label}</div>
        <div className="text-xs text-slate-400 tabular-nums">{String(value)}</div>
      </div>
      <input
        className="mt-2 w-full accent-teal-400"
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
      />
      <div className="mt-1 flex justify-between text-[11px] text-slate-500">
        <span>{min}</span>
        <span>{max}</span>
      </div>
    </div>
  );
}

