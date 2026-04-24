import { useEffect, useRef, useState, useCallback } from "react";
import classes from "./utils/yolo_classes.json";
import { useInferenceWorker } from "./hooks/useInferenceWorker";
import { useWebcam } from "./hooks/useWebcam";
import { useGazeDetector } from "./hooks/useGazeDetector";

const CELL_PHONE_CLASS = 67;

const ALERT_COOLDOWN_MS = 3000;
const GAZE_AWAY_THRESHOLD_MS = 2000;
const GAZE_INTERVAL_MS = 100;
const YOLO_INTERVAL_MS = 500;

// Iris landmark indices for debug overlay
const LEFT_IRIS = [474, 475, 476, 477];
const RIGHT_IRIS = [469, 470, 471, 472];

const MODEL_CONFIG = {
  inputShape: [1, 3, 640, 640],
  overlaySize: [640, 640],
  iouThreshold: 0.35,
  scoreThreshold: 0.25,
  backend: "webgpu",
  model: "yolo11s",
  modelPath: "",
  task: "detect",
  imgszType: "zeroPad",
  classes: classes,
};

// --- Singleton AudioContext for alert sounds ---
let audioCtx = null;
function playAlertSound() {
  if (!audioCtx) audioCtx = new AudioContext();
  if (audioCtx.state === "suspended") audioCtx.resume();
  const oscillator = audioCtx.createOscillator();
  const gain = audioCtx.createGain();
  oscillator.type = "square";
  oscillator.frequency.value = 880;
  gain.gain.value = 0.3;
  oscillator.connect(gain);
  gain.connect(audioCtx.destination);
  oscillator.start();
  oscillator.stop(audioCtx.currentTime + 0.3);
}

// --- Async screenshot capture ---
function captureScreenshotAsync(videoEl) {
  return new Promise((resolve) => {
    const canvas = document.createElement("canvas");
    canvas.width = videoEl.videoWidth;
    canvas.height = videoEl.videoHeight;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(videoEl, 0, 0);
    canvas.toBlob(
      (blob) => resolve(URL.createObjectURL(blob)),
      "image/jpeg",
      0.7,
    );
  });
}

function formatTime(ts) {
  return new Date(ts).toLocaleTimeString();
}

// --- Debug overlay drawing ---
function drawDebugOverlay(ctx, gazeData, w, h) {
  ctx.clearRect(0, 0, w, h);

  if (gazeData.landmarks) {
    for (const faceArr of gazeData.landmarks) {
      const pointCount = faceArr.length / 3;

      // All landmarks as small green dots
      ctx.fillStyle = "rgba(0, 255, 0, 0.5)";
      for (let i = 0; i < pointCount; i++) {
        const x = faceArr[i * 3] * w;
        const y = faceArr[i * 3 + 1] * h;
        ctx.beginPath();
        ctx.arc(x, y, 1.5, 0, 2 * Math.PI);
        ctx.fill();
      }

      // Iris landmarks in cyan
      ctx.fillStyle = "cyan";
      for (const idx of [...LEFT_IRIS, ...RIGHT_IRIS]) {
        if (idx < pointCount) {
          const x = faceArr[idx * 3] * w;
          const y = faceArr[idx * 3 + 1] * h;
          ctx.beginPath();
          ctx.arc(x, y, 3, 0, 2 * Math.PI);
          ctx.fill();
        }
      }
    }
  }

  // HUD
  const { gazeRatio, lookingAway, headPose, headTurned, talking, blendshapes } = gazeData;
  ctx.font = "14px monospace";
  ctx.textBaseline = "top";

  const lines = [];
  if (gazeRatio) {
    const hOff = Math.abs(gazeRatio.horizontal - 0.5);
    const vOff = Math.abs(gazeRatio.vertical - 0.5);
    lines.push({ text: `Gaze H: ${hOff.toFixed(3)}  V: ${vOff.toFixed(3)}`, ok: !lookingAway });
    lines.push({ text: lookingAway ? "  LOOKING AWAY" : "  LOOKING AT SCREEN", ok: !lookingAway });
  }
  if (headPose) {
    lines.push({ text: `Head Y:${headPose.yaw.toFixed(1)} P:${headPose.pitch.toFixed(1)} R:${headPose.roll.toFixed(1)}`, ok: !headTurned });
    lines.push({ text: headTurned ? "  HEAD TURNED" : "  HEAD FORWARD", ok: !headTurned });
  }
  if (blendshapes) {
    const jaw = (blendshapes["jawOpen"] || 0).toFixed(3);
    const funnel = (blendshapes["mouthFunnel"] || 0).toFixed(3);
    const pucker = (blendshapes["mouthPucker"] || 0).toFixed(3);
    lines.push({ text: `Jaw:${jaw} Fun:${funnel} Puk:${pucker}`, ok: !talking });
    lines.push({ text: talking ? "  TALKING" : "  silent", ok: !talking });
  }

  if (lines.length > 0) {
    const lineH = 18;
    const pad = 6;
    ctx.fillStyle = "rgba(0, 0, 0, 0.75)";
    ctx.fillRect(8, 8, 300, lines.length * lineH + pad * 2);
    lines.forEach((line, i) => {
      ctx.fillStyle = line.ok ? "#44ff44" : "#ff4444";
      ctx.fillText(line.text, 14, 8 + pad + i * lineH);
    });
  }
}

function PhoneDetector() {
  const [status, setStatus] = useState("Loading models...");
  const [modelReady, setModelReady] = useState(false);
  const [violations, setViolations] = useState([]);
  const [activeAlerts, setActiveAlerts] = useState([]);
  const [cameraStarted, setCameraStarted] = useState(false);
  const [debugMode, setDebugMode] = useState(false);

  const configRef = useRef({ ...MODEL_CONFIG });
  const cameraRef = useRef(null);
  const overlayRef = useRef(null);
  const activeRef = useRef(false);
  const lastAlertRef = useRef({});
  const gazeAwayStartRef = useRef(null);
  const lastGazeTimeRef = useRef(0);
  const lastYoloTimeRef = useRef(0);
  const debugModeRef = useRef(false);
  const prevAlertsRef = useRef("");

  const yoloReadyRef = useRef(false);
  const gazeReadyRef = useRef(false);
  const yoloResultsRef = useRef([]);
  const latestGazeRef = useRef(null);

  // Keep debugModeRef in sync
  useEffect(() => {
    debugModeRef.current = debugMode;
  }, [debugMode]);

  const updateLoadingStatus = useCallback(() => {
    const yolo = yoloReadyRef.current;
    const gaze = gazeReadyRef.current;
    if (yolo && gaze) {
      setStatus("All models loaded. Click Start to begin.");
    } else if (yolo) {
      setStatus("YOLO ready. Face mesh still loading...");
    } else if (gaze) {
      setStatus("Face mesh ready. YOLO still loading...");
    }
    // Enable start as soon as YOLO is ready (gaze will join when available)
    if (yolo) setModelReady(true);
  }, []);

  const handleYoloLoaded = useCallback(() => {
    yoloReadyRef.current = true;
    updateLoadingStatus();
  }, [updateLoadingStatus]);

  const handleYoloResult = useCallback((data) => {
    yoloResultsRef.current = data.results;
  }, []);

  const { postMessage } = useInferenceWorker({
    onModelLoaded: handleYoloLoaded,
    onResult: handleYoloResult,
  });

  const { detect: detectGaze, ready: gazeReady } = useGazeDetector();

  useEffect(() => {
    if (gazeReady) {
      gazeReadyRef.current = true;
      updateLoadingStatus();
    }
  }, [gazeReady, updateLoadingStatus]);

  const addViolation = useCallback((type, videoEl) => {
    captureScreenshotAsync(videoEl).then((screenshot) => {
      setViolations((prev) => [{ type, time: Date.now(), screenshot }, ...prev]);
    });
  }, []);

  const triggerAlert = useCallback(
    (type) => {
      const now = Date.now();
      const lastTime = lastAlertRef.current[type] || 0;
      if (now - lastTime > ALERT_COOLDOWN_MS) {
        lastAlertRef.current[type] = now;
        playAlertSound();
        if (cameraRef.current) {
          addViolation(type, cameraRef.current);
        }
      }
    },
    [addViolation],
  );

  // Load YOLO model on mount
  useEffect(() => {
    const base = import.meta.env.BASE_URL;
    const modelPath = `${window.location.origin}${base}models/${configRef.current.model}-${configRef.current.task}.onnx`;
    configRef.current.modelPath = modelPath;
    postMessage({ type: "LOAD_MODEL", config: configRef.current });
  }, [postMessage]);

  const { getCameras, openCamera, closeCamera } = useWebcam(cameraRef);

  // Main loop — only dispatches work and reads results
  const startLoop = useCallback(() => {
    const loop = () => {
      if (!activeRef.current) return;

      const video = cameraRef.current;
      if (!video || video.readyState < 2) {
        requestAnimationFrame(loop);
        return;
      }

      const now = performance.now();

      // --- Gaze detection (throttled, runs on main thread ~10fps) ---
      if (now - lastGazeTimeRef.current >= GAZE_INTERVAL_MS) {
        lastGazeTimeRef.current = now;
        const gazeResult = detectGaze(video, now);
        latestGazeRef.current = gazeResult;

        // Draw debug overlay if enabled
        if (debugModeRef.current && overlayRef.current) {
          const w = video.videoWidth;
          const h = video.videoHeight;
          const overlay = overlayRef.current;
          if (overlay.width !== w || overlay.height !== h) {
            overlay.width = w;
            overlay.height = h;
          }
          drawDebugOverlay(overlay.getContext("2d"), gazeResult, w, h);
        } else if (!debugModeRef.current && overlayRef.current) {
          const ctx = overlayRef.current.getContext("2d");
          ctx.clearRect(0, 0, overlayRef.current.width, overlayRef.current.height);
        }
      }

      // --- Dispatch YOLO inference to worker (throttled) ---
      if (now - lastYoloTimeRef.current >= YOLO_INTERVAL_MS) {
        lastYoloTimeRef.current = now;
        createImageBitmap(video).then((bitmap) => {
          configRef.current.overlaySize = [video.videoWidth, video.videoHeight];
          postMessage(
            { type: "INFERENCE", config: configRef.current, bitmap },
            [bitmap],
          );
        });
      }

      // --- Evaluate latest results from both workers ---
      const alerts = [];
      const gaze = latestGazeRef.current;

      if (gaze) {
        if (gaze.faceCount > 1) {
          alerts.push("multiple faces detected");
          triggerAlert("multiple faces detected");
        }

        if (gaze.faceCount === 0) {
          alerts.push("no person in frame");
          triggerAlert("no person in frame");
          gazeAwayStartRef.current = null;
        } else {
          if (gaze.lookingAway) {
            if (!gazeAwayStartRef.current) {
              gazeAwayStartRef.current = Date.now();
            } else if (Date.now() - gazeAwayStartRef.current > GAZE_AWAY_THRESHOLD_MS) {
              alerts.push("looking away from screen");
              triggerAlert("looking away from screen");
            }
          } else {
            gazeAwayStartRef.current = null;
          }

          if (gaze.headTurned) {
            alerts.push("head turned away");
            triggerAlert("head turned away");
          }

          if (gaze.talking) {
            alerts.push("talking detected");
            triggerAlert("talking detected");
          }
        }
      }

      const phoneResult = yoloResultsRef.current.find(
        (r) => r.classIdx === CELL_PHONE_CLASS,
      );
      if (phoneResult) {
        const msg = `cell phone detected (${(phoneResult.score * 100).toFixed(0)}%)`;
        alerts.push(msg);
        triggerAlert(msg);
      }

      // Only update React state if alerts actually changed
      const alertKey = alerts.join("|");
      if (alertKey !== prevAlertsRef.current) {
        prevAlertsRef.current = alertKey;
        setActiveAlerts(alerts);
      }

      requestAnimationFrame(loop);
    };
    loop();
  }, [postMessage, detectGaze, triggerAlert]);

  const handleStart = useCallback(async () => {
    const camerasList = await getCameras();
    if (camerasList.length === 0) {
      setStatus("No cameras found");
      return;
    }
    const success = await openCamera(camerasList[0].deviceId);
    if (success) {
      activeRef.current = true;
      setCameraStarted(true);
      setStatus("Monitoring...");
    } else {
      setStatus("Failed to open camera");
    }
  }, [getCameras, openCamera]);

  const handleStop = useCallback(() => {
    activeRef.current = false;
    closeCamera();
    setCameraStarted(false);
    setActiveAlerts([]);
    prevAlertsRef.current = "";
    gazeAwayStartRef.current = null;
    yoloResultsRef.current = [];
    latestGazeRef.current = null;
    if (overlayRef.current) {
      const ctx = overlayRef.current.getContext("2d");
      ctx.clearRect(0, 0, overlayRef.current.width, overlayRef.current.height);
    }
    setStatus("Stopped. Click Start to resume.");
  }, [closeCamera]);

  const handleCameraReady = useCallback(() => {
    startLoop();
  }, [startLoop]);

  return (
    <div className="min-h-screen bg-gray-900 flex flex-col items-center px-4 py-8">
      <h1 className="text-3xl font-bold text-white mb-6">
        Proctor{" "}
        <span className="bg-gradient-to-r from-red-500 to-orange-500 bg-clip-text text-transparent">
          Monitor
        </span>
      </h1>

      {/* Alert banners */}
      {activeAlerts.map((alert, i) => (
        <div
          key={i}
          className="w-full max-w-xl mb-2 p-3 bg-red-600 text-white text-center text-lg font-bold rounded-lg animate-pulse uppercase"
        >
          {alert}
        </div>
      ))}

      {/* Camera feed with debug overlay */}
      <div className="w-full max-w-xl bg-gray-800 rounded-lg overflow-hidden mb-4 relative">
        <video
          ref={cameraRef}
          autoPlay
          playsInline
          muted
          onLoadedData={handleCameraReady}
          className="w-full"
          style={{ display: cameraStarted ? "block" : "none" }}
        />
        <canvas
          ref={overlayRef}
          className="absolute top-0 left-0 w-full h-full pointer-events-none"
          style={{ display: cameraStarted && debugMode ? "block" : "none" }}
        />
        {!cameraStarted && (
          <div className="flex items-center justify-center h-64 text-gray-400">
            Camera off
          </div>
        )}
      </div>

      {/* Status */}
      <p className="text-gray-300 mb-4">{status}</p>

      {/* Controls */}
      <div className="flex gap-4 mb-8">
        {!cameraStarted ? (
          <button
            onClick={handleStart}
            disabled={!modelReady}
            className="px-6 py-3 bg-green-600 hover:bg-green-700 disabled:bg-gray-600 disabled:cursor-not-allowed text-white font-semibold rounded-lg transition-colors"
          >
            Start
          </button>
        ) : (
          <>
            <button
              onClick={handleStop}
              className="px-6 py-3 bg-red-600 hover:bg-red-700 text-white font-semibold rounded-lg transition-colors"
            >
              Stop
            </button>
            <button
              onClick={() => setDebugMode((d) => !d)}
              className={`px-6 py-3 font-semibold rounded-lg transition-colors ${
                debugMode
                  ? "bg-yellow-600 hover:bg-yellow-700 text-white"
                  : "bg-gray-700 hover:bg-gray-600 text-gray-300"
              }`}
            >
              Debug
            </button>
          </>
        )}
      </div>

      {/* Violation log */}
      {violations.length > 0 && (
        <div className="w-full max-w-xl">
          <h2 className="text-lg font-semibold text-white mb-3">
            Violation Log ({violations.length})
          </h2>
          <div className="space-y-3 max-h-96 overflow-y-auto">
            {violations.map((v, i) => (
              <div
                key={i}
                className="flex gap-3 bg-gray-800 rounded-lg p-3 items-center"
              >
                <img
                  src={v.screenshot}
                  alt="violation"
                  className="w-24 h-18 object-cover rounded"
                />
                <div>
                  <p className="text-red-400 font-medium uppercase">{v.type}</p>
                  <p className="text-gray-400 text-sm">{formatTime(v.time)}</p>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

export default PhoneDetector;
