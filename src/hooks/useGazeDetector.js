import { useRef, useEffect, useCallback, useState } from "react";
import { FaceLandmarker, FilesetResolver } from "@mediapipe/tasks-vision";

// Iris landmark indices
const LEFT_IRIS = [474, 475, 476, 477];
const RIGHT_IRIS = [469, 470, 471, 472];

// Eye corner landmarks
const LEFT_EYE_INNER = 362;
const LEFT_EYE_OUTER = 263;
const RIGHT_EYE_INNER = 133;
const RIGHT_EYE_OUTER = 33;

// Thresholds
const GAZE_HORIZONTAL_THRESHOLD = 0.15;
const GAZE_VERTICAL_THRESHOLD = 0.15;
const HEAD_YAW_THRESHOLD = 20;
const HEAD_PITCH_THRESHOLD = 20;
const MOUTH_ACTIVITY_THRESHOLD = 0.12;
const TALKING_FRAME_COUNT = 4;
const TALKING_WINDOW_SIZE = 12;

function irisCenter(landmarks, indices) {
  let x = 0, y = 0;
  for (const i of indices) {
    x += landmarks[i].x;
    y += landmarks[i].y;
  }
  return { x: x / indices.length, y: y / indices.length };
}

function computeGazeRatio(landmarks) {
  const leftIris = irisCenter(landmarks, LEFT_IRIS);
  const leftInner = landmarks[LEFT_EYE_INNER];
  const leftOuter = landmarks[LEFT_EYE_OUTER];
  const leftEyeWidth = Math.abs(leftOuter.x - leftInner.x);
  const leftHRatio = (leftIris.x - leftInner.x) / leftEyeWidth;

  const rightIris = irisCenter(landmarks, RIGHT_IRIS);
  const rightInner = landmarks[RIGHT_EYE_INNER];
  const rightOuter = landmarks[RIGHT_EYE_OUTER];
  const rightEyeWidth = Math.abs(rightOuter.x - rightInner.x);
  const rightHRatio = (rightIris.x - rightOuter.x) / rightEyeWidth;

  const horizontalRatio = (leftHRatio + rightHRatio) / 2;

  const leftTop = landmarks[386];
  const leftBottom = landmarks[374];
  const leftEyeHeight = Math.abs(leftBottom.y - leftTop.y);
  const leftVRatio = leftEyeHeight > 0.001 ? (leftIris.y - leftTop.y) / leftEyeHeight : 0.5;

  const rightTop = landmarks[159];
  const rightBottom = landmarks[145];
  const rightEyeHeight = Math.abs(rightBottom.y - rightTop.y);
  const rightVRatio = rightEyeHeight > 0.001 ? (rightIris.y - rightTop.y) / rightEyeHeight : 0.5;

  const verticalRatio = (leftVRatio + rightVRatio) / 2;
  return { horizontal: horizontalRatio, vertical: verticalRatio };
}

function extractEulerAngles(matrix) {
  const m = matrix.data;
  const toDeg = 180 / Math.PI;
  const pitch = Math.asin(-m[6]) * toDeg;
  const yaw = Math.atan2(m[2], m[10]) * toDeg;
  const roll = Math.atan2(m[4], m[5]) * toDeg;
  return { yaw, pitch, roll };
}

export const useGazeDetector = () => {
  const landmarkerRef = useRef(null);
  const [ready, setReady] = useState(false);
  const talkingWindowRef = useRef([]);

  useEffect(() => {
    let cancelled = false;

    async function init() {
      const vision = await FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm",
      );
      const landmarker = await FaceLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath:
            "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
          delegate: "GPU",
        },
        runningMode: "VIDEO",
        numFaces: 3,
        outputFacialTransformationMatrixes: true,
        outputFaceBlendshapes: true,
      });

      if (!cancelled) {
        landmarkerRef.current = landmarker;
        setReady(true);
      }
    }

    init();
    return () => {
      cancelled = true;
      landmarkerRef.current?.close();
    };
  }, []);

  const detect = useCallback((videoEl, timestamp) => {
    const empty = {
      faceCount: 0,
      lookingAway: false,
      gazeRatio: null,
      landmarks: null,
      headPose: null,
      headTurned: false,
      talking: false,
      blendshapes: null,
    };

    if (!landmarkerRef.current) return empty;

    const results = landmarkerRef.current.detectForVideo(videoEl, timestamp);
    const faceCount = results.faceLandmarks.length;

    if (faceCount === 0) {
      talkingWindowRef.current = [];
      return empty;
    }

    const landmarks = results.faceLandmarks[0];
    const gazeRatio = computeGazeRatio(landmarks);
    const hOff = Math.abs(gazeRatio.horizontal - 0.5);
    const vOff = Math.abs(gazeRatio.vertical - 0.5);
    const lookingAway = hOff > GAZE_HORIZONTAL_THRESHOLD || vOff > GAZE_VERTICAL_THRESHOLD;

    // Head pose
    let headPose = null;
    let headTurned = false;
    if (results.facialTransformationMatrixes?.length > 0) {
      headPose = extractEulerAngles(results.facialTransformationMatrixes[0]);
      headTurned =
        Math.abs(headPose.yaw) > HEAD_YAW_THRESHOLD ||
        Math.abs(headPose.pitch) > HEAD_PITCH_THRESHOLD;
    }

    // Talking
    let talking = false;
    let blendshapes = null;
    if (results.faceBlendshapes?.length > 0) {
      const shapes = results.faceBlendshapes[0].categories;
      blendshapes = {};
      for (const s of shapes) {
        blendshapes[s.categoryName] = s.score;
      }
      // Combine multiple mouth signals for sensitivity
      const jawOpen = blendshapes["jawOpen"] || 0;
      const mouthFunnel = blendshapes["mouthFunnel"] || 0;
      const mouthPucker = blendshapes["mouthPucker"] || 0;
      const mouthLeft = blendshapes["mouthLeft"] || 0;
      const mouthRight = blendshapes["mouthRight"] || 0;
      const mouthRollLower = blendshapes["mouthRollLower"] || 0;
      const mouthRollUpper = blendshapes["mouthRollUpper"] || 0;
      const mouthActivity = Math.max(
        jawOpen,
        mouthFunnel,
        mouthPucker,
        (mouthLeft + mouthRight) / 2,
        (mouthRollLower + mouthRollUpper) / 2,
      );
      const isMouthActive = mouthActivity > MOUTH_ACTIVITY_THRESHOLD;
      const window = talkingWindowRef.current;
      window.push(isMouthActive);
      if (window.length > TALKING_WINDOW_SIZE) window.shift();
      talking = window.filter(Boolean).length >= TALKING_FRAME_COUNT;
    }

    return {
      faceCount,
      lookingAway,
      gazeRatio,
      landmarks: results.faceLandmarks,
      headPose,
      headTurned,
      talking,
      blendshapes,
    };
  }, []);

  return { detect, ready };
};
