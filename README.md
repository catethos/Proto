# Proctor Monitor

Browser-based proctoring monitor that detects suspicious behavior during exams using client-side ML. All inference runs locally in the browser — no data leaves the device.

## What it detects

- **Cell phone usage** — YOLO11s object detection (COCO class 67)
- **Looking away** — Iris tracking via MediaPipe FaceLandmarker
- **Head turned** — Head pose estimation (yaw/pitch from facial transformation matrix)
- **Talking** — Mouth blendshape analysis (jaw, funnel, pucker signals)
- **Multiple faces** / **No person in frame**

Each violation triggers an audio alert, and a timestamped screenshot is saved to a violation log.

## Quick start

```bash
yarn install
yarn dev
```

Open the URL shown in the terminal (e.g. `http://localhost:5173/proctor-monitor/`). Click **Start** once the models finish loading.

> **Note:** The YOLO model (`yolo11s-detect.onnx`, ~36 MB) must be placed in `public/models/` for local development. It is gitignored but will be included in production builds automatically.

## Scripts

| Command | Description |
|---------|-------------|
| `yarn dev` | Start dev server |
| `yarn build` | Production build |
| `yarn preview` | Preview production build locally |
| `yarn deploy` | Build and deploy to GitHub Pages |

## Tech stack

- **React 19** with Babel React Compiler
- **ONNX Runtime Web** (WebGPU / WASM backends)
- **MediaPipe Tasks Vision** (FaceLandmarker)
- **OpenCV.js** (image preprocessing)
- **Tailwind CSS 4**
- **Vite** (rolldown-vite)

## How it works

Two ML pipelines run concurrently:

1. **YOLO inference** runs in a Web Worker at ~2 fps. Frames are sent as `ImageBitmap` for zero-copy transfer. The worker preprocesses with OpenCV (zero-pad to 640x640), runs ONNX inference, applies NMS, and returns detected objects.

2. **Gaze detection** runs on the main thread at ~10 fps using MediaPipe FaceLandmarker. It computes iris-to-eye-corner ratios for gaze direction, extracts Euler angles from the facial transformation matrix for head pose, and uses mouth blendshapes with a sliding window to detect talking.

## Browser support

Requires a Chromium-based browser (Chrome, Edge, Arc). WebGPU backend needs `chrome://flags/#enable-unsafe-webgpu` enabled; falls back to WASM otherwise.

## License

MIT
