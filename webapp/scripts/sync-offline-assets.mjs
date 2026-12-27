import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const appRoot = path.resolve(__dirname, '..');

function ensureDir(dir) {
  fs.mkdirSync(dir, { recursive: true });
}

function copyIfExists(src, dst) {
  if (fs.existsSync(src)) {
    fs.copyFileSync(src, dst);
    return true;
  }
  return false;
}

const wasmDst = path.join(appRoot, 'public', 'wasm');
const ortDst = path.join(appRoot, 'public', 'ort');
const modelsDst = path.join(appRoot, 'public', 'models');
ensureDir(wasmDst);
ensureDir(ortDst);
ensureDir(modelsDst);

// 1. Sync MediaPipe Vision WASM
const mpWasmSrc = path.join(appRoot, 'node_modules', '@mediapipe', 'tasks-vision', 'wasm');
if (fs.existsSync(mpWasmSrc)) {
  for (const file of fs.readdirSync(mpWasmSrc)) {
    copyIfExists(path.join(mpWasmSrc, file), path.join(wasmDst, file));
  }
  console.log('[OK] MediaPipe Vision WASM yerel dizine kopyalandi.');
}

// 2. Sync required ONNX Runtime Web WASM files
const ortSrc = path.join(appRoot, 'node_modules', 'onnxruntime-web', 'dist');
const ortFiles = [
  'ort-wasm-simd-threaded.wasm',
  'ort-wasm-simd-threaded.mjs',
  'ort-wasm-simd-threaded.jsep.wasm',
  'ort-wasm-simd-threaded.jsep.mjs',
];
if (fs.existsSync(ortSrc)) {
  for (const file of ortFiles) {
    copyIfExists(path.join(ortSrc, file), path.join(ortDst, file));
  }
  console.log('[OK] ONNX Runtime Web WASM yerel dizine kopyalandi.');
}

// 3. Ensure MediaPipe .task models exist locally
const taskModels = [
  {
    name: 'hand_landmarker.task',
    url: 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
  },
  {
    name: 'face_landmarker.task',
    url: 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
  },
];

for (const m of taskModels) {
  const target = path.join(modelsDst, m.name);
  if (fs.existsSync(target) && fs.statSync(target).size > 100_000) {
    console.log(`[OK] ${m.name} mevcut.`);
    continue;
  }
  console.log(`[INFO] ${m.name} indiriliyor...`);
  try {
    const resp = await fetch(m.url);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const buf = Buffer.from(await resp.arrayBuffer());
    fs.writeFileSync(target, buf);
    console.log(`[OK] ${m.name} indirildi (${buf.length} bayt).`);
  } catch (err) {
    console.warn(`[UYARI] ${m.name} indirilemedi:`, err.message);
  }
}
