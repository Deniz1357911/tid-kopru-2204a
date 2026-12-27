import { FEATURE_DIM, SEQUENCE_LENGTH } from '../data/tidSchema';

export interface CustomSample {
  id: string;
  classId: number;
  gloss: string;
  recordedAt: string;
  signerTag: string;
  frames: number[][]; // [T=30][D=158]
}

const STORAGE_KEY = 'tid_kopru_custom_samples_v1';

export function loadCustomSamples(): CustomSample[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

export function saveCustomSamples(samples: CustomSample[]): void {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(samples));
}

export function resampleFrames(frames: Float32Array[], targetLen = SEQUENCE_LENGTH): number[][] {
  if (frames.length === 0) {
    return Array.from({ length: targetLen }, () => new Array(FEATURE_DIM).fill(0));
  }
  const result: number[][] = [];
  for (let i = 0; i < targetLen; i++) {
    const pos = frames.length === 1 ? 0 : (i * (frames.length - 1)) / (targetLen - 1);
    const idx0 = Math.floor(pos);
    const idx1 = Math.min(frames.length - 1, idx0 + 1);
    const alpha = pos - idx0;
    const f0 = frames[idx0];
    const f1 = frames[idx1];
    const row = new Array<number>(FEATURE_DIM);
    for (let d = 0; d < FEATURE_DIM; d++) {
      row[d] = Number(((1 - alpha) * f0[d] + alpha * f1[d]).toFixed(4));
    }
    result.push(row);
  }
  return result;
}

function frameDistance(a: Float32Array | number[], b: number[]): number {
  let sum = 0;
  // Emphasize hand shape (0..125), spatial wrist trajectory (126..133), and NMM (134..142)
  for (let i = 0; i < 143; i++) {
    const w = i >= 126 && i < 143 ? 1.8 : 1.0;
    const diff = a[i] - b[i];
    sum += w * diff * diff;
  }
  return Math.sqrt(sum / 143);
}

/**
 * Sakoe-Chiba banded Dynamic Time Warping (DTW) for instant offline few-shot recognition.
 */
function dtwDistance(seqA: Float32Array[], seqB: number[][], band = 5): number {
  const n = seqA.length;
  const m = seqB.length;
  const INF = 1e9;
  const prev = new Float64Array(m + 1).fill(INF);
  const curr = new Float64Array(m + 1).fill(INF);
  prev[0] = 0;

  for (let i = 1; i <= n; i++) {
    curr.fill(INF);
    const jStart = Math.max(1, i - band);
    const jEnd = Math.min(m, i + band);
    for (let j = jStart; j <= jEnd; j++) {
      const cost = frameDistance(seqA[i - 1], seqB[j - 1]);
      curr[j] = cost + Math.min(prev[j], curr[j - 1], prev[j - 1]);
    }
    prev.set(curr);
  }
  return prev[m] / (n + m);
}

export interface DtwPrediction {
  classId: number;
  confidence: number;
  distance: number;
}

export function predictWithDtw(
  windowFrames: Float32Array[],
  samples: CustomSample[]
): DtwPrediction[] {
  if (samples.length === 0 || windowFrames.length < 10) return [];

  // Downsample window to 15 frames for ultra-fast <3ms browser DTW
  const stride = Math.max(1, Math.floor(windowFrames.length / 15));
  const query: Float32Array[] = [];
  for (let i = 0; i < windowFrames.length; i += stride) query.push(windowFrames[i]);

  const bestByClass = new Map<number, number>();
  for (const s of samples) {
    const ref: number[][] = [];
    const rStride = Math.max(1, Math.floor(s.frames.length / 15));
    for (let i = 0; i < s.frames.length; i += rStride) ref.push(s.frames[i]);
    const dist = dtwDistance(query, ref, 3);
    const prev = bestByClass.get(s.classId);
    if (prev === undefined || dist < prev) {
      bestByClass.set(s.classId, dist);
    }
  }

  const entries = Array.from(bestByClass.entries()).sort((a, b) => a[1] - b[1]);
  const scores = entries.map(([classId, distance]) => ({
    classId,
    distance,
    raw: Math.exp(-distance * 4.5),
  }));
  const sumRaw = scores.reduce((acc, s) => acc + s.raw, 0) + 1e-6;

  return scores.slice(0, 3).map((s) => ({
    classId: s.classId,
    distance: s.distance,
    confidence: Math.min(0.99, s.raw / sumRaw),
  }));
}
