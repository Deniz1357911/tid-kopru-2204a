import * as ort from 'onnxruntime-web';
import { FEATURE_DIM, SEQUENCE_LENGTH } from '../data/tidSchema';

export interface OnnxPrediction {
  classId: number;
  confidence: number;
}

export interface ModelMeta {
  model_name: string;
  architecture: string;
  num_classes: number;
  sequence_length: number;
  feature_dim: number;
  test_accuracy?: number;
  macro_f1?: number;
  top3_accuracy?: number;
  onnx_size_kb?: number;
  cpu_latency_ms?: number;
  nmm_ablation_gain_pp?: number;
  dataset_note?: string;
}

export class OfflineTidEngine {
  private session: ort.InferenceSession | null = null;
  public meta: ModelMeta | null = null;
  public ready = false;
  public loadError: string | null = null;

  async init(): Promise<boolean> {
    try {
      // Configure ONNX Runtime Web to load WASM strictly from local /ort/ directory (100% offline!)
      ort.env.wasm.wasmPaths = '/ort/';
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.simd = true;

      try {
        const metaResp = await fetch('/models/model_meta.json');
        if (metaResp.ok) {
          this.meta = (await metaResp.json()) as ModelMeta;
        }
      } catch {
        // Metadata optional
      }

      const modelResp = await fetch('/models/tid_model.onnx');
      if (!modelResp.ok) {
        this.loadError = 'ONNX model dosyası henüz yüklenmedi (Colab eğitimi bekleniyor).';
        return false;
      }

      const buffer = await modelResp.arrayBuffer();
      this.session = await ort.InferenceSession.create(buffer, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });
      this.ready = true;
      this.loadError = null;
      return true;
    } catch (err) {
      this.loadError = err instanceof Error ? err.message : 'ONNX motoru başlatılamadı.';
      this.ready = false;
      return false;
    }
  }

  async predict(frames: Float32Array[]): Promise<{ top3: OnnxPrediction[]; latencyMs: number }> {
    if (!this.session || frames.length < SEQUENCE_LENGTH) {
      return { top3: [], latencyMs: 0 };
    }

    const t0 = performance.now();
    const flat = new Float32Array(SEQUENCE_LENGTH * FEATURE_DIM);
    const startIdx = frames.length - SEQUENCE_LENGTH;
    for (let t = 0; t < SEQUENCE_LENGTH; t++) {
      flat.set(frames[startIdx + t], t * FEATURE_DIM);
    }

    const tensor = new ort.Tensor('float32', flat, [1, SEQUENCE_LENGTH, FEATURE_DIM]);
    const inputName = this.session.inputNames[0] || 'input';
    const outputName = this.session.outputNames[0] || 'logits';
    const results = await this.session.run({ [inputName]: tensor });
    const logits = results[outputName].data as Float32Array;

    // Softmax
    let maxLogit = -Infinity;
    for (let i = 0; i < logits.length; i++) {
      if (logits[i] > maxLogit) maxLogit = logits[i];
    }
    let sumExp = 0;
    const probs = new Float32Array(logits.length);
    for (let i = 0; i < logits.length; i++) {
      probs[i] = Math.exp(logits[i] - maxLogit);
      sumExp += probs[i];
    }

    const indexed: OnnxPrediction[] = [];
    for (let i = 0; i < probs.length; i++) {
      indexed.push({ classId: i, confidence: probs[i] / sumExp });
    }
    indexed.sort((a, b) => b.confidence - a.confidence);

    const latencyMs = performance.now() - t0;
    return { top3: indexed.slice(0, 3), latencyMs };
  }
}
