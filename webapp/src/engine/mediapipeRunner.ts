import {
  FaceLandmarker,
  FilesetResolver,
  HandLandmarker,
  type NormalizedLandmark,
} from '@mediapipe/tasks-vision';
import {
  extractFeatureFrame,
  type ExtractedFrame,
  type RawLandmarkFrame,
} from './featureExtractor';

const HAND_CONNECTIONS: Array<[number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

const KEY_FACE_DRAW_INDICES = [1, 9, 13, 14, 33, 61, 66, 152, 159, 263, 291, 296, 386];

export class OfflineMediaPipeRunner {
  private handLandmarker: HandLandmarker | null = null;
  private faceLandmarker: FaceLandmarker | null = null;
  public ready = false;
  public initError: string | null = null;

  async init(): Promise<boolean> {
    try {
      // Load MediaPipe Vision WASM strictly from local /wasm/ (100% offline, zero CDN)
      const vision = await FilesetResolver.forVisionTasks('/wasm');

      this.handLandmarker = await HandLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: '/models/hand_landmarker.task',
          delegate: 'GPU',
        },
        runningMode: 'VIDEO',
        numHands: 2,
        minHandDetectionConfidence: 0.45,
        minHandPresenceConfidence: 0.45,
        minTrackingConfidence: 0.45,
      });

      this.faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: '/models/face_landmarker.task',
          delegate: 'GPU',
        },
        runningMode: 'VIDEO',
        numFaces: 1,
        outputFaceBlendshapes: true,
        minFaceDetectionConfidence: 0.45,
        minFacePresenceConfidence: 0.45,
        minTrackingConfidence: 0.45,
      });

      this.ready = true;
      this.initError = null;
      return true;
    } catch {
      // Fallback to CPU delegate if WebGL/GPU delegate fails on restricted devices
      try {
        const vision = await FilesetResolver.forVisionTasks('/wasm');
        this.handLandmarker = await HandLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath: '/models/hand_landmarker.task', delegate: 'CPU' },
          runningMode: 'VIDEO',
          numHands: 2,
        });
        this.faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath: '/models/face_landmarker.task', delegate: 'CPU' },
          runningMode: 'VIDEO',
          numFaces: 1,
          outputFaceBlendshapes: true,
        });
        this.ready = true;
        this.initError = null;
        return true;
      } catch (err) {
        this.initError = err instanceof Error ? err.message : 'MediaPipe çevrimdışı başlatılamadı.';
        this.ready = false;
        return false;
      }
    }
  }

  processVideoFrame(
    video: HTMLVideoElement,
    timestampMs: number,
    canvas?: HTMLCanvasElement | null,
    mirror = true
  ): ExtractedFrame | null {
    if (!this.ready || !this.handLandmarker || !this.faceLandmarker) return null;
    if (video.readyState < 2 || video.videoWidth === 0) return null;

    const handRes = this.handLandmarker.detectForVideo(video, timestampMs);
    const faceRes = this.faceLandmarker.detectForVideo(video, timestampMs);

    let leftHand: NormalizedLandmark[] | null = null;
    let rightHand: NormalizedLandmark[] | null = null;

    if (handRes.landmarks && handRes.landmarks.length > 0) {
      handRes.landmarks.forEach((lm, idx) => {
        const handedness = handRes.handednesses?.[idx]?.[0]?.categoryName?.toLowerCase();
        if (handedness === 'left') {
          leftHand = lm;
        } else if (handedness === 'right') {
          rightHand = lm;
        } else if (!rightHand) {
          rightHand = lm;
        } else {
          leftHand = lm;
        }
      });
    }

    const faceLandmarks = faceRes.faceLandmarks?.[0] ?? null;
    const faceBlendshapes = faceRes.faceBlendshapes?.[0]?.categories ?? null;

    const raw: RawLandmarkFrame = {
      leftHand,
      rightHand,
      faceLandmarks,
      faceBlendshapes,
    };

    const extracted = extractFeatureFrame(raw);

    if (canvas) {
      this.drawOverlay(canvas, video.videoWidth, video.videoHeight, raw, extracted, mirror);
    }

    return extracted;
  }

  private drawOverlay(
    canvas: HTMLCanvasElement,
    width: number,
    height: number,
    raw: RawLandmarkFrame,
    extracted: ExtractedFrame,
    mirror: boolean
  ): void {
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.clearRect(0, 0, width, height);
    ctx.save();
    if (mirror) {
      ctx.translate(width, 0);
      ctx.scale(-1, 1);
    }

    const drawHand = (pts: NormalizedLandmark[] | null, stroke: string, dot: string) => {
      if (!pts) return;
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 3;
      for (const [a, b] of HAND_CONNECTIONS) {
        const pa = pts[a];
        const pb = pts[b];
        if (!pa || !pb) continue;
        ctx.beginPath();
        ctx.moveTo(pa.x * width, pa.y * height);
        ctx.lineTo(pb.x * width, pb.y * height);
        ctx.stroke();
      }
      ctx.fillStyle = dot;
      for (const p of pts) {
        ctx.beginPath();
        ctx.arc(p.x * width, p.y * height, 4.2, 0, Math.PI * 2);
        ctx.fill();
      }
    };

    drawHand(raw.leftHand as NormalizedLandmark[] | null, '#14B8A6', '#CCFBF1');
    drawHand(raw.rightHand as NormalizedLandmark[] | null, '#38BDF8', '#E0F2FE');

    // Draw key NMM facial points (brows, eyes, lips, chin) cleanly without clutter
    if (raw.faceLandmarks) {
      const nmmColor =
        extracted.nmm.mood === 'urgent'
          ? '#EF4444'
          : extracted.nmm.mood === 'question'
            ? '#F59E0B'
            : extracted.nmm.mood === 'negative'
              ? '#FB7185'
              : '#A7F3D0';
      ctx.fillStyle = nmmColor;
      for (const idx of KEY_FACE_DRAW_INDICES) {
        const p = raw.faceLandmarks[idx];
        if (!p) continue;
        ctx.beginPath();
        ctx.arc(p.x * width, p.y * height, 3.5, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    ctx.restore();
  }

  close(): void {
    this.handLandmarker?.close();
    this.faceLandmarker?.close();
    this.ready = false;
  }
}
