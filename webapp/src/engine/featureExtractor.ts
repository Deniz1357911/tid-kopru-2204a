import { FEATURE_DIM } from '../data/tidSchema';

export interface Point3D {
  x: number;
  y: number;
  z: number;
}

export interface BlendshapeCategory {
  categoryName: string;
  score: number;
}

export interface RawLandmarkFrame {
  leftHand: Point3D[] | null;
  rightHand: Point3D[] | null;
  faceLandmarks: Point3D[] | null;
  faceBlendshapes: BlendshapeCategory[] | null;
}

export type NmmMood = 'urgent' | 'question' | 'negative' | 'affirmative' | 'neutral';

export interface NmmTelemetry {
  browRaise: number;    // 0..1
  browFurrow: number;   // 0..1
  mouthOpen: number;    // 0..1
  mouthStretch: number; // 0..1
  eyeSquint: number;    // 0..1
  headPitch: number;    // -1..1
  headYaw: number;      // -1..1
  headRoll: number;     // -1..1
  mood: NmmMood;
  moodLabel: string;
}

export interface ExtractedFrame {
  features: Float32Array; // length 158
  hasHands: boolean;
  hasFace: boolean;
  nmm: NmmTelemetry;
}

const EPS = 1e-5;

function dist3(a: Point3D, b: Point3D): number {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  const dz = a.z - b.z;
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

function getBlendshape(list: BlendshapeCategory[] | null, name: string): number | null {
  if (!list) return null;
  const item = list.find((b) => b.categoryName === name);
  return item ? item.score : null;
}

function normalizeHand(hand: Point3D[] | null, out: Float32Array, offset: number): void {
  if (!hand || hand.length < 21) return;
  const wrist = hand[0];
  const midMcp = hand[9];
  const scale = Math.max(dist3(wrist, midMcp), 0.02);
  for (let i = 0; i < 21; i++) {
    const p = hand[i];
    out[offset + i * 3 + 0] = clamp((p.x - wrist.x) / scale, -4, 4);
    out[offset + i * 3 + 1] = clamp((p.y - wrist.y) / scale, -4, 4);
    out[offset + i * 3 + 2] = clamp((p.z - wrist.z) / scale, -4, 4);
  }
}

/**
 * Extracts the exact 158-dimensional normalized vector matching Colab Python contract:
 * [0..62]   Left hand 21x3 (wrist-centered, middle-MCP normalized)
 * [63..125] Right hand 21x3 (wrist-centered, middle-MCP normalized)
 * [126..133] Spatial: [left_present, right_present, lw_rel(x,y,z), rw_rel(x,y,z)]
 * [134..139] NMM signals: [brow_raise_L, brow_raise_R, brow_furrow, mouth_open, mouth_stretch, eye_squint]
 * [140..142] Head pose: [pitch, yaw, roll]
 * [143..157] 5 key face points x 3: brow_center(9), lip_top(13), lip_bottom(14), chin(152), nose_tip(1)
 */
export function extractFeatureFrame(raw: RawLandmarkFrame): ExtractedFrame {
  const out = new Float32Array(FEATURE_DIM);
  const hasLeft = !!(raw.leftHand && raw.leftHand.length >= 21);
  const hasRight = !!(raw.rightHand && raw.rightHand.length >= 21);
  const hasFace = !!(raw.faceLandmarks && raw.faceLandmarks.length >= 300);

  // 1. Hand local coordinates (0..125)
  if (hasLeft) normalizeHand(raw.leftHand, out, 0);
  if (hasRight) normalizeHand(raw.rightHand, out, 63);

  // Face reference origin & scale
  const nose: Point3D = hasFace ? raw.faceLandmarks![1] : { x: 0.5, y: 0.35, z: 0 };
  const leftEyeOuter: Point3D = hasFace ? raw.faceLandmarks![33] : { x: 0.43, y: 0.32, z: 0 };
  const rightEyeOuter: Point3D = hasFace ? raw.faceLandmarks![263] : { x: 0.57, y: 0.32, z: 0 };
  const faceScale = Math.max(dist3(leftEyeOuter, rightEyeOuter), 0.05);

  // 2. Hand presence & relative spatial position (126..133)
  out[126] = hasLeft ? 1 : 0;
  out[127] = hasRight ? 1 : 0;
  if (hasLeft && raw.leftHand) {
    const lw = raw.leftHand[0];
    out[128] = clamp((lw.x - nose.x) / faceScale, -5, 5);
    out[129] = clamp((lw.y - nose.y) / faceScale, -5, 5);
    out[130] = clamp((lw.z - nose.z) / faceScale, -5, 5);
  }
  if (hasRight && raw.rightHand) {
    const rw = raw.rightHand[0];
    out[131] = clamp((rw.x - nose.x) / faceScale, -5, 5);
    out[132] = clamp((rw.y - nose.y) / faceScale, -5, 5);
    out[133] = clamp((rw.z - nose.z) / faceScale, -5, 5);
  }

  // 3. Facial NMM signals (134..139) + Head Pose (140..142) + Key face landmarks (143..157)
  let browRaiseL = 0;
  let browRaiseR = 0;
  let browFurrow = 0;
  let mouthOpen = 0;
  let mouthStretch = 0;
  let eyeSquint = 0;
  let headPitch = 0;
  let headYaw = 0;
  let headRoll = 0;

  if (hasFace && raw.faceLandmarks) {
    const fl = raw.faceLandmarks;
    const bs = raw.faceBlendshapes;

    const bsInnerUp = getBlendshape(bs, 'browInnerUp');
    const bsOuterUpL = getBlendshape(bs, 'browOuterUpLeft');
    const bsOuterUpR = getBlendshape(bs, 'browOuterUpRight');
    const bsDownL = getBlendshape(bs, 'browDownLeft');
    const bsDownR = getBlendshape(bs, 'browDownRight');
    const bsJawOpen = getBlendshape(bs, 'jawOpen');
    const bsStretchL = getBlendshape(bs, 'mouthStretchLeft');
    const bsStretchR = getBlendshape(bs, 'mouthStretchRight');
    const bsSquintL = getBlendshape(bs, 'eyeSquintLeft');
    const bsSquintR = getBlendshape(bs, 'eyeSquintRight');

    if (bsInnerUp !== null && bsJawOpen !== null) {
      browRaiseL = clamp((bsInnerUp + (bsOuterUpL ?? bsInnerUp)) * 0.5, 0, 1);
      browRaiseR = clamp((bsInnerUp + (bsOuterUpR ?? bsInnerUp)) * 0.5, 0, 1);
      browFurrow = clamp(((bsDownL ?? 0) + (bsDownR ?? 0)) * 0.5, 0, 1);
      mouthOpen = clamp(bsJawOpen, 0, 1);
      mouthStretch = clamp(((bsStretchL ?? 0) + (bsStretchR ?? 0)) * 0.5, 0, 1);
      eyeSquint = clamp(((bsSquintL ?? 0) + (bsSquintR ?? 0)) * 0.5, 0, 1);
    } else {
      // Geometric fallback from FaceMesh landmarks
      const browL = fl[66];
      const eyeL = fl[159];
      const browR = fl[296];
      const eyeR = fl[386];
      const lipTop = fl[13];
      const lipBot = fl[14];
      const mouthL = fl[61];
      const mouthR = fl[291];

      const bDistL = Math.abs(eyeL.y - browL.y) / faceScale;
      const bDistR = Math.abs(eyeR.y - browR.y) / faceScale;
      browRaiseL = clamp((bDistL - 0.16) * 5, 0, 1);
      browRaiseR = clamp((bDistR - 0.16) * 5, 0, 1);
      browFurrow = clamp((0.18 - (bDistL + bDistR) * 0.5) * 6, 0, 1);
      mouthOpen = clamp((dist3(lipTop, lipBot) / faceScale) * 2.5, 0, 1);
      mouthStretch = clamp((dist3(mouthL, mouthR) / faceScale - 0.45) * 3, 0, 1);
      eyeSquint = 0.1;
    }

    // Head pose approximation from canonical face points
    const eyeMidX = (leftEyeOuter.x + rightEyeOuter.x) * 0.5;
    const eyeMidY = (leftEyeOuter.y + rightEyeOuter.y) * 0.5;
    const chin = fl[152];
    const faceHeight = Math.max(Math.abs(chin.y - eyeMidY), EPS);
    headYaw = clamp(((nose.x - eyeMidX) / faceScale) * 2.2, -1, 1);
    headPitch = clamp(((nose.y - eyeMidY) / faceHeight - 0.36) * 3.0, -1, 1);
    headRoll = clamp(Math.atan2(rightEyeOuter.y - leftEyeOuter.y, rightEyeOuter.x - leftEyeOuter.x), -1, 1);

    out[134] = browRaiseL;
    out[135] = browRaiseR;
    out[136] = browFurrow;
    out[137] = mouthOpen;
    out[138] = mouthStretch;
    out[139] = eyeSquint;

    out[140] = headPitch;
    out[141] = headYaw;
    out[142] = headRoll;

    const keyIds = [9, 13, 14, 152, 1];
    for (let k = 0; k < keyIds.length; k++) {
      const p = fl[keyIds[k]];
      out[143 + k * 3 + 0] = clamp((p.x - nose.x) / faceScale, -3, 3);
      out[143 + k * 3 + 1] = clamp((p.y - nose.y) / faceScale, -3, 3);
      out[143 + k * 3 + 2] = clamp((p.z - nose.z) / faceScale, -3, 3);
    }
  }

  const browRaise = (browRaiseL + browRaiseR) * 0.5;
  let mood: NmmMood = 'neutral';
  let moodLabel = 'Nötr Mimik';

  if (browFurrow > 0.42 && (mouthOpen > 0.25 || mouthStretch > 0.32)) {
    mood = 'urgent';
    moodLabel = 'Acil / Ağrı Mimiği';
  } else if (browRaise > 0.38) {
    mood = 'question';
    moodLabel = 'Soru Mimiği (Kaş Kalkık)';
  } else if (browFurrow > 0.4 && Math.abs(headYaw) > 0.22) {
    mood = 'negative';
    moodLabel = 'Olumsuzluk Mimiği';
  } else if (headPitch > 0.25) {
    mood = 'affirmative';
    moodLabel = 'Onay / Baş Hareketi';
  }

  return {
    features: out,
    hasHands: hasLeft || hasRight,
    hasFace,
    nmm: {
      browRaise,
      browFurrow,
      mouthOpen,
      mouthStretch,
      eyeSquint,
      headPitch,
      headYaw,
      headRoll,
      mood,
      moodLabel,
    },
  };
}
