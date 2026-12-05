import type { DatasetHandSample, SequenceFrameRecord } from '../../types/dataset';
import type { DetectedHand, HandLandmarkPoint } from '../../types/isl';

export const LANDMARKS_PER_HAND = 21;
export const FEATURES_PER_HAND = LANDMARKS_PER_HAND * 3; // 63
export const DUAL_HAND_FEATURE_DIM = FEATURES_PER_HAND * 2 + 2; // 126 coords + 2 presence mask flags

/**
 * Normalizes a single 21-point hand relative to its wrist (landmark 0)
 * and scales by the wrist-to-middle-MCP (landmark 9) or max radial span.
 * Matches Python `isl_ml/preprocessing.py` and TensorFlow.js browser inference identically.
 */
export function normalizeSingleHandLandmarks(
  landmarks: HandLandmarkPoint[]
): HandLandmarkPoint[] {
  if (landmarks.length !== LANDMARKS_PER_HAND) {
    return [];
  }

  const wrist = landmarks[0];
  const centered = landmarks.map((pt) => ({
    x: pt.x - wrist.x,
    y: pt.y - wrist.y,
    z: pt.z - wrist.z,
  }));

  // Use wrist (0) -> middle finger MCP (9) distance as primary anatomical scale;
  // fall back to max L2 distance from wrist if needed.
  const midMcp = centered[9];
  const palmDist = Math.hypot(midMcp.x, midMcp.y, midMcp.z);
  let scale = palmDist;

  if (!Number.isFinite(scale) || scale < 1e-4) {
    let maxDist = 0;
    for (const pt of centered) {
      const d = Math.hypot(pt.x, pt.y, pt.z);
      if (d > maxDist) maxDist = d;
    }
    scale = maxDist > 1e-4 ? maxDist : 1;
  }

  return centered.map((pt) => ({
    x: Number((pt.x / scale).toFixed(6)),
    y: Number((pt.y / scale).toFixed(6)),
    z: Number((pt.z / scale).toFixed(6)),
  }));
}

/**
 * Converts 1 or 2 hands into a fixed 128-length feature vector:
 * - [0..62]: Left hand (or single hand slot 0) normalized (x,y,z) x 21
 * - [63..125]: Right hand normalized (x,y,z) x 21 (zero-padded if absent)
 * - [126]: Left/Slot0 presence mask (1 or 0)
 * - [127]: Right/Slot1 presence mask (1 or 0)
 */
export function extractCanonicalFeatureVector(
  hands: Array<Pick<DatasetHandSample, 'handedness' | 'landmarks'> | DetectedHand>
): number[] {
  const vec = new Array<number>(DUAL_HAND_FEATURE_DIM).fill(0);
  if (!hands || hands.length === 0) return vec;

  let slotLeft: HandLandmarkPoint[] | null = null;
  let slotRight: HandLandmarkPoint[] | null = null;

  if (hands.length === 1) {
    const single = hands[0];
    if (single.handedness === 'Right') {
      slotRight = normalizeSingleHandLandmarks(single.landmarks);
    } else {
      slotLeft = normalizeSingleHandLandmarks(single.landmarks);
    }
  } else {
    const sorted = [...hands.slice(0, 2)].sort((a, b) => {
      if (a.handedness === b.handedness) {
        return (a.landmarks[0]?.x ?? 0) - (b.landmarks[0]?.x ?? 0);
      }
      if (a.handedness === 'Left') return -1;
      if (b.handedness === 'Left') return 1;
      return 0;
    });
    slotLeft = normalizeSingleHandLandmarks(sorted[0].landmarks);
    slotRight = normalizeSingleHandLandmarks(sorted[1].landmarks);
  }

  if (slotLeft && slotLeft.length === LANDMARKS_PER_HAND) {
    for (let i = 0; i < LANDMARKS_PER_HAND; i += 1) {
      vec[i * 3] = slotLeft[i].x;
      vec[i * 3 + 1] = slotLeft[i].y;
      vec[i * 3 + 2] = slotLeft[i].z;
    }
    vec[126] = 1;
  }

  if (slotRight && slotRight.length === LANDMARKS_PER_HAND) {
    const offset = FEATURES_PER_HAND;
    for (let i = 0; i < LANDMARKS_PER_HAND; i += 1) {
      vec[offset + i * 3] = slotRight[i].x;
      vec[offset + i * 3 + 1] = slotRight[i].y;
      vec[offset + i * 3 + 2] = slotRight[i].z;
    }
    vec[127] = 1;
  }

  return vec;
}

/**
 * Computes a mean feature signature vector across all frames of a sequence
 * for duplicate detection and sequence similarity checks.
 */
export function computeSequenceSignatureVector(frames: SequenceFrameRecord[]): number[] {
  const meanVec = new Array<number>(DUAL_HAND_FEATURE_DIM).fill(0);
  if (frames.length === 0) return meanVec;

  for (const frame of frames) {
    const fVec = extractCanonicalFeatureVector(frame.hands);
    for (let i = 0; i < DUAL_HAND_FEATURE_DIM; i += 1) {
      meanVec[i] += fVec[i];
    }
  }

  for (let i = 0; i < DUAL_HAND_FEATURE_DIM; i += 1) {
    meanVec[i] /= frames.length;
  }
  return meanVec;
}

export function cosineSimilarity(a: number[], b: number[]): number {
  if (a.length !== b.length || a.length === 0) return 0;
  let dot = 0;
  let magA = 0;
  let magB = 0;
  for (let i = 0; i < a.length; i += 1) {
    dot += a[i] * b[i];
    magA += a[i] * a[i];
    magB += b[i] * b[i];
  }
  if (magA === 0 || magB === 0) return 0;
  return dot / (Math.sqrt(magA) * Math.sqrt(magB));
}

/**
 * Computes a deterministic hash string over normalized frame features + label
 * so duplicate sequence uploads or re-recordings can be flagged consistently.
 */
export function computeSequenceContentHash(
  label: string,
  frames: SequenceFrameRecord[]
): string {
  const sig = computeSequenceSignatureVector(frames);
  const quantized = sig.map((v) => Math.round(v * 100)).join(',');
  const payload = `${label.trim().toLowerCase()}|${frames.length}|${quantized}`;

  // Deterministic 32-bit FNV-1a hash encoded in hex
  let hash = 0x811c9dc5;
  for (let i = 0; i < payload.length; i += 1) {
    hash ^= payload.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  return `seqh_${(hash >>> 0).toString(16).padStart(8, '0')}`;
}
