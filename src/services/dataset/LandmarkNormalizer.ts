import type { DatasetHandSample, HandednessLabel, SequenceFrameRecord } from '../../types/dataset';
import type { DetectedHand, HandLandmarkPoint } from '../../types/isl';

export const LANDMARKS_PER_HAND = 21;
export const FEATURES_PER_HAND = LANDMARKS_PER_HAND * 3; // 63
export const WRIST_TRAJECTORY_DIM = 6; // [leftDx, leftDy, leftDz, rightDx, rightDy, rightDz]
export const PRESENCE_MASK_DIM = 2; // [leftMask, rightMask]

export const LEGACY_DUAL_HAND_FEATURE_DIM = FEATURES_PER_HAND * 2 + PRESENCE_MASK_DIM; // 128
export const DUAL_HAND_FEATURE_DIM =
  FEATURES_PER_HAND * 2 + WRIST_TRAJECTORY_DIM + PRESENCE_MASK_DIM; // 134

export const UNIFIED_SEQUENCE_WINDOW_SIZE = 30;

export interface CanonicalHandSlotPair<T extends Pick<DatasetHandSample, 'handedness' | 'landmarks'> | DetectedHand> {
  left: T | null;
  right: T | null;
  leftHandedness: HandednessLabel | null;
  rightHandedness: HandednessLabel | null;
}

export interface NormalizedSequenceTensor {
  features: number[][]; // shape (windowSize, 134)
  frameValidityMask: Array<0 | 1>; // length windowSize
  validFrameCount: number;
  originalFrameCount: number;
  originalSequenceDuration: number;
  featureDim: number;
  windowSize: number;
}

function round6(value: number): number {
  return Number(value.toFixed(6));
}

/**
 * Deterministically maps 1 or 2 hands into canonical [Left, Right] slots.
 * - 1-hand Right -> right slot; 1-hand Left or Unknown -> left slot
 * - 2 hands -> sorted Left before Right, tie-broken by wrist x coordinate
 */
export function assignCanonicalHandSlots<
  T extends Pick<DatasetHandSample, 'handedness' | 'landmarks'> | DetectedHand,
>(hands: T[]): CanonicalHandSlotPair<T> {
  if (!hands || hands.length === 0) {
    return { left: null, right: null, leftHandedness: null, rightHandedness: null };
  }

  if (hands.length === 1) {
    const single = hands[0];
    if (single.handedness === 'Right') {
      return {
        left: null,
        right: single,
        leftHandedness: null,
        rightHandedness: single.handedness,
      };
    }
    return {
      left: single,
      right: null,
      leftHandedness: single.handedness,
      rightHandedness: null,
    };
  }

  const sorted = [...hands.slice(0, 2)].sort((a, b) => {
    const rankA = a.handedness === 'Left' ? 0 : a.handedness === 'Right' ? 1 : 2;
    const rankB = b.handedness === 'Left' ? 0 : b.handedness === 'Right' ? 1 : 2;
    if (rankA !== rankB) return rankA - rankB;
    return (a.landmarks[0]?.x ?? 0) - (b.landmarks[0]?.x ?? 0);
  });

  return {
    left: sorted[0],
    right: sorted[1],
    leftHandedness: sorted[0].handedness,
    rightHandedness: sorted[1].handedness,
  };
}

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
    x: round6(pt.x / scale),
    y: round6(pt.y / scale),
    z: round6(pt.z / scale),
  }));
}

/**
 * Extracts canonical frame features using optional sequence-level initial wrist anchors
 * so global wrist trajectory (dx, dy, dz) is preserved alongside wrist-relative hand shape.
 *
 * 134-dim Layout:
 * - [0..62]:    Left hand local normalized (x, y, z) x 21
 * - [63..125]:  Right hand local normalized (x, y, z) x 21
 * - [126..128]: Left wrist trajectory relative to sequence anchor (dx, dy, dz)
 * - [129..131]: Right wrist trajectory relative to sequence anchor (dx, dy, dz)
 * - [132]:      Left/Slot0 presence mask (1 or 0)
 * - [133]:      Right/Slot1 presence mask (1 or 0)
 */
export function extractCanonicalFeatureVector(
  hands: Array<Pick<DatasetHandSample, 'handedness' | 'landmarks'> | DetectedHand>,
  anchors?: {
    leftAnchor?: HandLandmarkPoint | null;
    rightAnchor?: HandLandmarkPoint | null;
  },
  featureDim: number = DUAL_HAND_FEATURE_DIM
): number[] {
  const targetDim =
    featureDim === LEGACY_DUAL_HAND_FEATURE_DIM
      ? LEGACY_DUAL_HAND_FEATURE_DIM
      : DUAL_HAND_FEATURE_DIM;
  const vec = new Array<number>(targetDim).fill(0);
  if (!hands || hands.length === 0) return vec;

  const { left, right } = assignCanonicalHandSlots(hands);
  const slotLeft = left ? normalizeSingleHandLandmarks(left.landmarks) : null;
  const slotRight = right ? normalizeSingleHandLandmarks(right.landmarks) : null;

  if (slotLeft && slotLeft.length === LANDMARKS_PER_HAND) {
    for (let i = 0; i < LANDMARKS_PER_HAND; i += 1) {
      vec[i * 3] = slotLeft[i].x;
      vec[i * 3 + 1] = slotLeft[i].y;
      vec[i * 3 + 2] = slotLeft[i].z;
    }
    if (targetDim === DUAL_HAND_FEATURE_DIM && left?.landmarks[0]) {
      const anchor = anchors?.leftAnchor ?? left.landmarks[0];
      vec[126] = round6(left.landmarks[0].x - anchor.x);
      vec[127] = round6(left.landmarks[0].y - anchor.y);
      vec[128] = round6(left.landmarks[0].z - anchor.z);
      vec[132] = 1;
    } else {
      vec[126] = 1;
    }
  }

  if (slotRight && slotRight.length === LANDMARKS_PER_HAND) {
    const offset = FEATURES_PER_HAND;
    for (let i = 0; i < LANDMARKS_PER_HAND; i += 1) {
      vec[offset + i * 3] = slotRight[i].x;
      vec[offset + i * 3 + 1] = slotRight[i].y;
      vec[offset + i * 3 + 2] = slotRight[i].z;
    }
    if (targetDim === DUAL_HAND_FEATURE_DIM && right?.landmarks[0]) {
      const anchor = anchors?.rightAnchor ?? right.landmarks[0];
      vec[129] = round6(right.landmarks[0].x - anchor.x);
      vec[130] = round6(right.landmarks[0].y - anchor.y);
      vec[131] = round6(right.landmarks[0].z - anchor.z);
      vec[133] = 1;
    } else {
      vec[127] = 1;
    }
  }

  return vec;
}

/**
 * Exact deterministic uniform resampling index mapping matching Python integer floor math:
 * `index(t) = (t * (sourceLength - 1)) // (targetLength - 1)` for `t in [0, targetLength - 1]`.
 */
export function computeUniformResampleIndices(
  sourceLength: number,
  targetLength: number = UNIFIED_SEQUENCE_WINDOW_SIZE
): number[] {
  if (sourceLength <= 0 || targetLength <= 0) return [];
  if (targetLength === 1) return [0];
  const indices: number[] = [];
  const denom = targetLength - 1;
  const span = sourceLength - 1;
  for (let t = 0; t < targetLength; t += 1) {
    indices.push(Math.min(sourceLength - 1, Math.floor((t * span) / denom)));
  }
  return indices;
}

/**
 * Normalizes a variable-length sequence into a fixed 30-frame window (zero-padding < 30 frames,
 * uniform resampling > 30 frames) while preserving `frameValidityMask`, `validFrameCount`,
 * `originalFrameCount`, and `originalSequenceDuration`.
 * Padded slots strictly remain zeros with `frameValidityMask[t] = 0`.
 */
export function normalizeSequenceToWindow(
  framesHands: Array<Array<Pick<DatasetHandSample, 'handedness' | 'landmarks'> | DetectedHand>>,
  timestamps?: number[],
  options: {
    windowSize?: number;
    featureDim?: number;
  } = {}
): NormalizedSequenceTensor {
  const windowSize = options.windowSize ?? UNIFIED_SEQUENCE_WINDOW_SIZE;
  const featureDim =
    options.featureDim === LEGACY_DUAL_HAND_FEATURE_DIM
      ? LEGACY_DUAL_HAND_FEATURE_DIM
      : DUAL_HAND_FEATURE_DIM;

  const originalFrameCount = framesHands.length;
  const originalSequenceDuration =
    timestamps && timestamps.length >= 2
      ? Math.max(0, Math.round(timestamps[timestamps.length - 1] - timestamps[0]))
      : 0;

  const features: number[][] = Array.from({ length: windowSize }, () =>
    new Array<number>(featureDim).fill(0)
  );
  const frameValidityMask: Array<0 | 1> = new Array<0 | 1>(windowSize).fill(0);

  if (originalFrameCount === 0) {
    return {
      features,
      frameValidityMask,
      validFrameCount: 0,
      originalFrameCount: 0,
      originalSequenceDuration,
      featureDim,
      windowSize,
    };
  }

  let selectedFrames: Array<
    Array<Pick<DatasetHandSample, 'handedness' | 'landmarks'> | DetectedHand>
  >;

  if (originalFrameCount <= windowSize) {
    selectedFrames = framesHands;
  } else {
    const indices = computeUniformResampleIndices(originalFrameCount, windowSize);
    selectedFrames = indices.map((idx) => framesHands[idx]);
  }

  const validFrameCount = selectedFrames.length;

  // Find sequence-level first-seen Left & Right wrist anchors strictly across valid frames
  let leftAnchor: HandLandmarkPoint | null = null;
  let rightAnchor: HandLandmarkPoint | null = null;
  for (const frame of selectedFrames) {
    const slots = assignCanonicalHandSlots(frame);
    if (!leftAnchor && slots.left?.landmarks[0]) {
      leftAnchor = slots.left.landmarks[0];
    }
    if (!rightAnchor && slots.right?.landmarks[0]) {
      rightAnchor = slots.right.landmarks[0];
    }
    if (leftAnchor && rightAnchor) break;
  }

  for (let t = 0; t < validFrameCount; t += 1) {
    frameValidityMask[t] = 1;
    features[t] = extractCanonicalFeatureVector(
      selectedFrames[t],
      { leftAnchor, rightAnchor },
      featureDim
    );
  }

  return {
    features,
    frameValidityMask,
    validFrameCount,
    originalFrameCount,
    originalSequenceDuration,
    featureDim,
    windowSize,
  };
}

/**
 * Computes a mean feature signature vector across valid frames of a sequence
 * for duplicate detection and sequence similarity checks.
 */
export function computeSequenceSignatureVector(frames: SequenceFrameRecord[]): number[] {
  const meanVec = new Array<number>(DUAL_HAND_FEATURE_DIM).fill(0);
  if (frames.length === 0) return meanVec;

  const normalized = normalizeSequenceToWindow(
    frames.map((f) => f.hands),
    frames.map((f) => f.timestamp)
  );
  if (normalized.validFrameCount === 0) return meanVec;

  for (let t = 0; t < normalized.windowSize; t += 1) {
    if (normalized.frameValidityMask[t] !== 1) continue;
    const row = normalized.features[t];
    for (let i = 0; i < DUAL_HAND_FEATURE_DIM; i += 1) {
      meanVec[i] += row[i];
    }
  }

  for (let i = 0; i < DUAL_HAND_FEATURE_DIM; i += 1) {
    meanVec[i] /= normalized.validFrameCount;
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
