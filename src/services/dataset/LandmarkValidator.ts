import type {
  DatasetHandSample,
  FrameHandednessEntry,
  GestureCategory,
  HandednessLabel,
  LandmarkSampleRecord,
  LandmarkSequenceRecord,
  QualityGrade,
  SampleValidationResult,
  SequenceFrameRecord,
  SequenceQualityReport,
  SequenceValidationResult,
  VerificationStatus,
} from '../../types/dataset';
import type { DetectedHand, HandLandmarkPoint } from '../../types/isl';
import {
  assignCanonicalHandSlots,
  computeSequenceContentHash,
  computeSequenceSignatureVector,
  cosineSimilarity,
  normalizeSequenceToWindow,
  normalizeSingleHandLandmarks,
  UNIFIED_SEQUENCE_WINDOW_SIZE,
} from './LandmarkNormalizer';

export const EXPECTED_LANDMARKS_PER_HAND = 21;
export const MAX_LABEL_LENGTH = 80;
export const MAX_SIGNER_ID_LENGTH = 48;
export const RECOMMENDED_MIN_SEQUENCE_FRAMES = 8;

/**
 * Normalized image-plane coordinate tolerance for MediaPipe x and y.
 * Allows slight boundary overshoot near frame edges while rejecting corrupted values.
 * Note: z represents relative depth and is NOT constrained to this x/y viewport range.
 */
export const MIN_IMAGE_COORD_TOLERANCE = -0.25;
export const MAX_IMAGE_COORD_TOLERANCE = 1.25;

const VALID_HANDEDNESS: ReadonlySet<string> = new Set(['Left', 'Right', 'Unknown']);
const VALID_VERIFICATION: ReadonlySet<string> = new Set([
  'unverified',
  'needs_review',
  'verified',
]);
const VALID_CATEGORIES: ReadonlySet<string> = new Set(['ISL_SIGN', 'HAND_ACTION']);

const DISALLOWED_SHARED_SIGNER_IDS: ReadonlySet<string> = new Set([
  'signer_01',
  'default',
  'unknown',
  'test',
  'legacy-signer',
  'anon',
  'anonymous',
  'user',
  'guest',
]);

export function isSharedPlaceholderSignerId(signerId: string): boolean {
  const normalized = signerId.trim().toLowerCase();
  if (!normalized) return true;
  return DISALLOWED_SHARED_SIGNER_IDS.has(normalized);
}

/**
 * Semantic landmark validation:
 * - All x, y, z values must be finite numbers.
 * - x and y are normalized image coordinates validated against [MIN_IMAGE_COORD_TOLERANCE, MAX_IMAGE_COORD_TOLERANCE].
 * - z is relative wrist-scale depth validated strictly for finiteness (not clamped to x/y bounds).
 */
export function isValidLandmarkPoint(pt: unknown): pt is HandLandmarkPoint {
  if (!pt || typeof pt !== 'object') return false;
  const candidate = pt as Record<string, unknown>;
  if (
    typeof candidate.x !== 'number' ||
    typeof candidate.y !== 'number' ||
    typeof candidate.z !== 'number'
  ) {
    return false;
  }
  if (
    !Number.isFinite(candidate.x) ||
    !Number.isFinite(candidate.y) ||
    !Number.isFinite(candidate.z)
  ) {
    return false;
  }
  if (
    candidate.x < MIN_IMAGE_COORD_TOLERANCE ||
    candidate.x > MAX_IMAGE_COORD_TOLERANCE ||
    candidate.y < MIN_IMAGE_COORD_TOLERANCE ||
    candidate.y > MAX_IMAGE_COORD_TOLERANCE
  ) {
    return false;
  }
  return true;
}

function isValidWorldLandmarkPoint(pt: unknown): pt is HandLandmarkPoint {
  if (!pt || typeof pt !== 'object') return false;
  const candidate = pt as Record<string, unknown>;
  return (
    typeof candidate.x === 'number' &&
    typeof candidate.y === 'number' &&
    typeof candidate.z === 'number' &&
    Number.isFinite(candidate.x) &&
    Number.isFinite(candidate.y) &&
    Number.isFinite(candidate.z)
  );
}

function clonePoints(points: HandLandmarkPoint[]): HandLandmarkPoint[] {
  return points.map((pt) => ({
    x: Number(pt.x.toFixed(6)),
    y: Number(pt.y.toFixed(6)),
    z: Number(pt.z.toFixed(6)),
  }));
}

function computeHandVisibilityScore(points: HandLandmarkPoint[]): number {
  if (points.length === 0) return 0;
  let insideCount = 0;
  for (const pt of points) {
    if (pt.x >= 0 && pt.x <= 1 && pt.y >= 0 && pt.y <= 1) {
      insideCount += 1;
    }
  }
  return Number((insideCount / points.length).toFixed(4));
}

function handednessRank(handedness: HandednessLabel): number {
  if (handedness === 'Left') return 0;
  if (handedness === 'Right') return 1;
  return 2;
}

/**
 * Deterministically orders 1 or 2 detected hands (`Left` before `Right`, tie-broken by wrist X)
 * and attaches normalized landmarks plus viewport visibility metrics.
 */
export function canonicalizeHands(hands: DetectedHand[]): DatasetHandSample[] {
  const limited = hands.slice(0, 2);
  const sorted = [...limited].sort((a, b) => {
    const rankDiff = handednessRank(a.handedness) - handednessRank(b.handedness);
    if (rankDiff !== 0) return rankDiff;
    const ax = a.landmarks[0]?.x ?? 0;
    const bx = b.landmarks[0]?.x ?? 0;
    return ax - bx;
  });

  return sorted.map((hand, idx) => {
    const rawCloned = clonePoints(hand.landmarks);
    const normalized = normalizeSingleHandLandmarks(rawCloned);
    return {
      slotIndex: idx === 0 ? 0 : 1,
      handedness: hand.handedness,
      detectionScore: Number((Number.isFinite(hand.score) ? hand.score : 0).toFixed(4)),
      visibilityScore: computeHandVisibilityScore(rawCloned),
      landmarks: rawCloned,
      normalizedLandmarks: normalized,
      ...(hand.worldLandmarks &&
      hand.worldLandmarks.length === EXPECTED_LANDMARKS_PER_HAND &&
      hand.worldLandmarks.every(isValidWorldLandmarkPoint)
        ? { worldLandmarks: clonePoints(hand.worldLandmarks) }
        : {}),
    };
  });
}

export function deriveUnifiedSequenceArrays(frames: SequenceFrameRecord[]): {
  timestamps: number[];
  leftHandLandmarks: Array<HandLandmarkPoint[] | null>;
  rightHandLandmarks: Array<HandLandmarkPoint[] | null>;
  handPresenceMasks: Array<[0 | 1, 0 | 1]>;
  handedness: FrameHandednessEntry[];
  originalFrameCount: number;
  originalSequenceDuration: number;
  validFrameCount: number;
  frameValidityMask: Array<0 | 1>;
} {
  const timestamps: number[] = [];
  const leftHandLandmarks: Array<HandLandmarkPoint[] | null> = [];
  const rightHandLandmarks: Array<HandLandmarkPoint[] | null> = [];
  const handPresenceMasks: Array<[0 | 1, 0 | 1]> = [];
  const handedness: FrameHandednessEntry[] = [];

  for (const frame of frames) {
    timestamps.push(frame.timestamp);
    const slots = assignCanonicalHandSlots(frame.hands);
    const hasLeft: 0 | 1 = slots.left ? 1 : 0;
    const hasRight: 0 | 1 = slots.right ? 1 : 0;

    leftHandLandmarks.push(slots.left ? clonePoints(slots.left.landmarks) : null);
    rightHandLandmarks.push(slots.right ? clonePoints(slots.right.landmarks) : null);
    handPresenceMasks.push([hasLeft, hasRight]);

    const presentSlots: Array<'Left' | 'Right'> = [];
    if (hasLeft === 1) presentSlots.push('Left');
    if (hasRight === 1) presentSlots.push('Right');

    handedness.push({
      left: slots.leftHandedness,
      right: slots.rightHandedness,
      presentSlots,
      order: frame.handednessOrder,
    });
  }

  const tensorMeta = normalizeSequenceToWindow(
    frames.map((f) => f.hands),
    timestamps,
    { windowSize: UNIFIED_SEQUENCE_WINDOW_SIZE }
  );

  return {
    timestamps,
    leftHandLandmarks,
    rightHandLandmarks,
    handPresenceMasks,
    handedness,
    originalFrameCount: tensorMeta.originalFrameCount,
    originalSequenceDuration: tensorMeta.originalSequenceDuration,
    validFrameCount: tensorMeta.validFrameCount,
    frameValidityMask: tensorMeta.frameValidityMask,
  };
}

export function generateUniqueId(prefix = 'smp'): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return `${prefix}_${crypto.randomUUID()}`;
  }
  const randomPart = Math.random().toString(36).slice(2, 10);
  return `${prefix}_${Date.now().toString(36)}_${randomPart}`;
}

export interface RawFrameCaptureInput {
  hands: DetectedHand[];
  timestamp: number;
}

export interface BuildSequenceInput {
  sequenceId?: string;
  category?: GestureCategory;
  label: string;
  signerId: string;
  sessionId: string;
  captureMode: 'sequence' | 'snapshot';
  rawFrames: RawFrameCaptureInput[];
  verificationStatus?: VerificationStatus;
  existingSequenceIds?: ReadonlySet<string>;
}

export function evaluateSequenceQuality(
  frames: SequenceFrameRecord[],
  captureMode: 'sequence' | 'snapshot'
): SequenceQualityReport {
  const warnings: string[] = [];
  if (frames.length === 0) {
    return {
      grade: 'low',
      completenessScore: 0,
      visibilityScore: 0,
      stabilityScore: 0,
      handDropoutCount: 0,
      clippedLandmarkFrames: 0,
      warnings: ['Sequence contains zero valid frames.'],
    };
  }

  let totalVisibility = 0;
  let totalHandSamples = 0;
  let clippedFrames = 0;
  let handCountChanges = 0;
  let prevHandCount = frames[0].handCount;

  frames.forEach((frame, idx) => {
    let frameClipped = false;
    frame.hands.forEach((hand) => {
      totalVisibility += hand.visibilityScore;
      totalHandSamples += 1;
      if (hand.visibilityScore < 0.9) {
        frameClipped = true;
      }
    });
    if (frameClipped) clippedFrames += 1;
    if (idx > 0 && frame.handCount !== prevHandCount) {
      handCountChanges += 1;
    }
    prevHandCount = frame.handCount;
  });

  const avgVisibility = totalHandSamples > 0 ? totalVisibility / totalHandSamples : 0;
  const completenessScore =
    captureMode === 'snapshot'
      ? 1
      : Math.min(1, Number((frames.length / RECOMMENDED_MIN_SEQUENCE_FRAMES).toFixed(3)));
  const stabilityScore =
    frames.length <= 1
      ? 1
      : Math.max(0, Number((1 - handCountChanges / Math.max(1, frames.length - 1)).toFixed(3)));

  if (captureMode === 'sequence' && frames.length < RECOMMENDED_MIN_SEQUENCE_FRAMES) {
    warnings.push(
      `Short sequence (${frames.length} frames). Record ${RECOMMENDED_MIN_SEQUENCE_FRAMES}+ frames for temporal modeling.`
    );
  }
  if (handCountChanges > 0) {
    warnings.push(`Hand count shifted ${handCountChanges} time(s) mid-sequence.`);
  }
  if (clippedFrames > 0) {
    warnings.push(`${clippedFrames} frame(s) had landmarks near or outside the camera edge.`);
  }
  if (avgVisibility < 0.85) {
    warnings.push('Average hand landmark visibility is below 85%.');
  }

  const combined = completenessScore * 0.35 + avgVisibility * 0.4 + stabilityScore * 0.25;
  let grade: QualityGrade = 'high';
  if (combined < 0.65 || (captureMode === 'sequence' && frames.length < 4)) {
    grade = 'low';
  } else if (combined < 0.85 || warnings.length > 0) {
    grade = 'medium';
  }

  return {
    grade,
    completenessScore: Number(completenessScore.toFixed(3)),
    visibilityScore: Number(avgVisibility.toFixed(3)),
    stabilityScore: Number(stabilityScore.toFixed(3)),
    handDropoutCount: handCountChanges,
    clippedLandmarkFrames: clippedFrames,
    warnings,
  };
}

/**
 * Validates all captured frames across all 8 integrity rules and constructs a canonical
 * unified `LandmarkSequenceRecord`.
 */
export function validateAndBuildSequence(input: BuildSequenceInput): SequenceValidationResult {
  const errors: string[] = [];

  const category: GestureCategory = input.category ?? 'ISL_SIGN';
  if (!VALID_CATEGORIES.has(category)) {
    errors.push(`Unsupported gesture category "${String(input.category)}".`);
  }

  const verificationStatus: VerificationStatus = input.verificationStatus ?? 'unverified';
  if (!VALID_VERIFICATION.has(verificationStatus)) {
    errors.push(`Invalid verification status "${String(input.verificationStatus)}".`);
  }

  const trimmedLabel = typeof input.label === 'string' ? input.label.trim() : '';
  if (!trimmedLabel) {
    errors.push('Sign label cannot be empty.');
  } else if (trimmedLabel.length > MAX_LABEL_LENGTH) {
    errors.push(`Sign label must be ${MAX_LABEL_LENGTH} characters or fewer.`);
  }

  const trimmedSigner = typeof input.signerId === 'string' ? input.signerId.trim() : '';
  if (!trimmedSigner) {
    errors.push('Signer ID cannot be empty.');
  } else if (trimmedSigner.length > MAX_SIGNER_ID_LENGTH) {
    errors.push(`Signer ID must be ${MAX_SIGNER_ID_LENGTH} characters or fewer.`);
  } else if (isSharedPlaceholderSignerId(trimmedSigner)) {
    errors.push(
      `Signer ID "${trimmedSigner}" is a shared placeholder. Use a unique pseudonymous signer ID (e.g., signer_a7b3c91d).`
    );
  }

  const trimmedSession = typeof input.sessionId === 'string' ? input.sessionId.trim() : '';
  if (!trimmedSession) {
    errors.push('Anonymous session ID is required.');
  }

  const sequenceId = input.sequenceId?.trim() || generateUniqueId('seq');
  if (input.existingSequenceIds && input.existingSequenceIds.has(sequenceId)) {
    errors.push(`Duplicate sequenceId "${sequenceId}" already exists in local storage.`);
  }

  if (!Array.isArray(input.rawFrames) || input.rawFrames.length === 0) {
    errors.push('Sequence is empty: at least one valid hand-landmark frame is required.');
  }

  const validFrames: SequenceFrameRecord[] = [];
  const startTimestamp = input.rawFrames[0]?.timestamp ?? Date.now();
  let prevTs = -Infinity;

  if (Array.isArray(input.rawFrames)) {
    input.rawFrames.forEach((rawFrame, idx) => {
      if (
        !rawFrame ||
        typeof rawFrame.timestamp !== 'number' ||
        !Number.isFinite(rawFrame.timestamp) ||
        rawFrame.timestamp <= 0
      ) {
        errors.push(`Frame #${idx + 1} is missing a valid finite timestamp.`);
        return;
      }
      if (rawFrame.timestamp < prevTs) {
        errors.push(`Frame #${idx + 1} timestamp regressed out of chronological order.`);
        return;
      }
      prevTs = rawFrame.timestamp;

      if (!Array.isArray(rawFrame.hands) || rawFrame.hands.length === 0) {
        errors.push(`Frame #${idx + 1} has no detected hands.`);
        return;
      }
      if (rawFrame.hands.length > 2) {
        errors.push(`Frame #${idx + 1} has more than 2 hands.`);
        return;
      }

      for (let hIdx = 0; hIdx < rawFrame.hands.length; hIdx += 1) {
        const hand = rawFrame.hands[hIdx];
        if (!hand || !VALID_HANDEDNESS.has(hand.handedness)) {
          errors.push(`Frame #${idx + 1} hand ${hIdx + 1} has incomplete or invalid handedness.`);
          return;
        }
        if (typeof hand.score !== 'number' || !Number.isFinite(hand.score)) {
          errors.push(`Frame #${idx + 1} hand ${hIdx + 1} is missing a finite detection score.`);
          return;
        }
        if (!Array.isArray(hand.landmarks) || hand.landmarks.length !== EXPECTED_LANDMARKS_PER_HAND) {
          errors.push(
            `Frame #${idx + 1} hand ${hIdx + 1} must contain exactly ${EXPECTED_LANDMARKS_PER_HAND} landmarks.`
          );
          return;
        }
        const invalidPt = hand.landmarks.findIndex((pt) => !isValidLandmarkPoint(pt));
        if (invalidPt !== -1) {
          errors.push(
            `Frame #${idx + 1} hand ${hIdx + 1} landmark #${invalidPt} has invalid coordinates (x,y must be in [${MIN_IMAGE_COORD_TOLERANCE}, ${MAX_IMAGE_COORD_TOLERANCE}] and x,y,z finite).`
          );
          return;
        }
      }

      const canonical = canonicalizeHands(rawFrame.hands);
      const handCount: 1 | 2 = canonical.length === 2 ? 2 : 1;
      validFrames.push({
        frameIndex: idx,
        timestamp: rawFrame.timestamp,
        relativeTimeMs: Math.max(0, Math.round(rawFrame.timestamp - startTimestamp)),
        hands: canonical,
        handCount,
        handednessOrder: canonical.map((h) => h.handedness).join(' + '),
      });
    });
  }

  if (errors.length > 0 || validFrames.length === 0) {
    return { valid: false, errors: errors.length > 0 ? errors : ['No valid frames recorded.'] };
  }

  const startedAt = validFrames[0].timestamp;
  const endedAt = validFrames[validFrames.length - 1].timestamp;
  const oneHandFrames = validFrames.filter((f) => f.handCount === 1).length;
  const twoHandFrames = validFrames.filter((f) => f.handCount === 2).length;
  const handCountMode: 'one-hand' | 'two-hand' | 'mixed' =
    oneHandFrames > 0 && twoHandFrames > 0
      ? 'mixed'
      : twoHandFrames > 0
        ? 'two-hand'
        : 'one-hand';

  const orderCounts = new Map<string, number>();
  for (const frame of validFrames) {
    orderCounts.set(frame.handednessOrder, (orderCounts.get(frame.handednessOrder) ?? 0) + 1);
  }
  let dominantHandednessOrder = validFrames[0].handednessOrder;
  let maxOrderCount = -1;
  for (const [order, cnt] of orderCounts.entries()) {
    if (cnt > maxOrderCount) {
      maxOrderCount = cnt;
      dominantHandednessOrder = order;
    }
  }

  const contentHash = computeSequenceContentHash(trimmedLabel, validFrames);
  const quality = evaluateSequenceQuality(validFrames, input.captureMode);
  const unifiedArrays = deriveUnifiedSequenceArrays(validFrames);

  const sequence: LandmarkSequenceRecord = {
    id: sequenceId,
    sequenceId,
    signerId: trimmedSigner,
    sessionId: trimmedSession,
    category,
    label: trimmedLabel,
    verificationStatus,
    captureMode: input.captureMode,
    timestamps: unifiedArrays.timestamps,
    leftHandLandmarks: unifiedArrays.leftHandLandmarks,
    rightHandLandmarks: unifiedArrays.rightHandLandmarks,
    handPresenceMasks: unifiedArrays.handPresenceMasks,
    handedness: unifiedArrays.handedness,
    originalFrameCount: unifiedArrays.originalFrameCount,
    originalSequenceDuration: unifiedArrays.originalSequenceDuration,
    validFrameCount: unifiedArrays.validFrameCount,
    frameValidityMask: unifiedArrays.frameValidityMask,
    frames: validFrames,
    frameCount: validFrames.length,
    durationMs: unifiedArrays.originalSequenceDuration,
    handCountMode,
    dominantHandednessOrder,
    startedAt,
    endedAt,
    isoTimestamp: new Date(startedAt).toISOString(),
    contentHash,
    duplicateOfId: null,
    quality,
    syncStatus: 'local-only',
  };

  return { valid: true, sequence };
}

/**
 * Checks whether a candidate sequence closely duplicates an existing sequence under the same
 * category & label.
 */
export function findNearDuplicateSequence(
  candidate: LandmarkSequenceRecord,
  existingSequences: LandmarkSequenceRecord[],
  similarityThreshold = 0.992
): { duplicateId: string; reason: 'exact-hash' | 'high-similarity'; similarity: number } | null {
  const sameScope = existingSequences.filter(
    (seq) =>
      seq.id !== candidate.id &&
      (seq.category ?? 'ISL_SIGN') === candidate.category &&
      seq.label.toLowerCase() === candidate.label.toLowerCase()
  );

  for (const seq of sameScope) {
    if (seq.contentHash === candidate.contentHash) {
      return { duplicateId: seq.id, reason: 'exact-hash', similarity: 1 };
    }
  }

  const candidateSig = computeSequenceSignatureVector(candidate.frames);
  for (const seq of sameScope) {
    if (Math.abs(seq.frameCount - candidate.frameCount) > 3) continue;
    const sim = cosineSimilarity(candidateSig, computeSequenceSignatureVector(seq.frames));
    if (sim >= similarityThreshold) {
      return {
        duplicateId: seq.id,
        reason: 'high-similarity',
        similarity: Number(sim.toFixed(4)),
      };
    }
  }

  return null;
}

/**
 * Hydrates historical v1/v2 IndexedDB sequence records into the unified schema,
 * defaulting missing `category` to `'ISL_SIGN'` and deriving unified arrays/padding masks.
 */
export function hydrateLegacySequenceRecord(record: unknown): LandmarkSequenceRecord | null {
  if (!record || typeof record !== 'object') return null;
  const r = record as Partial<LandmarkSequenceRecord>;
  if (typeof r.id !== 'string' || !r.id) return null;
  if (typeof r.sequenceId !== 'string' || !r.sequenceId) return null;
  if (typeof r.label !== 'string' || !r.label.trim()) return null;
  if (typeof r.signerId !== 'string' || !r.signerId.trim()) return null;
  if (typeof r.sessionId !== 'string' || !r.sessionId) return null;
  if (!r.verificationStatus || !VALID_VERIFICATION.has(r.verificationStatus)) return null;
  if (!Array.isArray(r.frames) || r.frames.length === 0) return null;

  const framesValid = r.frames.every(
    (frame) =>
      frame &&
      typeof frame.timestamp === 'number' &&
      Number.isFinite(frame.timestamp) &&
      Array.isArray(frame.hands) &&
      (frame.hands.length === 1 || frame.hands.length === 2) &&
      frame.hands.every(
        (hand) =>
          hand &&
          VALID_HANDEDNESS.has(hand.handedness) &&
          Array.isArray(hand.landmarks) &&
          hand.landmarks.length === EXPECTED_LANDMARKS_PER_HAND &&
          hand.landmarks.every(isValidLandmarkPoint)
      )
  );
  if (!framesValid) return null;

  const category: GestureCategory =
    r.category && VALID_CATEGORIES.has(r.category) ? r.category : 'ISL_SIGN';

  const hasUnifiedArrays =
    Array.isArray(r.timestamps) &&
    r.timestamps.length === r.frames.length &&
    Array.isArray(r.leftHandLandmarks) &&
    Array.isArray(r.rightHandLandmarks) &&
    Array.isArray(r.handPresenceMasks) &&
    Array.isArray(r.handedness) &&
    Array.isArray(r.frameValidityMask) &&
    r.frameValidityMask.length === UNIFIED_SEQUENCE_WINDOW_SIZE &&
    typeof r.originalFrameCount === 'number' &&
    typeof r.originalSequenceDuration === 'number' &&
    typeof r.validFrameCount === 'number';

  const derived = hasUnifiedArrays ? null : deriveUnifiedSequenceArrays(r.frames);

  return {
    ...(r as LandmarkSequenceRecord),
    category,
    timestamps: hasUnifiedArrays ? r.timestamps! : derived!.timestamps,
    leftHandLandmarks: hasUnifiedArrays ? r.leftHandLandmarks! : derived!.leftHandLandmarks,
    rightHandLandmarks: hasUnifiedArrays ? r.rightHandLandmarks! : derived!.rightHandLandmarks,
    handPresenceMasks: hasUnifiedArrays ? r.handPresenceMasks! : derived!.handPresenceMasks,
    handedness: hasUnifiedArrays ? r.handedness! : derived!.handedness,
    originalFrameCount: hasUnifiedArrays ? r.originalFrameCount! : derived!.originalFrameCount,
    originalSequenceDuration: hasUnifiedArrays
      ? r.originalSequenceDuration!
      : derived!.originalSequenceDuration,
    validFrameCount: hasUnifiedArrays ? r.validFrameCount! : derived!.validFrameCount,
    frameValidityMask: hasUnifiedArrays ? r.frameValidityMask! : derived!.frameValidityMask,
  };
}

export function validateStoredSequence(record: unknown): record is LandmarkSequenceRecord {
  return hydrateLegacySequenceRecord(record) !== null;
}

/**
 * Legacy single-frame builder preserved for backward compatibility.
 */
export interface BuildSampleInput {
  id?: string;
  label: string;
  hands: DetectedHand[];
  timestamp: number;
  sessionId: string;
  signerId?: string;
  category?: GestureCategory;
}

export function validateAndBuildSample(input: BuildSampleInput): SampleValidationResult {
  const fallbackSigner =
    input.signerId && !isSharedPlaceholderSignerId(input.signerId)
      ? input.signerId
      : `signer_legacy_${input.sessionId.slice(0, 8)}`;

  const seqResult = validateAndBuildSequence({
    sequenceId: input.id,
    category: input.category ?? 'ISL_SIGN',
    label: input.label,
    signerId: fallbackSigner,
    sessionId: input.sessionId,
    captureMode: 'snapshot',
    rawFrames: [{ hands: input.hands, timestamp: input.timestamp }],
  });
  if (!seqResult.valid) {
    return { valid: false, errors: seqResult.errors };
  }
  const firstFrame = seqResult.sequence.frames[0];
  return {
    valid: true,
    sample: {
      id: seqResult.sequence.id,
      label: seqResult.sequence.label,
      labelStatus: 'unverified-working-label',
      hands: firstFrame.hands,
      handCount: firstFrame.handCount,
      handednessOrder: firstFrame.handednessOrder,
      timestamp: firstFrame.timestamp,
      isoTimestamp: seqResult.sequence.isoTimestamp,
      sessionId: seqResult.sequence.sessionId,
    },
  };
}

export function validateStoredSample(record: unknown): record is LandmarkSampleRecord {
  if (!record || typeof record !== 'object') return false;
  const r = record as Partial<LandmarkSampleRecord>;
  if (typeof r.id !== 'string' || !r.id) return false;
  if (typeof r.label !== 'string' || !r.label.trim()) return false;
  if (typeof r.sessionId !== 'string' || !r.sessionId) return false;
  if (typeof r.timestamp !== 'number' || !Number.isFinite(r.timestamp)) return false;
  if (!Array.isArray(r.hands) || (r.hands.length !== 1 && r.hands.length !== 2)) return false;

  return r.hands.every(
    (hand) =>
      hand &&
      VALID_HANDEDNESS.has(hand.handedness) &&
      Array.isArray(hand.landmarks) &&
      hand.landmarks.length === EXPECTED_LANDMARKS_PER_HAND &&
      hand.landmarks.every(isValidLandmarkPoint)
  );
}
