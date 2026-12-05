import type {
  DatasetHandSample,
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
  computeSequenceContentHash,
  computeSequenceSignatureVector,
  cosineSimilarity,
  normalizeSingleHandLandmarks,
} from './LandmarkNormalizer';

export const EXPECTED_LANDMARKS_PER_HAND = 21;
export const MAX_LABEL_LENGTH = 80;
export const MAX_SIGNER_ID_LENGTH = 48;
export const RECOMMENDED_MIN_SEQUENCE_FRAMES = 8;

const VALID_HANDEDNESS: ReadonlySet<string> = new Set(['Left', 'Right', 'Unknown']);
const VALID_VERIFICATION: ReadonlySet<string> = new Set([
  'unverified',
  'needs_review',
  'verified',
]);

function isValidLandmarkPoint(pt: unknown): pt is HandLandmarkPoint {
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
  if (candidate.x < -0.25 || candidate.x > 1.25 || candidate.y < -0.25 || candidate.y > 1.25) {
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
 * Deterministically orders 1 or 2 detected hands and attaches normalized landmarks
 * plus viewport visibility metrics.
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
  label: string;
  signerId: string;
  sessionId: string;
  captureMode: 'sequence' | 'snapshot';
  rawFrames: RawFrameCaptureInput[];
  verificationStatus?: VerificationStatus;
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
      `Short sequence (${frames.length} frames). Record ${RECOMMENDED_MIN_SEQUENCE_FRAMES}+ frames for temporal LSTM/GRU training.`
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
 * Validates all captured frames and constructs a canonical LandmarkSequenceRecord.
 */
export function validateAndBuildSequence(input: BuildSequenceInput): SequenceValidationResult {
  const errors: string[] = [];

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
  }

  const trimmedSession = typeof input.sessionId === 'string' ? input.sessionId.trim() : '';
  if (!trimmedSession) {
    errors.push('Anonymous session ID is required.');
  }

  if (!Array.isArray(input.rawFrames) || input.rawFrames.length === 0) {
    errors.push('At least one valid hand-landmark frame is required.');
  }

  const validFrames: SequenceFrameRecord[] = [];
  const startTimestamp = input.rawFrames[0]?.timestamp ?? Date.now();

  if (Array.isArray(input.rawFrames)) {
    input.rawFrames.forEach((rawFrame, idx) => {
      if (
        !rawFrame ||
        typeof rawFrame.timestamp !== 'number' ||
        !Number.isFinite(rawFrame.timestamp)
      ) {
        errors.push(`Frame #${idx + 1} has an invalid timestamp.`);
        return;
      }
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
          errors.push(`Frame #${idx + 1} hand ${hIdx + 1} has invalid handedness.`);
          return;
        }
        if (!Array.isArray(hand.landmarks) || hand.landmarks.length !== EXPECTED_LANDMARKS_PER_HAND) {
          errors.push(
            `Frame #${idx + 1} hand ${hIdx + 1} must contain ${EXPECTED_LANDMARKS_PER_HAND} landmarks.`
          );
          return;
        }
        const invalidPt = hand.landmarks.findIndex((pt) => !isValidLandmarkPoint(pt));
        if (invalidPt !== -1) {
          errors.push(`Frame #${idx + 1} hand ${hIdx + 1} landmark #${invalidPt} is invalid.`);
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

  // Most frequent handednessOrder across frames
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

  const sequenceId = input.sequenceId?.trim() || generateUniqueId('seq');
  const contentHash = computeSequenceContentHash(trimmedLabel, validFrames);
  const quality = evaluateSequenceQuality(validFrames, input.captureMode);

  const sequence: LandmarkSequenceRecord = {
    id: sequenceId,
    sequenceId,
    label: trimmedLabel,
    verificationStatus: input.verificationStatus ?? 'unverified',
    captureMode: input.captureMode,
    frames: validFrames,
    frameCount: validFrames.length,
    durationMs: Math.max(0, Math.round(endedAt - startedAt)),
    handCountMode,
    dominantHandednessOrder,
    startedAt,
    endedAt,
    isoTimestamp: new Date(startedAt).toISOString(),
    signerId: trimmedSigner,
    sessionId: trimmedSession,
    contentHash,
    duplicateOfId: null,
    quality,
    syncStatus: 'local-only',
  };

  return { valid: true, sequence };
}

/**
 * Checks whether a candidate sequence closely duplicates an existing sequence under the same label.
 */
export function findNearDuplicateSequence(
  candidate: LandmarkSequenceRecord,
  existingSequences: LandmarkSequenceRecord[],
  similarityThreshold = 0.992
): { duplicateId: string; reason: 'exact-hash' | 'high-similarity'; similarity: number } | null {
  const sameLabel = existingSequences.filter(
    (seq) => seq.id !== candidate.id && seq.label.toLowerCase() === candidate.label.toLowerCase()
  );

  for (const seq of sameLabel) {
    if (seq.contentHash === candidate.contentHash) {
      return { duplicateId: seq.id, reason: 'exact-hash', similarity: 1 };
    }
  }

  const candidateSig = computeSequenceSignatureVector(candidate.frames);
  for (const seq of sameLabel) {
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

export function validateStoredSequence(record: unknown): record is LandmarkSequenceRecord {
  if (!record || typeof record !== 'object') return false;
  const r = record as Partial<LandmarkSequenceRecord>;
  if (typeof r.id !== 'string' || !r.id) return false;
  if (typeof r.sequenceId !== 'string' || !r.sequenceId) return false;
  if (typeof r.label !== 'string' || !r.label.trim()) return false;
  if (typeof r.signerId !== 'string' || !r.signerId.trim()) return false;
  if (typeof r.sessionId !== 'string' || !r.sessionId) return false;
  if (!r.verificationStatus || !VALID_VERIFICATION.has(r.verificationStatus)) return false;
  if (!Array.isArray(r.frames) || r.frames.length === 0) return false;

  return r.frames.every(
    (frame) =>
      frame &&
      typeof frame.timestamp === 'number' &&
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
}

export function validateAndBuildSample(input: BuildSampleInput): SampleValidationResult {
  const seqResult = validateAndBuildSequence({
    sequenceId: input.id,
    label: input.label,
    signerId: 'legacy-signer',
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
