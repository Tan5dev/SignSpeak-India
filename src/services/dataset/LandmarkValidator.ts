import type {
  DatasetHandSample,
  HandednessLabel,
  LandmarkSampleRecord,
  SampleValidationResult,
} from '../../types/dataset';
import type { DetectedHand, HandLandmarkPoint } from '../../types/isl';

export const EXPECTED_LANDMARKS_PER_HAND = 21;
export const MAX_LABEL_LENGTH = 80;

const VALID_HANDEDNESS: ReadonlySet<string> = new Set(['Left', 'Right', 'Unknown']);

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
  // MediaPipe normalized coordinates sit around [0, 1] with minor margin near frame edges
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

function handednessRank(handedness: HandednessLabel): number {
  if (handedness === 'Left') return 0;
  if (handedness === 'Right') return 1;
  return 2;
}

/**
 * Deterministically orders 1 or 2 detected hands so multi-hand samples preserve
 * consistent slot identity across frames:
 * 1. Canonical handedness rank: Left (0) before Right (1) before Unknown (2)
 * 2. Spatial tie-breaker: smaller wrist X coordinate (landmarks[0].x) first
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

  return sorted.map((hand, idx) => ({
    slotIndex: idx === 0 ? 0 : 1,
    handedness: hand.handedness,
    detectionScore: Number((Number.isFinite(hand.score) ? hand.score : 0).toFixed(4)),
    landmarks: clonePoints(hand.landmarks),
    ...(hand.worldLandmarks &&
    hand.worldLandmarks.length === EXPECTED_LANDMARKS_PER_HAND &&
    hand.worldLandmarks.every(isValidWorldLandmarkPoint)
      ? { worldLandmarks: clonePoints(hand.worldLandmarks) }
      : {}),
  }));
}

export function generateUniqueId(prefix = 'smp'): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return `${prefix}_${crypto.randomUUID()}`;
  }
  const randomPart = Math.random().toString(36).slice(2, 10);
  return `${prefix}_${Date.now().toString(36)}_${randomPart}`;
}

export interface BuildSampleInput {
  id?: string;
  label: string;
  hands: DetectedHand[];
  timestamp: number;
  sessionId: string;
}

/**
 * Validates raw MediaPipe hand landmarks and metadata before saving to IndexedDB.
 */
export function validateAndBuildSample(input: BuildSampleInput): SampleValidationResult {
  const errors: string[] = [];

  const trimmedLabel = typeof input.label === 'string' ? input.label.trim() : '';
  if (!trimmedLabel) {
    errors.push('Sign label cannot be empty.');
  } else if (trimmedLabel.length > MAX_LABEL_LENGTH) {
    errors.push(`Sign label must be ${MAX_LABEL_LENGTH} characters or fewer.`);
  }

  const trimmedSession = typeof input.sessionId === 'string' ? input.sessionId.trim() : '';
  if (!trimmedSession) {
    errors.push('Anonymous session ID is required.');
  }

  if (typeof input.timestamp !== 'number' || !Number.isFinite(input.timestamp) || input.timestamp <= 0) {
    errors.push('Sample timestamp must be a valid positive number.');
  }

  if (!Array.isArray(input.hands) || input.hands.length === 0) {
    errors.push('At least one detected hand is required to capture a sample.');
  } else if (input.hands.length > 2) {
    errors.push('A sample can contain at most two hands.');
  } else {
    input.hands.forEach((hand, handIdx) => {
      if (!hand || !VALID_HANDEDNESS.has(hand.handedness)) {
        errors.push(`Hand ${handIdx + 1} has invalid handedness metadata.`);
      }
      if (!Array.isArray(hand?.landmarks) || hand.landmarks.length !== EXPECTED_LANDMARKS_PER_HAND) {
        errors.push(
          `Hand ${handIdx + 1} must contain exactly ${EXPECTED_LANDMARKS_PER_HAND} landmarks (received ${
            Array.isArray(hand?.landmarks) ? hand.landmarks.length : 0
          }).`
        );
      } else {
        const invalidIdx = hand.landmarks.findIndex((pt) => !isValidLandmarkPoint(pt));
        if (invalidIdx !== -1) {
          errors.push(`Hand ${handIdx + 1} landmark #${invalidIdx} has incomplete or out-of-bounds coordinates.`);
        }
      }
    });
  }

  if (errors.length > 0) {
    return { valid: false, errors };
  }

  const canonicalHands = canonicalizeHands(input.hands);
  const handCount: 1 | 2 = canonicalHands.length === 2 ? 2 : 1;
  const handednessOrder = canonicalHands.map((h) => h.handedness).join(' + ');

  const sample: LandmarkSampleRecord = {
    id: input.id?.trim() || generateUniqueId('isl'),
    label: trimmedLabel,
    labelStatus: 'unverified-working-label',
    hands: canonicalHands,
    handCount,
    handednessOrder,
    timestamp: input.timestamp,
    isoTimestamp: new Date(input.timestamp).toISOString(),
    sessionId: trimmedSession,
  };

  return { valid: true, sample };
}

/**
 * Runtime structural check for persisted records retrieved from IndexedDB.
 */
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
