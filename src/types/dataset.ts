import type { GestureCategory, HandLandmarkPoint } from './isl';

export type { GestureCategory };

export type HandednessLabel = 'Left' | 'Right' | 'Unknown';

export type VerificationStatus = 'unverified' | 'needs_review' | 'verified';

export type QualityGrade = 'high' | 'medium' | 'low';

/**
 * Initial experimental working labels per category.
 * User-editable and explicitly distinct from certified official ISL ground truth.
 */
export const ISL_SIGN_STARTER_LABELS = [
  'HELLO',
  'YES',
  'NO',
  'THANK_YOU',
  'PLEASE',
] as const;

export const HAND_ACTION_STARTER_LABELS = [
  'WAVE',
  'POINT',
  'THUMBS_UP',
  'OPEN_PALM',
  'FIST',
] as const;

export const CATEGORY_STARTER_LABELS: Record<GestureCategory, readonly string[]> = {
  ISL_SIGN: ISL_SIGN_STARTER_LABELS,
  HAND_ACTION: HAND_ACTION_STARTER_LABELS,
};

export interface DatasetHandSample {
  /**
   * Canonical slot index after deterministic ordering:
   * - 1-hand sample: Left/Unknown -> slot 0, Right -> slot 1 (in sequence arrays) or slot 0 in legacy frame list
   * - 2-hand sample: Left hand = 0, Right hand = 1 (tie-broken by wrist X coordinate)
   */
  slotIndex: 0 | 1;
  handedness: HandednessLabel;
  detectionScore: number;
  /**
   * Fraction of the 21 landmarks inside normalized [0, 1] viewport bounds (0.0 - 1.0).
   */
  visibilityScore: number;
  landmarks: HandLandmarkPoint[];
  /**
   * Wrist-centered, palm-scale-normalized (x, y, z) coordinates matching Python & TF.js preprocessing.
   */
  normalizedLandmarks?: HandLandmarkPoint[];
  worldLandmarks?: HandLandmarkPoint[];
}

export interface SequenceFrameRecord {
  frameIndex: number;
  timestamp: number;
  relativeTimeMs: number;
  hands: DatasetHandSample[];
  handCount: 1 | 2;
  handednessOrder: string;
}

export interface FrameHandednessEntry {
  left: HandednessLabel | null;
  right: HandednessLabel | null;
  presentSlots: Array<'Left' | 'Right'>;
  order: string;
}

export interface SequenceQualityReport {
  grade: QualityGrade;
  completenessScore: number; // 0 - 1
  visibilityScore: number; // 0 - 1
  stabilityScore: number; // 0 - 1
  handDropoutCount: number;
  clippedLandmarkFrames: number;
  warnings: string[];
}

export interface LandmarkSequenceRecord {
  id: string; // Same as sequenceId for primary key
  sequenceId: string;
  signerId: string;
  sessionId: string;
  category: GestureCategory;
  label: string;
  verificationStatus: VerificationStatus;
  verifiedBy?: string;
  verifiedAt?: number;
  captureMode: 'sequence' | 'snapshot';
  /**
   * Unified sequence arrays preserving per-frame timestamps, Left/Right hand coordinates,
   * missing-hand masks, and handedness alongside structured `frames`.
   */
  timestamps: number[];
  leftHandLandmarks: Array<HandLandmarkPoint[] | null>;
  rightHandLandmarks: Array<HandLandmarkPoint[] | null>;
  handPresenceMasks: Array<[0 | 1, 0 | 1]>;
  handedness: FrameHandednessEntry[];
  /**
   * Temporal 30-frame normalization padding metadata.
   */
  originalFrameCount: number;
  originalSequenceDuration: number;
  validFrameCount: number;
  frameValidityMask: Array<0 | 1>;
  /**
   * Structured frame history preserved for replay, quality scoring, and cloud sync.
   */
  frames: SequenceFrameRecord[];
  frameCount: number;
  durationMs: number;
  handCountMode: 'one-hand' | 'two-hand' | 'mixed';
  dominantHandednessOrder: string;
  startedAt: number;
  endedAt: number;
  isoTimestamp: string;
  contentHash: string;
  duplicateOfId?: string | null;
  quality: SequenceQualityReport;
  syncStatus?: 'local-only' | 'pending-sync' | 'synced';
  cloudOwnerUid?: string;
}

/**
 * Legacy single-frame record retained for backward compatibility with v1 IndexedDB entries.
 */
export interface LandmarkSampleRecord {
  id: string;
  label: string;
  labelStatus: 'unverified-working-label';
  hands: DatasetHandSample[];
  handCount: 1 | 2;
  handednessOrder: string;
  timestamp: number;
  isoTimestamp: string;
  sessionId: string;
}

export interface LabelSummary {
  label: string;
  category: GestureCategory;
  totalCount: number;
  totalFrames: number;
  verifiedCount: number;
  needsReviewCount: number;
  unverifiedCount: number;
  oneHandCount: number;
  twoHandCount: number;
  lastUpdated: number;
}

export interface ClassBalanceEntry {
  label: string;
  category: GestureCategory;
  sequenceCount: number;
  verifiedCount: number;
  sharePercent: number;
  status: 'balanced' | 'under-represented' | 'critical-low';
}

export interface DatasetStatistics {
  totalSequences: number;
  totalFrames: number;
  islSignSequences: number;
  handActionSequences: number;
  verifiedSequences: number;
  needsReviewSequences: number;
  unverifiedSequences: number;
  uniqueLabels: number;
  uniqueSigners: number;
  uniqueSessions: number;
  oneHandSequences: number;
  twoHandSequences: number;
  mixedHandSequences: number;
  duplicateSequences: number;
  highQualityCount: number;
  mediumQualityCount: number;
  lowQualityCount: number;
  imbalanceRatio: number | null;
  classBalance: ClassBalanceEntry[];
}

export interface DatasetConsentState {
  consentAccepted: boolean;
  consentTimestamp: number | null;
  anonymizeExports: boolean;
  skipDuplicateSequences: boolean;
}

export type SampleValidationResult =
  | { valid: true; sample: LandmarkSampleRecord }
  | { valid: false; errors: string[] };

export type SequenceValidationResult =
  | { valid: true; sequence: LandmarkSequenceRecord }
  | { valid: false; errors: string[] };
