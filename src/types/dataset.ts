import type { HandLandmarkPoint } from './isl';

export type HandednessLabel = 'Left' | 'Right' | 'Unknown';

export interface DatasetHandSample {
  /**
   * Canonical slot index after deterministic ordering:
   * - 1-hand sample: slotIndex = 0
   * - 2-hand sample: Left hand = 0, Right hand = 1 (tie-broken by wrist X coordinate)
   */
  slotIndex: 0 | 1;
  handedness: HandednessLabel;
  detectionScore: number;
  landmarks: HandLandmarkPoint[];
  worldLandmarks?: HandLandmarkPoint[];
}

export interface LandmarkSampleRecord {
  id: string;
  /**
   * Editable user-assigned working label. Unverified labels do not imply official ISL certification.
   */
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
  totalCount: number;
  oneHandCount: number;
  twoHandCount: number;
  lastUpdated: number;
}

export type SampleValidationResult =
  | { valid: true; sample: LandmarkSampleRecord }
  | { valid: false; errors: string[] };
