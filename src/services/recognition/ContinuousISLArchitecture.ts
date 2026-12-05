import type { DetectedHand, HandLandmarkPoint } from '../../types/isl';
import {
  DUAL_HAND_FEATURE_DIM,
  extractCanonicalFeatureVector,
} from '../dataset/LandmarkNormalizer';
import type { ISLModelPrediction, ISLRecognitionModel } from './ISLGestureRecognizer';

/**
 * Interfaces for future Non-Manual Feature (NMF) integration (facial expressions & posture).
 * Kept cleanly extensible without fabricating facial or pose predictions today.
 */
export interface FacialNonManualSignal {
  eyebrowRaiseScore: number; // 0.0 - 1.0
  browFurrowScore: number; // 0.0 - 1.0
  mouthAperture: number; // 0.0 - 1.0
  headPitchDeg: number;
  headYawDeg: number;
  headRollDeg: number;
}

export interface BodyPoseSignal {
  shoulderTiltDeg: number;
  torsoLeanDeg: number;
  neckAnchorPoint?: HandLandmarkPoint;
}

export interface NonManualFeatureExtractor {
  readonly id: string;
  isAvailable(): boolean;
  extract(timestampMs: number): {
    face?: FacialNonManualSignal;
    pose?: BodyPoseSignal;
  } | null;
}

export class NullNonManualFeatureExtractor implements NonManualFeatureExtractor {
  public readonly id = 'nmf-stub-unconnected';

  public isAvailable(): boolean {
    return false;
  }

  public extract(): null {
    return null;
  }
}

export interface TemporalMotionMetrics {
  timestampMs: number;
  motionEnergy: number;
  leftWristSpeed: number;
  rightWristSpeed: number;
  activeHandCount: number;
}

export type BoundaryState = 'idle' | 'signing' | 'settling';

export interface SegmentedSignWindow {
  segmentId: string;
  startTimeMs: number;
  endTimeMs: number;
  durationMs: number;
  frameCount: number;
  peakMotionEnergy: number;
  frames: DetectedHand[][];
}

export interface ContinuousSignToken {
  tokenId: string;
  segmentId: string;
  gloss: string;
  confidence: number | null;
  uncertaintyEntropy: number | null;
  isUncertain: boolean;
  status: 'classified' | 'low_confidence' | 'model_not_connected';
  startTimeMs: number;
  endTimeMs: number;
  frameCount: number;
}

/**
 * Extracts velocity and normalized displacement energy between consecutive 128-dim hand frames.
 */
export function extractTemporalMovementFeatures(
  prevVec: number[] | null,
  currVec: number[],
  dtMs: number,
  timestampMs: number
): TemporalMotionMetrics {
  const leftIdx = currVec.length >= DUAL_HAND_FEATURE_DIM ? 132 : 126;
  const rightIdx = currVec.length >= DUAL_HAND_FEATURE_DIM ? 133 : 127;
  const activeHandCount = (currVec[leftIdx] > 0.5 ? 1 : 0) + (currVec[rightIdx] > 0.5 ? 1 : 0);

  if (!prevVec || prevVec.length !== currVec.length || dtMs <= 0) {
    return {
      timestampMs,
      motionEnergy: 0,
      leftWristSpeed: 0,
      rightWristSpeed: 0,
      activeHandCount,
    };
  }

  const dtSec = Math.max(0.016, dtMs / 1000);
  let sumSq = 0;
  let activeCoords = 0;

  if (prevVec[leftIdx] > 0.5 && currVec[leftIdx] > 0.5) {
    for (let i = 0; i < 63; i += 1) {
      const d = currVec[i] - prevVec[i];
      sumSq += d * d;
    }
    activeCoords += 63;
  }
  if (prevVec[rightIdx] > 0.5 && currVec[rightIdx] > 0.5) {
    for (let i = 63; i < 126; i += 1) {
      const d = currVec[i] - prevVec[i];
      sumSq += d * d;
    }
    activeCoords += 63;
  }

  const rmsDelta = activeCoords > 0 ? Math.sqrt(sumSq / activeCoords) : 0;
  const leftWristSpeed =
    prevVec[leftIdx] > 0.5 && currVec[leftIdx] > 0.5
      ? Math.hypot(currVec[27] - prevVec[27], currVec[28] - prevVec[28]) / dtSec
      : 0;
  const rightWristSpeed =
    prevVec[rightIdx] > 0.5 && currVec[rightIdx] > 0.5
      ? Math.hypot(currVec[90] - prevVec[90], currVec[91] - prevVec[91]) / dtSec
      : 0;

  const motionEnergy = Number((rmsDelta / dtSec).toFixed(4));
  return {
    timestampMs,
    motionEnergy,
    leftWristSpeed: Number(leftWristSpeed.toFixed(4)),
    rightWristSpeed: Number(rightWristSpeed.toFixed(4)),
    activeHandCount,
  };
}

export function computePredictionEntropy(prediction: ISLModelPrediction): number {
  const probs: number[] = [prediction.confidence];
  if (prediction.alternatives) {
    for (const alt of prediction.alternatives) {
      probs.push(alt.confidence);
    }
  }
  const sum = probs.reduce((a, b) => a + b, 0);
  const residual = Math.max(0, 1 - sum);
  if (residual > 1e-4) probs.push(residual);

  let entropy = 0;
  for (const p of probs) {
    if (p > 1e-6) {
      entropy -= p * Math.log2(p);
    }
  }
  const maxEntropy = Math.log2(Math.max(2, probs.length));
  return Number((entropy / maxEntropy).toFixed(4));
}

/**
 * Hysteresis-based sign boundary detector separating active signing segments from pauses.
 */
export class SignBoundaryDetector {
  private state: BoundaryState = 'idle';
  private prevVec: number[] | null = null;
  private prevTimestampMs = 0;
  private currentFrames: DetectedHand[][] = [];
  private segmentStartMs = 0;
  private peakEnergy = 0;
  private lowMotionStreak = 0;
  private segmentCounter = 0;

  private readonly startMotionThreshold: number;
  private readonly endMotionThreshold: number;
  private readonly settleFrameCount: number;
  private readonly minSegmentFrames: number;
  private readonly maxSegmentFrames: number;

  constructor(options?: {
    startMotionThreshold?: number;
    endMotionThreshold?: number;
    settleFrameCount?: number;
    minSegmentFrames?: number;
    maxSegmentFrames?: number;
  }) {
    this.startMotionThreshold = options?.startMotionThreshold ?? 0.45;
    this.endMotionThreshold = options?.endMotionThreshold ?? 0.22;
    this.settleFrameCount = options?.settleFrameCount ?? 5;
    this.minSegmentFrames = options?.minSegmentFrames ?? 6;
    this.maxSegmentFrames = options?.maxSegmentFrames ?? 30;
  }

  public getState(): BoundaryState {
    return this.state;
  }

  public reset(): void {
    this.state = 'idle';
    this.prevVec = null;
    this.prevTimestampMs = 0;
    this.currentFrames = [];
    this.peakEnergy = 0;
    this.lowMotionStreak = 0;
  }

  public pushFrame(
    hands: DetectedHand[],
    timestampMs: number
  ): { metrics: TemporalMotionMetrics; completedSegment: SegmentedSignWindow | null } {
    if (hands.length === 0) {
      const completed = this.flushSegment(timestampMs);
      this.prevVec = null;
      this.state = 'idle';
      return {
        metrics: {
          timestampMs,
          motionEnergy: 0,
          leftWristSpeed: 0,
          rightWristSpeed: 0,
          activeHandCount: 0,
        },
        completedSegment: completed,
      };
    }

    const currVec = extractCanonicalFeatureVector(hands);
    const dtMs = this.prevTimestampMs > 0 ? timestampMs - this.prevTimestampMs : 80;
    const metrics = extractTemporalMovementFeatures(this.prevVec, currVec, dtMs, timestampMs);
    this.prevVec = currVec;
    this.prevTimestampMs = timestampMs;

    let completedSegment: SegmentedSignWindow | null = null;

    if (this.state === 'idle') {
      if (metrics.motionEnergy >= this.startMotionThreshold || this.currentFrames.length === 0) {
        this.state = 'signing';
        this.segmentStartMs = timestampMs;
        this.currentFrames = [hands];
        this.peakEnergy = metrics.motionEnergy;
        this.lowMotionStreak = 0;
      }
    } else {
      this.currentFrames.push(hands);
      if (metrics.motionEnergy > this.peakEnergy) {
        this.peakEnergy = metrics.motionEnergy;
      }

      if (metrics.motionEnergy <= this.endMotionThreshold) {
        this.lowMotionStreak += 1;
        this.state = 'settling';
      } else {
        this.lowMotionStreak = 0;
        this.state = 'signing';
      }

      if (
        this.lowMotionStreak >= this.settleFrameCount ||
        this.currentFrames.length >= this.maxSegmentFrames
      ) {
        completedSegment = this.flushSegment(timestampMs);
      }
    }

    return { metrics, completedSegment };
  }

  private flushSegment(endTimeMs: number): SegmentedSignWindow | null {
    const frames = this.currentFrames;
    const peak = this.peakEnergy;
    const start = this.segmentStartMs;

    this.currentFrames = [];
    this.peakEnergy = 0;
    this.lowMotionStreak = 0;
    this.state = 'idle';

    if (frames.length < this.minSegmentFrames) {
      return null;
    }

    this.segmentCounter += 1;
    return {
      segmentId: `seg_${this.segmentCounter}_${Math.round(endTimeMs)}`,
      startTimeMs: start,
      endTimeMs,
      durationMs: Math.max(0, Math.round(endTimeMs - start)),
      frameCount: frames.length,
      peakMotionEnergy: peak,
      frames,
    };
  }
}

/**
 * Coordinates boundary segmentation, per-segment classification, uncertainty tagging,
 * and phrase gloss buffering (explicitly distinct from full grammatical ISL translation).
 */
export class ContinuousISLSession {
  public readonly boundaryDetector: SignBoundaryDetector;
  public readonly nonManualExtractor: NonManualFeatureExtractor;
  private tokens: ContinuousSignToken[] = [];
  private readonly confidenceThreshold: number;

  constructor(options?: {
    confidenceThreshold?: number;
    nonManualExtractor?: NonManualFeatureExtractor;
  }) {
    this.boundaryDetector = new SignBoundaryDetector();
    this.nonManualExtractor = options?.nonManualExtractor ?? new NullNonManualFeatureExtractor();
    this.confidenceThreshold = options?.confidenceThreshold ?? 0.65;
  }

  public getTokens(): ContinuousSignToken[] {
    return [...this.tokens];
  }

  public clearPhrase(): void {
    this.tokens = [];
    this.boundaryDetector.reset();
  }

  public getGlossPhrase(): string {
    return this.tokens
      .filter((t) => t.status === 'classified')
      .map((t) => t.gloss)
      .join(' ');
  }

  public async processFrame(
    hands: DetectedHand[],
    timestampMs: number,
    model: ISLRecognitionModel
  ): Promise<{
    boundaryState: BoundaryState;
    motionEnergy: number;
    newToken: ContinuousSignToken | null;
    tokens: ContinuousSignToken[];
  }> {
    // Non-manual features hook (returns null unless face/pose extractor is wired)
    if (this.nonManualExtractor.isAvailable()) {
      this.nonManualExtractor.extract(timestampMs);
    }

    const { metrics, completedSegment } = this.boundaryDetector.pushFrame(hands, timestampMs);
    let newToken: ContinuousSignToken | null = null;

    if (completedSegment) {
      if (!model.isReady()) {
        newToken = {
          tokenId: `tok_${completedSegment.segmentId}`,
          segmentId: completedSegment.segmentId,
          gloss: `[Segment ${completedSegment.frameCount}f — Model Not Connected]`,
          confidence: null,
          uncertaintyEntropy: null,
          isUncertain: true,
          status: 'model_not_connected',
          startTimeMs: completedSegment.startTimeMs,
          endTimeMs: completedSegment.endTimeMs,
          frameCount: completedSegment.frameCount,
        };
      } else {
        const lastHands = completedSegment.frames[completedSegment.frames.length - 1];
        const pred = await model.predict(lastHands, completedSegment.frames);
        if (!pred || pred.confidence < this.confidenceThreshold) {
          const entropy = pred ? computePredictionEntropy(pred) : null;
          newToken = {
            tokenId: `tok_${completedSegment.segmentId}`,
            segmentId: completedSegment.segmentId,
            gloss: '[Uncertain Segment]',
            confidence: pred ? pred.confidence : null,
            uncertaintyEntropy: entropy,
            isUncertain: true,
            status: 'low_confidence',
            startTimeMs: completedSegment.startTimeMs,
            endTimeMs: completedSegment.endTimeMs,
            frameCount: completedSegment.frameCount,
          };
        } else {
          const entropy = computePredictionEntropy(pred);
          newToken = {
            tokenId: `tok_${completedSegment.segmentId}`,
            segmentId: completedSegment.segmentId,
            gloss: pred.label,
            confidence: pred.confidence,
            uncertaintyEntropy: entropy,
            isUncertain: entropy > 0.55,
            status: 'classified',
            startTimeMs: completedSegment.startTimeMs,
            endTimeMs: completedSegment.endTimeMs,
            frameCount: completedSegment.frameCount,
          };
        }
      }

      if (newToken) {
        this.tokens = [...this.tokens, newToken].slice(-20);
      }
    }

    return {
      boundaryState: this.boundaryDetector.getState(),
      motionEnergy: metrics.motionEnergy,
      newToken,
      tokens: this.getTokens(),
    };
  }
}
