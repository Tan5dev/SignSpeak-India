import type {
  CategoryPredictionCandidate,
  DetectedHand,
  GestureCategory,
  ModelCalibrationProfile,
  ModelReadinessState,
  RecognitionMode,
  RecognitionOutput,
} from '../../types/isl';
import { UNIFIED_SEQUENCE_WINDOW_SIZE } from '../dataset/LandmarkNormalizer';

/**
 * Metadata describing a custom Indian Sign Language (ISL) or Hand Action classification model.
 */
export interface ISLModelMetadata {
  id: string;
  name: string;
  version: string;
  category?: GestureCategory;
  supportedLabels: string[];
  requiresSequence: boolean;
  sequenceWindowSize?: number;
  calibration?: ModelCalibrationProfile;
  description?: string;
}

/**
 * Raw or calibrated prediction returned by a connected model.
 */
export interface ISLModelPrediction {
  label: string;
  confidence: number; // 0.0 to 1.0 (calibrated when isCalibrated=true, raw softmax otherwise)
  rawConfidence?: number;
  calibratedConfidence?: number;
  isCalibrated?: boolean;
  category?: GestureCategory;
  alternatives?: Array<{ label: string; confidence: number }>;
  latencyMs?: number;
}

export interface RecognitionStabilizerConfig {
  /** Shared fallback threshold kept for backward compatibility */
  confidenceThreshold: number;
  /** Independent category-specific rejection thresholds */
  islConfidenceThreshold: number;
  actionConfidenceThreshold: number;
  /** Minimum margin between top-1 and top-2 classes inside one model */
  minTopMargin: number;
  /** Minimum calibrated margin required when both category models fire in AUTO mode */
  crossModelAmbiguityMargin: number;
  smoothingWindowSize: number;
  cooldownMs: number;
}

export interface ISLRecognitionModel {
  readonly metadata: ISLModelMetadata;
  isReady(): boolean;
  load?(): Promise<void>;
  predict(
    hands: DetectedHand[],
    sequenceWindow?: DetectedHand[][]
  ): Promise<ISLModelPrediction | null> | ISLModelPrediction | null;
  dispose?(): void;
}

/**
 * Placeholder used when no trained model artifact has been trained/connected for a category.
 * Never invents or simulates gesture classifications.
 */
export class UnconnectedISLModel implements ISLRecognitionModel {
  readonly metadata: ISLModelMetadata;

  constructor(category: GestureCategory = 'ISL_SIGN') {
    this.metadata = {
      id: `unconnected-${category.toLowerCase()}`,
      name:
        category === 'HAND_ACTION'
          ? 'No Trained Hand-Action Model Connected'
          : 'No Trained ISL Model Connected',
      version: '0.0.0',
      category,
      supportedLabels: [],
      requiresSequence: true,
      sequenceWindowSize: UNIFIED_SEQUENCE_WINDOW_SIZE,
      calibration: {
        method: 'uncalibrated',
        temperature: 1,
        calibratedAtEvaluation: false,
      },
      description: `MODEL_NOT_TRAINED: Awaiting a trained ${category} classifier. Landmarks are tracked without fabricating predictions.`,
    };
  }

  isReady(): boolean {
    return false;
  }

  predict(): null {
    return null;
  }
}

interface BufferedFrame {
  hands: DetectedHand[];
  timestamp: number;
}

/**
 * Unified dual-slot recognition engine supporting ISL_SIGN, HAND_ACTION, and AUTO modes
 * on one shared MediaPipe webcam pipeline, with category-specific rejection thresholds,
 * independent calibration awareness, UNKNOWN / AMBIGUOUS reporting, and stabilization.
 */
export class ISLRecognitionEngine {
  private models: Record<GestureCategory, ISLRecognitionModel> = {
    ISL_SIGN: new UnconnectedISLModel('ISL_SIGN'),
    HAND_ACTION: new UnconnectedISLModel('HAND_ACTION'),
  };

  private mode: RecognitionMode = 'AUTO';
  private frameBuffer: BufferedFrame[] = [];
  private readonly maxBufferSize = UNIFIED_SEQUENCE_WINDOW_SIZE;

  private predictionHistory: Array<{
    category: GestureCategory;
    label: string;
    confidence: number;
  }> = [];
  private lastEmittedKey: string | null = null;
  private lastEmittedAt = 0;
  private lastLatencyMs: number | null = null;

  private config: RecognitionStabilizerConfig = {
    confidenceThreshold: 0.65,
    islConfidenceThreshold: 0.65,
    actionConfidenceThreshold: 0.68,
    minTopMargin: 0.12,
    crossModelAmbiguityMargin: 0.10,
    smoothingWindowSize: 4,
    cooldownMs: 2200,
  };

  constructor(initialModel?: ISLRecognitionModel) {
    if (initialModel) {
      const cat = initialModel.metadata.category ?? 'ISL_SIGN';
      this.models[cat] = initialModel;
    }
  }

  public setMode(mode: RecognitionMode): void {
    if (this.mode !== mode) {
      this.mode = mode;
      this.predictionHistory = [];
    }
  }

  public getMode(): RecognitionMode {
    return this.mode;
  }

  public configure(partial: Partial<RecognitionStabilizerConfig>): void {
    const next = {
      ...this.config,
      ...partial,
    };
    if (
      typeof partial.confidenceThreshold === 'number' &&
      partial.islConfidenceThreshold === undefined &&
      partial.actionConfidenceThreshold === undefined
    ) {
      next.islConfidenceThreshold = partial.confidenceThreshold;
      next.actionConfidenceThreshold = partial.confidenceThreshold;
    }
    this.config = next;
  }

  public getConfig(): RecognitionStabilizerConfig {
    return { ...this.config };
  }

  public getLastLatencyMs(): number | null {
    return this.lastLatencyMs;
  }

  public async registerModel(
    model: ISLRecognitionModel,
    categoryOverride?: GestureCategory
  ): Promise<void> {
    const targetCategory: GestureCategory =
      categoryOverride ?? model.metadata.category ?? 'ISL_SIGN';
    const current = this.models[targetCategory];
    if (current.dispose) {
      current.dispose();
    }
    this.models[targetCategory] = model;
    this.clearBuffer();
    if (model.load && !model.isReady()) {
      await model.load();
    }
  }

  public disconnectModel(category?: GestureCategory): void {
    const targets: GestureCategory[] = category ? [category] : ['ISL_SIGN', 'HAND_ACTION'];
    for (const cat of targets) {
      const m = this.models[cat];
      if (m.dispose) {
        m.dispose();
      }
      this.models[cat] = new UnconnectedISLModel(cat);
    }
    this.clearBuffer();
  }

  public getSlotReadiness(category: GestureCategory): ModelReadinessState {
    const m = this.models[category];
    if (m.isReady()) return 'READY';
    if (m instanceof UnconnectedISLModel) return 'MODEL_NOT_TRAINED';
    return 'MODEL_NOT_LOADED';
  }

  public getReadinessForMode(mode: RecognitionMode = this.mode): ModelReadinessState {
    if (mode === 'ISL_SIGN') return this.getSlotReadiness('ISL_SIGN');
    if (mode === 'HAND_ACTION') return this.getSlotReadiness('HAND_ACTION');
    const isl = this.getSlotReadiness('ISL_SIGN');
    const act = this.getSlotReadiness('HAND_ACTION');
    if (isl === 'READY' || act === 'READY') return 'READY';
    if (isl === 'MODEL_NOT_LOADED' || act === 'MODEL_NOT_LOADED') return 'MODEL_NOT_LOADED';
    return 'MODEL_NOT_TRAINED';
  }

  public getActiveModel(category?: GestureCategory): ISLRecognitionModel {
    if (category) return this.models[category];
    if (this.mode === 'HAND_ACTION') return this.models.HAND_ACTION;
    if (this.mode === 'ISL_SIGN') return this.models.ISL_SIGN;
    if (this.models.ISL_SIGN.isReady()) return this.models.ISL_SIGN;
    if (this.models.HAND_ACTION.isReady()) return this.models.HAND_ACTION;
    return this.models.ISL_SIGN;
  }

  public getModelMetadata(category?: GestureCategory): ISLModelMetadata {
    return this.getActiveModel(category).metadata;
  }

  public hasConnectedModel(category?: GestureCategory): boolean {
    if (category) return this.models[category].isReady();
    if (this.mode === 'ISL_SIGN') return this.models.ISL_SIGN.isReady();
    if (this.mode === 'HAND_ACTION') return this.models.HAND_ACTION.isReady();
    return this.models.ISL_SIGN.isReady() || this.models.HAND_ACTION.isReady();
  }

  public clearBuffer(): void {
    this.frameBuffer = [];
    this.predictionHistory = [];
    this.lastEmittedKey = null;
    this.lastEmittedAt = 0;
    this.lastLatencyMs = null;
  }

  private thresholdForCategory(category: GestureCategory): number {
    return category === 'HAND_ACTION'
      ? this.config.actionConfidenceThreshold
      : this.config.islConfidenceThreshold;
  }

  public async evaluate(hands: DetectedHand[], timestampMs = Date.now()): Promise<RecognitionOutput> {
    const now = Date.now();
    const activeCategories: GestureCategory[] =
      this.mode === 'AUTO' ? ['ISL_SIGN', 'HAND_ACTION'] : [this.mode];

    if (hands.length === 0) {
      this.predictionHistory = [];
      const activeModel = this.getActiveModel();
      return {
        status: 'insufficient_data',
        mode: this.mode,
        readinessState: this.getReadinessForMode(this.mode),
        recognizedText: null,
        confidence: null,
        modelName: this.hasConnectedModel() ? activeModel.metadata.name : null,
        modelVersion: this.hasConnectedModel() ? activeModel.metadata.version : undefined,
        message: 'No hand detected',
        timestamp: now,
      };
    }

    const readyCategories = activeCategories.filter((c) => this.models[c].isReady());
    if (readyCategories.length === 0) {
      const readiness = this.getReadinessForMode(this.mode);
      return {
        status: 'model_not_connected',
        mode: this.mode,
        readinessState: readiness,
        outcomeTag: readiness === 'MODEL_NOT_LOADED' ? 'MODEL_NOT_LOADED' : 'MODEL_NOT_TRAINED',
        recognizedText: null,
        confidence: null,
        modelName: null,
        message: `Landmarks detected – recognition model not connected (${readiness})`,
        timestamp: now,
      };
    }

    // Shared 30-frame temporal buffer
    this.frameBuffer.push({ hands, timestamp: timestampMs });
    if (this.frameBuffer.length > this.maxBufferSize) {
      this.frameBuffer.shift();
    }
    const sequenceHands = this.frameBuffer.map((f) => f.hands);

    const anyRequiresSequence = readyCategories.some(
      (c) => this.models[c].metadata.requiresSequence
    );
    const requiredFrames = anyRequiresSequence
      ? Math.max(
          1,
          ...readyCategories
            .filter((c) => this.models[c].metadata.requiresSequence)
            .map((c) => Math.min(this.maxBufferSize, this.models[c].metadata.sequenceWindowSize ?? 16))
        )
      : 1;

    if (anyRequiresSequence && this.frameBuffer.length < Math.min(requiredFrames, 8)) {
      const primary = this.models[readyCategories[0]];
      return {
        status: 'insufficient_data',
        mode: this.mode,
        readinessState: 'READY',
        recognizedText: null,
        confidence: null,
        modelName: primary.metadata.name,
        modelVersion: primary.metadata.version,
        message: `Collecting 30-frame temporal window (${this.frameBuffer.length}/${requiredFrames} frames)...`,
        timestamp: now,
      };
    }

    const candidates: Array<
      CategoryPredictionCandidate & {
        alternatives?: Array<{ label: string; confidence: number }>;
        latencyMs?: number;
      }
    > = [];

    for (const cat of readyCategories) {
      const model = this.models[cat];
      try {
        const pred = await model.predict(hands, sequenceHands);
        if (!pred) continue;

        if (typeof pred.latencyMs === 'number') {
          this.lastLatencyMs = pred.latencyMs;
        }

        const rawConf = Math.max(0, Math.min(1, pred.rawConfidence ?? pred.confidence));
        const calConf = Math.max(0, Math.min(1, pred.calibratedConfidence ?? pred.confidence));
        const isCalibrated = Boolean(
          pred.isCalibrated && model.metadata.calibration?.calibratedAtEvaluation
        );
        const threshold = this.thresholdForCategory(cat);
        const secondConf = pred.alternatives?.[0]?.confidence ?? 0;
        const intraMargin = calConf - secondConf;
        const hasAlternatives = Boolean(pred.alternatives && pred.alternatives.length > 0);
        const passedThreshold =
          calConf >= threshold && (!hasAlternatives || intraMargin >= this.config.minTopMargin);

        candidates.push({
          category: cat,
          label: pred.label,
          rawConfidence: rawConf,
          calibratedConfidence: calConf,
          isCalibrated,
          thresholdApplied: threshold,
          passedThreshold,
          modelName: model.metadata.name,
          modelVersion: model.metadata.version,
          alternatives: pred.alternatives,
          latencyMs: pred.latencyMs,
        });
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'Inference failed';
        return {
          status: 'insufficient_data',
          mode: this.mode,
          readinessState: 'READY',
          recognizedText: null,
          confidence: null,
          modelName: model.metadata.name,
          modelVersion: model.metadata.version,
          message: `Model inference error (${cat}): ${msg}`,
          timestamp: now,
        };
      }
    }

    if (candidates.length === 0) {
      return {
        status: 'insufficient_data',
        mode: this.mode,
        readinessState: 'READY',
        recognizedText: null,
        confidence: null,
        modelName: this.models[readyCategories[0]].metadata.name,
        message: 'Hand landmarks detected – awaiting stable classification',
        timestamp: now,
      };
    }

    const passing = candidates.filter((c) => c.passedThreshold);

    // 1. No candidate passed its category-specific threshold & intra-model margin -> UNKNOWN
    if (passing.length === 0) {
      this.predictionHistory = [];
      const top = [...candidates].sort((a, b) => b.calibratedConfidence - a.calibratedConfidence)[0];
      return {
        status: 'unknown_sign',
        mode: this.mode,
        readinessState: 'READY',
        outcomeTag: 'UNKNOWN',
        category: top.category,
        recognizedText: null,
        confidence: top.calibratedConfidence,
        calibratedConfidence: top.isCalibrated ? top.calibratedConfidence : null,
        isCalibrated: top.isCalibrated,
        modelName: top.modelName,
        modelVersion: top.modelVersion,
        inferenceLatencyMs: top.latencyMs,
        alternatives: top.alternatives,
        categoryCandidates: candidates,
        message: `UNKNOWN: Below ${top.category} rejection threshold (${(
          top.calibratedConfidence * 100
        ).toFixed(0)}% < ${(top.thresholdApplied * 100).toFixed(0)}%)`,
        timestamp: now,
      };
    }

    // 2. Multiple categories passed in AUTO mode -> apply calibration-aware arbitration
    let winner = passing[0];
    if (passing.length > 1) {
      const allCalibrated = passing.every((c) => c.isCalibrated);
      if (!allCalibrated) {
        this.predictionHistory = [];
        return {
          status: 'ambiguous_sign',
          mode: this.mode,
          readinessState: 'READY',
          outcomeTag: 'AMBIGUOUS',
          recognizedText: null,
          confidence: null,
          calibratedConfidence: null,
          isCalibrated: false,
          modelName: 'Auto Arbitration (Uncalibrated Conflict)',
          categoryCandidates: candidates,
          message:
            'AMBIGUOUS: Both ISL_SIGN and HAND_ACTION models passed thresholds without independent post-evaluation calibration.',
          timestamp: now,
        };
      }

      const sortedCal = [...passing].sort(
        (a, b) => b.calibratedConfidence - a.calibratedConfidence
      );
      const margin = sortedCal[0].calibratedConfidence - sortedCal[1].calibratedConfidence;
      if (margin < this.config.crossModelAmbiguityMargin) {
        this.predictionHistory = [];
        return {
          status: 'ambiguous_sign',
          mode: this.mode,
          readinessState: 'READY',
          outcomeTag: 'AMBIGUOUS',
          recognizedText: null,
          confidence: sortedCal[0].calibratedConfidence,
          calibratedConfidence: sortedCal[0].calibratedConfidence,
          isCalibrated: true,
          modelName: 'Auto Arbitration',
          categoryCandidates: candidates,
          message: `AMBIGUOUS: Conflicting calibrated predictions (${sortedCal[0].category}: ${sortedCal[0].label} vs ${sortedCal[1].category}: ${sortedCal[1].label})`,
          timestamp: now,
        };
      }
      winner = sortedCal[0];
    }

    // 3. Temporal smoothing over recent accepted frames
    this.predictionHistory.push({
      category: winner.category,
      label: winner.label,
      confidence: winner.calibratedConfidence,
    });
    if (this.predictionHistory.length > this.config.smoothingWindowSize) {
      this.predictionHistory.shift();
    }

    const voteCounts = new Map<
      string,
      { category: GestureCategory; label: string; count: number; confSum: number }
    >();
    for (const item of this.predictionHistory) {
      const key = `${item.category}::${item.label}`;
      const entry = voteCounts.get(key) ?? {
        category: item.category,
        label: item.label,
        count: 0,
        confSum: 0,
      };
      entry.count += 1;
      entry.confSum += item.confidence;
      voteCounts.set(key, entry);
    }

    let bestVote = {
      category: winner.category,
      label: winner.label,
      count: 0,
      confSum: winner.calibratedConfidence,
    };
    let bestKey = `${winner.category}::${winner.label}`;
    for (const [key, stats] of voteCounts.entries()) {
      if (stats.count > bestVote.count) {
        bestVote = stats;
        bestKey = key;
      }
    }

    const avgConf = bestVote.confSum / Math.max(1, bestVote.count);
    const requiredVotes = Math.min(2, this.config.smoothingWindowSize);
    if (bestVote.count < requiredVotes) {
      return {
        status: 'insufficient_data',
        mode: this.mode,
        readinessState: 'READY',
        category: bestVote.category,
        recognizedText: null,
        confidence: avgConf,
        calibratedConfidence: winner.isCalibrated ? avgConf : null,
        isCalibrated: winner.isCalibrated,
        modelName: winner.modelName,
        modelVersion: winner.modelVersion,
        inferenceLatencyMs: winner.latencyMs,
        categoryCandidates: candidates,
        message: `Stabilizing ${bestVote.category} prediction (${bestVote.count}/${requiredVotes})...`,
        timestamp: now,
      };
    }

    const withinCooldown =
      this.lastEmittedKey === bestKey && now - this.lastEmittedAt < this.config.cooldownMs;
    const isNewStabilizedEvent =
      !withinCooldown && this.lastEmittedKey !== bestKey
        ? true
        : this.lastEmittedKey === bestKey && now - this.lastEmittedAt >= this.config.cooldownMs;

    if (isNewStabilizedEvent) {
      this.lastEmittedKey = bestKey;
      this.lastEmittedAt = now;
    }

    return {
      status: 'recognized',
      mode: this.mode,
      readinessState: 'READY',
      category: bestVote.category,
      recognizedText: bestVote.label,
      confidence: Number(avgConf.toFixed(4)),
      calibratedConfidence: winner.isCalibrated ? Number(avgConf.toFixed(4)) : null,
      isCalibrated: winner.isCalibrated,
      modelName: winner.modelName,
      modelVersion: winner.modelVersion,
      inferenceLatencyMs: winner.latencyMs,
      isNewStabilizedEvent,
      alternatives: winner.alternatives,
      categoryCandidates: candidates,
      message: `Recognized [${bestVote.category}] via ${winner.modelName} v${winner.modelVersion}${
        winner.isCalibrated ? '' : ' (Uncalibrated)'
      }`,
      timestamp: now,
    };
  }
}

export const islRecognitionEngine = new ISLRecognitionEngine();
