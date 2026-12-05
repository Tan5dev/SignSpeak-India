import type { DetectedHand, RecognitionOutput } from '../../types/isl';

/**
 * Metadata describing a custom Indian Sign Language (ISL) classification model.
 */
export interface ISLModelMetadata {
  id: string;
  name: string;
  version: string;
  supportedLabels: string[];
  requiresSequence: boolean;
  sequenceWindowSize?: number;
  description?: string;
}

/**
 * Raw prediction returned by a connected custom ISL model.
 */
export interface ISLModelPrediction {
  label: string;
  confidence: number; // Normalized 0.0 to 1.0
  alternatives?: Array<{ label: string; confidence: number }>;
  latencyMs?: number;
}

export interface RecognitionStabilizerConfig {
  confidenceThreshold: number; // Default 0.65
  minTopMargin: number; // Default 0.12 (rejects ambiguous ties)
  smoothingWindowSize: number; // Default 4 consecutive predictions
  cooldownMs: number; // Default 2200 ms between duplicate emissions
}

/**
 * Contract that any future trained ISL machine learning model must implement.
 *
 * Integration examples:
 * - TensorFlow.js MLP / LSTM trained on canonical 128-float dual-hand normalized landmarks
 * - ONNX Runtime Web classifier exported from PyTorch
 * - Custom MediaPipe GestureRecognizer (.task) bundle
 */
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
 * Default placeholder implementation used when no trained ISL model is connected.
 * Intentionally never fabricates or guesses ISL sign meanings from raw landmarks.
 */
export class UnconnectedISLModel implements ISLRecognitionModel {
  readonly metadata: ISLModelMetadata = {
    id: 'unconnected-placeholder',
    name: 'No Trained ISL Model Connected',
    version: '0.0.0',
    supportedLabels: [],
    requiresSequence: false,
    description:
      'Awaiting a trained Indian Sign Language classifier. MediaPipe landmarks are captured without guessing gesture meanings.',
  };

  isReady(): boolean {
    return false;
  }

  predict(): null {
    return null;
  }
}

/**
 * Modular recognition engine decoupling MediaPipe landmark extraction from ML inference,
 * adding temporal buffering, unknown-sign rejection, prediction smoothing, and cooldown suppression.
 */
export class ISLRecognitionEngine {
  private activeModel: ISLRecognitionModel;
  private frameBuffer: DetectedHand[][] = [];
  private readonly maxBufferSize = 32;

  private predictionHistory: Array<{ label: string; confidence: number }> = [];
  private lastEmittedLabel: string | null = null;
  private lastEmittedAt = 0;
  private lastLatencyMs: number | null = null;

  private config: RecognitionStabilizerConfig = {
    confidenceThreshold: 0.65,
    minTopMargin: 0.12,
    smoothingWindowSize: 4,
    cooldownMs: 2200,
  };

  constructor(initialModel?: ISLRecognitionModel) {
    this.activeModel = initialModel ?? new UnconnectedISLModel();
  }

  public configure(partial: Partial<RecognitionStabilizerConfig>): void {
    this.config = {
      ...this.config,
      ...partial,
    };
  }

  public getConfig(): RecognitionStabilizerConfig {
    return { ...this.config };
  }

  public getLastLatencyMs(): number | null {
    return this.lastLatencyMs;
  }

  /**
   * Connects a custom trained ISL recognition model at runtime.
   */
  public async registerModel(model: ISLRecognitionModel): Promise<void> {
    if (this.activeModel.dispose) {
      this.activeModel.dispose();
    }
    this.activeModel = model;
    this.clearBuffer();
    if (model.load && !model.isReady()) {
      await model.load();
    }
  }

  /**
   * Disconnects any active model and reverts to the honest unconnected state.
   */
  public disconnectModel(): void {
    if (this.activeModel.dispose) {
      this.activeModel.dispose();
    }
    this.activeModel = new UnconnectedISLModel();
    this.clearBuffer();
  }

  public getModelMetadata(): ISLModelMetadata {
    return this.activeModel.metadata;
  }

  public getActiveModel(): ISLRecognitionModel {
    return this.activeModel;
  }

  public hasConnectedModel(): boolean {
    return this.activeModel.isReady();
  }

  public clearBuffer(): void {
    this.frameBuffer = [];
    this.predictionHistory = [];
    this.lastEmittedLabel = null;
    this.lastEmittedAt = 0;
    this.lastLatencyMs = null;
  }

  /**
   * Evaluates detected hand landmarks through the connected ISL model, if one is loaded.
   * When no trained model is connected, explicitly reports that landmarks are detected
   * without inventing a sign label or confidence score.
   */
  public async evaluate(hands: DetectedHand[]): Promise<RecognitionOutput> {
    const now = Date.now();

    if (hands.length === 0) {
      this.predictionHistory = [];
      return {
        status: 'insufficient_data',
        recognizedText: null,
        confidence: null,
        modelName: this.hasConnectedModel() ? this.activeModel.metadata.name : null,
        modelVersion: this.hasConnectedModel() ? this.activeModel.metadata.version : undefined,
        message: 'No hand detected',
        timestamp: now,
      };
    }

    if (!this.activeModel.isReady()) {
      return {
        status: 'model_not_connected',
        recognizedText: null,
        confidence: null,
        modelName: null,
        message: 'Landmarks detected – recognition model not connected',
        timestamp: now,
      };
    }

    const windowSize = this.activeModel.metadata.sequenceWindowSize ?? 16;
    this.frameBuffer.push(hands);
    if (this.frameBuffer.length > Math.min(windowSize, this.maxBufferSize)) {
      this.frameBuffer.shift();
    }

    if (this.activeModel.metadata.requiresSequence && this.frameBuffer.length < windowSize) {
      return {
        status: 'insufficient_data',
        recognizedText: null,
        confidence: null,
        modelName: this.activeModel.metadata.name,
        modelVersion: this.activeModel.metadata.version,
        message: `Collecting gesture sequence (${this.frameBuffer.length}/${windowSize} frames)`,
        timestamp: now,
      };
    }

    let prediction: ISLModelPrediction | null = null;
    try {
      prediction = await this.activeModel.predict(hands, this.frameBuffer);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Inference failed';
      return {
        status: 'insufficient_data',
        recognizedText: null,
        confidence: null,
        modelName: this.activeModel.metadata.name,
        modelVersion: this.activeModel.metadata.version,
        message: `Model inference error: ${msg}`,
        timestamp: now,
      };
    }

    if (!prediction) {
      return {
        status: 'insufficient_data',
        recognizedText: null,
        confidence: null,
        modelName: this.activeModel.metadata.name,
        modelVersion: this.activeModel.metadata.version,
        message: 'Hand landmarks detected – awaiting stable sign classification',
        timestamp: now,
      };
    }

    if (typeof prediction.latencyMs === 'number') {
      this.lastLatencyMs = prediction.latencyMs;
    }

    const clampedConf = Math.max(0, Math.min(1, prediction.confidence));
    const secondConf = prediction.alternatives?.[0]?.confidence ?? 0;
    const margin = clampedConf - secondConf;

    // Unknown-sign / low-confidence rejection gate
    if (
      clampedConf < this.config.confidenceThreshold ||
      (prediction.alternatives && prediction.alternatives.length > 0 && margin < this.config.minTopMargin)
    ) {
      this.predictionHistory = [];
      return {
        status: 'unknown_sign',
        recognizedText: null,
        confidence: clampedConf,
        modelName: this.activeModel.metadata.name,
        modelVersion: this.activeModel.metadata.version,
        inferenceLatencyMs: prediction.latencyMs,
        alternatives: prediction.alternatives,
        message: `Unknown or ambiguous gesture rejected (${(clampedConf * 100).toFixed(0)}% < ${(this.config.confidenceThreshold * 100).toFixed(0)}% threshold)`,
        timestamp: now,
      };
    }

    // Temporal prediction smoothing over recent accepted frames
    this.predictionHistory.push({ label: prediction.label, confidence: clampedConf });
    if (this.predictionHistory.length > this.config.smoothingWindowSize) {
      this.predictionHistory.shift();
    }

    const voteCounts = new Map<string, { count: number; confSum: number }>();
    for (const item of this.predictionHistory) {
      const entry = voteCounts.get(item.label) ?? { count: 0, confSum: 0 };
      entry.count += 1;
      entry.confSum += item.confidence;
      voteCounts.set(item.label, entry);
    }

    let winningLabel = prediction.label;
    let maxVotes = 0;
    let avgConf = clampedConf;
    for (const [lbl, stats] of voteCounts.entries()) {
      if (stats.count > maxVotes) {
        maxVotes = stats.count;
        winningLabel = lbl;
        avgConf = stats.confSum / stats.count;
      }
    }

    const requiredVotes = Math.min(2, this.config.smoothingWindowSize);
    if (maxVotes < requiredVotes) {
      return {
        status: 'insufficient_data',
        recognizedText: null,
        confidence: avgConf,
        modelName: this.activeModel.metadata.name,
        modelVersion: this.activeModel.metadata.version,
        inferenceLatencyMs: prediction.latencyMs,
        message: `Stabilizing prediction (${maxVotes}/${requiredVotes})...`,
        timestamp: now,
      };
    }

    const withinCooldown =
      this.lastEmittedLabel === winningLabel && now - this.lastEmittedAt < this.config.cooldownMs;

    const isNewStabilizedEvent = !withinCooldown && this.lastEmittedLabel !== winningLabel
      ? true
      : this.lastEmittedLabel === winningLabel && now - this.lastEmittedAt >= this.config.cooldownMs;

    if (isNewStabilizedEvent) {
      this.lastEmittedLabel = winningLabel;
      this.lastEmittedAt = now;
    }

    return {
      status: 'recognized',
      recognizedText: winningLabel,
      confidence: Number(avgConf.toFixed(4)),
      modelName: this.activeModel.metadata.name,
      modelVersion: this.activeModel.metadata.version,
      inferenceLatencyMs: prediction.latencyMs,
      isNewStabilizedEvent,
      alternatives: prediction.alternatives,
      message: `Recognized via ${this.activeModel.metadata.name} v${this.activeModel.metadata.version}`,
      timestamp: now,
    };
  }
}

export const islRecognitionEngine = new ISLRecognitionEngine();
