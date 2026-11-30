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
}

/**
 * Contract that any future trained ISL machine learning model must implement.
 *
 * Integration examples:
 * - TensorFlow.js MLP / LSTM trained on 21-point (63-float) or 42-point (126-float) normalized hand landmarks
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
 * Modular recognition engine decoupling MediaPipe landmark extraction from ML inference.
 */
export class ISLRecognitionEngine {
  private activeModel: ISLRecognitionModel;
  private frameBuffer: DetectedHand[][] = [];
  private readonly maxBufferSize = 30;

  constructor(initialModel?: ISLRecognitionModel) {
    this.activeModel = initialModel ?? new UnconnectedISLModel();
  }

  /**
   * Connects a custom trained ISL recognition model at runtime.
   */
  public async registerModel(model: ISLRecognitionModel): Promise<void> {
    if (this.activeModel.dispose) {
      this.activeModel.dispose();
    }
    this.activeModel = model;
    this.frameBuffer = [];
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
    this.frameBuffer = [];
  }

  public getModelMetadata(): ISLModelMetadata {
    return this.activeModel.metadata;
  }

  public hasConnectedModel(): boolean {
    return this.activeModel.isReady();
  }

  public clearBuffer(): void {
    this.frameBuffer = [];
  }

  /**
   * Evaluates detected hand landmarks through the connected ISL model, if one is loaded.
   * When no trained model is connected, explicitly reports that landmarks are detected
   * without inventing a sign label or confidence score.
   */
  public async evaluate(hands: DetectedHand[]): Promise<RecognitionOutput> {
    const now = Date.now();

    if (hands.length === 0) {
      return {
        status: 'insufficient_data',
        recognizedText: null,
        confidence: null,
        modelName: this.hasConnectedModel() ? this.activeModel.metadata.name : null,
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
        message: `Collecting gesture sequence (${this.frameBuffer.length}/${windowSize} frames)`,
        timestamp: now,
      };
    }

    const prediction = await this.activeModel.predict(hands, this.frameBuffer);
    if (!prediction) {
      return {
        status: 'insufficient_data',
        recognizedText: null,
        confidence: null,
        modelName: this.activeModel.metadata.name,
        message: 'Hand landmarks detected – awaiting stable sign classification',
        timestamp: now,
      };
    }

    return {
      status: 'recognized',
      recognizedText: prediction.label,
      confidence: Math.max(0, Math.min(1, prediction.confidence)),
      modelName: this.activeModel.metadata.name,
      message: `Recognized via ${this.activeModel.metadata.name}`,
      timestamp: now,
    };
  }
}

export const islRecognitionEngine = new ISLRecognitionEngine();
