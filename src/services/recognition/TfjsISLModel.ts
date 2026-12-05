import * as tf from '@tensorflow/tfjs';
import type { DetectedHand } from '../../types/isl';
import {
  DUAL_HAND_FEATURE_DIM,
  extractCanonicalFeatureVector,
} from '../dataset/LandmarkNormalizer';
import type {
  ISLModelMetadata,
  ISLModelPrediction,
  ISLRecognitionModel,
} from './ISLGestureRecognizer';

export interface TfjsBundleManifest {
  schema?: string;
  modelVersion: string;
  architecture?: string;
  mode: 'static' | 'temporal';
  labels: string[];
  maxSeqLen: number;
  featureDim: number;
  trainedAt?: string;
  signerIndependent?: boolean;
}

export interface TfjsRuntimeMetrics {
  modelVersion: string;
  architecture: string;
  mode: 'static' | 'temporal';
  lastLatencyMs: number | null;
  avgLatencyMs: number | null;
  inferenceCount: number;
  loadedAt: number;
}

export class TfjsISLModel implements ISLRecognitionModel {
  public readonly metadata: ISLModelMetadata;
  private model: tf.LayersModel | null = null;
  private readonly manifest: TfjsBundleManifest;
  private readonly sourceKind: 'files' | 'url';
  private readonly files?: File[];
  private readonly modelUrl?: string;
  private ready = false;
  private latencyHistoryMs: number[] = [];
  private loadedAt = Date.now();

  private constructor(
    manifest: TfjsBundleManifest,
    source: { kind: 'files'; files: File[] } | { kind: 'url'; modelUrl: string }
  ) {
    this.manifest = manifest;
    this.sourceKind = source.kind;
    this.files = source.kind === 'files' ? source.files : undefined;
    this.modelUrl = source.kind === 'url' ? source.modelUrl : undefined;

    this.metadata = {
      id: `tfjs-${manifest.architecture ?? manifest.mode}-${manifest.modelVersion}`,
      name: `SignSpeak TF.js (${manifest.architecture ?? manifest.mode})`,
      version: manifest.modelVersion,
      supportedLabels: [...manifest.labels],
      requiresSequence: manifest.mode === 'temporal',
      sequenceWindowSize: manifest.mode === 'temporal' ? manifest.maxSeqLen : 1,
      description: `Loaded TensorFlow.js ${manifest.mode} model with ${manifest.labels.length} sign classes.`,
    };
  }

  public static async fromBrowserFiles(fileList: FileList | File[]): Promise<TfjsISLModel> {
    const files = Array.from(fileList);
    const metaFile = files.find((f) => f.name.endsWith('tfjs_metadata.json'));
    const modelJsonFile = files.find((f) => f.name === 'model.json' || f.name.endsWith('model.json'));

    if (!metaFile) {
      throw new Error(
        'Missing tfjs_metadata.json in selected bundle. Export your model via `python -m isl_ml.export_tfjs`.'
      );
    }
    if (!modelJsonFile) {
      throw new Error('Missing model.json in selected TensorFlow.js bundle.');
    }

    const rawMeta = await metaFile.text();
    const manifest = TfjsISLModel.parseAndValidateManifest(JSON.parse(rawMeta));
    const weightFiles = files.filter(
      (f) => f.name !== metaFile.name && f.name !== modelJsonFile.name && f.name.endsWith('.bin')
    );
    if (weightFiles.length === 0) {
      throw new Error('Missing TensorFlow.js binary weight shard (*.bin) files.');
    }

    const instance = new TfjsISLModel(manifest, {
      kind: 'files',
      files: [modelJsonFile, ...weightFiles],
    });
    await instance.load();
    return instance;
  }

  public static async fromUrl(bundleBaseUrl: string): Promise<TfjsISLModel> {
    const normalizedBase = bundleBaseUrl.replace(/\/+$/, '');
    const metaRes = await fetch(`${normalizedBase}/tfjs_metadata.json`);
    if (!metaRes.ok) {
      throw new Error(`Unable to fetch tfjs_metadata.json (${metaRes.status}).`);
    }
    const manifest = TfjsISLModel.parseAndValidateManifest(await metaRes.json());
    const instance = new TfjsISLModel(manifest, {
      kind: 'url',
      modelUrl: `${normalizedBase}/model.json`,
    });
    await instance.load();
    return instance;
  }

  private static parseAndValidateManifest(raw: unknown): TfjsBundleManifest {
    if (!raw || typeof raw !== 'object') {
      throw new Error('Invalid tfjs_metadata.json structure.');
    }
    const obj = raw as Partial<TfjsBundleManifest>;
    if (!Array.isArray(obj.labels) || obj.labels.length < 2) {
      throw new Error('tfjs_metadata.json must define at least 2 class labels.');
    }
    if (typeof obj.modelVersion !== 'string' || !obj.modelVersion.trim()) {
      throw new Error('tfjs_metadata.json is missing modelVersion.');
    }
    const mode = obj.mode === 'static' ? 'static' : 'temporal';
    const featureDim = typeof obj.featureDim === 'number' ? obj.featureDim : DUAL_HAND_FEATURE_DIM;
    if (featureDim !== DUAL_HAND_FEATURE_DIM) {
      throw new Error(
        `Incompatible featureDim (${featureDim}). Expected canonical ${DUAL_HAND_FEATURE_DIM}-dim dual-hand vector.`
      );
    }
    const maxSeqLen =
      mode === 'static' ? 1 : Math.max(1, typeof obj.maxSeqLen === 'number' ? obj.maxSeqLen : 32);

    return {
      schema: obj.schema,
      modelVersion: obj.modelVersion.trim(),
      architecture: obj.architecture ?? mode,
      mode,
      labels: obj.labels.map((l) => String(l)),
      maxSeqLen,
      featureDim,
      trainedAt: obj.trainedAt,
      signerIndependent: obj.signerIndependent,
    };
  }

  public async load(): Promise<void> {
    if (this.ready && this.model) return;
    await tf.ready();

    if (this.sourceKind === 'files' && this.files) {
      this.model = await tf.loadLayersModel(tf.io.browserFiles(this.files));
    } else if (this.sourceKind === 'url' && this.modelUrl) {
      this.model = await tf.loadLayersModel(this.modelUrl);
    } else {
      throw new Error('No TensorFlow.js model source configured.');
    }

    // Validate output shape against labels.length and warm up execution kernels
    const outputShape = this.model.outputs[0]?.shape;
    const numOutputs = outputShape ? outputShape[outputShape.length - 1] : null;
    if (typeof numOutputs === 'number' && numOutputs !== this.manifest.labels.length) {
      this.dispose();
      throw new Error(
        `Model output units (${numOutputs}) do not match tfjs_metadata.json labels (${this.manifest.labels.length}).`
      );
    }

    tf.tidy(() => {
      const dummy =
        this.manifest.mode === 'static'
          ? tf.zeros([1, DUAL_HAND_FEATURE_DIM], 'float32')
          : tf.zeros([1, this.manifest.maxSeqLen, DUAL_HAND_FEATURE_DIM], 'float32');
      const warmupOut = this.model?.predict(dummy);
      if (Array.isArray(warmupOut)) {
        warmupOut.forEach((t) => t.dispose());
      } else if (warmupOut) {
        warmupOut.dispose();
      }
    });

    this.loadedAt = Date.now();
    this.ready = true;
  }

  public isReady(): boolean {
    return this.ready && this.model !== null;
  }

  public getRuntimeMetrics(): TfjsRuntimeMetrics {
    const count = this.latencyHistoryMs.length;
    const avg =
      count > 0
        ? Number((this.latencyHistoryMs.reduce((a, b) => a + b, 0) / count).toFixed(2))
        : null;
    const last = count > 0 ? this.latencyHistoryMs[count - 1] : null;
    return {
      modelVersion: this.manifest.modelVersion,
      architecture: this.manifest.architecture ?? this.manifest.mode,
      mode: this.manifest.mode,
      lastLatencyMs: last,
      avgLatencyMs: avg,
      inferenceCount: count,
      loadedAt: this.loadedAt,
    };
  }

  public predict(
    hands: DetectedHand[],
    sequenceWindow?: DetectedHand[][]
  ): ISLModelPrediction | null {
    if (!this.ready || !this.model || hands.length === 0) {
      return null;
    }

    const startMs = performance.now();
    let probs: Float32Array | null = null;

    if (this.manifest.mode === 'static') {
      const vec = extractCanonicalFeatureVector(hands);
      probs = tf.tidy(() => {
        const inputTensor = tf.tensor2d([vec], [1, DUAL_HAND_FEATURE_DIM], 'float32');
        const output = this.model!.predict(inputTensor) as tf.Tensor;
        return output.dataSync() as Float32Array;
      });
    } else {
      const frames =
        sequenceWindow && sequenceWindow.length > 0 ? sequenceWindow : [hands];
      const maxLen = this.manifest.maxSeqLen;
      const flatSeq = new Float32Array(maxLen * DUAL_HAND_FEATURE_DIM);

      if (frames.length <= maxLen) {
        for (let t = 0; t < frames.length; t += 1) {
          const fv = extractCanonicalFeatureVector(frames[t]);
          flatSeq.set(fv, t * DUAL_HAND_FEATURE_DIM);
        }
      } else {
        const step = (frames.length - 1) / Math.max(1, maxLen - 1);
        for (let t = 0; t < maxLen; t += 1) {
          const srcIdx = Math.min(frames.length - 1, Math.round(t * step));
          const fv = extractCanonicalFeatureVector(frames[srcIdx]);
          flatSeq.set(fv, t * DUAL_HAND_FEATURE_DIM);
        }
      }

      probs = tf.tidy(() => {
        const inputTensor = tf.tensor3d(flatSeq, [1, maxLen, DUAL_HAND_FEATURE_DIM], 'float32');
        const output = this.model!.predict(inputTensor) as tf.Tensor;
        return output.dataSync() as Float32Array;
      });
    }

    const latencyMs = Number((performance.now() - startMs).toFixed(2));
    this.latencyHistoryMs.push(latencyMs);
    if (this.latencyHistoryMs.length > 50) {
      this.latencyHistoryMs.shift();
    }

    if (!probs || probs.length === 0) return null;

    const scored = this.manifest.labels.map((label, idx) => ({
      label,
      confidence: Number((probs![idx] ?? 0).toFixed(4)),
    }));
    scored.sort((a, b) => b.confidence - a.confidence);

    const best = scored[0];
    if (!best) return null;

    return {
      label: best.label,
      confidence: best.confidence,
      alternatives: scored.slice(1, 4),
      latencyMs,
    };
  }

  public dispose(): void {
    if (this.model) {
      this.model.dispose();
      this.model = null;
    }
    this.ready = false;
  }
}
