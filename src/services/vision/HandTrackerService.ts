import {
  FilesetResolver,
  HandLandmarker,
  type HandLandmarkerResult,
  type NormalizedLandmark,
} from '@mediapipe/tasks-vision';
import type { DetectedHand } from '../../types/isl';

const LOCAL_WASM_PATH = '/mediapipe/wasm';
const CDN_WASM_PATH = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/wasm';
const LOCAL_MODEL_PATH = '/mediapipe/models/hand_landmarker.task';
const CDN_MODEL_PATH =
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';

export class HandTrackerService {
  private landmarker: HandLandmarker | null = null;
  private isInitializing = false;
  private lastTimestampMs = -1;

  public async initialize(): Promise<void> {
    if (this.landmarker) return;
    if (this.isInitializing) {
      while (this.isInitializing) {
        await new Promise((resolve) => setTimeout(resolve, 60));
      }
      return;
    }

    this.isInitializing = true;
    try {
      let vision;
      try {
        vision = await FilesetResolver.forVisionTasks(LOCAL_WASM_PATH);
      } catch {
        vision = await FilesetResolver.forVisionTasks(CDN_WASM_PATH);
      }

      try {
        this.landmarker = await HandLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: LOCAL_MODEL_PATH,
            delegate: 'GPU',
          },
          runningMode: 'VIDEO',
          numHands: 2,
          minHandDetectionConfidence: 0.5,
          minHandPresenceConfidence: 0.5,
          minTrackingConfidence: 0.5,
        });
      } catch {
        // Fallback to CPU delegate or CDN model if GPU WebGL initialization fails
        try {
          this.landmarker = await HandLandmarker.createFromOptions(vision, {
            baseOptions: {
              modelAssetPath: LOCAL_MODEL_PATH,
              delegate: 'CPU',
            },
            runningMode: 'VIDEO',
            numHands: 2,
            minHandDetectionConfidence: 0.5,
            minHandPresenceConfidence: 0.5,
            minTrackingConfidence: 0.5,
          });
        } catch {
          this.landmarker = await HandLandmarker.createFromOptions(vision, {
            baseOptions: {
              modelAssetPath: CDN_MODEL_PATH,
              delegate: 'CPU',
            },
            runningMode: 'VIDEO',
            numHands: 2,
            minHandDetectionConfidence: 0.5,
            minHandPresenceConfidence: 0.5,
            minTrackingConfidence: 0.5,
          });
        }
      }
    } finally {
      this.isInitializing = false;
    }
  }

  public isReady(): boolean {
    return this.landmarker !== null;
  }

  public detectVideoFrame(video: HTMLVideoElement, nowMs: number): DetectedHand[] {
    if (!this.landmarker) return [];
    if (video.readyState < 2 || video.videoWidth === 0 || video.videoHeight === 0) {
      return [];
    }

    // Ensure strictly monotonic timestamps required by MediaPipe VIDEO mode
    const timestamp = nowMs > this.lastTimestampMs ? nowMs : this.lastTimestampMs + 1;
    this.lastTimestampMs = timestamp;

    const result: HandLandmarkerResult = this.landmarker.detectForVideo(video, timestamp);
    return this.mapResultToHands(result);
  }

  private mapResultToHands(result: HandLandmarkerResult): DetectedHand[] {
    if (!result.landmarks || result.landmarks.length === 0) {
      return [];
    }

    const mapped: DetectedHand[] = result.landmarks
      .slice(0, 2)
      .map((landmarks: NormalizedLandmark[], index: number) => {
        const handednessInfo = result.handedness?.[index]?.[0];
        const rawName = handednessInfo?.categoryName;
        const handedness: 'Left' | 'Right' | 'Unknown' =
          rawName === 'Left' || rawName === 'Right' ? rawName : 'Unknown';

        return {
          landmarks: landmarks.map((pt) => ({ x: pt.x, y: pt.y, z: pt.z })),
          worldLandmarks: result.worldLandmarks?.[index]?.map((pt) => ({
            x: pt.x,
            y: pt.y,
            z: pt.z,
          })),
          handedness,
          score: handednessInfo?.score ?? 0,
        };
      });

    // Deterministic Left-before-Right ordering (tie-broken by wrist x coordinate)
    mapped.sort((a, b) => {
      const rankA = a.handedness === 'Left' ? 0 : a.handedness === 'Right' ? 1 : 2;
      const rankB = b.handedness === 'Left' ? 0 : b.handedness === 'Right' ? 1 : 2;
      if (rankA !== rankB) return rankA - rankB;
      return (a.landmarks[0]?.x ?? 0) - (b.landmarks[0]?.x ?? 0);
    });

    return mapped;
  }

  public dispose(): void {
    if (this.landmarker) {
      this.landmarker.close();
      this.landmarker = null;
    }
    this.lastTimestampMs = -1;
  }
}

/**
 * Renders hand connections and 21 landmark joints onto a 2D overlay canvas.
 */
export function drawHandLandmarksOnCanvas(
  ctx: CanvasRenderingContext2D,
  hands: DetectedHand[],
  canvasWidth: number,
  canvasHeight: number,
  mirrored: boolean
): void {
  ctx.clearRect(0, 0, canvasWidth, canvasHeight);
  if (hands.length === 0) return;

  const connections = HandLandmarker.HAND_CONNECTIONS;
  const palettes = [
    {
      bone: 'rgba(34, 211, 238, 0.85)',
      jointFill: '#22D3EE',
      jointStroke: '#060D1A',
      wristFill: '#E0F2FE',
    },
    {
      bone: 'rgba(94, 234, 212, 0.85)',
      jointFill: '#5EEAD4',
      jointStroke: '#060D1A',
      wristFill: '#CCFBF1',
    },
  ];

  ctx.save();
  if (mirrored) {
    ctx.translate(canvasWidth, 0);
    ctx.scale(-1, 1);
  }

  hands.forEach((hand, handIdx) => {
    const palette = palettes[handIdx % palettes.length];
    const pts = hand.landmarks;

    // Draw anatomical connections
    ctx.lineWidth = 2.5;
    ctx.lineCap = 'round';
    ctx.strokeStyle = palette.bone;

    for (const connection of connections) {
      const start = pts[connection.start];
      const end = pts[connection.end];
      if (!start || !end) continue;

      ctx.beginPath();
      ctx.moveTo(start.x * canvasWidth, start.y * canvasHeight);
      ctx.lineTo(end.x * canvasWidth, end.y * canvasHeight);
      ctx.stroke();
    }

    // Draw 21 landmark vertices
    pts.forEach((pt, idx) => {
      const x = pt.x * canvasWidth;
      const y = pt.y * canvasHeight;
      const isWristOrTip = idx === 0 || idx === 4 || idx === 8 || idx === 12 || idx === 16 || idx === 20;
      const radius = idx === 0 ? 5.5 : isWristOrTip ? 4.5 : 3.2;

      ctx.beginPath();
      ctx.arc(x, y, radius, 0, Math.PI * 2);
      ctx.fillStyle = idx === 0 ? palette.wristFill : palette.jointFill;
      ctx.fill();
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = palette.jointStroke;
      ctx.stroke();
    });
  });

  ctx.restore();
}

export const handTrackerService = new HandTrackerService();
