import { useCallback, useEffect, useRef, useState } from 'react';
import {
  drawHandLandmarksOnCanvas,
  handTrackerService,
} from '../services/vision/HandTrackerService';
import type { CameraState, DetectedHand } from '../types/isl';

export interface UseHandTrackingCameraOptions {
  /**
   * Optional high-frequency callback invoked on every processed video frame.
   */
  onHandsFrame?: (hands: DetectedHand[], timestampMs: number) => void;
  /**
   * Interval in milliseconds to sync React UI state (defaults to 90ms).
   */
  uiSyncIntervalMs?: number;
  /**
   * Optional callback fired when camera stops.
   */
  onCameraStopped?: () => void;
}

export function useHandTrackingCamera(options: UseHandTrackingCameraOptions = {}) {
  const { onHandsFrame, uiSyncIntervalMs = 90, onCameraStopped } = options;

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const rafIdRef = useRef<number | null>(null);
  const lastUiSyncRef = useRef<number>(0);

  const [cameraState, setCameraState] = useState<CameraState>('idle');
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [mirrored, setMirrored] = useState<boolean>(true);
  const [showLandmarks, setShowLandmarks] = useState<boolean>(true);
  const [detectedHands, setDetectedHands] = useState<DetectedHand[]>([]);

  const mirroredRef = useRef(mirrored);
  const showLandmarksRef = useRef(showLandmarks);
  const onHandsFrameRef = useRef(onHandsFrame);
  const onCameraStoppedRef = useRef(onCameraStopped);

  useEffect(() => {
    mirroredRef.current = mirrored;
  }, [mirrored]);

  useEffect(() => {
    showLandmarksRef.current = showLandmarks;
  }, [showLandmarks]);

  useEffect(() => {
    onHandsFrameRef.current = onHandsFrame;
  }, [onHandsFrame]);

  useEffect(() => {
    onCameraStoppedRef.current = onCameraStopped;
  }, [onCameraStopped]);

  const stopCamera = useCallback(() => {
    if (rafIdRef.current !== null) {
      cancelAnimationFrame(rafIdRef.current);
      rafIdRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    if (canvasRef.current) {
      const ctx = canvasRef.current.getContext('2d');
      ctx?.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);
    }
    setDetectedHands([]);
    setCameraState('idle');
    setCameraError(null);
    onCameraStoppedRef.current?.();
  }, []);

  useEffect(() => {
    return () => {
      if (rafIdRef.current !== null) {
        cancelAnimationFrame(rafIdRef.current);
      }
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop());
      }
    };
  }, []);

  const runDetectionLoop = useCallback(() => {
    const step = () => {
      const video = videoRef.current;
      const canvas = canvasRef.current;

      if (!video || !canvas || !streamRef.current) {
        return;
      }

      if (video.readyState >= 2 && video.videoWidth > 0 && video.videoHeight > 0) {
        if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
          canvas.width = video.videoWidth;
          canvas.height = video.videoHeight;
        }

        const nowMs = performance.now();
        const hands = handTrackerService.detectVideoFrame(video, nowMs);
        const ctx = canvas.getContext('2d');

        if (ctx) {
          if (showLandmarksRef.current) {
            drawHandLandmarksOnCanvas(
              ctx,
              hands,
              canvas.width,
              canvas.height,
              mirroredRef.current
            );
          } else {
            ctx.clearRect(0, 0, canvas.width, canvas.height);
          }
        }

        onHandsFrameRef.current?.(hands, Date.now());

        if (nowMs - lastUiSyncRef.current >= uiSyncIntervalMs) {
          lastUiSyncRef.current = nowMs;
          setDetectedHands(hands);
        }
      }

      rafIdRef.current = requestAnimationFrame(step);
    };

    rafIdRef.current = requestAnimationFrame(step);
  }, [uiSyncIntervalMs]);

  const startCamera = useCallback(async () => {
    if (cameraState === 'requesting_permission' || cameraState === 'loading_tracker') return;

    setCameraError(null);

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setCameraState('error');
      setCameraError(
        'Camera API is unavailable in this browser context. Ensure you are running over HTTPS or localhost in a supported browser.'
      );
      return;
    }

    try {
      setCameraState('requesting_permission');

      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: 'user',
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
        audio: false,
      });

      streamRef.current = stream;

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }

      setCameraState('loading_tracker');
      await handTrackerService.initialize();

      setCameraState('active');
      runDetectionLoop();
    } catch (err) {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop());
        streamRef.current = null;
      }

      let message = 'Unable to access camera or initialize hand tracking.';
      if (err instanceof DOMException) {
        if (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError') {
          message =
            'Camera permission was denied. Allow camera access in your browser address bar settings, then click Retry Camera.';
        } else if (err.name === 'NotFoundError' || err.name === 'DevicesNotFoundError') {
          message = 'No webcam device was found. Connect a camera and try again.';
        } else if (err.name === 'NotReadableError' || err.name === 'TrackStartError') {
          message =
            'Your webcam is currently in use by another application or tab. Close the other app and try again.';
        } else if (err.name === 'OverconstrainedError') {
          message = 'Requested camera resolution is unsupported on this device.';
        }
      } else if (err instanceof Error && err.message) {
        message = err.message;
      }

      setCameraState('error');
      setCameraError(message);
    }
  }, [cameraState, runDetectionLoop]);

  return {
    videoRef,
    canvasRef,
    cameraState,
    cameraError,
    mirrored,
    setMirrored,
    showLandmarks,
    setShowLandmarks,
    detectedHands,
    startCamera,
    stopCamera,
  };
}
