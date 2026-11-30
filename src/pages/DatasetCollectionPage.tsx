import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Camera,
  CameraOff,
  CheckCircle2,
  Circle,
  Database,
  Download,
  Eye,
  EyeOff,
  FileJson,
  FileSpreadsheet,
  FlipHorizontal2,
  Hand,
  Info,
  Loader2,
  RefreshCw,
  RotateCcw,
  Square,
  Trash2,
} from 'lucide-react';
import { ConfirmActionModal } from '../components/ConfirmActionModal';
import { SamplePreviewModal } from '../components/SamplePreviewModal';
import { useHandTrackingCamera } from '../hooks/useHandTrackingCamera';
import {
  computeLabelSummaries,
  datasetStorageService,
  exportSamplesAsCsv,
  exportSamplesAsJson,
  getOrCreateAnonymousSessionId,
  rotateAnonymousSessionId,
} from '../services/dataset/DatasetStorageService';
import {
  MAX_LABEL_LENGTH,
  validateAndBuildSample,
} from '../services/dataset/LandmarkValidator';
import type { LandmarkSampleRecord } from '../types/dataset';
import type { DetectedHand } from '../types/isl';

const STARTER_WORKING_LABELS = [
  'namaste_draft',
  'thank_you_draft',
  'help_draft',
  'water_draft',
  'yes_draft',
  'no_draft',
];

const CAPTURE_INTERVALS_MS = [
  { value: 100, label: '100 ms (~10/sec)' },
  { value: 150, label: '150 ms (~6.5/sec)' },
  { value: 300, label: '300 ms (~3.3/sec)' },
  { value: 500, label: '500 ms (2/sec)' },
];

type PendingConfirmation =
  | { type: 'delete-sample'; sample: LandmarkSampleRecord }
  | { type: 'delete-label'; label: string; count: number }
  | { type: 'clear-all'; count: number }
  | null;

export const DatasetCollectionPage: React.FC = () => {
  const [workingLabel, setWorkingLabel] = useState<string>('namaste_draft');
  const [sessionId, setSessionId] = useState<string>(() => getOrCreateAnonymousSessionId());
  const [captureIntervalMs, setCaptureIntervalMs] = useState<number>(150);

  const [isRecording, setIsRecording] = useState<boolean>(false);
  const [sessionSavedCount, setSessionSavedCount] = useState<number>(0);
  const [skippedNoHandFrames, setSkippedNoHandFrames] = useState<number>(0);
  const [validationRejectedCount, setValidationRejectedCount] = useState<number>(0);
  const [captureFeedback, setCaptureFeedback] = useState<string | null>(null);

  const [samples, setSamples] = useState<LandmarkSampleRecord[]>([]);
  const [isLoadingDataset, setIsLoadingDataset] = useState<boolean>(true);
  const [storageError, setStorageError] = useState<string | null>(null);

  const [labelFilter, setLabelFilter] = useState<string>('ALL');
  const [previewSample, setPreviewSample] = useState<LandmarkSampleRecord | null>(null);
  const [pendingConfirm, setPendingConfirm] = useState<PendingConfirmation>(null);
  const [isMutatingStorage, setIsMutatingStorage] = useState<boolean>(false);

  const isRecordingRef = useRef<boolean>(isRecording);
  const workingLabelRef = useRef<string>(workingLabel);
  const sessionIdRef = useRef<string>(sessionId);
  const captureIntervalRef = useRef<number>(captureIntervalMs);
  const lastCaptureTimeRef = useRef<number>(0);
  const writeQueueRef = useRef<Promise<void>>(Promise.resolve());

  useEffect(() => {
    isRecordingRef.current = isRecording;
  }, [isRecording]);

  useEffect(() => {
    workingLabelRef.current = workingLabel;
  }, [workingLabel]);

  useEffect(() => {
    sessionIdRef.current = sessionId;
  }, [sessionId]);

  useEffect(() => {
    captureIntervalRef.current = captureIntervalMs;
  }, [captureIntervalMs]);

  const loadDatasetFromIndexedDB = useCallback(async () => {
    if (!datasetStorageService.isSupported()) {
      setStorageError('IndexedDB is unavailable in this browser. Local dataset storage cannot run.');
      setIsLoadingDataset(false);
      return;
    }

    try {
      setStorageError(null);
      const records = await datasetStorageService.getAllSamples();
      setSamples(records);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Unable to load local IndexedDB dataset.';
      setStorageError(msg);
    } finally {
      setIsLoadingDataset(false);
    }
  }, []);

  useEffect(() => {
    void loadDatasetFromIndexedDB();
  }, [loadDatasetFromIndexedDB]);

  const persistCapturedHands = useCallback((hands: DetectedHand[], timestampMs: number) => {
    const validation = validateAndBuildSample({
      label: workingLabelRef.current,
      hands,
      timestamp: timestampMs,
      sessionId: sessionIdRef.current,
    });

    if (!validation.valid) {
      setValidationRejectedCount((prev) => prev + 1);
      setCaptureFeedback(validation.errors[0]);
      return;
    }

    const validSample = validation.sample;
    writeQueueRef.current = writeQueueRef.current
      .then(async () => {
        await datasetStorageService.saveSample(validSample);
        setSamples((prev) => [validSample, ...prev]);
        setSessionSavedCount((prev) => prev + 1);
        setCaptureFeedback(
          `Saved ${validSample.handCount}-hand sample (${validSample.handednessOrder}) to "${validSample.label}"`
        );
      })
      .catch((err) => {
        const msg = err instanceof Error ? err.message : 'Failed to store landmark sample.';
        setStorageError(msg);
      });
  }, []);

  const handleHandsFrame = useCallback(
    (hands: DetectedHand[], timestampMs: number) => {
      if (!isRecordingRef.current) return;

      const nowPerf = performance.now();
      if (nowPerf - lastCaptureTimeRef.current < captureIntervalRef.current) {
        return;
      }
      lastCaptureTimeRef.current = nowPerf;

      if (hands.length === 0) {
        setSkippedNoHandFrames((prev) => prev + 1);
        return;
      }

      persistCapturedHands(hands, timestampMs);
    },
    [persistCapturedHands]
  );

  const handleCameraStopped = useCallback(() => {
    setIsRecording(false);
  }, []);

  const {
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
  } = useHandTrackingCamera({
    onHandsFrame: handleHandsFrame,
    onCameraStopped: handleCameraStopped,
  });

  const handleStartRecording = () => {
    const trimmed = workingLabel.trim();
    if (!trimmed) {
      setCaptureFeedback('Enter a working sign label before starting recording.');
      return;
    }
    if (cameraState !== 'active') {
      setCaptureFeedback('Start the camera before recording landmark samples.');
      return;
    }
    setStorageError(null);
    setSessionSavedCount(0);
    setSkippedNoHandFrames(0);
    setValidationRejectedCount(0);
    lastCaptureTimeRef.current = 0;
    setIsRecording(true);
    setCaptureFeedback(`Recording active for "${trimmed}". Perform the sign in camera view.`);
  };

  const handleStopRecording = () => {
    setIsRecording(false);
    setCaptureFeedback(
      `Recording stopped. Captured ${sessionSavedCount} validated sample${
        sessionSavedCount === 1 ? '' : 's'
      } in this burst.`
    );
  };

  const handleCaptureSingleSample = () => {
    if (cameraState !== 'active') {
      setCaptureFeedback('Start the camera first to capture a snapshot.');
      return;
    }
    if (detectedHands.length === 0) {
      setCaptureFeedback('No hand detected — hold one or both hands in view to capture.');
      return;
    }
    persistCapturedHands(detectedHands, Date.now());
  };

  const handleRotateSession = () => {
    const nextId = rotateAnonymousSessionId();
    setSessionId(nextId);
  };

  const labelSummaries = useMemo(() => computeLabelSummaries(samples), [samples]);

  const suggestedLabels = useMemo(() => {
    const existingNames = labelSummaries.map((item) => item.label);
    return Array.from(new Set([...existingNames, ...STARTER_WORKING_LABELS]));
  }, [labelSummaries]);

  const filteredSamples = useMemo(() => {
    if (labelFilter === 'ALL') return samples;
    return samples.filter((s) => s.label === labelFilter);
  }, [samples, labelFilter]);

  const oneHandTotal = useMemo(
    () => samples.filter((s) => s.handCount === 1).length,
    [samples]
  );
  const twoHandTotal = useMemo(
    () => samples.filter((s) => s.handCount === 2).length,
    [samples]
  );

  const landmarkCount = detectedHands.reduce((sum, hand) => sum + hand.landmarks.length, 0);

  const handleConfirmAction = async () => {
    if (!pendingConfirm) return;
    setIsMutatingStorage(true);
    setStorageError(null);

    try {
      if (pendingConfirm.type === 'delete-sample') {
        const targetId = pendingConfirm.sample.id;
        await datasetStorageService.deleteSample(targetId);
        setSamples((prev) => prev.filter((item) => item.id !== targetId));
        if (previewSample?.id === targetId) {
          setPreviewSample(null);
        }
      } else if (pendingConfirm.type === 'delete-label') {
        const targetLabel = pendingConfirm.label;
        await datasetStorageService.deleteSamplesByLabel(targetLabel);
        setSamples((prev) => prev.filter((item) => item.label !== targetLabel));
        if (labelFilter === targetLabel) {
          setLabelFilter('ALL');
        }
        if (previewSample?.label === targetLabel) {
          setPreviewSample(null);
        }
      } else if (pendingConfirm.type === 'clear-all') {
        await datasetStorageService.clearAllSamples();
        setSamples([]);
        setLabelFilter('ALL');
        setPreviewSample(null);
      }
      setPendingConfirm(null);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Unable to update local IndexedDB dataset.';
      setStorageError(msg);
    } finally {
      setIsMutatingStorage(false);
    }
  };

  const confirmationDetails = useMemo(() => {
    if (!pendingConfirm) {
      return { title: '', description: '', confirmLabel: 'Confirm' };
    }
    if (pendingConfirm.type === 'delete-sample') {
      return {
        title: 'Delete Landmark Sample?',
        description: `Remove sample "${pendingConfirm.sample.id}" (${pendingConfirm.sample.label}, ${pendingConfirm.sample.handednessOrder}) from local IndexedDB storage? This cannot be undone.`,
        confirmLabel: 'Delete Sample',
      };
    }
    if (pendingConfirm.type === 'delete-label') {
      return {
        title: `Delete Label "${pendingConfirm.label}"?`,
        description: `This will permanently delete all ${pendingConfirm.count} recorded landmark sample${
          pendingConfirm.count === 1 ? '' : 's'
        } under "${pendingConfirm.label}" from IndexedDB.`,
        confirmLabel: 'Delete Label',
      };
    }
    return {
      title: 'Clear Entire Local Dataset?',
      description: `This will permanently delete all ${pendingConfirm.count} recorded landmark samples across every label from IndexedDB. Export JSON or CSV first if you need a backup.`,
      confirmLabel: 'Clear Dataset',
    };
  }, [pendingConfirm]);

  return (
    <section className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 lg:py-10 space-y-6">
      {/* Header */}
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4">
        <div className="space-y-1.5">
          <p className="text-xs font-medium text-cyan-300 tracking-wide">
            Local Browser Training Data Recorder
          </p>
          <h1 className="font-display text-2xl sm:text-3xl font-semibold text-slate-50 tracking-tight">
            ISL Dataset Collection
          </h1>
          <p className="text-sm text-slate-300 max-w-2xl">
            Record validated 1-hand and 2-hand MediaPipe landmark samples directly into local
            IndexedDB for training future Indian Sign Language models.
          </p>
        </div>

        {/* Anonymous Session ID Control */}
        <div className="flex flex-wrap items-center gap-2.5 shrink-0">
          <div className="px-3 py-2 rounded-lg glass-panel-subtle text-xs flex items-center gap-2">
            <span className="text-slate-400">Session ID:</span>
            <span className="font-mono text-cyan-200">{sessionId}</span>
          </div>
          <button
            type="button"
            onClick={handleRotateSession}
            disabled={isRecording}
            title="Generate a new anonymous signer session ID"
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg text-xs font-medium border border-cyan-400/25 bg-cyan-400/10 text-cyan-200 hover:bg-cyan-400/20 disabled:opacity-40 disabled:cursor-not-allowed transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            <span>New Session</span>
          </button>
        </div>
      </div>

      {/* Verification & Privacy Notice */}
      <div className="rounded-xl bg-[#091428]/80 border border-cyan-400/20 px-4 py-3 flex items-start gap-3 text-xs text-slate-300 leading-relaxed">
        <Info className="w-4 h-4 text-cyan-300 shrink-0 mt-0.5" />
        <p>
          <strong className="text-slate-100 font-medium">Unverified Working Labels:</strong>{' '}
          Labels recorded here are editable working tags for dataset creation and research. Unverified
          recordings do not imply official or standardized ISL sign verification. All video frames
          and IndexedDB records stay strictly inside your browser.
        </p>
      </div>

      {storageError && (
        <div
          role="alert"
          className="rounded-xl bg-rose-500/10 border border-rose-400/30 px-4 py-3 flex items-center gap-2.5 text-sm text-rose-200"
        >
          <AlertTriangle className="w-4 h-4 shrink-0" />
          <span>{storageError}</span>
        </div>
      )}

      {/* Main Capture Workspace: Camera (7 cols) + Recording Controls (5 cols) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left: Shared MediaPipe Camera Viewport */}
        <div className="lg:col-span-7 glass-panel rounded-2xl p-4 sm:p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2.5">
              {cameraState === 'active' ||
              cameraState === 'requesting_permission' ||
              cameraState === 'loading_tracker' ? (
                <button
                  type="button"
                  onClick={stopCamera}
                  className="inline-flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-semibold bg-rose-500/20 text-rose-200 border border-rose-400/30 hover:bg-rose-500/30 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <CameraOff className="w-4 h-4" />
                  <span>Stop Camera</span>
                </button>
              ) : (
                <button
                  type="button"
                  onClick={startCamera}
                  className="inline-flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-semibold bg-cyan-400 text-slate-950 hover:bg-cyan-300 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <Camera className="w-4 h-4" />
                  <span>{cameraState === 'error' ? 'Retry Camera' : 'Start Camera'}</span>
                </button>
              )}

              <button
                type="button"
                onClick={() => setMirrored((prev) => !prev)}
                aria-pressed={mirrored}
                className={`inline-flex items-center gap-1.5 px-3 py-2 rounded-lg text-xs font-medium border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  mirrored
                    ? 'border-cyan-400/30 bg-cyan-400/10 text-cyan-200'
                    : 'border-slate-700 bg-slate-900/60 text-slate-300 hover:text-slate-100'
                }`}
              >
                <FlipHorizontal2 className="w-3.5 h-3.5" />
                <span>Mirror</span>
              </button>

              <button
                type="button"
                onClick={() => setShowLandmarks((prev) => !prev)}
                aria-pressed={showLandmarks}
                className={`inline-flex items-center gap-1.5 px-3 py-2 rounded-lg text-xs font-medium border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  showLandmarks
                    ? 'border-cyan-400/30 bg-cyan-400/10 text-cyan-200'
                    : 'border-slate-700 bg-slate-900/60 text-slate-300 hover:text-slate-100'
                }`}
              >
                {showLandmarks ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
                <span>Landmarks</span>
              </button>
            </div>

            <div className="flex items-center gap-2 text-xs text-slate-300 font-mono tabular-nums">
              <span>Hands: {detectedHands.length}/2</span>
              <span aria-hidden="true" className="text-slate-600">·</span>
              <span>Points: {landmarkCount}</span>
            </div>
          </div>

          <div className="relative w-full aspect-video rounded-xl overflow-hidden bg-[#040914] border border-cyan-400/20">
            <video
              ref={videoRef}
              playsInline
              muted
              className={`w-full h-full object-cover ${mirrored ? '-scale-x-100' : ''} ${
                cameraState === 'active' ? 'opacity-100' : 'opacity-0'
              } transition-opacity duration-200`}
            />
            <canvas
              ref={canvasRef}
              aria-label="Dataset capture hand landmark overlay"
              className="absolute inset-0 w-full h-full object-cover pointer-events-none"
            />

            {/* Live Recording Banner */}
            {isRecording && cameraState === 'active' && (
              <div className="absolute top-3 left-3 px-3 py-1.5 rounded-lg bg-rose-500/90 text-white text-xs font-semibold flex items-center gap-2 shadow-lg">
                <Circle className="w-2.5 h-2.5 fill-white" />
                <span className="font-mono tabular-nums">
                  REC · {sessionSavedCount} saved
                </span>
              </div>
            )}

            {cameraState !== 'active' && (
              <div className="absolute inset-0 flex flex-col items-center justify-center p-6 text-center bg-[#060E1F]/90">
                {cameraState === 'requesting_permission' || cameraState === 'loading_tracker' ? (
                  <div className="space-y-3 max-w-sm">
                    <Loader2 className="w-10 h-10 text-cyan-300 animate-spin mx-auto" />
                    <p className="font-display text-base font-semibold text-slate-100">
                      {cameraState === 'requesting_permission'
                        ? 'Waiting for Camera Permission'
                        : 'Loading Shared Hand Tracker'}
                    </p>
                  </div>
                ) : cameraState === 'error' ? (
                  <div className="space-y-3 max-w-md">
                    <AlertTriangle className="w-8 h-8 text-rose-300 mx-auto" />
                    <p className="font-display text-base font-semibold text-rose-200">
                      Camera Access Issue
                    </p>
                    <p className="text-sm text-slate-300">{cameraError}</p>
                    <button
                      type="button"
                      onClick={startCamera}
                      className="inline-flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-semibold bg-cyan-400 text-slate-950 hover:bg-cyan-300 transition-colors cursor-pointer"
                    >
                      <RotateCcw className="w-4 h-4" />
                      <span>Retry Camera</span>
                    </button>
                  </div>
                ) : (
                  <div className="space-y-3 max-w-md">
                    <div className="w-12 h-12 rounded-xl bg-cyan-400/10 border border-cyan-400/25 flex items-center justify-center mx-auto">
                      <Camera className="w-6 h-6 text-cyan-300" />
                    </div>
                    <p className="font-display text-lg font-semibold text-slate-100">
                      Start Camera to Record Samples
                    </p>
                    <p className="text-sm text-slate-300">
                      Uses the shared MediaPipe Hand Landmarker to capture 21 landmarks per hand
                      for up to two hands.
                    </p>
                  </div>
                )}
              </div>
            )}

            {cameraState === 'active' && detectedHands.length === 0 && (
              <div className="absolute bottom-4 left-4 right-4 flex justify-center pointer-events-none">
                <div className="px-4 py-2 rounded-lg bg-[#050B18]/85 backdrop-blur-md border border-slate-600/50 text-sm text-slate-100 flex items-center gap-2">
                  <Hand className="w-4 h-4 text-cyan-300 shrink-0" />
                  <span>
                    {isRecording
                      ? 'No hand detected — frame skipped to prevent empty samples'
                      : 'No hand detected — hold one or both hands in view'}
                  </span>
                </div>
              </div>
            )}
          </div>

          {/* Live Canonical Hand Order Preview */}
          <div className="rounded-xl bg-[#071022]/85 border border-slate-800 px-4 py-3 flex flex-wrap items-center justify-between gap-3 text-xs">
            <span className="text-slate-300">
              Canonical Order:{' '}
              <span className="font-mono text-cyan-200">
                {detectedHands.length === 0
                  ? 'Waiting for hands'
                  : detectedHands.length === 1
                    ? `Slot 0: ${detectedHands[0].handedness}`
                    : 'Left → Right (tie-broken by wrist X)'}
              </span>
            </span>
            <span className="text-slate-400">Raw un-mirrored MediaPipe coordinates [0..1]</span>
          </div>
        </div>

        {/* Right: Label Selector & Recording Controls */}
        <div className="lg:col-span-5 glass-panel rounded-2xl p-5 space-y-5">
          <div className="space-y-1">
            <h2 className="font-display text-lg font-semibold text-slate-100">
              Recording Configuration
            </h2>
            <p className="text-xs text-slate-400">
              Choose or edit a working sign label before recording samples.
            </p>
          </div>

          {/* Editable Sign-Label Selector */}
          <div className="space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <label htmlFor="working-label-input" className="text-xs font-medium text-slate-200">
                Editable Working Sign Label
              </label>
              <span className="text-xs text-amber-300">Unverified Draft</span>
            </div>

            <input
              id="working-label-input"
              type="text"
              maxLength={MAX_LABEL_LENGTH}
              value={workingLabel}
              disabled={isRecording}
              onChange={(e) => setWorkingLabel(e.target.value)}
              placeholder="e.g., namaste_draft or custom_sign_01"
              className="w-full px-3.5 py-2.5 rounded-xl bg-[#050C1B] border border-slate-700/80 text-sm text-slate-100 placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none disabled:opacity-60"
            />

            <div className="space-y-1.5">
              <span className="block text-xs text-slate-400">Quick-select working labels:</span>
              <div className="flex flex-wrap gap-1.5">
                {suggestedLabels.slice(0, 10).map((labelName) => {
                  const isSelected = workingLabel.trim() === labelName;
                  return (
                    <button
                      key={labelName}
                      type="button"
                      disabled={isRecording}
                      onClick={() => setWorkingLabel(labelName)}
                      className={`px-2.5 py-1 rounded-md text-xs font-medium transition-colors cursor-pointer disabled:opacity-50 ${
                        isSelected
                          ? 'bg-cyan-400 text-slate-950 font-semibold'
                          : 'bg-slate-800/80 text-slate-300 hover:bg-slate-700 hover:text-slate-100'
                      }`}
                    >
                      {labelName}
                    </button>
                  );
                })}
              </div>
            </div>
          </div>

          {/* Capture Interval Selector */}
          <div className="space-y-1.5">
            <label htmlFor="capture-interval" className="block text-xs font-medium text-slate-200">
              Continuous Capture Interval
            </label>
            <select
              id="capture-interval"
              value={captureIntervalMs}
              disabled={isRecording}
              onChange={(e) => setCaptureIntervalMs(Number(e.target.value))}
              className="w-full px-3 py-2 rounded-xl bg-[#050C1B] border border-slate-700/80 text-xs text-slate-100 font-mono tabular-nums focus:border-cyan-400 focus:outline-none disabled:opacity-60"
            >
              {CAPTURE_INTERVALS_MS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
          </div>

          {/* Recording Action Buttons */}
          <div className="space-y-2.5 pt-1">
            <div className="flex items-center gap-2.5">
              {isRecording ? (
                <button
                  type="button"
                  onClick={handleStopRecording}
                  className="flex-1 inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded-xl text-sm font-semibold bg-rose-500 text-white hover:bg-rose-400 transition-colors cursor-pointer"
                >
                  <Square className="w-4 h-4 fill-white" />
                  <span>Stop Recording</span>
                </button>
              ) : (
                <button
                  type="button"
                  onClick={handleStartRecording}
                  disabled={cameraState !== 'active' || !workingLabel.trim()}
                  className="flex-1 inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded-xl text-sm font-semibold bg-cyan-400 text-slate-950 hover:bg-cyan-300 disabled:opacity-40 disabled:cursor-not-allowed transition-colors cursor-pointer"
                >
                  <Circle className="w-4 h-4 fill-slate-950" />
                  <span>Start Recording</span>
                </button>
              )}

              <button
                type="button"
                onClick={handleCaptureSingleSample}
                disabled={isRecording || cameraState !== 'active' || detectedHands.length === 0}
                className="px-4 py-2.5 rounded-xl text-xs font-semibold border border-cyan-400/30 bg-cyan-400/10 text-cyan-200 hover:bg-cyan-400/20 disabled:opacity-40 disabled:cursor-not-allowed transition-colors whitespace-nowrap cursor-pointer"
              >
                Snapshot
              </button>
            </div>

            {captureFeedback && (
              <p className="text-xs text-slate-300 rounded-lg bg-[#050C1B] border border-slate-800 px-3 py-2 flex items-center gap-2">
                <CheckCircle2 className="w-3.5 h-3.5 text-cyan-300 shrink-0" />
                <span>{captureFeedback}</span>
              </p>
            )}
          </div>

          {/* Current Recording Telemetry */}
          <div className="grid grid-cols-3 gap-2.5 pt-2 border-t border-slate-800 text-center">
            <div className="rounded-xl bg-[#050C1B] border border-slate-800/80 p-2.5">
              <span className="block text-xs text-slate-400">Saved Burst</span>
              <span className="font-mono tabular-nums text-base font-semibold text-cyan-300">
                {sessionSavedCount}
              </span>
            </div>
            <div className="rounded-xl bg-[#050C1B] border border-slate-800/80 p-2.5">
              <span className="block text-xs text-slate-400">Skipped Empty</span>
              <span className="font-mono tabular-nums text-base font-semibold text-slate-200">
                {skippedNoHandFrames}
              </span>
            </div>
            <div className="rounded-xl bg-[#050C1B] border border-slate-800/80 p-2.5">
              <span className="block text-xs text-slate-400">Rejected</span>
              <span className="font-mono tabular-nums text-base font-semibold text-amber-300">
                {validationRejectedCount}
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* Dataset Dashboard */}
      <div className="glass-panel rounded-2xl p-5 sm:p-6 space-y-6">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div className="flex items-center gap-2.5">
            <Database className="w-5 h-5 text-cyan-300" />
            <div>
              <h2 className="font-display text-xl font-semibold text-slate-50">
                Local IndexedDB Dataset Dashboard
              </h2>
              <p className="text-xs text-slate-400">
                Persisted locally in IndexedDB ({samples.length} validated samples across{' '}
                {labelSummaries.length} working labels)
              </p>
            </div>
          </div>

          {/* Export & Clear Actions */}
          <div className="flex flex-wrap items-center gap-2.5">
            <button
              type="button"
              disabled={samples.length === 0}
              onClick={() => exportSamplesAsJson(samples)}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-semibold border border-cyan-400/30 bg-cyan-400/10 text-cyan-200 hover:bg-cyan-400/20 disabled:opacity-40 disabled:cursor-not-allowed transition-colors whitespace-nowrap cursor-pointer"
            >
              <FileJson className="w-3.5 h-3.5" />
              <span>Export JSON</span>
            </button>

            <button
              type="button"
              disabled={samples.length === 0}
              onClick={() => exportSamplesAsCsv(samples)}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-semibold border border-cyan-400/30 bg-cyan-400/10 text-cyan-200 hover:bg-cyan-400/20 disabled:opacity-40 disabled:cursor-not-allowed transition-colors whitespace-nowrap cursor-pointer"
            >
              <FileSpreadsheet className="w-3.5 h-3.5" />
              <span>Export CSV</span>
            </button>

            <button
              type="button"
              disabled={samples.length === 0 || isRecording}
              onClick={() => setPendingConfirm({ type: 'clear-all', count: samples.length })}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-semibold border border-rose-400/30 bg-rose-500/15 text-rose-200 hover:bg-rose-500/25 disabled:opacity-40 disabled:cursor-not-allowed transition-colors whitespace-nowrap cursor-pointer"
            >
              <Trash2 className="w-3.5 h-3.5" />
              <span>Clear Dataset</span>
            </button>
          </div>
        </div>

        {/* Summary KPIs */}
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
          <div className="rounded-xl bg-[#050C1B] border border-slate-800 p-4">
            <span className="text-xs text-slate-400 block">Total Samples</span>
            <span className="font-display text-2xl font-semibold text-slate-50 font-mono tabular-nums mt-1 block">
              {samples.length}
            </span>
          </div>
          <div className="rounded-xl bg-[#050C1B] border border-slate-800 p-4">
            <span className="text-xs text-slate-400 block">Working Labels</span>
            <span className="font-display text-2xl font-semibold text-cyan-300 font-mono tabular-nums mt-1 block">
              {labelSummaries.length}
            </span>
          </div>
          <div className="rounded-xl bg-[#050C1B] border border-slate-800 p-4">
            <span className="text-xs text-slate-400 block">One-Hand Samples</span>
            <span className="font-display text-2xl font-semibold text-slate-100 font-mono tabular-nums mt-1 block">
              {oneHandTotal}
            </span>
          </div>
          <div className="rounded-xl bg-[#050C1B] border border-slate-800 p-4">
            <span className="text-xs text-slate-400 block">Two-Hand Samples</span>
            <span className="font-display text-2xl font-semibold text-slate-100 font-mono tabular-nums mt-1 block">
              {twoHandTotal}
            </span>
          </div>
        </div>

        {/* Sample Counts per Label */}
        {isLoadingDataset ? (
          <div className="rounded-xl bg-[#050C1B] border border-slate-800 p-8 text-center text-sm text-slate-400">
            Loading local IndexedDB dataset...
          </div>
        ) : labelSummaries.length === 0 ? (
          <div className="rounded-xl bg-[#050C1B] border border-slate-800 p-8 text-center space-y-2">
            <p className="text-sm font-medium text-slate-200">No landmark samples collected yet</p>
            <p className="text-xs text-slate-400 max-w-md mx-auto">
              Start the camera, pick or type an editable working sign label, and click Start
              Recording or Snapshot to store validated samples in IndexedDB.
            </p>
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            {/* Label Breakdown Table (6 cols) */}
            <div className="lg:col-span-6 space-y-3">
              <h3 className="font-display text-base font-semibold text-slate-100">
                Sample Counts by Working Label
              </h3>
              <div className="rounded-xl border border-slate-800 bg-[#050C1B] overflow-hidden">
                <table className="w-full text-left border-collapse text-xs">
                  <thead>
                    <tr className="border-b border-slate-800 text-slate-400">
                      <th className="py-2.5 px-3.5 font-medium">Working Label</th>
                      <th className="py-2.5 px-2.5 font-medium text-right">Total</th>
                      <th className="py-2.5 px-2.5 font-medium text-right">1H / 2H</th>
                      <th className="py-2.5 px-3.5 font-medium text-right">Actions</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70">
                    {labelSummaries.map((summary) => {
                      const labelSamples = samples.filter((s) => s.label === summary.label);
                      return (
                        <tr key={summary.label} className="hover:bg-slate-900/50 transition-colors">
                          <td className="py-2.5 px-3.5">
                            <button
                              type="button"
                              onClick={() => setLabelFilter(summary.label)}
                              className="font-medium text-slate-100 hover:text-cyan-300 transition-colors text-left cursor-pointer"
                            >
                              {summary.label}
                            </button>
                          </td>
                          <td className="py-2.5 px-2.5 text-right font-mono tabular-nums text-cyan-300 font-semibold">
                            {summary.totalCount}
                          </td>
                          <td className="py-2.5 px-2.5 text-right font-mono tabular-nums text-slate-300">
                            {summary.oneHandCount} / {summary.twoHandCount}
                          </td>
                          <td className="py-2.5 px-3.5 text-right">
                            <div className="inline-flex items-center gap-1.5">
                              <button
                                type="button"
                                disabled={isRecording}
                                onClick={() => setWorkingLabel(summary.label)}
                                title="Load into label input"
                                className="px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-200 disabled:opacity-40 cursor-pointer"
                              >
                                Use
                              </button>
                              <button
                                type="button"
                                onClick={() => exportSamplesAsJson(labelSamples, summary.label)}
                                title={`Export ${summary.label} as JSON`}
                                className="p-1.5 rounded bg-slate-800 hover:bg-slate-700 text-cyan-300 cursor-pointer"
                              >
                                <Download className="w-3.5 h-3.5" />
                              </button>
                              <button
                                type="button"
                                disabled={isRecording}
                                onClick={() =>
                                  setPendingConfirm({
                                    type: 'delete-label',
                                    label: summary.label,
                                    count: summary.totalCount,
                                  })
                                }
                                title={`Delete all samples for ${summary.label}`}
                                className="p-1.5 rounded bg-rose-500/15 hover:bg-rose-500/30 text-rose-300 disabled:opacity-40 cursor-pointer"
                              >
                                <Trash2 className="w-3.5 h-3.5" />
                              </button>
                            </div>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Individual Sample Browser (6 cols) */}
            <div className="lg:col-span-6 space-y-3">
              <div className="flex items-center justify-between gap-3">
                <h3 className="font-display text-base font-semibold text-slate-100">
                  Recorded Samples
                </h3>
                <select
                  aria-label="Filter samples by label"
                  value={labelFilter}
                  onChange={(e) => setLabelFilter(e.target.value)}
                  className="px-2.5 py-1.5 rounded-lg bg-[#050C1B] border border-slate-700/80 text-xs text-slate-200 focus:border-cyan-400 focus:outline-none"
                >
                  <option value="ALL">All Labels ({samples.length})</option>
                  {labelSummaries.map((item) => (
                    <option key={item.label} value={item.label}>
                      {item.label} ({item.totalCount})
                    </option>
                  ))}
                </select>
              </div>

              <ul className="space-y-2 max-h-80 overflow-y-auto pr-1">
                {filteredSamples.slice(0, 60).map((sample) => (
                  <li
                    key={sample.id}
                    className="rounded-xl bg-[#050C1B] border border-slate-800/90 px-3.5 py-2.5 flex items-center justify-between gap-3"
                  >
                    <div className="min-w-0 space-y-0.5">
                      <p className="text-xs font-semibold text-slate-100 truncate">
                        {sample.label}
                      </p>
                      <div className="flex flex-wrap items-center gap-1.5 text-[11px] text-slate-400 font-mono tabular-nums">
                        <span>{sample.handCount}H ({sample.handednessOrder})</span>
                        <span aria-hidden="true">·</span>
                        <span>
                          {new Date(sample.timestamp).toLocaleTimeString([], {
                            hour: '2-digit',
                            minute: '2-digit',
                            second: '2-digit',
                          })}
                        </span>
                        <span aria-hidden="true">·</span>
                        <span>{sample.sessionId}</span>
                      </div>
                    </div>

                    <div className="flex items-center gap-1.5 shrink-0">
                      <button
                        type="button"
                        onClick={() => setPreviewSample(sample)}
                        className="px-2.5 py-1.5 rounded-lg text-xs font-medium bg-cyan-400/10 border border-cyan-400/25 text-cyan-200 hover:bg-cyan-400/20 transition-colors cursor-pointer"
                      >
                        Preview
                      </button>
                      <button
                        type="button"
                        disabled={isRecording}
                        onClick={() => setPendingConfirm({ type: 'delete-sample', sample })}
                        aria-label={`Delete sample ${sample.id}`}
                        className="p-1.5 rounded-lg border border-slate-700/80 text-rose-300 hover:bg-rose-500/20 disabled:opacity-40 transition-colors cursor-pointer"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  </li>
                ))}
              </ul>
              {filteredSamples.length > 60 && (
                <p className="text-xs text-slate-400">
                  Showing most recent 60 of {filteredSamples.length} samples. Export JSON or CSV to
                  inspect all records.
                </p>
              )}
            </div>
          </div>
        )}
      </div>

      {/* Preview Modal */}
      <SamplePreviewModal
        sample={previewSample}
        onClose={() => setPreviewSample(null)}
        onRequestDelete={(sample) => setPendingConfirm({ type: 'delete-sample', sample })}
      />

      {/* Confirmation Modal */}
      <ConfirmActionModal
        isOpen={pendingConfirm !== null}
        title={confirmationDetails.title}
        description={confirmationDetails.description}
        confirmLabel={confirmationDetails.confirmLabel}
        isBusy={isMutatingStorage}
        onConfirm={() => void handleConfirmAction()}
        onCancel={() => setPendingConfirm(null)}
      />
    </section>
  );
};
