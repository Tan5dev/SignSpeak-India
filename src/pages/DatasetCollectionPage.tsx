import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  BarChart3,
  Camera,
  CameraOff,
  CheckCircle2,
  Circle,
  Cloud,
  CloudUpload,
  Database,
  Download,
  Eye,
  EyeOff,
  FileJson,
  FileSpreadsheet,
  FlipHorizontal2,
  Hand,
  Loader2,
  LogIn,
  LogOut,
  RefreshCw,
  RotateCcw,
  ShieldCheck,
  Square,
  Trash2,
  UserCheck,
} from 'lucide-react';
import type { User } from 'firebase/auth';
import { ConfirmActionModal } from '../components/ConfirmActionModal';
import { SequencePreviewModal } from '../components/SequencePreviewModal';
import { useHandTrackingCamera } from '../hooks/useHandTrackingCamera';
import {
  computeDatasetStatistics,
  computeLabelSummaries,
  datasetStorageService,
  exportSequencesAsCsv,
  exportSequencesAsJson,
  getOrCreateCategorySessionId,
  getOrCreateSignerId,
  loadConsentState,
  rotateCategorySessionId,
  rotateSignerId,
  saveConsentState,
  saveSignerIdPreference,
} from '../services/dataset/DatasetStorageService';
import {
  isSharedPlaceholderSignerId,
  MAX_LABEL_LENGTH,
  MAX_SIGNER_ID_LENGTH,
  type RawFrameCaptureInput,
  findNearDuplicateSequence,
  validateAndBuildSequence,
} from '../services/dataset/LandmarkValidator';
import {
  deleteCloudSequenceIfOwned,
  signInWithGoogleContributor,
  signOutContributor,
  subscribeToAuthState,
  syncLocalSequencesToFirestore,
  type SyncProgressUpdate,
} from '../services/firebase/FirebaseSyncService';
import { formatSyncErrorMessage } from '../services/firebase/firebaseClient';
import {
  CATEGORY_STARTER_LABELS,
  type DatasetConsentState,
  type GestureCategory,
  type LandmarkSequenceRecord,
  type VerificationStatus,
} from '../types/dataset';
import type { DetectedHand } from '../types/isl';

const CAPTURE_INTERVALS_MS = [
  { value: 50, label: '50 ms (~20 fps)' },
  { value: 80, label: '80 ms (~12.5 fps)' },
  { value: 120, label: '120 ms (~8 fps)' },
  { value: 200, label: '200 ms (5 fps)' },
];

const SEQUENCE_TARGET_FRAMES = [
  { value: 30, label: '30 frames (Unified Window)' },
  { value: 16, label: '16 frames (Short Clip)' },
  { value: 24, label: '24 frames (Extended)' },
  { value: 32, label: '32 frames (Long Motion)' },
  { value: 0, label: 'Manual stop only' },
];

type PendingConfirmation =
  | { type: 'delete-sequence'; sequence: LandmarkSequenceRecord }
  | { type: 'delete-label'; label: string; category: GestureCategory; count: number }
  | { type: 'clear-all'; categoryFilter?: GestureCategory; count: number }
  | null;

export const DatasetCollectionPage: React.FC = () => {
  const [activeCategory, setActiveCategory] = useState<GestureCategory>('ISL_SIGN');
  const [dashboardCategoryFilter, setDashboardCategoryFilter] = useState<'ALL' | GestureCategory>(
    'ALL'
  );
  const [workingLabel, setWorkingLabel] = useState<string>(CATEGORY_STARTER_LABELS.ISL_SIGN[0]);
  const [signerId, setSignerId] = useState<string>(() => getOrCreateSignerId());
  const [sessionId, setSessionId] = useState<string>(() =>
    getOrCreateCategorySessionId('ISL_SIGN')
  );
  const [consentState, setConsentState] = useState<DatasetConsentState>(() => loadConsentState());

  const [captureIntervalMs, setCaptureIntervalMs] = useState<number>(80);
  const [targetFrameCount, setTargetFrameCount] = useState<number>(30);

  const [isRecording, setIsRecording] = useState<boolean>(false);
  const [capturedFrameCount, setCapturedFrameCount] = useState<number>(0);
  const [skippedNoHandFrames, setSkippedNoHandFrames] = useState<number>(0);
  const [captureFeedback, setCaptureFeedback] = useState<string | null>(null);

  const [sequences, setSequences] = useState<LandmarkSequenceRecord[]>([]);
  const [isLoadingDataset, setIsLoadingDataset] = useState<boolean>(true);
  const [storageError, setStorageError] = useState<string | null>(null);

  const [labelFilter, setLabelFilter] = useState<string>('ALL');
  const [verificationFilter, setVerificationFilter] = useState<'ALL' | VerificationStatus>('ALL');
  const [previewSequence, setPreviewSequence] = useState<LandmarkSequenceRecord | null>(null);
  const [pendingConfirm, setPendingConfirm] = useState<PendingConfirmation>(null);
  const [isMutatingStorage, setIsMutatingStorage] = useState<boolean>(false);

  const [cloudUser, setCloudUser] = useState<User | null>(null);
  const [isAuthenticating, setIsAuthenticating] = useState<boolean>(false);
  const [isSyncingCloud, setIsSyncingCloud] = useState<boolean>(false);
  const [syncProgress, setSyncProgress] = useState<SyncProgressUpdate | null>(null);
  const [shareAnonymizedResearch, setShareAnonymizedResearch] = useState<boolean>(true);
  const [syncFeedback, setSyncFeedback] = useState<string | null>(null);

  const isRecordingRef = useRef<boolean>(isRecording);
  const activeCategoryRef = useRef<GestureCategory>(activeCategory);
  const workingLabelRef = useRef<string>(workingLabel);
  const signerIdRef = useRef<string>(signerId);
  const sessionIdRef = useRef<string>(sessionId);
  const captureIntervalRef = useRef<number>(captureIntervalMs);
  const targetFrameCountRef = useRef<number>(targetFrameCount);
  const consentRef = useRef<DatasetConsentState>(consentState);
  const sequencesRef = useRef<LandmarkSequenceRecord[]>(sequences);

  const lastCaptureTimeRef = useRef<number>(0);
  const activeSequenceFramesRef = useRef<RawFrameCaptureInput[]>([]);
  const finalizingRef = useRef<boolean>(false);

  useEffect(() => {
    isRecordingRef.current = isRecording;
  }, [isRecording]);

  useEffect(() => {
    activeCategoryRef.current = activeCategory;
  }, [activeCategory]);

  useEffect(() => {
    workingLabelRef.current = workingLabel;
  }, [workingLabel]);

  useEffect(() => {
    signerIdRef.current = signerId;
    saveSignerIdPreference(signerId);
  }, [signerId]);

  useEffect(() => {
    sessionIdRef.current = sessionId;
  }, [sessionId]);

  useEffect(() => {
    captureIntervalRef.current = captureIntervalMs;
  }, [captureIntervalMs]);

  useEffect(() => {
    targetFrameCountRef.current = targetFrameCount;
  }, [targetFrameCount]);

  useEffect(() => {
    consentRef.current = consentState;
    saveConsentState(consentState);
  }, [consentState]);

  useEffect(() => {
    sequencesRef.current = sequences;
  }, [sequences]);

  const loadDatasetFromIndexedDB = useCallback(async () => {
    if (!datasetStorageService.isSupported()) {
      setStorageError('IndexedDB is unavailable in this browser. Local dataset storage cannot run.');
      setIsLoadingDataset(false);
      return;
    }

    try {
      setStorageError(null);
      const records = await datasetStorageService.getAllSequences();
      setSequences(records);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Unable to load local IndexedDB dataset.';
      setStorageError(msg);
    } finally {
      setIsLoadingDataset(false);
    }
  }, []);

  useEffect(() => {
    void loadDatasetFromIndexedDB();
    const unsub = subscribeToAuthState((user) => {
      setCloudUser(user);
    });
    return () => unsub();
  }, [loadDatasetFromIndexedDB]);

  const finalizeAndSaveSequence = useCallback(
    async (rawFrames: RawFrameCaptureInput[], mode: 'sequence' | 'snapshot') => {
      if (finalizingRef.current) return;
      finalizingRef.current = true;
      setIsRecording(false);

      try {
        if (rawFrames.length === 0) {
          setCaptureFeedback('No hand-landmark frames were captured. Keep hands visible and retry.');
          return;
        }

        const validation = validateAndBuildSequence({
          category: activeCategoryRef.current,
          label: workingLabelRef.current,
          signerId: signerIdRef.current,
          sessionId: sessionIdRef.current,
          captureMode: mode,
          rawFrames,
          existingSequenceIds: new Set(sequencesRef.current.map((s) => s.sequenceId)),
        });

        if (!validation.valid) {
          setCaptureFeedback(validation.errors[0]);
          return;
        }

        let seqRecord = validation.sequence;
        const dupMatch = findNearDuplicateSequence(seqRecord, sequencesRef.current);

        if (dupMatch && consentRef.current.skipDuplicateSequences) {
          setCaptureFeedback(
            `Skipped near-duplicate ${mode} (similarity ${(dupMatch.similarity * 100).toFixed(
              1
            )}% with ${dupMatch.duplicateId}). Vary hand angle or disable duplicate skip.`
          );
          return;
        }

        if (dupMatch) {
          seqRecord = {
            ...seqRecord,
            duplicateOfId: dupMatch.duplicateId,
          };
        }

        await datasetStorageService.saveSequence(seqRecord);
        setSequences((prev) => [seqRecord, ...prev]);

        setCaptureFeedback(
          `Saved [${seqRecord.category}] ${seqRecord.frameCount}f→30w (${seqRecord.validFrameCount} valid · ${seqRecord.quality.grade} quality · ${seqRecord.dominantHandednessOrder}) to "${seqRecord.label}".`
        );
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'Failed to store landmark sequence.';
        setStorageError(msg);
      } finally {
        activeSequenceFramesRef.current = [];
        finalizingRef.current = false;
      }
    },
    []
  );

  const handleHandsFrame = useCallback(
    (hands: DetectedHand[], timestampMs: number) => {
      if (!isRecordingRef.current || finalizingRef.current) return;

      const nowPerf = performance.now();
      if (nowPerf - lastCaptureTimeRef.current < captureIntervalRef.current) {
        return;
      }
      lastCaptureTimeRef.current = nowPerf;

      if (hands.length === 0) {
        setSkippedNoHandFrames((prev) => prev + 1);
        return;
      }

      const clonedHands: DetectedHand[] = hands.map((h) => ({
        handedness: h.handedness,
        score: h.score,
        landmarks: h.landmarks.map((pt) => ({ x: pt.x, y: pt.y, z: pt.z })),
        worldLandmarks: h.worldLandmarks?.map((pt) => ({ x: pt.x, y: pt.y, z: pt.z })),
      }));

      activeSequenceFramesRef.current.push({
        hands: clonedHands,
        timestamp: timestampMs,
      });

      const nextCount = activeSequenceFramesRef.current.length;
      setCapturedFrameCount(nextCount);

      const target = targetFrameCountRef.current;
      if (target > 0 && nextCount >= target) {
        const bufferCopy = [...activeSequenceFramesRef.current];
        void finalizeAndSaveSequence(bufferCopy, 'sequence');
      }
    },
    [finalizeAndSaveSequence]
  );

  const handleCameraStopped = useCallback(() => {
    if (isRecordingRef.current && activeSequenceFramesRef.current.length > 0) {
      const bufferCopy = [...activeSequenceFramesRef.current];
      void finalizeAndSaveSequence(bufferCopy, 'sequence');
    } else {
      setIsRecording(false);
      activeSequenceFramesRef.current = [];
    }
  }, [finalizeAndSaveSequence]);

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

  const isPlaceholderSigner = useMemo(
    () => isSharedPlaceholderSignerId(signerId),
    [signerId]
  );

  const handleChangeCategory = (nextCat: GestureCategory) => {
    if (isRecording || nextCat === activeCategory) return;
    setActiveCategory(nextCat);
    setSessionId(getOrCreateCategorySessionId(nextCat));
    const oppositeStarter = new Set<string>(
      CATEGORY_STARTER_LABELS[nextCat === 'ISL_SIGN' ? 'HAND_ACTION' : 'ISL_SIGN']
    );
    if (!workingLabel.trim() || oppositeStarter.has(workingLabel.trim())) {
      setWorkingLabel(CATEGORY_STARTER_LABELS[nextCat][0]);
    }
  };

  const handleRotateSignerId = () => {
    if (isRecording) return;
    setSignerId(rotateSignerId());
  };

  const handleStartRecording = () => {
    if (!consentState.consentAccepted) {
      setCaptureFeedback('Accept the local landmark consent notice below before recording.');
      return;
    }
    if (!workingLabel.trim()) {
      setCaptureFeedback('Enter a working sign label before starting recording.');
      return;
    }
    if (isPlaceholderSigner) {
      setCaptureFeedback(
        'Replace shared placeholder signer ID with a unique pseudonymous signer ID (click New ID).'
      );
      return;
    }
    if (cameraState !== 'active') {
      setCaptureFeedback('Start the camera before recording a sign sequence.');
      return;
    }

    setStorageError(null);
    setCapturedFrameCount(0);
    setSkippedNoHandFrames(0);
    activeSequenceFramesRef.current = [];
    lastCaptureTimeRef.current = 0;
    setIsRecording(true);
    setCaptureFeedback(
      `Recording [${activeCategory}] sequence for "${workingLabel.trim()}" (${
        targetFrameCount > 0 ? `auto-stops at ${targetFrameCount} frames` : 'click Stop Recording when done'
      }).`
    );
  };

  const handleStopRecording = () => {
    const bufferCopy = [...activeSequenceFramesRef.current];
    void finalizeAndSaveSequence(bufferCopy, 'sequence');
  };

  const handleCaptureSnapshot = () => {
    if (!consentState.consentAccepted) {
      setCaptureFeedback('Accept the local landmark consent notice below before recording.');
      return;
    }
    if (isPlaceholderSigner) {
      setCaptureFeedback(
        'Replace shared placeholder signer ID with a unique pseudonymous signer ID (click New ID).'
      );
      return;
    }
    if (cameraState !== 'active') {
      setCaptureFeedback('Start the camera first to capture a snapshot.');
      return;
    }
    if (detectedHands.length === 0) {
      setCaptureFeedback('No hand detected — hold one or both hands in view to capture.');
      return;
    }
    void finalizeAndSaveSequence([{ hands: detectedHands, timestamp: Date.now() }], 'snapshot');
  };

  const handleRotateSession = () => {
    const nextId = rotateCategorySessionId(activeCategory);
    setSessionId(nextId);
  };

  const handleUpdateSequenceVerification = async (
    sequenceId: string,
    status: VerificationStatus
  ) => {
    try {
      const updated = await datasetStorageService.updateVerificationStatus(
        sequenceId,
        status,
        signerId
      );
      if (updated) {
        setSequences((prev) => prev.map((s) => (s.id === sequenceId ? updated : s)));
        setPreviewSequence((prev) => (prev?.id === sequenceId ? updated : prev));
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Unable to update verification status.';
      setStorageError(msg);
    }
  };

  const handleBulkVerifyLabel = async (
    label: string,
    category: GestureCategory,
    status: VerificationStatus
  ) => {
    try {
      await datasetStorageService.updateLabelVerificationStatus(label, status, signerId, category);
      await loadDatasetFromIndexedDB();
      setCaptureFeedback(
        `Marked all [${category}] "${label}" sequences as ${status.replace('_', ' ')}.`
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Unable to bulk-update verification status.';
      setStorageError(msg);
    }
  };

  const dashboardCategoryArg =
    dashboardCategoryFilter === 'ALL' ? undefined : dashboardCategoryFilter;

  const allDatasetStats = useMemo(() => computeDatasetStatistics(sequences), [sequences]);
  const labelSummaries = useMemo(
    () => computeLabelSummaries(sequences, dashboardCategoryArg),
    [sequences, dashboardCategoryArg]
  );
  const datasetStats = useMemo(
    () => computeDatasetStatistics(sequences, dashboardCategoryArg),
    [sequences, dashboardCategoryArg]
  );

  const suggestedLabels = useMemo(() => {
    const existingForCategory = sequences
      .filter((s) => (s.category ?? 'ISL_SIGN') === activeCategory)
      .map((s) => s.label);
    return Array.from(new Set([...CATEGORY_STARTER_LABELS[activeCategory], ...existingForCategory]));
  }, [sequences, activeCategory]);

  const filteredSequences = useMemo(() => {
    return sequences.filter((seq) => {
      const seqCat = seq.category ?? 'ISL_SIGN';
      const matchesCategory =
        dashboardCategoryFilter === 'ALL' || seqCat === dashboardCategoryFilter;
      const matchesLabel = labelFilter === 'ALL' || seq.label === labelFilter;
      const matchesVerification =
        verificationFilter === 'ALL' || seq.verificationStatus === verificationFilter;
      return matchesCategory && matchesLabel && matchesVerification;
    });
  }, [sequences, dashboardCategoryFilter, labelFilter, verificationFilter]);

  const landmarkCount = detectedHands.reduce((sum, hand) => sum + hand.landmarks.length, 0);

  const liveVisibilityPercent = useMemo(() => {
    if (detectedHands.length === 0) return null;
    let total = 0;
    let inBounds = 0;
    detectedHands.forEach((h) => {
      h.landmarks.forEach((pt) => {
        total += 1;
        if (pt.x >= 0 && pt.x <= 1 && pt.y >= 0 && pt.y <= 1) inBounds += 1;
      });
    });
    return total > 0 ? Math.round((inBounds / total) * 100) : 0;
  }, [detectedHands]);

  const handleConfirmAction = async () => {
    if (!pendingConfirm) return;
    setIsMutatingStorage(true);
    setStorageError(null);

    try {
      if (pendingConfirm.type === 'delete-sequence') {
        const targetSeq = pendingConfirm.sequence;
        const targetId = targetSeq.id;
        await datasetStorageService.deleteSequence(targetId);
        if (cloudUser) {
          await deleteCloudSequenceIfOwned(targetSeq).catch((err) => {
            console.warn('Cloud sequence delete skipped:', err);
          });
        }
        setSequences((prev) => prev.filter((item) => item.id !== targetId));
        if (previewSequence?.id === targetId) {
          setPreviewSequence(null);
        }
      } else if (pendingConfirm.type === 'delete-label') {
        const { label: targetLabel, category: targetCategory } = pendingConfirm;
        const toDeleteCloud = sequencesRef.current.filter(
          (item) => item.label === targetLabel && (item.category ?? 'ISL_SIGN') === targetCategory
        );
        await datasetStorageService.deleteSequencesByLabel(targetLabel, targetCategory);
        if (cloudUser) {
          for (const seq of toDeleteCloud) {
            await deleteCloudSequenceIfOwned(seq).catch(() => {});
          }
        }
        setSequences((prev) =>
          prev.filter(
            (item) =>
              !(item.label === targetLabel && (item.category ?? 'ISL_SIGN') === targetCategory)
          )
        );
        if (labelFilter === targetLabel) {
          setLabelFilter('ALL');
        }
        if (
          previewSequence?.label === targetLabel &&
          (previewSequence.category ?? 'ISL_SIGN') === targetCategory
        ) {
          setPreviewSequence(null);
        }
      } else if (pendingConfirm.type === 'clear-all') {
        const scopeCat = pendingConfirm.categoryFilter;
        await datasetStorageService.clearAllSequences(scopeCat);
        setSequences((prev) =>
          scopeCat ? prev.filter((item) => (item.category ?? 'ISL_SIGN') !== scopeCat) : []
        );
        setLabelFilter('ALL');
        setPreviewSequence(null);
      }
      setPendingConfirm(null);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Unable to update local IndexedDB dataset.';
      setStorageError(msg);
    } finally {
      setIsMutatingStorage(false);
    }
  };

  const pendingSyncCount = useMemo(
    () => sequences.filter((s) => s.syncStatus !== 'synced').length,
    [sequences]
  );

  const handleGoogleSignIn = async () => {
    setIsAuthenticating(true);
    setStorageError(null);
    setSyncFeedback(null);
    try {
      const signedInUser = await signInWithGoogleContributor();
      setSyncFeedback(
        `Signed in as verified contributor (${signedInUser.email ?? signedInUser.uid.slice(0, 8)}). Offline collection stays active.`
      );
    } catch (err) {
      setStorageError(formatSyncErrorMessage(err));
    } finally {
      setIsAuthenticating(false);
    }
  };

  const handleGoogleSignOut = async () => {
    setIsAuthenticating(true);
    try {
      await signOutContributor();
      setSyncFeedback('Signed out. Offline IndexedDB capture remains enabled.');
    } catch (err) {
      setStorageError(formatSyncErrorMessage(err));
    } finally {
      setIsAuthenticating(false);
    }
  };

  const handleSyncToFirestore = async () => {
    if (!cloudUser) return;
    if (!consentRef.current.consentAccepted) {
      setStorageError('Accept the dataset collection consent notice before syncing to Firestore.');
      return;
    }
    if (isSharedPlaceholderSignerId(signerIdRef.current)) {
      setStorageError(
        `Signer ID "${signerIdRef.current}" is a shared placeholder. Generate or enter a unique pseudonymous signer ID before syncing.`
      );
      return;
    }

    setIsSyncingCloud(true);
    setSyncProgress(null);
    setStorageError(null);
    setSyncFeedback(null);
    try {
      const result = await syncLocalSequencesToFirestore(sequencesRef.current, {
        shareAnonymizedResearch,
        signerAlias: signerIdRef.current,
        consentAccepted: consentRef.current.consentAccepted,
        consentTimestamp: consentRef.current.consentTimestamp,
        onProgress: (progress) => setSyncProgress(progress),
      });
      await loadDatasetFromIndexedDB();
      setSyncFeedback(
        `Firestore sync complete: ${result.uploaded} uploaded, ${result.updated} updated, ${result.skippedDuplicates} duplicate(s) skipped${
          result.failed > 0 ? `, ${result.failed} failed` : ''
        }.`
      );
      if (result.errors.length > 0) {
        setStorageError(result.errors[0]);
      }
    } catch (err) {
      setStorageError(formatSyncErrorMessage(err));
    } finally {
      setIsSyncingCloud(false);
    }
  };

  const confirmationDetails = useMemo(() => {
    if (!pendingConfirm) {
      return { title: '', description: '', confirmLabel: 'Confirm' };
    }
    if (pendingConfirm.type === 'delete-sequence') {
      return {
        title: 'Delete Recorded Sequence?',
        description: `Remove ${pendingConfirm.sequence.frameCount}-frame [${pendingConfirm.sequence.category ?? 'ISL_SIGN'}] sequence "${pendingConfirm.sequence.id}" (${pendingConfirm.sequence.label}) from local IndexedDB storage?`,
        confirmLabel: 'Delete Sequence',
      };
    }
    if (pendingConfirm.type === 'delete-label') {
      return {
        title: `Delete [${pendingConfirm.category}] Label "${pendingConfirm.label}"?`,
        description: `This will permanently delete all ${pendingConfirm.count} recorded sequence${
          pendingConfirm.count === 1 ? '' : 's'
        } under [${pendingConfirm.category}] "${pendingConfirm.label}" from IndexedDB.`,
        confirmLabel: 'Delete Label',
      };
    }
    return {
      title: pendingConfirm.categoryFilter
        ? `Clear ${pendingConfirm.categoryFilter} Dataset?`
        : 'Clear Entire Local Dataset?',
      description: `This will permanently delete all ${pendingConfirm.count} recorded sequence${
        pendingConfirm.count === 1 ? '' : 's'
      }${
        pendingConfirm.categoryFilter ? ` in ${pendingConfirm.categoryFilter}` : ' across every category'
      } from IndexedDB. Export JSON or CSV first if you need a backup.`,
      confirmLabel: 'Clear Dataset',
    };
  }, [pendingConfirm]);

  return (
    <section className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 lg:py-10 space-y-6">
      {/* Header */}
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4">
        <div className="space-y-1.5">
          <p className="text-xs font-medium text-cyan-300 tracking-wide">
            Unified Sequence Landmark Dataset Infrastructure
          </p>
          <h1 className="font-display text-2xl sm:text-3xl font-semibold text-slate-50 tracking-tight">
            ISL &amp; Hand-Action Dataset Collection
          </h1>
          <p className="text-sm text-slate-300 max-w-2xl">
            Collect separate 30-frame masked 21-point sequences for ISL Signs and General Hand
            Actions over one shared MediaPipe webcam pipeline, stored locally in IndexedDB.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5 shrink-0">
          <div className="px-3 py-2 rounded-lg glass-panel-subtle text-xs flex items-center gap-2">
            <span className="text-slate-400">{activeCategory} Session:</span>
            <span className="font-mono text-cyan-200">{sessionId}</span>
          </div>
          <button
            type="button"
            onClick={handleRotateSession}
            disabled={isRecording}
            title={`Generate a new anonymous ${activeCategory} session ID`}
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg text-xs font-medium border border-cyan-400/25 bg-cyan-400/10 text-cyan-200 hover:bg-cyan-400/20 disabled:opacity-40 disabled:cursor-not-allowed transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            <span>New Session</span>
          </button>
        </div>
      </div>

      {/* Consent & Privacy Controls */}
      <div className="glass-panel rounded-2xl p-4 sm:p-5 space-y-3">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div className="flex items-start gap-3">
            <ShieldCheck className="w-5 h-5 text-cyan-300 shrink-0 mt-0.5" />
            <div className="space-y-1">
              <h2 className="font-display text-sm font-semibold text-slate-100">
                Consent & Privacy Controls (Landmarks Only — No Video Saved)
              </h2>
              <p className="text-xs text-slate-300 leading-relaxed max-w-3xl">
                Webcam frames remain strictly in browser memory and are never saved or uploaded.
                Only numerical 21-point hand coordinates, timestamps, and working labels are stored
                locally. Unverified working labels do not imply official ISL certification.
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-4 text-xs shrink-0">
            <label className="inline-flex items-center gap-2 cursor-pointer text-slate-100 font-medium">
              <input
                type="checkbox"
                checked={consentState.consentAccepted}
                onChange={(e) =>
                  setConsentState((prev) => ({
                    ...prev,
                    consentAccepted: e.target.checked,
                    consentTimestamp: e.target.checked ? Date.now() : null,
                  }))
                }
                className="w-4 h-4 accent-cyan-400 rounded cursor-pointer"
              />
              <span>I consent to local landmark capture</span>
            </label>

            <label className="inline-flex items-center gap-2 cursor-pointer text-slate-300">
              <input
                type="checkbox"
                checked={consentState.skipDuplicateSequences}
                onChange={(e) =>
                  setConsentState((prev) => ({
                    ...prev,
                    skipDuplicateSequences: e.target.checked,
                  }))
                }
                className="w-4 h-4 accent-cyan-400 rounded cursor-pointer"
              />
              <span>Skip near-duplicates</span>
            </label>

            <label className="inline-flex items-center gap-2 cursor-pointer text-slate-300">
              <input
                type="checkbox"
                checked={consentState.anonymizeExports}
                onChange={(e) =>
                  setConsentState((prev) => ({
                    ...prev,
                    anonymizeExports: e.target.checked,
                  }))
                }
                className="w-4 h-4 accent-cyan-400 rounded cursor-pointer"
              />
              <span>Anonymize Signer ID on export</span>
            </label>
          </div>
        </div>
      </div>

      {/* Firebase Cloud Sync & Multi-Contributor Panel */}
      <div className="glass-panel rounded-2xl p-4 sm:p-5 space-y-3">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div className="flex items-start gap-3">
            <Cloud className="w-5 h-5 text-cyan-300 shrink-0 mt-0.5" />
            <div className="space-y-1">
              <div className="flex flex-wrap items-center gap-2">
                <h2 className="font-display text-sm font-semibold text-slate-100">
                  Firebase Cloud Sync & Contributor Backup
                </h2>
                <span className="text-[11px] font-mono tabular-nums text-cyan-300">
                  {pendingSyncCount} pending · {sequences.length - pendingSyncCount} synced
                </span>
              </div>
              <p className="text-xs text-slate-300 leading-relaxed max-w-3xl">
                {cloudUser
                  ? `Connected as ${cloudUser.email ?? 'Verified Contributor'}. Account email is stored strictly inside private user rules; only pseudonymous landmarks and sequence hashes sync to Firestore.`
                  : 'Optional multi-contributor synchronization. Local IndexedDB recording works offline without signing in.'}
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-3 shrink-0">
            {cloudUser && (
              <label className="inline-flex items-center gap-2 cursor-pointer text-xs text-slate-300">
                <input
                  type="checkbox"
                  checked={shareAnonymizedResearch}
                  onChange={(e) => setShareAnonymizedResearch(e.target.checked)}
                  className="w-4 h-4 accent-cyan-400 rounded cursor-pointer"
                />
                <span>Share anonymized landmarks</span>
              </label>
            )}

            {cloudUser ? (
              <>
                <button
                  type="button"
                  disabled={
                    isSyncingCloud ||
                    sequences.length === 0 ||
                    isRecording ||
                    !consentState.consentAccepted ||
                    isPlaceholderSigner
                  }
                  onClick={() => void handleSyncToFirestore()}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-semibold bg-cyan-400 text-slate-950 hover:bg-cyan-300 disabled:opacity-40 disabled:cursor-not-allowed transition-colors whitespace-nowrap cursor-pointer"
                >
                  {isSyncingCloud ? (
                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  ) : (
                    <CloudUpload className="w-3.5 h-3.5" />
                  )}
                  <span>
                    {isSyncingCloud
                      ? `Syncing (${syncProgress?.processed ?? 0}/${syncProgress?.total ?? sequences.length})...`
                      : `Sync to Firestore (${pendingSyncCount})`}
                  </span>
                </button>
                <button
                  type="button"
                  disabled={isAuthenticating || isSyncingCloud}
                  onClick={() => void handleGoogleSignOut()}
                  className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg text-xs font-medium border border-slate-700 bg-slate-900/70 text-slate-200 hover:bg-slate-800 disabled:opacity-40 transition-colors whitespace-nowrap cursor-pointer"
                >
                  <LogOut className="w-3.5 h-3.5" />
                  <span>Sign Out</span>
                </button>
              </>
            ) : (
              <button
                type="button"
                disabled={isAuthenticating}
                onClick={() => void handleGoogleSignIn()}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-semibold border border-cyan-400/35 bg-cyan-400/15 text-cyan-200 hover:bg-cyan-400/25 disabled:opacity-40 transition-colors whitespace-nowrap cursor-pointer"
              >
                {isAuthenticating ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <LogIn className="w-3.5 h-3.5" />
                )}
                <span>Sign In with Google to Sync</span>
              </button>
            )}
          </div>
        </div>

        {cloudUser && (!consentState.consentAccepted || isPlaceholderSigner) && (
          <p className="text-xs text-amber-300 rounded-lg bg-[#050C1B] border border-amber-400/25 px-3 py-2">
            {!consentState.consentAccepted
              ? 'Accept local landmark consent above before syncing sequences to Firestore.'
              : 'Replace the shared placeholder Signer ID below with a unique pseudonymous ID before syncing.'}
          </p>
        )}

        {isSyncingCloud && syncProgress && syncProgress.total > 0 && (
          <div className="space-y-1.5 rounded-lg bg-[#050C1B] border border-cyan-500/25 px-3 py-2.5">
            <div className="flex items-center justify-between text-xs font-mono tabular-nums text-cyan-200">
              <span>
                Syncing {syncProgress.processed}/{syncProgress.total}
                {syncProgress.currentLabel ? ` · ${syncProgress.currentLabel}` : ''}
              </span>
              <span>
                +{syncProgress.uploaded} new · {syncProgress.updated} upd ·{' '}
                {syncProgress.skippedDuplicates} dup · {syncProgress.failed} err
              </span>
            </div>
            <div className="h-1.5 rounded-full bg-slate-800 overflow-hidden">
              <div
                className="h-full bg-cyan-400 transition-all duration-150"
                style={{
                  width: `${Math.round((syncProgress.processed / syncProgress.total) * 100)}%`,
                }}
              />
            </div>
          </div>
        )}

        {syncFeedback && (
          <p className="text-xs text-cyan-200 rounded-lg bg-[#050C1B] border border-cyan-500/25 px-3 py-2 flex items-center gap-2">
            <CheckCircle2 className="w-3.5 h-3.5 text-cyan-300 shrink-0" />
            <span>{syncFeedback}</span>
          </p>
        )}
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

      {/* Main Capture Workspace */}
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
              <span>Pts: {landmarkCount}</span>
              {liveVisibilityPercent !== null && (
                <>
                  <span aria-hidden="true" className="text-slate-600">·</span>
                  <span>Vis: {liveVisibilityPercent}%</span>
                </>
              )}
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

            {isRecording && cameraState === 'active' && (
              <div className="absolute top-3 left-3 px-3 py-1.5 rounded-lg bg-rose-500/90 text-white text-xs font-semibold flex items-center gap-2 shadow-lg">
                <Circle className="w-2.5 h-2.5 fill-white" />
                <span className="font-mono tabular-nums">
                  REC SEQ · {capturedFrameCount}
                  {targetFrameCount > 0 ? `/${targetFrameCount}` : ''} frames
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
                      Start Camera to Record Sequences
                    </p>
                    <p className="text-sm text-slate-300">
                      Reuses the shared MediaPipe Hand Landmarker to capture consecutive normalized
                      x, y, z frames for up to two hands.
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
                      ? 'No hand detected — frame skipped to preserve sequence integrity'
                      : 'No hand detected — hold one or both hands in view'}
                  </span>
                </div>
              </div>
            )}
          </div>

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
            <span className="text-slate-400">
              Stores raw [0..1] & wrist-normalized (x, y, z)
            </span>
          </div>
        </div>

        {/* Right: Sequence Recording Configuration */}
        <div className="lg:col-span-5 glass-panel rounded-2xl p-5 space-y-4">
          <div className="space-y-1">
            <h2 className="font-display text-lg font-semibold text-slate-100">
              Sequence Capture Settings
            </h2>
            <p className="text-xs text-slate-400">
              Select dataset category, editable working label, and unique pseudonymous signer ID.
            </p>
          </div>

          {/* Dataset Category Selector */}
          <div className="space-y-1.5">
            <span className="block text-xs font-medium text-slate-200">
              Dataset Category (Separate Collection &amp; Exports)
            </span>
            <div
              role="group"
              aria-label="Dataset recording category"
              className="grid grid-cols-2 gap-1.5 p-1 rounded-xl bg-[#050C1B] border border-slate-800"
            >
              {(
                [
                  { id: 'ISL_SIGN', label: 'ISL Signs (ISL_SIGN)' },
                  { id: 'HAND_ACTION', label: 'Hand Actions (HAND_ACTION)' },
                ] as const
              ).map((cat) => (
                <button
                  key={cat.id}
                  type="button"
                  disabled={isRecording}
                  onClick={() => handleChangeCategory(cat.id)}
                  className={`px-3 py-2 rounded-lg text-xs font-medium transition-colors whitespace-nowrap cursor-pointer disabled:opacity-50 ${
                    activeCategory === cat.id
                      ? 'bg-cyan-400 text-slate-950 font-semibold'
                      : 'text-slate-300 hover:text-slate-100'
                  }`}
                >
                  {cat.label}
                </button>
              ))}
            </div>
          </div>

          {/* Signer ID & Sequence Target Length */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <div className="space-y-1">
              <div className="flex items-center justify-between gap-2">
                <label htmlFor="signer-id-input" className="block text-xs font-medium text-slate-200">
                  Signer ID (Unique)
                </label>
                <button
                  type="button"
                  disabled={isRecording}
                  onClick={handleRotateSignerId}
                  className="text-[11px] font-medium text-cyan-300 hover:text-cyan-200 disabled:opacity-40 cursor-pointer"
                >
                  New ID
                </button>
              </div>
              <input
                id="signer-id-input"
                type="text"
                maxLength={MAX_SIGNER_ID_LENGTH}
                value={signerId}
                disabled={isRecording}
                onChange={(e) => setSignerId(e.target.value)}
                placeholder="signer_xxxxxxxx"
                className={`w-full px-3 py-2 rounded-xl bg-[#050C1B] border text-xs font-mono text-slate-100 placeholder:text-slate-500 focus:outline-none disabled:opacity-60 ${
                  isPlaceholderSigner
                    ? 'border-rose-400/60 focus:border-rose-400'
                    : 'border-slate-700/80 focus:border-cyan-400'
                }`}
              />
              {isPlaceholderSigner && (
                <p className="text-[11px] text-rose-300">
                  Shared placeholder IDs are blocked. Click New ID.
                </p>
              )}
            </div>

            <div className="space-y-1">
              <label htmlFor="target-frames-select" className="block text-xs font-medium text-slate-200">
                Sequence Length
              </label>
              <select
                id="target-frames-select"
                value={targetFrameCount}
                disabled={isRecording}
                onChange={(e) => setTargetFrameCount(Number(e.target.value))}
                className="w-full px-3 py-2 rounded-xl bg-[#050C1B] border border-slate-700/80 text-xs text-slate-100 font-mono tabular-nums focus:border-cyan-400 focus:outline-none disabled:opacity-60"
              >
                {SEQUENCE_TARGET_FRAMES.map((opt) => (
                  <option key={opt.value} value={opt.value}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </div>
          </div>

          {/* Editable Sign-Label Selector */}
          <div className="space-y-2">
            <div className="flex items-center justify-between gap-2">
              <label htmlFor="working-label-input" className="text-xs font-medium text-slate-200">
                Editable {activeCategory === 'HAND_ACTION' ? 'Action' : 'ISL Sign'} Label
              </label>
              <span className="text-xs text-amber-300">Unverified Working Tag</span>
            </div>

            <input
              id="working-label-input"
              type="text"
              maxLength={MAX_LABEL_LENGTH}
              value={workingLabel}
              disabled={isRecording}
              onChange={(e) => setWorkingLabel(e.target.value)}
              placeholder={
                activeCategory === 'HAND_ACTION' ? 'e.g., WAVE or custom_action' : 'e.g., HELLO or custom_sign'
              }
              className="w-full px-3.5 py-2.5 rounded-xl bg-[#050C1B] border border-slate-700/80 text-sm text-slate-100 placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none disabled:opacity-60"
            />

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

          {/* Capture Frame Rate */}
          <div className="space-y-1">
            <label htmlFor="capture-interval" className="block text-xs font-medium text-slate-200">
              Frame Sampling Interval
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

          {/* Recording Buttons */}
          <div className="space-y-2.5 pt-1">
            <div className="flex items-center gap-2.5">
              {isRecording ? (
                <button
                  type="button"
                  onClick={handleStopRecording}
                  className="flex-1 inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded-xl text-sm font-semibold bg-rose-500 text-white hover:bg-rose-400 transition-colors cursor-pointer"
                >
                  <Square className="w-4 h-4 fill-white" />
                  <span>Stop &amp; Save Sequence</span>
                </button>
              ) : (
                <button
                  type="button"
                  onClick={handleStartRecording}
                  disabled={
                    !consentState.consentAccepted ||
                    cameraState !== 'active' ||
                    !workingLabel.trim() ||
                    isPlaceholderSigner
                  }
                  className="flex-1 inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded-xl text-sm font-semibold bg-cyan-400 text-slate-950 hover:bg-cyan-300 disabled:opacity-40 disabled:cursor-not-allowed transition-colors cursor-pointer"
                >
                  <Circle className="w-4 h-4 fill-slate-950" />
                  <span>Start Sequence Recording</span>
                </button>
              )}

              <button
                type="button"
                onClick={handleCaptureSnapshot}
                disabled={
                  isRecording ||
                  !consentState.consentAccepted ||
                  cameraState !== 'active' ||
                  detectedHands.length === 0 ||
                  isPlaceholderSigner
                }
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

          {/* Live Capture Telemetry */}
          <div className="grid grid-cols-3 gap-2.5 pt-2 border-t border-slate-800 text-center">
            <div className="rounded-xl bg-[#050C1B] border border-slate-800/80 p-2.5">
              <span className="block text-xs text-slate-400">Active Frames</span>
              <span className="font-mono tabular-nums text-base font-semibold text-cyan-300">
                {capturedFrameCount}
              </span>
            </div>
            <div className="rounded-xl bg-[#050C1B] border border-slate-800/80 p-2.5">
              <span className="block text-xs text-slate-400">Skipped Empty</span>
              <span className="font-mono tabular-nums text-base font-semibold text-slate-200">
                {skippedNoHandFrames}
              </span>
            </div>
            <div className="rounded-xl bg-[#050C1B] border border-slate-800/80 p-2.5">
              <span className="block text-xs text-slate-400">Duplicates Flagged</span>
              <span className="font-mono tabular-nums text-base font-semibold text-amber-300">
                {datasetStats.duplicateSequences}
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* Dataset Dashboard, Statistics & Class Balance */}
      <div className="glass-panel rounded-2xl p-5 sm:p-6 space-y-6">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div className="flex items-center gap-2.5">
            <Database className="w-5 h-5 text-cyan-300" />
            <div>
              <h2 className="font-display text-xl font-semibold text-slate-50">
                Local IndexedDB Dataset Statistics &amp; Verification
              </h2>
              <p className="text-xs text-slate-400 font-mono tabular-nums">
                {datasetStats.totalSequences} sequences ({allDatasetStats.islSignSequences} ISL ·{' '}
                {allDatasetStats.handActionSequences} Action) · {datasetStats.totalFrames} frames ·{' '}
                {datasetStats.uniqueSigners} signer(s) ·{' '}
                {datasetStats.imbalanceRatio !== null
                  ? `Imbalance ${datasetStats.imbalanceRatio}x`
                  : 'Single or empty class'}
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <div
              role="group"
              aria-label="Filter dataset statistics and export by category"
              className="inline-flex items-center gap-1 p-1 rounded-lg bg-[#050C1B] border border-slate-800"
            >
              {(['ALL', 'ISL_SIGN', 'HAND_ACTION'] as const).map((cat) => (
                <button
                  key={cat}
                  type="button"
                  onClick={() => {
                    setDashboardCategoryFilter(cat);
                    setLabelFilter('ALL');
                  }}
                  className={`px-2.5 py-1 rounded-md text-xs font-medium transition-colors whitespace-nowrap cursor-pointer ${
                    dashboardCategoryFilter === cat
                      ? 'bg-cyan-400 text-slate-950 font-semibold'
                      : 'text-slate-300 hover:text-slate-100'
                  }`}
                >
                  {cat === 'ALL' ? 'All' : cat}
                </button>
              ))}
            </div>

            <button
              type="button"
              disabled={datasetStats.totalSequences === 0}
              onClick={() =>
                exportSequencesAsJson(sequences, {
                  categoryFilter: dashboardCategoryArg,
                  anonymize: consentState.anonymizeExports,
                })
              }
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-semibold border border-cyan-400/30 bg-cyan-400/10 text-cyan-200 hover:bg-cyan-400/20 disabled:opacity-40 disabled:cursor-not-allowed transition-colors whitespace-nowrap cursor-pointer"
            >
              <FileJson className="w-3.5 h-3.5" />
              <span>Export JSON</span>
            </button>

            <button
              type="button"
              disabled={datasetStats.totalSequences === 0}
              onClick={() =>
                exportSequencesAsCsv(sequences, {
                  categoryFilter: dashboardCategoryArg,
                  anonymize: consentState.anonymizeExports,
                })
              }
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-semibold border border-cyan-400/30 bg-cyan-400/10 text-cyan-200 hover:bg-cyan-400/20 disabled:opacity-40 disabled:cursor-not-allowed transition-colors whitespace-nowrap cursor-pointer"
            >
              <FileSpreadsheet className="w-3.5 h-3.5" />
              <span>Export CSV</span>
            </button>

            <button
              type="button"
              disabled={datasetStats.totalSequences === 0 || isRecording}
              onClick={() =>
                setPendingConfirm({
                  type: 'clear-all',
                  categoryFilter: dashboardCategoryArg,
                  count: datasetStats.totalSequences,
                })
              }
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-semibold border border-rose-400/30 bg-rose-500/15 text-rose-200 hover:bg-rose-500/25 disabled:opacity-40 disabled:cursor-not-allowed transition-colors whitespace-nowrap cursor-pointer"
            >
              <Trash2 className="w-3.5 h-3.5" />
              <span>{dashboardCategoryArg ? `Clear ${dashboardCategoryArg}` : 'Clear Dataset'}</span>
            </button>
          </div>
        </div>

        {/* KPI Cards */}
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
          <div className="rounded-xl bg-[#050C1B] border border-slate-800 p-4">
            <span className="text-xs text-slate-400 block">Total Sequences</span>
            <span className="font-display text-2xl font-semibold text-slate-50 font-mono tabular-nums mt-1 block">
              {datasetStats.totalSequences}
            </span>
          </div>
          <div className="rounded-xl bg-[#050C1B] border border-slate-800 p-4">
            <span className="text-xs text-slate-400 block">Verified Sequences</span>
            <span className="font-display text-2xl font-semibold text-emerald-300 font-mono tabular-nums mt-1 block">
              {datasetStats.verifiedSequences}
            </span>
          </div>
          <div className="rounded-xl bg-[#050C1B] border border-slate-800 p-4">
            <span className="text-xs text-slate-400 block">High / Med / Low Quality</span>
            <span className="font-display text-xl font-semibold text-cyan-300 font-mono tabular-nums mt-1.5 block">
              {datasetStats.highQualityCount} / {datasetStats.mediumQualityCount} /{' '}
              {datasetStats.lowQualityCount}
            </span>
          </div>
          <div className="rounded-xl bg-[#050C1B] border border-slate-800 p-4">
            <span className="text-xs text-slate-400 block">1H / 2H / Mixed</span>
            <span className="font-display text-xl font-semibold text-slate-100 font-mono tabular-nums mt-1.5 block">
              {datasetStats.oneHandSequences} / {datasetStats.twoHandSequences} /{' '}
              {datasetStats.mixedHandSequences}
            </span>
          </div>
        </div>

        {/* Class Balance Bar Section */}
        {datasetStats.classBalance.length > 0 && (
          <div className="rounded-xl bg-[#050C1B] border border-slate-800 p-4 space-y-3">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <BarChart3 className="w-4 h-4 text-cyan-300" />
                <h3 className="font-display text-sm font-semibold text-slate-100">
                  Class Balance & Verification Coverage
                </h3>
              </div>
              <span className="text-xs text-slate-400">
                Target 5+ sequences per label before training
              </span>
            </div>

            <div className="space-y-2.5">
              {datasetStats.classBalance.map((item) => (
                <div key={`${item.category}::${item.label}`} className="space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-medium text-slate-200">
                      {item.label}{' '}
                      <span className="text-slate-400 font-mono">· {item.category}</span>
                    </span>
                    <span className="font-mono tabular-nums text-slate-300">
                      {item.sequenceCount} seq ({item.verifiedCount} verified · {item.sharePercent}
                      %)
                      {item.status === 'critical-low' && ' · Low (<5)'}
                      {item.status === 'under-represented' && ' · Under-represented'}
                    </span>
                  </div>
                  <div className="h-2 rounded-full bg-slate-800 overflow-hidden">
                    <div
                      className={`h-full transition-all duration-200 ${
                        item.status === 'critical-low'
                          ? 'bg-amber-400'
                          : item.status === 'under-represented'
                            ? 'bg-cyan-500'
                            : 'bg-cyan-300'
                      }`}
                      style={{ width: `${Math.max(4, item.sharePercent)}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Table & Sequence Browser */}
        {isLoadingDataset ? (
          <div className="rounded-xl bg-[#050C1B] border border-slate-800 p-8 text-center text-sm text-slate-400">
            Loading local IndexedDB sequence dataset...
          </div>
        ) : labelSummaries.length === 0 ? (
          <div className="rounded-xl bg-[#050C1B] border border-slate-800 p-8 text-center space-y-2">
            <p className="text-sm font-medium text-slate-200">No sequences collected yet</p>
            <p className="text-xs text-slate-400 max-w-md mx-auto">
              Accept consent above, start the camera, choose a working label and signer ID, and
              click Start Sequence Recording.
            </p>
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            {/* Label Breakdown */}
            <div className="lg:col-span-6 space-y-3">
              <h3 className="font-display text-base font-semibold text-slate-100">
                Working Labels Summary
              </h3>
              <div className="rounded-xl border border-slate-800 bg-[#050C1B] overflow-x-auto">
                <table className="w-full text-left border-collapse text-xs">
                  <thead>
                    <tr className="border-b border-slate-800 text-slate-400">
                      <th className="py-2.5 px-3 font-medium">Label</th>
                      <th className="py-2.5 px-2 font-medium text-right">Seq / Frm</th>
                      <th className="py-2.5 px-2 font-medium text-right">Verified</th>
                      <th className="py-2.5 px-3 font-medium text-right">Actions</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70">
                    {labelSummaries.map((summary) => {
                      const labelSeqs = sequences.filter(
                        (s) =>
                          s.label === summary.label &&
                          (s.category ?? 'ISL_SIGN') === summary.category
                      );
                      return (
                        <tr
                          key={`${summary.category}::${summary.label}`}
                          className="hover:bg-slate-900/50 transition-colors"
                        >
                          <td className="py-2.5 px-3">
                            <button
                              type="button"
                              onClick={() => {
                                setDashboardCategoryFilter(summary.category);
                                setLabelFilter(summary.label);
                              }}
                              className="font-medium text-slate-100 hover:text-cyan-300 transition-colors text-left cursor-pointer"
                            >
                              <span>{summary.label}</span>
                              <span className="text-slate-400 font-mono ml-1.5">
                                · {summary.category}
                              </span>
                            </button>
                          </td>
                          <td className="py-2.5 px-2 text-right font-mono tabular-nums text-cyan-300">
                            {summary.totalCount} / {summary.totalFrames}
                          </td>
                          <td className="py-2.5 px-2 text-right font-mono tabular-nums text-emerald-300">
                            {summary.verifiedCount}/{summary.totalCount}
                          </td>
                          <td className="py-2.5 px-3 text-right">
                            <div className="inline-flex items-center gap-1">
                              <button
                                type="button"
                                disabled={isRecording}
                                onClick={() => {
                                  setActiveCategory(summary.category);
                                  setSessionId(getOrCreateCategorySessionId(summary.category));
                                  setWorkingLabel(summary.label);
                                }}
                                title="Load into category & label input"
                                className="px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-200 disabled:opacity-40 cursor-pointer"
                              >
                                Use
                              </button>
                              <button
                                type="button"
                                disabled={isRecording}
                                onClick={() =>
                                  void handleBulkVerifyLabel(
                                    summary.label,
                                    summary.category,
                                    'verified'
                                  )
                                }
                                title={`Mark all [${summary.category}] ${summary.label} sequences as verified`}
                                className="p-1.5 rounded bg-emerald-500/15 hover:bg-emerald-500/30 text-emerald-300 disabled:opacity-40 cursor-pointer"
                              >
                                <UserCheck className="w-3.5 h-3.5" />
                              </button>
                              <button
                                type="button"
                                onClick={() =>
                                  exportSequencesAsJson(labelSeqs, {
                                    labelFilter: summary.label,
                                    categoryFilter: summary.category,
                                    anonymize: consentState.anonymizeExports,
                                  })
                                }
                                title={`Export [${summary.category}] ${summary.label} sequences as JSON`}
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
                                    category: summary.category,
                                    count: summary.totalCount,
                                  })
                                }
                                title={`Delete all [${summary.category}] sequences for ${summary.label}`}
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

            {/* Individual Sequence Browser */}
            <div className="lg:col-span-6 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="font-display text-base font-semibold text-slate-100">
                  Recorded Sequences
                </h3>
                <div className="flex items-center gap-2">
                  <select
                    aria-label="Filter sequences by verification status"
                    value={verificationFilter}
                    onChange={(e) =>
                      setVerificationFilter(e.target.value as 'ALL' | VerificationStatus)
                    }
                    className="px-2.5 py-1.5 rounded-lg bg-[#050C1B] border border-slate-700/80 text-xs text-slate-200 focus:border-cyan-400 focus:outline-none"
                  >
                    <option value="ALL">All Status</option>
                    <option value="verified">Verified</option>
                    <option value="needs_review">Needs Review</option>
                    <option value="unverified">Unverified</option>
                  </select>

                  <select
                    aria-label="Filter sequences by label"
                    value={labelFilter}
                    onChange={(e) => setLabelFilter(e.target.value)}
                    className="px-2.5 py-1.5 rounded-lg bg-[#050C1B] border border-slate-700/80 text-xs text-slate-200 focus:border-cyan-400 focus:outline-none"
                  >
                    <option value="ALL">All Labels ({datasetStats.totalSequences})</option>
                    {labelSummaries.map((item) => (
                      <option
                        key={`${item.category}::${item.label}`}
                        value={item.label}
                      >
                        {item.label} ({item.category} · {item.totalCount})
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              <ul className="space-y-2 max-h-80 overflow-y-auto pr-1">
                {filteredSequences.slice(0, 60).map((seq) => (
                  <li
                    key={seq.id}
                    className="rounded-xl bg-[#050C1B] border border-slate-800/90 px-3.5 py-2.5 flex items-center justify-between gap-3"
                  >
                    <div className="min-w-0 space-y-0.5">
                      <div className="flex items-center gap-2">
                        <p className="text-xs font-semibold text-slate-100 truncate">{seq.label}</p>
                        <span className="text-[11px] font-mono text-cyan-300">
                          · {seq.category ?? 'ISL_SIGN'}
                        </span>
                        <span
                          className={`text-[11px] font-medium ${
                            seq.verificationStatus === 'verified'
                              ? 'text-emerald-300'
                              : seq.verificationStatus === 'needs_review'
                                ? 'text-amber-300'
                                : 'text-slate-400'
                          }`}
                        >
                          · {seq.verificationStatus.replace('_', ' ')}
                        </span>
                      </div>
                      <div className="flex flex-wrap items-center gap-1.5 text-[11px] text-slate-400 font-mono tabular-nums">
                        <span>
                          {seq.frameCount}f→30w ({seq.validFrameCount ?? Math.min(30, seq.frameCount)}v)
                        </span>
                        <span aria-hidden="true">·</span>
                        <span>{seq.dominantHandednessOrder}</span>
                        <span aria-hidden="true">·</span>
                        <span>Q:{seq.quality.grade}</span>
                        <span aria-hidden="true">·</span>
                        <span>{seq.signerId}</span>
                        {seq.duplicateOfId && (
                          <>
                            <span aria-hidden="true">·</span>
                            <span className="text-amber-300">Near-dup</span>
                          </>
                        )}
                      </div>
                    </div>

                    <div className="flex items-center gap-1.5 shrink-0">
                      <button
                        type="button"
                        onClick={() => setPreviewSequence(seq)}
                        className="px-2.5 py-1.5 rounded-lg text-xs font-medium bg-cyan-400/10 border border-cyan-400/25 text-cyan-200 hover:bg-cyan-400/20 transition-colors cursor-pointer"
                      >
                        Preview
                      </button>
                      <button
                        type="button"
                        disabled={isRecording}
                        onClick={() =>
                          setPendingConfirm({ type: 'delete-sequence', sequence: seq })
                        }
                        aria-label={`Delete sequence ${seq.id}`}
                        className="p-1.5 rounded-lg border border-slate-700/80 text-rose-300 hover:bg-rose-500/20 disabled:opacity-40 transition-colors cursor-pointer"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  </li>
                ))}
              </ul>
            </div>
          </div>
        )}
      </div>

      {/* Sequence Preview & Verification Modal */}
      <SequencePreviewModal
        sequence={previewSequence}
        onClose={() => setPreviewSequence(null)}
        onUpdateVerification={handleUpdateSequenceVerification}
        onRequestDelete={(sequence) =>
          setPendingConfirm({ type: 'delete-sequence', sequence })
        }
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
