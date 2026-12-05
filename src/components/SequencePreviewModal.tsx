import React, { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Eye,
  Pause,
  Play,
  ShieldAlert,
  Trash2,
  X,
} from 'lucide-react';
import { drawHandLandmarksOnCanvas } from '../services/vision/HandTrackerService';
import type { LandmarkSequenceRecord, VerificationStatus } from '../types/dataset';
import type { DetectedHand } from '../types/isl';

interface SequencePreviewModalProps {
  sequence: LandmarkSequenceRecord | null;
  onClose: () => void;
  onUpdateVerification: (sequenceId: string, status: VerificationStatus) => Promise<void>;
  onRequestDelete: (sequence: LandmarkSequenceRecord) => void;
}

const VERIFICATION_OPTIONS: Array<{ value: VerificationStatus; label: string }> = [
  { value: 'unverified', label: 'Unverified' },
  { value: 'needs_review', label: 'Needs Review' },
  { value: 'verified', label: 'Verified' },
];

export const SequencePreviewModal: React.FC<SequencePreviewModalProps> = ({
  sequence,
  onClose,
  onUpdateVerification,
  onRequestDelete,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [currentFrameIdx, setCurrentFrameIdx] = useState(0);
  const [isPlaying, setIsPlaying] = useState(true);
  const [mirrorPreview, setMirrorPreview] = useState(true);
  const [showRawJson, setShowRawJson] = useState(false);
  const [isSavingStatus, setIsSavingStatus] = useState(false);

  useEffect(() => {
    setCurrentFrameIdx(0);
    setIsPlaying(Boolean(sequence && sequence.frames.length > 1));
    setShowRawJson(false);
  }, [sequence]);

  useEffect(() => {
    if (!sequence) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        onClose();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [sequence, onClose]);

  useEffect(() => {
    if (!sequence || !isPlaying || sequence.frames.length <= 1) return;
    const timer = window.setInterval(() => {
      setCurrentFrameIdx((prev) => (prev + 1) % sequence.frames.length);
    }, 120);
    return () => window.clearInterval(timer);
  }, [sequence, isPlaying]);

  useEffect(() => {
    if (!sequence || !canvasRef.current) return;
    const frame = sequence.frames[currentFrameIdx] ?? sequence.frames[0];
    if (!frame) return;

    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const detectedShape: DetectedHand[] = frame.hands.map((hand) => ({
      landmarks: hand.landmarks,
      worldLandmarks: hand.worldLandmarks,
      handedness: hand.handedness,
      score: hand.detectionScore,
    }));

    drawHandLandmarksOnCanvas(ctx, detectedShape, canvas.width, canvas.height, mirrorPreview);
  }, [sequence, currentFrameIdx, mirrorPreview]);

  if (!sequence) return null;

  const activeFrame = sequence.frames[currentFrameIdx] ?? sequence.frames[0];

  const handleStatusChange = async (nextStatus: VerificationStatus) => {
    if (nextStatus === sequence.verificationStatus || isSavingStatus) return;
    setIsSavingStatus(true);
    try {
      await onUpdateVerification(sequence.id, nextStatus);
    } finally {
      setIsSavingStatus(false);
    }
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="sequence-preview-title"
      className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-[#030712]/80 backdrop-blur-sm"
    >
      <div className="glass-panel rounded-2xl max-w-3xl w-full max-h-[92vh] overflow-y-auto p-6 space-y-5 shadow-2xl">
        {/* Header */}
        <div className="flex items-start justify-between gap-4">
          <div className="space-y-1">
            <p className="text-xs font-medium text-cyan-300">
              {sequence.captureMode === 'sequence'
                ? 'Recorded Temporal Sequence Preview'
                : 'Recorded Snapshot Preview'}
            </p>
            <h2 id="sequence-preview-title" className="font-display text-xl font-semibold text-slate-50">
              {sequence.label}
            </h2>
            <p className="text-xs text-slate-400 font-mono tabular-nums">
              {sequence.category ?? 'ISL_SIGN'} · {sequence.frameCount} frame
              {sequence.frameCount === 1 ? '' : 's'} · {sequence.durationMs} ms ·{' '}
              {sequence.dominantHandednessOrder}
            </p>
          </div>

          <button
            type="button"
            onClick={onClose}
            aria-label="Close sequence preview"
            className="p-2 rounded-lg text-slate-400 hover:text-slate-100 hover:bg-slate-800/70 transition-colors cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Skeleton Playback Viewport */}
        <div className="space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-3 text-xs">
            <span className="text-slate-300 font-mono tabular-nums">
              Frame {currentFrameIdx + 1} / {sequence.frameCount} (t +{activeFrame?.relativeTimeMs ?? 0}{' '}
              ms)
            </span>
            <div className="flex items-center gap-3">
              {sequence.frames.length > 1 && (
                <button
                  type="button"
                  onClick={() => setIsPlaying((prev) => !prev)}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-cyan-400/15 border border-cyan-400/30 text-cyan-200 hover:bg-cyan-400/25 cursor-pointer"
                >
                  {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                  <span>{isPlaying ? 'Pause' : 'Play'}</span>
                </button>
              )}
              <button
                type="button"
                onClick={() => setMirrorPreview((prev) => !prev)}
                className="text-cyan-300 hover:text-cyan-200 transition-colors cursor-pointer"
              >
                {mirrorPreview ? 'Mirrored View' : 'Raw View'}
              </button>
            </div>
          </div>

          <div className="rounded-xl bg-[#040914] border border-cyan-400/20 overflow-hidden flex items-center justify-center">
            <canvas
              ref={canvasRef}
              width={640}
              height={360}
              aria-label={`Landmark playback for ${sequence.label}`}
              className="w-full h-56 sm:h-64 object-contain"
            />
          </div>

          {sequence.frames.length > 1 && (
            <div className="space-y-1">
              <label htmlFor="frame-scrubber" className="sr-only">
                Sequence frame scrubber
              </label>
              <input
                id="frame-scrubber"
                type="range"
                min={0}
                max={sequence.frames.length - 1}
                value={currentFrameIdx}
                onChange={(e) => {
                  setIsPlaying(false);
                  setCurrentFrameIdx(Number(e.target.value));
                }}
                className="w-full accent-cyan-400 cursor-pointer"
              />
            </div>
          )}
        </div>

        {/* Verification Workflow */}
        <div className="rounded-xl bg-[#050C1B] border border-slate-800 p-4 space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <p className="text-xs font-semibold text-slate-200">Label Verification Workflow</p>
              <p className="text-xs text-slate-400">
                Verification marks contributor review only and does not certify official ISL status.
              </p>
            </div>
            <div className="flex items-center gap-1 p-1 rounded-lg bg-[#081226] border border-slate-800">
              {VERIFICATION_OPTIONS.map((opt) => {
                const active = sequence.verificationStatus === opt.value;
                return (
                  <button
                    key={opt.value}
                    type="button"
                    disabled={isSavingStatus}
                    onClick={() => void handleStatusChange(opt.value)}
                    className={`px-2.5 py-1 rounded-md text-xs font-medium transition-colors cursor-pointer ${
                      active
                        ? opt.value === 'verified'
                          ? 'bg-emerald-400/20 text-emerald-200 border border-emerald-400/40'
                          : opt.value === 'needs_review'
                            ? 'bg-amber-400/20 text-amber-200 border border-amber-400/40'
                            : 'bg-cyan-400 text-slate-950 font-semibold'
                        : 'text-slate-300 hover:text-slate-100'
                    }`}
                  >
                    {opt.label}
                  </button>
                );
              })}
            </div>
          </div>
        </div>

        {/* Quality Report */}
        <div className="rounded-xl bg-[#050C1B] border border-slate-800 p-4 space-y-3">
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-semibold text-slate-200">Sequence Quality Diagnostics</span>
            <span
              className={`inline-flex items-center gap-1.5 text-xs font-semibold ${
                sequence.quality.grade === 'high'
                  ? 'text-emerald-300'
                  : sequence.quality.grade === 'medium'
                    ? 'text-amber-300'
                    : 'text-rose-300'
              }`}
            >
              {sequence.quality.grade === 'high' ? (
                <CheckCircle2 className="w-3.5 h-3.5" />
              ) : (
                <AlertTriangle className="w-3.5 h-3.5" />
              )}
              <span className="capitalize">{sequence.quality.grade} Quality</span>
            </span>
          </div>

          <div className="grid grid-cols-3 gap-3 text-xs font-mono tabular-nums">
            <div className="rounded-lg bg-[#081226] p-2.5">
              <span className="text-slate-400 block font-sans">Completeness</span>
              <span className="text-slate-100 font-semibold">
                {Math.round(sequence.quality.completenessScore * 100)}%
              </span>
            </div>
            <div className="rounded-lg bg-[#081226] p-2.5">
              <span className="text-slate-400 block font-sans">Visibility</span>
              <span className="text-slate-100 font-semibold">
                {Math.round(sequence.quality.visibilityScore * 100)}%
              </span>
            </div>
            <div className="rounded-lg bg-[#081226] p-2.5">
              <span className="text-slate-400 block font-sans">Hand Stability</span>
              <span className="text-slate-100 font-semibold">
                {Math.round(sequence.quality.stabilityScore * 100)}%
              </span>
            </div>
          </div>

          {sequence.quality.warnings.length > 0 && (
            <ul className="space-y-1 text-xs text-amber-200">
              {sequence.quality.warnings.map((w, idx) => (
                <li key={idx} className="flex items-center gap-1.5">
                  <ShieldAlert className="w-3.5 h-3.5 shrink-0" />
                  <span>{w}</span>
                </li>
              ))}
            </ul>
          )}

          {sequence.duplicateOfId && (
            <p className="text-xs text-amber-300">
              Flagged as near-duplicate of sequence{' '}
              <code className="font-mono">{sequence.duplicateOfId}</code>.
            </p>
          )}
        </div>

        {/* Metadata Grid */}
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
          <div className="rounded-xl bg-[#050C1B] border border-slate-800 p-3 space-y-1">
            <span className="text-slate-400 block">Sequence ID · Content Hash</span>
            <span className="font-mono text-slate-200 break-all">
              {sequence.sequenceId} · {sequence.contentHash}
            </span>
          </div>
          <div className="rounded-xl bg-[#050C1B] border border-slate-800 p-3 space-y-1">
            <span className="text-slate-400 block">Signer ID · Anonymous Session</span>
            <span className="font-mono text-cyan-200">
              {sequence.signerId} · {sequence.sessionId}
            </span>
          </div>
          <div className="rounded-xl bg-[#050C1B] border border-slate-800 p-3 space-y-1">
            <span className="text-slate-400 block">30-Frame Model Window</span>
            <span className="font-mono tabular-nums text-slate-200">
              {sequence.validFrameCount ?? Math.min(30, sequence.frameCount)}/30 valid ·{' '}
              {sequence.originalFrameCount ?? sequence.frameCount} raw ({sequence.originalSequenceDuration ?? sequence.durationMs} ms)
            </span>
          </div>
        </div>

        {/* Raw JSON Toggle */}
        <div className="space-y-2">
          <button
            type="button"
            onClick={() => setShowRawJson((prev) => !prev)}
            className="inline-flex items-center gap-1.5 text-xs font-medium text-cyan-300 hover:text-cyan-200 transition-colors cursor-pointer"
          >
            <Eye className="w-3.5 h-3.5" />
            <span>{showRawJson ? 'Hide Sequence JSON' : 'Inspect Frame & Normalized Coordinates JSON'}</span>
          </button>

          {showRawJson && (
            <pre className="p-3 rounded-xl bg-[#050C1B] border border-slate-800 text-xs font-mono text-slate-300 max-h-52 overflow-auto leading-relaxed">
              {JSON.stringify(activeFrame, null, 2)}
            </pre>
          )}
        </div>

        {/* Footer Actions */}
        <div className="flex items-center justify-between gap-3 pt-2 border-t border-slate-800">
          <button
            type="button"
            onClick={() => onRequestDelete(sequence)}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-semibold bg-rose-500/15 border border-rose-400/30 text-rose-200 hover:bg-rose-500/25 transition-colors cursor-pointer"
          >
            <Trash2 className="w-3.5 h-3.5" />
            <span>Delete Sequence</span>
          </button>

          <button
            type="button"
            onClick={onClose}
            className="px-4 py-2 rounded-lg text-sm font-semibold bg-cyan-400 text-slate-950 hover:bg-cyan-300 transition-colors cursor-pointer"
          >
            Done
          </button>
        </div>
      </div>
    </div>
  );
};
