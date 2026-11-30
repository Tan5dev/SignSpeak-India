import React, { useEffect, useRef, useState } from 'react';
import { Eye, Trash2, X } from 'lucide-react';
import { drawHandLandmarksOnCanvas } from '../services/vision/HandTrackerService';
import type { LandmarkSampleRecord } from '../types/dataset';
import type { DetectedHand } from '../types/isl';

interface SamplePreviewModalProps {
  sample: LandmarkSampleRecord | null;
  onClose: () => void;
  onRequestDelete: (sample: LandmarkSampleRecord) => void;
}

export const SamplePreviewModal: React.FC<SamplePreviewModalProps> = ({
  sample,
  onClose,
  onRequestDelete,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [mirrorPreview, setMirrorPreview] = useState(true);
  const [showRawJson, setShowRawJson] = useState(false);

  useEffect(() => {
    if (!sample) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        onClose();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [sample, onClose]);

  useEffect(() => {
    if (!sample || !canvasRef.current) return;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const detectedShape: DetectedHand[] = sample.hands.map((hand) => ({
      landmarks: hand.landmarks,
      worldLandmarks: hand.worldLandmarks,
      handedness: hand.handedness,
      score: hand.detectionScore,
    }));

    drawHandLandmarksOnCanvas(ctx, detectedShape, canvas.width, canvas.height, mirrorPreview);
  }, [sample, mirrorPreview]);

  if (!sample) return null;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby="sample-preview-title"
      className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-[#030712]/80 backdrop-blur-sm"
    >
      <div className="glass-panel rounded-2xl max-w-2xl w-full max-h-[90vh] overflow-y-auto p-6 space-y-5 shadow-2xl">
        {/* Header */}
        <div className="flex items-start justify-between gap-4">
          <div className="space-y-1">
            <p className="text-xs font-medium text-cyan-300">Recorded Landmark Sample Preview</p>
            <h2 id="sample-preview-title" className="font-display text-xl font-semibold text-slate-50">
              {sample.label}
            </h2>
            <p className="text-xs text-slate-400">
              Unverified working label · {sample.handCount === 2 ? 'Two-Handed' : 'One-Handed'} (
              {sample.handednessOrder})
            </p>
          </div>

          <button
            type="button"
            onClick={onClose}
            aria-label="Close sample preview"
            className="p-2 rounded-lg text-slate-400 hover:text-slate-100 hover:bg-slate-800/70 transition-colors cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Recorded Landmark Canvas Visualization */}
        <div className="space-y-2.5">
          <div className="flex items-center justify-between text-xs">
            <span className="text-slate-300 font-medium">Captured 2D Normalized Skeleton</span>
            <button
              type="button"
              onClick={() => setMirrorPreview((prev) => !prev)}
              className="text-cyan-300 hover:text-cyan-200 transition-colors cursor-pointer"
            >
              {mirrorPreview ? 'Mirrored View (Active)' : 'Raw Camera View'}
            </button>
          </div>

          <div className="rounded-xl bg-[#040914] border border-cyan-400/20 overflow-hidden flex items-center justify-center">
            <canvas
              ref={canvasRef}
              width={640}
              height={360}
              aria-label={`Landmark visualization for ${sample.label}`}
              className="w-full h-56 sm:h-64 object-contain"
            />
          </div>
        </div>

        {/* Sample Metadata */}
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
          <div className="rounded-xl bg-[#050C1B] border border-slate-800 p-3 space-y-1">
            <span className="text-slate-400 block">Sample ID</span>
            <span className="font-mono text-slate-200 break-all">{sample.id}</span>
          </div>
          <div className="rounded-xl bg-[#050C1B] border border-slate-800 p-3 space-y-1">
            <span className="text-slate-400 block">Anonymous Session ID</span>
            <span className="font-mono text-cyan-200">{sample.sessionId}</span>
          </div>
          <div className="rounded-xl bg-[#050C1B] border border-slate-800 p-3 space-y-1">
            <span className="text-slate-400 block">Recorded Timestamp</span>
            <span className="font-mono tabular-nums text-slate-200">
              {new Date(sample.timestamp).toLocaleString()}
            </span>
          </div>
          <div className="rounded-xl bg-[#050C1B] border border-slate-800 p-3 space-y-1">
            <span className="text-slate-400 block">Canonical Hand Slots</span>
            <span className="font-mono tabular-nums text-slate-200">
              {sample.hands
                .map((h) => `Slot ${h.slotIndex}: ${h.handedness} (${h.landmarks.length} pts)`)
                .join(' · ')}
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
            <span>{showRawJson ? 'Hide Landmark JSON' : 'Inspect Landmark Coordinates JSON'}</span>
          </button>

          {showRawJson && (
            <pre className="p-3 rounded-xl bg-[#050C1B] border border-slate-800 text-xs font-mono text-slate-300 max-h-52 overflow-auto leading-relaxed">
              {JSON.stringify(sample, null, 2)}
            </pre>
          )}
        </div>

        {/* Footer Actions */}
        <div className="flex items-center justify-between gap-3 pt-2 border-t border-slate-800">
          <button
            type="button"
            onClick={() => onRequestDelete(sample)}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-semibold bg-rose-500/15 border border-rose-400/30 text-rose-200 hover:bg-rose-500/25 transition-colors cursor-pointer"
          >
            <Trash2 className="w-3.5 h-3.5" />
            <span>Delete Sample</span>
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
