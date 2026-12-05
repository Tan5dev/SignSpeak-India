import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  Cpu,
  Database,
  FileBarChart2,
  Gauge,
  RefreshCw,
  Upload,
  Users,
} from 'lucide-react';
import {
  computeDatasetStatistics,
  computeLabelSummaries,
  datasetStorageService,
} from '../services/dataset/DatasetStorageService';
import {
  fetchPublicContributorStats,
  subscribeToAuthState,
  type ContributorStatsRecord,
} from '../services/firebase/FirebaseSyncService';
import { islRecognitionEngine } from '../services/recognition/ISLGestureRecognizer';
import { TfjsISLModel } from '../services/recognition/TfjsISLModel';
import type { GestureCategory, LandmarkSequenceRecord } from '../types/dataset';

interface EvaluationReportData {
  schema: string;
  evaluatedAt: string;
  category?: string;
  modelVersion: string;
  architecture: string;
  mode: string;
  testSampleCount: number;
  signerIndependent: boolean;
  splitNote: string;
  labels: string[];
  overallMetrics: {
    accuracy: number;
    macroPrecision: number;
    macroRecall: number;
    macroF1: number;
    weightedF1: number;
  };
  inferenceLatency: {
    meanMs: number;
    p95Ms: number;
  };
  perClass: Array<{
    label: string;
    precision: number;
    recall: number;
    f1: number;
    support: number;
  }>;
  confusionMatrix: number[][];
}

export const ResearchDashboardPage: React.FC = () => {
  const [sequences, setSequences] = useState<LandmarkSequenceRecord[]>([]);
  const [categoryFilter, setCategoryFilter] = useState<'ALL' | GestureCategory>('ALL');
  const [loadingLocal, setLoadingLocal] = useState<boolean>(true);
  const [cloudStats, setCloudStats] = useState<ContributorStatsRecord[]>([]);
  const [isSignedIn, setIsSignedIn] = useState<boolean>(false);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [evalReport, setEvalReport] = useState<EvaluationReportData | null>(null);
  const [evalError, setEvalError] = useState<string | null>(null);
  const reportInputRef = useRef<HTMLInputElement | null>(null);

  const refreshData = async (signedIn: boolean) => {
    setLoadingLocal(true);
    setLoadError(null);
    try {
      const local = datasetStorageService.isSupported()
        ? await datasetStorageService.getAllSequences()
        : [];
      setSequences(local);
      if (signedIn) {
        const stats = await fetchPublicContributorStats().catch(() => []);
        setCloudStats(stats);
      } else {
        setCloudStats([]);
      }
    } catch (err) {
      setLoadError(err instanceof Error ? err.message : 'Unable to refresh research metrics.');
    } finally {
      setLoadingLocal(false);
    }
  };

  useEffect(() => {
    const unsub = subscribeToAuthState((user) => {
      const signedIn = Boolean(user);
      setIsSignedIn(signedIn);
      void refreshData(signedIn);
    });
    return () => unsub();
  }, []);

  const activeCategoryArg = categoryFilter === 'ALL' ? undefined : categoryFilter;
  const scopedSequences = useMemo(
    () =>
      activeCategoryArg
        ? sequences.filter((s) => (s.category ?? 'ISL_SIGN') === activeCategoryArg)
        : sequences,
    [sequences, activeCategoryArg]
  );

  const stats = useMemo(
    () => computeDatasetStatistics(sequences, activeCategoryArg),
    [sequences, activeCategoryArg]
  );
  const labelSummaries = useMemo(
    () => computeLabelSummaries(sequences, activeCategoryArg),
    [sequences, activeCategoryArg]
  );

  const localSignerBreakdown = useMemo(() => {
    const map = new Map<
      string,
      { signerId: string; total: number; verified: number; frames: number }
    >();
    for (const seq of scopedSequences) {
      const curr = map.get(seq.signerId) ?? {
        signerId: seq.signerId,
        total: 0,
        verified: 0,
        frames: 0,
      };
      curr.total += 1;
      if (seq.verificationStatus === 'verified') curr.verified += 1;
      curr.frames += seq.frameCount;
      map.set(seq.signerId, curr);
    }
    return Array.from(map.values()).sort((a, b) => b.total - a.total);
  }, [scopedSequences]);

  const islModel = islRecognitionEngine.getActiveModel('ISL_SIGN');
  const actionModel = islRecognitionEngine.getActiveModel('HAND_ACTION');
  const islReadiness = islRecognitionEngine.getSlotReadiness('ISL_SIGN');
  const actionReadiness = islRecognitionEngine.getSlotReadiness('HAND_ACTION');
  const activeModel = islRecognitionEngine.getActiveModel();
  const modelMeta = islRecognitionEngine.getModelMetadata();
  const modelConnected = islRecognitionEngine.hasConnectedModel();
  const tfjsMetrics =
    activeModel instanceof TfjsISLModel ? activeModel.getRuntimeMetrics() : null;
  const lastEngineLatency = islRecognitionEngine.getLastLatencyMs();

  const handleImportEvaluationReport = async (
    event: React.ChangeEvent<HTMLInputElement>
  ) => {
    const file = event.target.files?.[0];
    if (!file) return;
    setEvalError(null);
    try {
      const text = await file.text();
      const parsed = JSON.parse(text) as Partial<EvaluationReportData>;
      if (
        parsed.schema !== 'signspeak-evaluation-report-v1' ||
        !Array.isArray(parsed.labels) ||
        !Array.isArray(parsed.confusionMatrix) ||
        !parsed.overallMetrics
      ) {
        throw new Error(
          'Invalid evaluation report. Expected output from `python -m isl_ml.evaluate`.'
        );
      }
      setEvalReport(parsed as EvaluationReportData);
    } catch (err) {
      setEvalError(err instanceof Error ? err.message : 'Unable to parse evaluation report.');
    } finally {
      event.target.value = '';
    }
  };

  const maxMatrixCell = useMemo(() => {
    if (!evalReport) return 1;
    let maxVal = 1;
    for (const row of evalReport.confusionMatrix) {
      for (const cell of row) {
        if (cell > maxVal) maxVal = cell;
      }
    }
    return maxVal;
  }, [evalReport]);

  return (
    <section className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 lg:py-10 space-y-6">
      {/* Header */}
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4">
        <div className="space-y-1.5">
          <p className="text-xs font-medium text-cyan-300 tracking-wide">
            Empirical Dataset & Model Diagnostics
          </p>
          <h1 className="font-display text-2xl sm:text-3xl font-semibold text-slate-50 tracking-tight">
            ISL Research Dashboard
          </h1>
          <p className="text-sm text-slate-300 max-w-2xl">
            Live audit of local IndexedDB & synced Firestore dataset coverage, active TensorFlow.js
            model latency, and imported Python evaluation reports. Zero synthetic metrics.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5 shrink-0">
          <div
            role="group"
            aria-label="Filter research dashboard by category"
            className="inline-flex items-center gap-1 p-1 rounded-lg bg-[#050C1B] border border-slate-800"
          >
            {(['ALL', 'ISL_SIGN', 'HAND_ACTION'] as const).map((cat) => (
              <button
                key={cat}
                type="button"
                onClick={() => setCategoryFilter(cat)}
                className={`px-2.5 py-1 rounded-md text-xs font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  categoryFilter === cat
                    ? 'bg-cyan-400 text-slate-950 font-semibold'
                    : 'text-slate-300 hover:text-slate-100'
                }`}
              >
                {cat === 'ALL' ? 'All Categories' : cat === 'ISL_SIGN' ? 'ISL_SIGN' : 'HAND_ACTION'}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={() => void refreshData(isSignedIn)}
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg text-xs font-medium border border-cyan-400/25 bg-cyan-400/10 text-cyan-200 hover:bg-cyan-400/20 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            <span>Refresh Metrics</span>
          </button>

          <input
            ref={reportInputRef}
            type="file"
            accept=".json"
            onChange={(e) => void handleImportEvaluationReport(e)}
            className="hidden"
          />
          <button
            type="button"
            onClick={() => reportInputRef.current?.click()}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-semibold bg-cyan-400 text-slate-950 hover:bg-cyan-300 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Upload className="w-3.5 h-3.5" />
            <span>Load evaluation_report.json</span>
          </button>
        </div>
      </div>

      {loadError && (
        <div
          role="alert"
          className="rounded-xl bg-rose-500/10 border border-rose-400/30 px-4 py-3 flex items-center gap-2.5 text-xs text-rose-200"
        >
          <AlertTriangle className="w-4 h-4 shrink-0" />
          <span>{loadError}</span>
        </div>
      )}

      {/* Top KPI Row */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="glass-panel rounded-2xl p-4 space-y-1">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Total Sequences</span>
            <Database className="w-4 h-4 text-cyan-300" />
          </div>
          <p className="font-display text-2xl font-semibold text-slate-50 font-mono tabular-nums">
            {loadingLocal ? '...' : stats.totalSequences}
          </p>
          <p className="text-[11px] text-slate-400 font-mono tabular-nums">
            ISL: {stats.islSignSequences} · Action: {stats.handActionSequences} · {stats.uniqueLabels} classes
          </p>
        </div>

        <div className="glass-panel rounded-2xl p-4 space-y-1">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Verified Samples</span>
            <CheckCircle2 className="w-4 h-4 text-emerald-300" />
          </div>
          <p className="font-display text-2xl font-semibold text-emerald-300 font-mono tabular-nums">
            {loadingLocal ? '...' : stats.verifiedSequences}
          </p>
          <p className="text-[11px] text-slate-400 font-mono tabular-nums">
            {stats.needsReviewSequences} review · {stats.unverifiedSequences} unverified
          </p>
        </div>

        <div className="glass-panel rounded-2xl p-4 space-y-1">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Dual Model Slots</span>
            <Cpu className="w-4 h-4 text-cyan-300" />
          </div>
          <p
            className={`font-display text-lg font-semibold font-mono tabular-nums truncate ${
              modelConnected ? 'text-cyan-200' : 'text-amber-300'
            }`}
          >
            {modelConnected
              ? `v${modelMeta.version} (${islRecognitionEngine.getMode()})`
              : islReadiness}
          </p>
          <p className="text-[11px] text-slate-400 font-mono tabular-nums truncate">
            ISL: {islReadiness === 'READY' ? `v${islModel.metadata.version}` : islReadiness} · Act:{' '}
            {actionReadiness === 'READY' ? `v${actionModel.metadata.version}` : actionReadiness}
          </p>
        </div>

        <div className="glass-panel rounded-2xl p-4 space-y-1">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Recognition Latency</span>
            <Gauge className="w-4 h-4 text-cyan-300" />
          </div>
          <p className="font-display text-2xl font-semibold text-slate-50 font-mono tabular-nums">
            {tfjsMetrics?.avgLatencyMs != null
              ? `${tfjsMetrics.avgLatencyMs} ms`
              : lastEngineLatency !== null
                ? `${lastEngineLatency} ms`
                : evalReport
                  ? `${evalReport.inferenceLatency.meanMs} ms`
                  : 'N/A'}
          </p>
          <p className="text-[11px] text-slate-400 font-mono tabular-nums">
            {tfjsMetrics
              ? `Browser TF.js (${tfjsMetrics.inferenceCount} inferences)`
              : evalReport
                ? `Python test p95: ${evalReport.inferenceLatency.p95Ms} ms`
                : 'No model run measured yet'}
          </p>
        </div>
      </div>

      {/* Dataset Coverage & Contributors */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <div className="lg:col-span-7 glass-panel rounded-2xl p-5 space-y-4">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <BarChart3 className="w-4 h-4 text-cyan-300" />
              <h2 className="font-display text-base font-semibold text-slate-100">
                Samples per Sign & Dataset Quality
              </h2>
            </div>
            <span className="text-xs font-mono tabular-nums text-slate-400">
              High: {stats.highQualityCount} · Med: {stats.mediumQualityCount} · Low:{' '}
              {stats.lowQualityCount} · Dupes: {stats.duplicateSequences}
            </span>
          </div>

          {labelSummaries.length === 0 ? (
            <div className="rounded-xl bg-[#050C1B] border border-slate-800 p-6 text-center text-xs text-slate-400">
              No sequences recorded locally yet. Collect sequences on the Dataset page to inspect
              class coverage and quality distribution.
            </div>
          ) : (
            <div className="space-y-2.5 max-h-72 overflow-y-auto pr-1">
              {stats.classBalance.map((item) => (
                <div key={`${item.category}::${item.label}`} className="space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-medium text-slate-200">
                      {item.label}{' '}
                      {categoryFilter === 'ALL' && (
                        <span className="text-slate-400 font-mono">· {item.category}</span>
                      )}
                    </span>
                    <span className="font-mono tabular-nums text-slate-300">
                      {item.sequenceCount} seq · {item.verifiedCount} verified ({item.sharePercent}%)
                    </span>
                  </div>
                  <div className="h-2 rounded-full bg-slate-800 overflow-hidden">
                    <div
                      className={`h-full ${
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
          )}
        </div>

        <div className="lg:col-span-5 glass-panel rounded-2xl p-5 space-y-4">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Users className="w-4 h-4 text-cyan-300" />
              <h2 className="font-display text-base font-semibold text-slate-100">
                Contributor Statistics
              </h2>
            </div>
            <span className="text-xs font-mono tabular-nums text-slate-400">
              {stats.uniqueSigners} local signer(s)
            </span>
          </div>

          <div className="space-y-3">
            <div className="rounded-xl bg-[#050C1B] border border-slate-800 overflow-hidden">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400">
                    <th className="py-2 px-3 font-medium">Local Signer ID</th>
                    <th className="py-2 px-2 text-right font-medium">Seq</th>
                    <th className="py-2 px-2 text-right font-medium">Verified</th>
                    <th className="py-2 px-3 text-right font-medium">Frames</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70 font-mono tabular-nums">
                  {localSignerBreakdown.length === 0 ? (
                    <tr>
                      <td colSpan={4} className="py-4 px-3 text-center text-slate-500 font-sans">
                        No local signers recorded yet.
                      </td>
                    </tr>
                  ) : (
                    localSignerBreakdown.map((row) => (
                      <tr key={row.signerId}>
                        <td className="py-2 px-3 text-slate-200">{row.signerId}</td>
                        <td className="py-2 px-2 text-right text-cyan-300">{row.total}</td>
                        <td className="py-2 px-2 text-right text-emerald-300">{row.verified}</td>
                        <td className="py-2 px-3 text-right text-slate-300">{row.frames}</td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>

            {cloudStats.length > 0 && (
              <div className="rounded-xl bg-[#050C1B] border border-cyan-500/20 p-3 space-y-2">
                <span className="text-xs font-medium text-cyan-300 block">
                  Synced Cloud Contributors (Pseudonymous Firestore Index)
                </span>
                <div className="space-y-1 text-xs font-mono tabular-nums">
                  {cloudStats.map((c) => (
                    <div key={c.ownerUid} className="flex items-center justify-between text-slate-300">
                      <span>{c.signerAlias}</span>
                      <span>
                        {c.sequenceCount} seq ({c.verifiedCount} verified)
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Model Evaluation Metrics & Confusion Matrix */}
      <div className="glass-panel rounded-2xl p-5 sm:p-6 space-y-5">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <FileBarChart2 className="w-5 h-5 text-cyan-300" />
            <div>
              <h2 className="font-display text-lg font-semibold text-slate-100">
                Model Evaluation Report & Confusion Matrix
              </h2>
              <p className="text-xs text-slate-400">
                Displays empirical test-split outputs from <code className="font-mono text-cyan-300">python -m isl_ml.evaluate</code>.
              </p>
            </div>
          </div>

          {evalReport && (
            <span className="text-xs font-mono text-cyan-200">
              {evalReport.modelVersion} · {evalReport.architecture} ·{' '}
              {evalReport.signerIndependent ? 'Signer-Independent Test' : 'Stratified Split'}
            </span>
          )}
        </div>

        {evalError && (
          <p className="text-xs text-rose-300 rounded-lg bg-rose-500/10 border border-rose-400/30 px-3 py-2">
            {evalError}
          </p>
        )}

        {!evalReport ? (
          <div className="rounded-xl bg-[#050C1B] border border-slate-800 p-6 space-y-2 text-xs text-slate-300">
            <p className="font-semibold text-slate-100">
              No experimental evaluation report loaded yet
            </p>
            <p className="text-slate-400 leading-relaxed max-w-3xl">
              To preserve scientific accuracy, SignSpeak India never displays simulated accuracy or
              placeholder confusion matrices. Export your recorded sequences as JSON, train a model
              in <code className="font-mono text-cyan-300">ml_pipeline/</code>, run{' '}
              <code className="font-mono text-cyan-300">python -m isl_ml.evaluate</code>, and load
              the generated <code className="font-mono text-cyan-300">evaluation_report.json</code>{' '}
              above.
            </p>
          </div>
        ) : (
          <div className="space-y-6">
            <div className="grid grid-cols-2 md:grid-cols-5 gap-3 font-mono tabular-nums">
              <div className="rounded-xl bg-[#050C1B] border border-slate-800 p-3">
                <span className="text-[11px] text-slate-400 block font-sans">Accuracy</span>
                <span className="text-lg font-semibold text-cyan-300">
                  {(evalReport.overallMetrics.accuracy * 100).toFixed(1)}%
                </span>
              </div>
              <div className="rounded-xl bg-[#050C1B] border border-slate-800 p-3">
                <span className="text-[11px] text-slate-400 block font-sans">Macro Precision</span>
                <span className="text-lg font-semibold text-slate-100">
                  {(evalReport.overallMetrics.macroPrecision * 100).toFixed(1)}%
                </span>
              </div>
              <div className="rounded-xl bg-[#050C1B] border border-slate-800 p-3">
                <span className="text-[11px] text-slate-400 block font-sans">Macro Recall</span>
                <span className="text-lg font-semibold text-slate-100">
                  {(evalReport.overallMetrics.macroRecall * 100).toFixed(1)}%
                </span>
              </div>
              <div className="rounded-xl bg-[#050C1B] border border-slate-800 p-3">
                <span className="text-[11px] text-slate-400 block font-sans">Macro F1</span>
                <span className="text-lg font-semibold text-emerald-300">
                  {(evalReport.overallMetrics.macroF1 * 100).toFixed(1)}%
                </span>
              </div>
              <div className="rounded-xl bg-[#050C1B] border border-slate-800 p-3">
                <span className="text-[11px] text-slate-400 block font-sans">Test Samples</span>
                <span className="text-lg font-semibold text-slate-100">
                  {evalReport.testSampleCount}
                </span>
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
              {/* Confusion Matrix */}
              <div className="lg:col-span-7 space-y-2">
                <h3 className="font-display text-sm font-semibold text-slate-200">
                  Confusion Matrix (Rows = True Label, Columns = Predicted Label)
                </h3>
                <div className="rounded-xl bg-[#050C1B] border border-slate-800 overflow-x-auto p-3">
                  <table className="w-full text-xs font-mono tabular-nums border-collapse">
                    <thead>
                      <tr>
                        <th className="p-2 text-left text-slate-400">True \ Pred</th>
                        {evalReport.labels.map((lbl) => (
                          <th key={lbl} className="p-2 text-center text-slate-300 font-medium">
                            {lbl}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {evalReport.confusionMatrix.map((row, rIdx) => (
                        <tr key={evalReport.labels[rIdx] ?? rIdx}>
                          <td className="p-2 text-slate-300 font-medium whitespace-nowrap">
                            {evalReport.labels[rIdx]}
                          </td>
                          {row.map((val, cIdx) => {
                            const alpha = val > 0 ? Math.max(0.15, val / maxMatrixCell) : 0;
                            const isDiag = rIdx === cIdx;
                            return (
                              <td
                                key={`${rIdx}-${cIdx}`}
                                className="p-2 text-center border border-slate-800/80"
                                style={{
                                  backgroundColor:
                                    val === 0
                                      ? 'transparent'
                                      : isDiag
                                        ? `rgba(34, 211, 238, ${alpha * 0.45})`
                                        : `rgba(251, 113, 133, ${alpha * 0.4})`,
                                }}
                              >
                                {val}
                              </td>
                            );
                          })}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              {/* Per-Class Metrics */}
              <div className="lg:col-span-5 space-y-2">
                <h3 className="font-display text-sm font-semibold text-slate-200">
                  Per-Class Precision / Recall / F1
                </h3>
                <div className="rounded-xl bg-[#050C1B] border border-slate-800 overflow-x-auto">
                  <table className="w-full text-left text-xs font-mono tabular-nums">
                    <thead>
                      <tr className="border-b border-slate-800 text-slate-400">
                        <th className="py-2 px-3 font-sans font-medium">Sign</th>
                        <th className="py-2 px-2 text-right font-medium">P</th>
                        <th className="py-2 px-2 text-right font-medium">R</th>
                        <th className="py-2 px-2 text-right font-medium">F1</th>
                        <th className="py-2 px-3 text-right font-medium">N</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/70">
                      {evalReport.perClass.map((cls) => (
                        <tr key={cls.label}>
                          <td className="py-2 px-3 text-slate-200 font-sans">{cls.label}</td>
                          <td className="py-2 px-2 text-right">{(cls.precision * 100).toFixed(0)}%</td>
                          <td className="py-2 px-2 text-right">{(cls.recall * 100).toFixed(0)}%</td>
                          <td className="py-2 px-2 text-right text-cyan-300">
                            {(cls.f1 * 100).toFixed(0)}%
                          </td>
                          <td className="py-2 px-3 text-right text-slate-400">{cls.support}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          </div>
        )}
      </div>
    </section>
  );
};
