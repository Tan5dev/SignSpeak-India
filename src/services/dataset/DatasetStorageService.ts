import type {
  ClassBalanceEntry,
  DatasetConsentState,
  DatasetStatistics,
  LabelSummary,
  LandmarkSampleRecord,
  LandmarkSequenceRecord,
  VerificationStatus,
} from '../../types/dataset';
import {
  EXPECTED_LANDMARKS_PER_HAND,
  evaluateSequenceQuality,
  generateUniqueId,
  validateStoredSample,
  validateStoredSequence,
} from './LandmarkValidator';
import {
  computeSequenceContentHash,
  normalizeSingleHandLandmarks,
} from './LandmarkNormalizer';

const DB_NAME = 'signspeak_india_dataset_db';
const DB_VERSION = 2;
const LEGACY_STORE_NAME = 'landmark_samples';
const SEQUENCE_STORE_NAME = 'landmark_sequences';
const SESSION_KEY = 'signspeak_anon_session_id';
const SIGNER_KEY = 'signspeak_signer_id';
const CONSENT_KEY = 'signspeak_dataset_consent';

let memorySessionId: string | null = null;

function createSessionId(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return `anon-${crypto.randomUUID().slice(0, 8)}`;
  }
  return `anon-${Math.random().toString(36).slice(2, 10)}`;
}

export function getOrCreateAnonymousSessionId(): string {
  if (memorySessionId) return memorySessionId;
  try {
    const existing =
      typeof sessionStorage !== 'undefined' ? sessionStorage.getItem(SESSION_KEY) : null;
    if (existing && existing.trim()) {
      memorySessionId = existing;
      return existing;
    }
    const created = createSessionId();
    if (typeof sessionStorage !== 'undefined') {
      sessionStorage.setItem(SESSION_KEY, created);
    }
    memorySessionId = created;
    return created;
  } catch {
    memorySessionId = createSessionId();
    return memorySessionId;
  }
}

export function rotateAnonymousSessionId(): string {
  const next = createSessionId();
  memorySessionId = next;
  try {
    if (typeof sessionStorage !== 'undefined') {
      sessionStorage.setItem(SESSION_KEY, next);
    }
  } catch {
    // Ignore restricted sessionStorage environments
  }
  return next;
}

export function getOrCreateSignerId(): string {
  try {
    const existing =
      typeof sessionStorage !== 'undefined' ? sessionStorage.getItem(SIGNER_KEY) : null;
    if (existing && existing.trim()) return existing;
    return 'signer_01';
  } catch {
    return 'signer_01';
  }
}

export function saveSignerIdPreference(signerId: string): void {
  try {
    if (typeof sessionStorage !== 'undefined') {
      sessionStorage.setItem(SIGNER_KEY, signerId.trim() || 'signer_01');
    }
  } catch {
    // Ignore storage error
  }
}

export function loadConsentState(): DatasetConsentState {
  try {
    const raw = typeof sessionStorage !== 'undefined' ? sessionStorage.getItem(CONSENT_KEY) : null;
    if (raw) {
      const parsed = JSON.parse(raw) as Partial<DatasetConsentState>;
      return {
        consentAccepted: Boolean(parsed.consentAccepted),
        consentTimestamp:
          typeof parsed.consentTimestamp === 'number' ? parsed.consentTimestamp : null,
        anonymizeExports: Boolean(parsed.anonymizeExports),
        skipDuplicateSequences:
          typeof parsed.skipDuplicateSequences === 'boolean' ? parsed.skipDuplicateSequences : true,
      };
    }
  } catch {
    // Ignore parse failures
  }
  return {
    consentAccepted: false,
    consentTimestamp: null,
    anonymizeExports: false,
    skipDuplicateSequences: true,
  };
}

export function saveConsentState(state: DatasetConsentState): void {
  try {
    if (typeof sessionStorage !== 'undefined') {
      sessionStorage.setItem(CONSENT_KEY, JSON.stringify(state));
    }
  } catch {
    // Ignore storage errors
  }
}

function upgradeLegacySampleToSequence(sample: LandmarkSampleRecord): LandmarkSequenceRecord {
  const handsWithNorm = sample.hands.map((hand) => ({
    ...hand,
    visibilityScore: typeof hand.visibilityScore === 'number' ? hand.visibilityScore : 1,
    normalizedLandmarks:
      hand.normalizedLandmarks && hand.normalizedLandmarks.length === EXPECTED_LANDMARKS_PER_HAND
        ? hand.normalizedLandmarks
        : normalizeSingleHandLandmarks(hand.landmarks),
  }));

  const frames = [
    {
      frameIndex: 0,
      timestamp: sample.timestamp,
      relativeTimeMs: 0,
      hands: handsWithNorm,
      handCount: sample.handCount,
      handednessOrder: sample.handednessOrder,
    },
  ];

  return {
    id: sample.id,
    sequenceId: sample.id,
    label: sample.label,
    verificationStatus: 'unverified',
    captureMode: 'snapshot',
    frames,
    frameCount: 1,
    durationMs: 0,
    handCountMode: sample.handCount === 2 ? 'two-hand' : 'one-hand',
    dominantHandednessOrder: sample.handednessOrder,
    startedAt: sample.timestamp,
    endedAt: sample.timestamp,
    isoTimestamp: sample.isoTimestamp,
    signerId: 'legacy-signer',
    sessionId: sample.sessionId,
    contentHash: computeSequenceContentHash(sample.label, frames),
    duplicateOfId: null,
    quality: evaluateSequenceQuality(frames, 'snapshot'),
    syncStatus: 'local-only',
  };
}

class DatasetStorageService {
  private dbPromise: Promise<IDBDatabase> | null = null;

  public isSupported(): boolean {
    return typeof window !== 'undefined' && 'indexedDB' in window;
  }

  private openDatabase(): Promise<IDBDatabase> {
    if (!this.isSupported()) {
      return Promise.reject(new Error('IndexedDB is not supported in this browser.'));
    }

    if (this.dbPromise) return this.dbPromise;

    this.dbPromise = new Promise<IDBDatabase>((resolve, reject) => {
      const request = window.indexedDB.open(DB_NAME, DB_VERSION);

      request.onupgradeneeded = () => {
        const db = request.result;
        if (!db.objectStoreNames.contains(LEGACY_STORE_NAME)) {
          const legacyStore = db.createObjectStore(LEGACY_STORE_NAME, { keyPath: 'id' });
          legacyStore.createIndex('by_label', 'label', { unique: false });
          legacyStore.createIndex('by_timestamp', 'timestamp', { unique: false });
          legacyStore.createIndex('by_session', 'sessionId', { unique: false });
        }

        if (!db.objectStoreNames.contains(SEQUENCE_STORE_NAME)) {
          const seqStore = db.createObjectStore(SEQUENCE_STORE_NAME, { keyPath: 'id' });
          seqStore.createIndex('by_label', 'label', { unique: false });
          seqStore.createIndex('by_started_at', 'startedAt', { unique: false });
          seqStore.createIndex('by_signer', 'signerId', { unique: false });
          seqStore.createIndex('by_verification', 'verificationStatus', { unique: false });
          seqStore.createIndex('by_content_hash', 'contentHash', { unique: false });
        }
      };

      request.onsuccess = () => {
        const db = request.result;
        db.onversionchange = () => {
          db.close();
          this.dbPromise = null;
        };
        resolve(db);
      };

      request.onerror = () => {
        this.dbPromise = null;
        reject(request.error ?? new Error('Failed to open local IndexedDB dataset store.'));
      };
    });

    return this.dbPromise;
  }

  public async saveSequence(sequence: LandmarkSequenceRecord): Promise<LandmarkSequenceRecord> {
    if (!validateStoredSequence(sequence)) {
      throw new Error('Cannot save invalid or incomplete landmark sequence.');
    }

    const db = await this.openDatabase();
    return new Promise<LandmarkSequenceRecord>((resolve, reject) => {
      const tx = db.transaction(SEQUENCE_STORE_NAME, 'readwrite');
      const store = tx.objectStore(SEQUENCE_STORE_NAME);
      const req = store.put(sequence);

      req.onerror = () => reject(req.error ?? new Error('Failed to write sequence to IndexedDB.'));
      tx.oncomplete = () => resolve(sequence);
      tx.onerror = () => reject(tx.error ?? new Error('IndexedDB transaction failed.'));
    });
  }

  public async getAllSequences(): Promise<LandmarkSequenceRecord[]> {
    const db = await this.openDatabase();

    // Read both v2 sequence store and any legacy v1 single-frame samples, upgrading seamlessly
    const sequences = await new Promise<LandmarkSequenceRecord[]>((resolve, reject) => {
      const tx = db.transaction(SEQUENCE_STORE_NAME, 'readonly');
      const store = tx.objectStore(SEQUENCE_STORE_NAME);
      const req = store.getAll();

      req.onsuccess = () => {
        const raw = Array.isArray(req.result) ? req.result : [];
        resolve(raw.filter(validateStoredSequence));
      };
      req.onerror = () => reject(req.error ?? new Error('Failed to read sequences from IndexedDB.'));
    });

    const legacySamples = await this.getAllSamples();
    if (legacySamples.length > 0) {
      const existingIds = new Set(sequences.map((s) => s.id));
      const upgraded: LandmarkSequenceRecord[] = [];
      for (const sample of legacySamples) {
        if (!existingIds.has(sample.id)) {
          upgraded.push(upgradeLegacySampleToSequence(sample));
        }
      }
      if (upgraded.length > 0) {
        for (const seq of upgraded) {
          await this.saveSequence(seq);
        }
        sequences.push(...upgraded);
      }
    }

    sequences.sort((a, b) => b.startedAt - a.startedAt);
    return sequences;
  }

  public async updateVerificationStatus(
    id: string,
    status: VerificationStatus,
    verifiedBy?: string
  ): Promise<LandmarkSequenceRecord | null> {
    const db = await this.openDatabase();
    return new Promise<LandmarkSequenceRecord | null>((resolve, reject) => {
      const tx = db.transaction(SEQUENCE_STORE_NAME, 'readwrite');
      const store = tx.objectStore(SEQUENCE_STORE_NAME);
      const getReq = store.get(id);

      let updatedRecord: LandmarkSequenceRecord | null = null;

      getReq.onsuccess = () => {
        const current = getReq.result;
        if (!validateStoredSequence(current)) {
          return;
        }
        updatedRecord = {
          ...current,
          verificationStatus: status,
          verifiedBy: status === 'verified' ? verifiedBy?.trim() || 'reviewer' : undefined,
          verifiedAt: status === 'verified' ? Date.now() : undefined,
          syncStatus: current.syncStatus === 'synced' ? 'pending-sync' : current.syncStatus,
        };
        store.put(updatedRecord);
      };

      getReq.onerror = () => reject(getReq.error ?? new Error('Failed to load sequence.'));
      tx.oncomplete = () => resolve(updatedRecord);
      tx.onerror = () => reject(tx.error ?? new Error('Failed to update verification status.'));
    });
  }

  public async updateLabelVerificationStatus(
    label: string,
    status: VerificationStatus,
    verifiedBy?: string
  ): Promise<number> {
    const db = await this.openDatabase();
    return new Promise<number>((resolve, reject) => {
      const tx = db.transaction(SEQUENCE_STORE_NAME, 'readwrite');
      const store = tx.objectStore(SEQUENCE_STORE_NAME);
      const index = store.index('by_label');
      const cursorReq = index.openCursor(IDBKeyRange.only(label));
      let updatedCount = 0;

      cursorReq.onsuccess = () => {
        const cursor = cursorReq.result;
        if (cursor) {
          const current = cursor.value;
          if (validateStoredSequence(current)) {
            const next: LandmarkSequenceRecord = {
              ...current,
              verificationStatus: status,
              verifiedBy: status === 'verified' ? verifiedBy?.trim() || 'reviewer' : undefined,
              verifiedAt: status === 'verified' ? Date.now() : undefined,
              syncStatus: current.syncStatus === 'synced' ? 'pending-sync' : current.syncStatus,
            };
            cursor.update(next);
            updatedCount += 1;
          }
          cursor.continue();
        }
      };

      cursorReq.onerror = () =>
        reject(cursorReq.error ?? new Error('Failed to bulk-update label verification status.'));
      tx.oncomplete = () => resolve(updatedCount);
      tx.onerror = () =>
        reject(tx.error ?? new Error('Failed to commit label verification update.'));
    });
  }

  public async deleteSequence(id: string): Promise<void> {
    const db = await this.openDatabase();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction([SEQUENCE_STORE_NAME, LEGACY_STORE_NAME], 'readwrite');
      tx.objectStore(SEQUENCE_STORE_NAME).delete(id);
      tx.objectStore(LEGACY_STORE_NAME).delete(id);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error('Failed to delete sequence.'));
    });
  }

  public async deleteSequencesByLabel(label: string): Promise<number> {
    const db = await this.openDatabase();
    return new Promise<number>((resolve, reject) => {
      const tx = db.transaction([SEQUENCE_STORE_NAME, LEGACY_STORE_NAME], 'readwrite');
      const seqIndex = tx.objectStore(SEQUENCE_STORE_NAME).index('by_label');
      const seqCursor = seqIndex.openCursor(IDBKeyRange.only(label));
      let deletedCount = 0;

      seqCursor.onsuccess = () => {
        const cursor = seqCursor.result;
        if (cursor) {
          cursor.delete();
          deletedCount += 1;
          cursor.continue();
        }
      };

      const legIndex = tx.objectStore(LEGACY_STORE_NAME).index('by_label');
      const legCursor = legIndex.openCursor(IDBKeyRange.only(label));
      legCursor.onsuccess = () => {
        const cursor = legCursor.result;
        if (cursor) {
          cursor.delete();
          cursor.continue();
        }
      };

      tx.oncomplete = () => resolve(deletedCount);
      tx.onerror = () => reject(tx.error ?? new Error('Failed to delete label sequences.'));
    });
  }

  public async clearAllSequences(): Promise<void> {
    const db = await this.openDatabase();
    return new Promise<void>((resolve, reject) => {
      const tx = db.transaction([SEQUENCE_STORE_NAME, LEGACY_STORE_NAME], 'readwrite');
      tx.objectStore(SEQUENCE_STORE_NAME).clear();
      tx.objectStore(LEGACY_STORE_NAME).clear();
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error('Failed to clear IndexedDB dataset.'));
    });
  }

  // Legacy v1 single-sample helpers kept for compatibility
  public async saveSample(sample: LandmarkSampleRecord): Promise<LandmarkSampleRecord> {
    if (!validateStoredSample(sample)) {
      throw new Error('Cannot save invalid or incomplete landmark sample.');
    }
    const db = await this.openDatabase();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(LEGACY_STORE_NAME, 'readwrite');
      tx.objectStore(LEGACY_STORE_NAME).put(sample);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error('Failed to save sample.'));
    });
    const seq = upgradeLegacySampleToSequence(sample);
    await this.saveSequence(seq);
    return sample;
  }

  public async getAllSamples(): Promise<LandmarkSampleRecord[]> {
    const db = await this.openDatabase();
    return new Promise<LandmarkSampleRecord[]>((resolve, reject) => {
      const tx = db.transaction(LEGACY_STORE_NAME, 'readonly');
      const req = tx.objectStore(LEGACY_STORE_NAME).getAll();
      req.onsuccess = () => {
        const raw = Array.isArray(req.result) ? req.result : [];
        const valid = raw.filter(validateStoredSample);
        valid.sort((a, b) => b.timestamp - a.timestamp);
        resolve(valid);
      };
      req.onerror = () => reject(req.error ?? new Error('Failed to read legacy samples.'));
    });
  }

  public async deleteSample(id: string): Promise<void> {
    return this.deleteSequence(id);
  }

  public async deleteSamplesByLabel(label: string): Promise<number> {
    return this.deleteSequencesByLabel(label);
  }

  public async clearAllSamples(): Promise<void> {
    return this.clearAllSequences();
  }
}

export function computeLabelSummaries(sequences: LandmarkSequenceRecord[]): LabelSummary[] {
  const map = new Map<string, LabelSummary>();

  for (const seq of sequences) {
    const existing = map.get(seq.label);
    const isOne = seq.handCountMode === 'one-hand' ? 1 : 0;
    const isTwo = seq.handCountMode === 'two-hand' || seq.handCountMode === 'mixed' ? 1 : 0;

    if (!existing) {
      map.set(seq.label, {
        label: seq.label,
        totalCount: 1,
        totalFrames: seq.frameCount,
        verifiedCount: seq.verificationStatus === 'verified' ? 1 : 0,
        needsReviewCount: seq.verificationStatus === 'needs_review' ? 1 : 0,
        unverifiedCount: seq.verificationStatus === 'unverified' ? 1 : 0,
        oneHandCount: isOne,
        twoHandCount: isTwo,
        lastUpdated: seq.startedAt,
      });
    } else {
      existing.totalCount += 1;
      existing.totalFrames += seq.frameCount;
      if (seq.verificationStatus === 'verified') existing.verifiedCount += 1;
      else if (seq.verificationStatus === 'needs_review') existing.needsReviewCount += 1;
      else existing.unverifiedCount += 1;
      existing.oneHandCount += isOne;
      existing.twoHandCount += isTwo;
      if (seq.startedAt > existing.lastUpdated) existing.lastUpdated = seq.startedAt;
    }
  }

  return Array.from(map.values()).sort((a, b) => b.lastUpdated - a.lastUpdated);
}

export function computeDatasetStatistics(
  sequences: LandmarkSequenceRecord[]
): DatasetStatistics {
  const summaries = computeLabelSummaries(sequences);
  const totalSequences = sequences.length;
  const totalFrames = sequences.reduce((sum, s) => sum + s.frameCount, 0);

  const uniqueSigners = new Set(sequences.map((s) => s.signerId)).size;
  const uniqueSessions = new Set(sequences.map((s) => s.sessionId)).size;

  const verifiedSequences = sequences.filter((s) => s.verificationStatus === 'verified').length;
  const needsReviewSequences = sequences.filter(
    (s) => s.verificationStatus === 'needs_review'
  ).length;
  const unverifiedSequences = sequences.filter((s) => s.verificationStatus === 'unverified').length;

  const oneHandSequences = sequences.filter((s) => s.handCountMode === 'one-hand').length;
  const twoHandSequences = sequences.filter((s) => s.handCountMode === 'two-hand').length;
  const mixedHandSequences = sequences.filter((s) => s.handCountMode === 'mixed').length;

  const duplicateSequences = sequences.filter((s) => Boolean(s.duplicateOfId)).length;
  const highQualityCount = sequences.filter((s) => s.quality.grade === 'high').length;
  const mediumQualityCount = sequences.filter((s) => s.quality.grade === 'medium').length;
  const lowQualityCount = sequences.filter((s) => s.quality.grade === 'low').length;

  const counts = summaries.map((s) => s.totalCount);
  const maxCount = counts.length > 0 ? Math.max(...counts) : 0;
  const minCount = counts.length > 0 ? Math.min(...counts) : 0;
  const imbalanceRatio =
    counts.length >= 2 && minCount > 0 ? Number((maxCount / minCount).toFixed(2)) : null;

  const sortedCounts = [...counts].sort((a, b) => a - b);
  const medianCount =
    sortedCounts.length > 0 ? sortedCounts[Math.floor(sortedCounts.length / 2)] : 0;

  const classBalance: ClassBalanceEntry[] = summaries.map((s) => {
    const sharePercent =
      totalSequences > 0 ? Number(((s.totalCount / totalSequences) * 100).toFixed(1)) : 0;
    let status: ClassBalanceEntry['status'] = 'balanced';
    if (s.totalCount < 5) {
      status = 'critical-low';
    } else if (medianCount > 0 && s.totalCount < medianCount * 0.5) {
      status = 'under-represented';
    }
    return {
      label: s.label,
      sequenceCount: s.totalCount,
      verifiedCount: s.verifiedCount,
      sharePercent,
      status,
    };
  });

  return {
    totalSequences,
    totalFrames,
    verifiedSequences,
    needsReviewSequences,
    unverifiedSequences,
    uniqueLabels: summaries.length,
    uniqueSigners,
    uniqueSessions,
    oneHandSequences,
    twoHandSequences,
    mixedHandSequences,
    duplicateSequences,
    highQualityCount,
    mediumQualityCount,
    lowQualityCount,
    imbalanceRatio,
    classBalance,
  };
}

function triggerFileDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function sanitizeFilenameSegment(segment: string): string {
  return (
    segment
      .trim()
      .toLowerCase()
      .replace(/[^a-z0-9-_]+/g, '_')
      .replace(/^_+|_+$/g, '') || 'dataset'
  );
}

function maybeAnonymizeSequence(
  seq: LandmarkSequenceRecord,
  anonymize: boolean
): LandmarkSequenceRecord {
  if (!anonymize) return seq;
  return {
    ...seq,
    signerId: 'anonymized',
    verifiedBy: seq.verifiedBy ? 'anonymized' : undefined,
    cloudOwnerUid: undefined,
  };
}

export function exportSequencesAsJson(
  sequences: LandmarkSequenceRecord[],
  options: { labelFilter?: string; anonymize?: boolean } = {}
): void {
  const { labelFilter, anonymize = false } = options;
  const prepared = sequences.map((seq) => maybeAnonymizeSequence(seq, anonymize));
  const stats = computeDatasetStatistics(prepared);

  const payload = {
    schema: 'signspeak-isl-sequence-dataset-v2',
    exportedAt: new Date().toISOString(),
    anonymized: anonymize,
    verificationNotice:
      'User-recorded landmark sequences with editable working labels. Verification status reflects contributor/researcher review and does not imply official ISL certification unless audited by an ISL linguist.',
    statistics: stats,
    sequences: prepared,
  };

  const suffix = labelFilter ? sanitizeFilenameSegment(labelFilter) : 'all_labels';
  const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-');
  const blob = new Blob([JSON.stringify(payload, null, 2)], {
    type: 'application/json;charset=utf-8',
  });
  triggerFileDownload(blob, `signspeak_isl_sequences_${suffix}_${stamp}.json`);
}

function escapeCsvField(value: string | number): string {
  const str = String(value);
  if (str.includes(',') || str.includes('"') || str.includes('\n')) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export function exportSequencesAsCsv(
  sequences: LandmarkSequenceRecord[],
  options: { labelFilter?: string; anonymize?: boolean } = {}
): void {
  const { labelFilter, anonymize = false } = options;
  const prepared = sequences.map((seq) => maybeAnonymizeSequence(seq, anonymize));

  const headers: string[] = [
    'sequence_id',
    'frame_index',
    'frame_count',
    'label',
    'verification_status',
    'capture_mode',
    'signer_id',
    'session_id',
    'timestamp',
    'relative_time_ms',
    'hand_count',
    'handedness_order',
    'quality_grade',
    'content_hash',
  ];

  for (let handSlot = 0; handSlot < 2; handSlot += 1) {
    headers.push(
      `hand${handSlot}_handedness`,
      `hand${handSlot}_score`,
      `hand${handSlot}_visibility`
    );
    for (let lm = 0; lm < EXPECTED_LANDMARKS_PER_HAND; lm += 1) {
      headers.push(
        `hand${handSlot}_lm${lm}_x`,
        `hand${handSlot}_lm${lm}_y`,
        `hand${handSlot}_lm${lm}_z`
      );
    }
  }

  const rows: string[] = [headers.join(',')];

  for (const seq of prepared) {
    for (const frame of seq.frames) {
      const row: Array<string | number> = [
        seq.sequenceId,
        frame.frameIndex,
        seq.frameCount,
        seq.label,
        seq.verificationStatus,
        seq.captureMode,
        seq.signerId,
        seq.sessionId,
        frame.timestamp,
        frame.relativeTimeMs,
        frame.handCount,
        frame.handednessOrder,
        seq.quality.grade,
        seq.contentHash,
      ];

      for (let handSlot = 0; handSlot < 2; handSlot += 1) {
        const hand = frame.hands[handSlot];
        if (!hand) {
          row.push('', '', '');
          for (let lm = 0; lm < EXPECTED_LANDMARKS_PER_HAND; lm += 1) {
            row.push('', '', '');
          }
        } else {
          row.push(hand.handedness, hand.detectionScore, hand.visibilityScore);
          for (let lm = 0; lm < EXPECTED_LANDMARKS_PER_HAND; lm += 1) {
            const pt = hand.landmarks[lm];
            if (pt) {
              row.push(pt.x, pt.y, pt.z);
            } else {
              row.push('', '', '');
            }
          }
        }
      }

      rows.push(row.map(escapeCsvField).join(','));
    }
  }

  const suffix = labelFilter ? sanitizeFilenameSegment(labelFilter) : 'all_labels';
  const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-');
  const blob = new Blob([rows.join('\n')], { type: 'text/csv;charset=utf-8' });
  triggerFileDownload(blob, `signspeak_isl_sequences_${suffix}_${stamp}.csv`);
}

// Keep legacy export aliases for any callers
export const exportSamplesAsJson = (samples: LandmarkSampleRecord[], labelFilter?: string) => {
  const seqs = samples.map(upgradeLegacySampleToSequence);
  exportSequencesAsJson(seqs, { labelFilter });
};

export const exportSamplesAsCsv = (samples: LandmarkSampleRecord[], labelFilter?: string) => {
  const seqs = samples.map(upgradeLegacySampleToSequence);
  exportSequencesAsCsv(seqs, { labelFilter });
};

export { generateUniqueId };
export const datasetStorageService = new DatasetStorageService();
