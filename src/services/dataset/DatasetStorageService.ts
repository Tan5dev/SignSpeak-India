import type {
  ClassBalanceEntry,
  DatasetConsentState,
  DatasetStatistics,
  GestureCategory,
  LabelSummary,
  LandmarkSampleRecord,
  LandmarkSequenceRecord,
  VerificationStatus,
} from '../../types/dataset';
import {
  computeSequenceContentHash,
  normalizeSingleHandLandmarks,
} from './LandmarkNormalizer';
import {
  deriveUnifiedSequenceArrays,
  evaluateSequenceQuality,
  EXPECTED_LANDMARKS_PER_HAND,
  generateUniqueId,
  hydrateLegacySequenceRecord,
  isSharedPlaceholderSignerId,
  validateStoredSample,
  validateStoredSequence,
} from './LandmarkValidator';

const DB_NAME = 'signspeak_india_dataset_db';
const DB_VERSION = 3;
const LEGACY_STORE_NAME = 'landmark_samples';
const SEQUENCE_STORE_NAME = 'landmark_sequences';
const SESSION_KEY_PREFIX = 'signspeak_anon_session_id';
const SIGNER_KEY = 'signspeak_contributor_signer_id';
const CONSENT_KEY = 'signspeak_dataset_consent';

const memoryCategorySessionIds: Partial<Record<GestureCategory, string>> = {};
let memorySignerId: string | null = null;

function createSessionId(category: GestureCategory): string {
  const tag = category === 'HAND_ACTION' ? 'act' : 'isl';
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return `anon-${tag}-${crypto.randomUUID().slice(0, 8)}`;
  }
  return `anon-${tag}-${Math.random().toString(36).slice(2, 10)}`;
}

function createUniqueSignerId(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return `signer_${crypto.randomUUID().slice(0, 8)}`;
  }
  return `signer_${Date.now().toString(36).slice(-4)}${Math.random().toString(36).slice(2, 6)}`;
}

function categorySessionStorageKey(category: GestureCategory): string {
  return `${SESSION_KEY_PREFIX}_${category}`;
}

export function getOrCreateCategorySessionId(category: GestureCategory): string {
  const cached = memoryCategorySessionIds[category];
  if (cached) return cached;

  const key = categorySessionStorageKey(category);
  try {
    const existing = typeof sessionStorage !== 'undefined' ? sessionStorage.getItem(key) : null;
    if (existing && existing.trim()) {
      memoryCategorySessionIds[category] = existing;
      return existing;
    }
    const created = createSessionId(category);
    if (typeof sessionStorage !== 'undefined') {
      sessionStorage.setItem(key, created);
    }
    memoryCategorySessionIds[category] = created;
    return created;
  } catch {
    const created = createSessionId(category);
    memoryCategorySessionIds[category] = created;
    return created;
  }
}

export function rotateCategorySessionId(category: GestureCategory): string {
  const next = createSessionId(category);
  memoryCategorySessionIds[category] = next;
  try {
    if (typeof sessionStorage !== 'undefined') {
      sessionStorage.setItem(categorySessionStorageKey(category), next);
    }
  } catch {
    // Ignore restricted sessionStorage environments
  }
  return next;
}

export function getOrCreateAnonymousSessionId(): string {
  return getOrCreateCategorySessionId('ISL_SIGN');
}

export function rotateAnonymousSessionId(): string {
  return rotateCategorySessionId('ISL_SIGN');
}

/**
 * Generates and persists a stable pseudonymous contributor signer ID unique to this browser
 * profile (never returning an accidental shared default such as `signer_01`).
 */
export function getOrCreateSignerId(): string {
  if (memorySignerId && !isSharedPlaceholderSignerId(memorySignerId)) {
    return memorySignerId;
  }

  try {
    const fromLocal =
      typeof localStorage !== 'undefined' ? localStorage.getItem(SIGNER_KEY) : null;
    if (fromLocal && !isSharedPlaceholderSignerId(fromLocal)) {
      memorySignerId = fromLocal.trim();
      return memorySignerId;
    }

    const fromSession =
      typeof sessionStorage !== 'undefined' ? sessionStorage.getItem(SIGNER_KEY) : null;
    if (fromSession && !isSharedPlaceholderSignerId(fromSession)) {
      memorySignerId = fromSession.trim();
      if (typeof localStorage !== 'undefined') {
        localStorage.setItem(SIGNER_KEY, memorySignerId);
      }
      return memorySignerId;
    }

    const generated = createUniqueSignerId();
    memorySignerId = generated;
    if (typeof localStorage !== 'undefined') {
      localStorage.setItem(SIGNER_KEY, generated);
    }
    if (typeof sessionStorage !== 'undefined') {
      sessionStorage.setItem(SIGNER_KEY, generated);
    }
    return generated;
  } catch {
    const generated = createUniqueSignerId();
    memorySignerId = generated;
    return generated;
  }
}

export function saveSignerIdPreference(signerId: string): void {
  const trimmed = signerId.trim();
  if (!trimmed || isSharedPlaceholderSignerId(trimmed)) {
    return;
  }
  memorySignerId = trimmed;
  try {
    if (typeof localStorage !== 'undefined') {
      localStorage.setItem(SIGNER_KEY, trimmed);
    }
    if (typeof sessionStorage !== 'undefined') {
      sessionStorage.setItem(SIGNER_KEY, trimmed);
    }
  } catch {
    // Ignore storage error
  }
}

export function rotateSignerId(): string {
  const next = createUniqueSignerId();
  saveSignerIdPreference(next);
  return next;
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
  const unified = deriveUnifiedSequenceArrays(frames);

  return {
    id: sample.id,
    sequenceId: sample.id,
    signerId: `legacy_${sample.sessionId.slice(0, 8)}`,
    sessionId: sample.sessionId,
    category: 'ISL_SIGN',
    label: sample.label,
    verificationStatus: 'unverified',
    captureMode: 'snapshot',
    timestamps: unified.timestamps,
    leftHandLandmarks: unified.leftHandLandmarks,
    rightHandLandmarks: unified.rightHandLandmarks,
    handPresenceMasks: unified.handPresenceMasks,
    handedness: unified.handedness,
    originalFrameCount: unified.originalFrameCount,
    originalSequenceDuration: unified.originalSequenceDuration,
    validFrameCount: unified.validFrameCount,
    frameValidityMask: unified.frameValidityMask,
    frames,
    frameCount: 1,
    durationMs: 0,
    handCountMode: sample.handCount === 2 ? 'two-hand' : 'one-hand',
    dominantHandednessOrder: sample.handednessOrder,
    startedAt: sample.timestamp,
    endedAt: sample.timestamp,
    isoTimestamp: sample.isoTimestamp,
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
        const tx = request.transaction;

        if (!db.objectStoreNames.contains(LEGACY_STORE_NAME)) {
          const legacyStore = db.createObjectStore(LEGACY_STORE_NAME, { keyPath: 'id' });
          legacyStore.createIndex('by_label', 'label', { unique: false });
          legacyStore.createIndex('by_timestamp', 'timestamp', { unique: false });
          legacyStore.createIndex('by_session', 'sessionId', { unique: false });
        }

        if (!db.objectStoreNames.contains(SEQUENCE_STORE_NAME)) {
          const seqStore = db.createObjectStore(SEQUENCE_STORE_NAME, { keyPath: 'id' });
          seqStore.createIndex('by_label', 'label', { unique: false });
          seqStore.createIndex('by_category', 'category', { unique: false });
          seqStore.createIndex('by_started_at', 'startedAt', { unique: false });
          seqStore.createIndex('by_signer', 'signerId', { unique: false });
          seqStore.createIndex('by_verification', 'verificationStatus', { unique: false });
          seqStore.createIndex('by_content_hash', 'contentHash', { unique: false });
        } else if (tx) {
          const seqStore = tx.objectStore(SEQUENCE_STORE_NAME);
          if (!seqStore.indexNames.contains('by_category')) {
            seqStore.createIndex('by_category', 'category', { unique: false });
          }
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
    const hydrated = hydrateLegacySequenceRecord(sequence);
    if (!hydrated || !validateStoredSequence(hydrated)) {
      throw new Error('Cannot save invalid or incomplete landmark sequence.');
    }

    const db = await this.openDatabase();
    return new Promise<LandmarkSequenceRecord>((resolve, reject) => {
      const tx = db.transaction(SEQUENCE_STORE_NAME, 'readwrite');
      const store = tx.objectStore(SEQUENCE_STORE_NAME);
      const req = store.put(hydrated);

      req.onerror = () => reject(req.error ?? new Error('Failed to write sequence to IndexedDB.'));
      tx.oncomplete = () => resolve(hydrated);
      tx.onerror = () => reject(tx.error ?? new Error('IndexedDB transaction failed.'));
    });
  }

  public async getAllSequences(categoryFilter?: GestureCategory): Promise<LandmarkSequenceRecord[]> {
    const db = await this.openDatabase();

    const sequences = await new Promise<LandmarkSequenceRecord[]>((resolve, reject) => {
      const tx = db.transaction(SEQUENCE_STORE_NAME, 'readonly');
      const store = tx.objectStore(SEQUENCE_STORE_NAME);
      const req = store.getAll();

      req.onsuccess = () => {
        const raw = Array.isArray(req.result) ? req.result : [];
        const hydrated = raw
          .map(hydrateLegacySequenceRecord)
          .filter((item): item is LandmarkSequenceRecord => item !== null);
        resolve(hydrated);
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

    const result = categoryFilter
      ? sequences.filter((s) => s.category === categoryFilter)
      : sequences;
    result.sort((a, b) => b.startedAt - a.startedAt);
    return result;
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
        const current = hydrateLegacySequenceRecord(getReq.result);
        if (!current) {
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
    verifiedBy?: string,
    categoryFilter?: GestureCategory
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
          const current = hydrateLegacySequenceRecord(cursor.value);
          if (current && (!categoryFilter || current.category === categoryFilter)) {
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

  public async deleteSequencesByLabel(
    label: string,
    categoryFilter?: GestureCategory
  ): Promise<number> {
    const db = await this.openDatabase();
    return new Promise<number>((resolve, reject) => {
      const tx = db.transaction([SEQUENCE_STORE_NAME, LEGACY_STORE_NAME], 'readwrite');
      const seqIndex = tx.objectStore(SEQUENCE_STORE_NAME).index('by_label');
      const seqCursor = seqIndex.openCursor(IDBKeyRange.only(label));
      let deletedCount = 0;

      seqCursor.onsuccess = () => {
        const cursor = seqCursor.result;
        if (cursor) {
          const current = hydrateLegacySequenceRecord(cursor.value);
          if (!categoryFilter || !current || current.category === categoryFilter) {
            cursor.delete();
            deletedCount += 1;
          }
          cursor.continue();
        }
      };

      if (!categoryFilter || categoryFilter === 'ISL_SIGN') {
        const legIndex = tx.objectStore(LEGACY_STORE_NAME).index('by_label');
        const legCursor = legIndex.openCursor(IDBKeyRange.only(label));
        legCursor.onsuccess = () => {
          const cursor = legCursor.result;
          if (cursor) {
            cursor.delete();
            cursor.continue();
          }
        };
      }

      tx.oncomplete = () => resolve(deletedCount);
      tx.onerror = () => reject(tx.error ?? new Error('Failed to delete label sequences.'));
    });
  }

  public async clearAllSequences(categoryFilter?: GestureCategory): Promise<void> {
    const db = await this.openDatabase();
    if (!categoryFilter) {
      return new Promise<void>((resolve, reject) => {
        const tx = db.transaction([SEQUENCE_STORE_NAME, LEGACY_STORE_NAME], 'readwrite');
        tx.objectStore(SEQUENCE_STORE_NAME).clear();
        tx.objectStore(LEGACY_STORE_NAME).clear();
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error ?? new Error('Failed to clear IndexedDB dataset.'));
      });
    }

    return new Promise<void>((resolve, reject) => {
      const tx = db.transaction(SEQUENCE_STORE_NAME, 'readwrite');
      const cursorReq = tx.objectStore(SEQUENCE_STORE_NAME).openCursor();
      cursorReq.onsuccess = () => {
        const cursor = cursorReq.result;
        if (cursor) {
          const current = hydrateLegacySequenceRecord(cursor.value);
          if (current && current.category === categoryFilter) {
            cursor.delete();
          }
          cursor.continue();
        }
      };
      cursorReq.onerror = () => reject(cursorReq.error ?? new Error('Failed to clear category records.'));
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error('Failed to clear category records.'));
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

export function computeLabelSummaries(
  sequences: LandmarkSequenceRecord[],
  categoryFilter?: GestureCategory
): LabelSummary[] {
  const scoped = categoryFilter
    ? sequences.filter((s) => (s.category ?? 'ISL_SIGN') === categoryFilter)
    : sequences;
  const map = new Map<string, LabelSummary>();

  for (const seq of scoped) {
    const cat: GestureCategory = seq.category ?? 'ISL_SIGN';
    const key = categoryFilter ? seq.label : `${cat}::${seq.label}`;
    const existing = map.get(key);
    const isOne = seq.handCountMode === 'one-hand' ? 1 : 0;
    const isTwo = seq.handCountMode === 'two-hand' || seq.handCountMode === 'mixed' ? 1 : 0;

    if (!existing) {
      map.set(key, {
        label: seq.label,
        category: cat,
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
  sequences: LandmarkSequenceRecord[],
  categoryFilter?: GestureCategory
): DatasetStatistics {
  const scoped = categoryFilter
    ? sequences.filter((s) => (s.category ?? 'ISL_SIGN') === categoryFilter)
    : sequences;

  const summaries = computeLabelSummaries(scoped, categoryFilter);
  const totalSequences = scoped.length;
  const totalFrames = scoped.reduce((sum, s) => sum + s.frameCount, 0);
  const islSignSequences = scoped.filter((s) => (s.category ?? 'ISL_SIGN') === 'ISL_SIGN').length;
  const handActionSequences = scoped.filter((s) => s.category === 'HAND_ACTION').length;

  const uniqueSigners = new Set(scoped.map((s) => s.signerId)).size;
  const uniqueSessions = new Set(scoped.map((s) => s.sessionId)).size;

  const verifiedSequences = scoped.filter((s) => s.verificationStatus === 'verified').length;
  const needsReviewSequences = scoped.filter(
    (s) => s.verificationStatus === 'needs_review'
  ).length;
  const unverifiedSequences = scoped.filter((s) => s.verificationStatus === 'unverified').length;

  const oneHandSequences = scoped.filter((s) => s.handCountMode === 'one-hand').length;
  const twoHandSequences = scoped.filter((s) => s.handCountMode === 'two-hand').length;
  const mixedHandSequences = scoped.filter((s) => s.handCountMode === 'mixed').length;

  const duplicateSequences = scoped.filter((s) => Boolean(s.duplicateOfId)).length;
  const highQualityCount = scoped.filter((s) => s.quality.grade === 'high').length;
  const mediumQualityCount = scoped.filter((s) => s.quality.grade === 'medium').length;
  const lowQualityCount = scoped.filter((s) => s.quality.grade === 'low').length;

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
      category: s.category,
      sequenceCount: s.totalCount,
      verifiedCount: s.verifiedCount,
      sharePercent,
      status,
    };
  });

  return {
    totalSequences,
    totalFrames,
    islSignSequences,
    handActionSequences,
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
  options: { labelFilter?: string; categoryFilter?: GestureCategory; anonymize?: boolean } = {}
): void {
  const { labelFilter, categoryFilter, anonymize = false } = options;
  const scoped = categoryFilter
    ? sequences.filter((s) => (s.category ?? 'ISL_SIGN') === categoryFilter)
    : sequences;
  const prepared = scoped.map((seq) => maybeAnonymizeSequence(seq, anonymize));
  const stats = computeDatasetStatistics(prepared);

  const payload = {
    schema: 'signspeak-isl-sequence-dataset-v3',
    exportedAt: new Date().toISOString(),
    categoryFilter: categoryFilter ?? 'ALL',
    anonymized: anonymize,
    verificationNotice:
      'User-recorded landmark sequences with editable working labels. Verification status reflects contributor/researcher review and does not imply official ISL certification unless audited by an ISL linguist.',
    statistics: stats,
    sequences: prepared,
  };

  const catSeg = categoryFilter ? sanitizeFilenameSegment(categoryFilter) : 'all_categories';
  const lblSeg = labelFilter ? sanitizeFilenameSegment(labelFilter) : 'all_labels';
  const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-');
  const blob = new Blob([JSON.stringify(payload, null, 2)], {
    type: 'application/json;charset=utf-8',
  });
  triggerFileDownload(blob, `signspeak_${catSeg}_${lblSeg}_${stamp}.json`);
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
  options: { labelFilter?: string; categoryFilter?: GestureCategory; anonymize?: boolean } = {}
): void {
  const { labelFilter, categoryFilter, anonymize = false } = options;
  const scoped = categoryFilter
    ? sequences.filter((s) => (s.category ?? 'ISL_SIGN') === categoryFilter)
    : sequences;
  const prepared = scoped.map((seq) => maybeAnonymizeSequence(seq, anonymize));

  const headers: string[] = [
    'sequence_id',
    'category',
    'frame_index',
    'frame_count',
    'original_frame_count',
    'original_sequence_duration_ms',
    'valid_frame_count',
    'label',
    'verification_status',
    'capture_mode',
    'signer_id',
    'session_id',
    'timestamp',
    'relative_time_ms',
    'hand_count',
    'handedness_order',
    'left_hand_present',
    'right_hand_present',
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
    for (let fIdx = 0; fIdx < seq.frames.length; fIdx += 1) {
      const frame = seq.frames[fIdx];
      const presence = seq.handPresenceMasks?.[fIdx] ?? [
        seq.leftHandLandmarks?.[fIdx] ? 1 : 0,
        seq.rightHandLandmarks?.[fIdx] ? 1 : 0,
      ];
      const row: Array<string | number> = [
        seq.sequenceId,
        seq.category ?? 'ISL_SIGN',
        frame.frameIndex,
        seq.frameCount,
        seq.originalFrameCount ?? seq.frameCount,
        seq.originalSequenceDuration ?? seq.durationMs,
        seq.validFrameCount ?? Math.min(30, seq.frameCount),
        seq.label,
        seq.verificationStatus,
        seq.captureMode,
        seq.signerId,
        seq.sessionId,
        frame.timestamp,
        frame.relativeTimeMs,
        frame.handCount,
        frame.handednessOrder,
        presence[0],
        presence[1],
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

  const catSeg = categoryFilter ? sanitizeFilenameSegment(categoryFilter) : 'all_categories';
  const lblSeg = labelFilter ? sanitizeFilenameSegment(labelFilter) : 'all_labels';
  const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-');
  const blob = new Blob([rows.join('\n')], { type: 'text/csv;charset=utf-8' });
  triggerFileDownload(blob, `signspeak_${catSeg}_${lblSeg}_${stamp}.csv`);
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
