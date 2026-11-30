import type { LabelSummary, LandmarkSampleRecord } from '../../types/dataset';
import {
  EXPECTED_LANDMARKS_PER_HAND,
  generateUniqueId,
  validateStoredSample,
} from './LandmarkValidator';

const DB_NAME = 'signspeak_india_dataset_db';
const DB_VERSION = 1;
const STORE_NAME = 'landmark_samples';
const SESSION_KEY = 'signspeak_anon_session_id';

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
    const existing = typeof sessionStorage !== 'undefined' ? sessionStorage.getItem(SESSION_KEY) : null;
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
    // Ignore restricted sessionStorage environments; memorySessionId holds the value
  }
  return next;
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
        if (!db.objectStoreNames.contains(STORE_NAME)) {
          const store = db.createObjectStore(STORE_NAME, { keyPath: 'id' });
          store.createIndex('by_label', 'label', { unique: false });
          store.createIndex('by_timestamp', 'timestamp', { unique: false });
          store.createIndex('by_session', 'sessionId', { unique: false });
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

  public async saveSample(sample: LandmarkSampleRecord): Promise<LandmarkSampleRecord> {
    if (!validateStoredSample(sample)) {
      throw new Error('Cannot save invalid or incomplete landmark sample.');
    }

    const db = await this.openDatabase();
    return new Promise<LandmarkSampleRecord>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      const store = tx.objectStore(STORE_NAME);
      const req = store.put(sample);

      req.onerror = () => reject(req.error ?? new Error('Failed to write sample to IndexedDB.'));
      tx.oncomplete = () => resolve(sample);
      tx.onerror = () => reject(tx.error ?? new Error('IndexedDB transaction failed.'));
    });
  }

  public async getAllSamples(): Promise<LandmarkSampleRecord[]> {
    const db = await this.openDatabase();
    return new Promise<LandmarkSampleRecord[]>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const store = tx.objectStore(STORE_NAME);
      const req = store.getAll();

      req.onsuccess = () => {
        const raw = Array.isArray(req.result) ? req.result : [];
        const valid = raw.filter(validateStoredSample);
        valid.sort((a, b) => b.timestamp - a.timestamp);
        resolve(valid);
      };

      req.onerror = () => reject(req.error ?? new Error('Failed to read dataset from IndexedDB.'));
    });
  }

  public async getSamplesByLabel(label: string): Promise<LandmarkSampleRecord[]> {
    const db = await this.openDatabase();
    return new Promise<LandmarkSampleRecord[]>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const store = tx.objectStore(STORE_NAME);
      const index = store.index('by_label');
      const req = index.getAll(IDBKeyRange.only(label));

      req.onsuccess = () => {
        const raw = Array.isArray(req.result) ? req.result : [];
        const valid = raw.filter(validateStoredSample);
        valid.sort((a, b) => b.timestamp - a.timestamp);
        resolve(valid);
      };

      req.onerror = () => reject(req.error ?? new Error('Failed to query label samples.'));
    });
  }

  public async deleteSample(id: string): Promise<void> {
    const db = await this.openDatabase();
    return new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      const store = tx.objectStore(STORE_NAME);
      const req = store.delete(id);

      req.onerror = () => reject(req.error ?? new Error('Failed to delete sample.'));
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error('Failed to commit sample deletion.'));
    });
  }

  public async deleteSamplesByLabel(label: string): Promise<number> {
    const db = await this.openDatabase();
    return new Promise<number>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      const store = tx.objectStore(STORE_NAME);
      const index = store.index('by_label');
      const cursorReq = index.openCursor(IDBKeyRange.only(label));
      let deletedCount = 0;

      cursorReq.onsuccess = () => {
        const cursor = cursorReq.result;
        if (cursor) {
          cursor.delete();
          deletedCount += 1;
          cursor.continue();
        }
      };

      cursorReq.onerror = () => reject(cursorReq.error ?? new Error('Failed to delete label samples.'));
      tx.oncomplete = () => resolve(deletedCount);
      tx.onerror = () => reject(tx.error ?? new Error('Failed to commit label deletion.'));
    });
  }

  public async clearAllSamples(): Promise<void> {
    const db = await this.openDatabase();
    return new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      const store = tx.objectStore(STORE_NAME);
      const req = store.clear();

      req.onerror = () => reject(req.error ?? new Error('Failed to clear IndexedDB dataset.'));
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error('Failed to commit dataset clear.'));
    });
  }
}

export function computeLabelSummaries(samples: LandmarkSampleRecord[]): LabelSummary[] {
  const map = new Map<string, LabelSummary>();

  for (const sample of samples) {
    const existing = map.get(sample.label);
    if (!existing) {
      map.set(sample.label, {
        label: sample.label,
        totalCount: 1,
        oneHandCount: sample.handCount === 1 ? 1 : 0,
        twoHandCount: sample.handCount === 2 ? 1 : 0,
        lastUpdated: sample.timestamp,
      });
    } else {
      existing.totalCount += 1;
      if (sample.handCount === 1) existing.oneHandCount += 1;
      if (sample.handCount === 2) existing.twoHandCount += 1;
      if (sample.timestamp > existing.lastUpdated) existing.lastUpdated = sample.timestamp;
    }
  }

  return Array.from(map.values()).sort((a, b) => b.lastUpdated - a.lastUpdated);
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
  return segment
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9-_]+/g, '_')
    .replace(/^_+|_+$/g, '') || 'dataset';
}

export function exportSamplesAsJson(
  samples: LandmarkSampleRecord[],
  labelFilter?: string
): void {
  const payload = {
    schema: 'signspeak-isl-dataset-v1',
    exportedAt: new Date().toISOString(),
    verificationNotice:
      'User-recorded landmark samples with editable working labels. Unverified labels do not imply official ISL certification.',
    totalSamples: samples.length,
    samples,
  };

  const suffix = labelFilter ? sanitizeFilenameSegment(labelFilter) : 'all_labels';
  const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-');
  const blob = new Blob([JSON.stringify(payload, null, 2)], {
    type: 'application/json;charset=utf-8',
  });
  triggerFileDownload(blob, `signspeak_isl_${suffix}_${stamp}.json`);
}

function escapeCsvField(value: string | number): string {
  const str = String(value);
  if (str.includes(',') || str.includes('"') || str.includes('\n')) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export function exportSamplesAsCsv(
  samples: LandmarkSampleRecord[],
  labelFilter?: string
): void {
  const headers: string[] = [
    'sample_id',
    'label',
    'label_status',
    'session_id',
    'timestamp',
    'iso_timestamp',
    'hand_count',
    'handedness_order',
  ];

  for (let handSlot = 0; handSlot < 2; handSlot += 1) {
    headers.push(`hand${handSlot}_handedness`, `hand${handSlot}_score`);
    for (let lm = 0; lm < EXPECTED_LANDMARKS_PER_HAND; lm += 1) {
      headers.push(
        `hand${handSlot}_lm${lm}_x`,
        `hand${handSlot}_lm${lm}_y`,
        `hand${handSlot}_lm${lm}_z`
      );
    }
  }

  const rows: string[] = [headers.join(',')];

  for (const sample of samples) {
    const row: Array<string | number> = [
      sample.id,
      sample.label,
      sample.labelStatus,
      sample.sessionId,
      sample.timestamp,
      sample.isoTimestamp,
      sample.handCount,
      sample.handednessOrder,
    ];

    for (let handSlot = 0; handSlot < 2; handSlot += 1) {
      const hand = sample.hands[handSlot];
      if (!hand) {
        row.push('', '');
        for (let lm = 0; lm < EXPECTED_LANDMARKS_PER_HAND; lm += 1) {
          row.push('', '', '');
        }
      } else {
        row.push(hand.handedness, hand.detectionScore);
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

  const suffix = labelFilter ? sanitizeFilenameSegment(labelFilter) : 'all_labels';
  const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-');
  const blob = new Blob([rows.join('\n')], { type: 'text/csv;charset=utf-8' });
  triggerFileDownload(blob, `signspeak_isl_${suffix}_${stamp}.csv`);
}

export { generateUniqueId };
export const datasetStorageService = new DatasetStorageService();
