import {
  onAuthStateChanged,
  signInWithPopup,
  signOut,
  type User,
} from 'firebase/auth';
import {
  collection,
  doc,
  getDoc,
  getDocs,
  limit,
  query,
  serverTimestamp,
  setDoc,
  updateDoc,
  where,
  writeBatch,
} from 'firebase/firestore';
import type {
  DatasetHandSample,
  LandmarkSequenceRecord,
  SequenceFrameRecord,
} from '../../types/dataset';
import { datasetStorageService } from '../dataset/DatasetStorageService';
import {
  MAX_LABEL_LENGTH,
  MAX_SIGNER_ID_LENGTH,
  evaluateSequenceQuality,
} from '../dataset/LandmarkValidator';
import {
  auth,
  db,
  googleProvider,
  handleFirestoreError,
  OperationType,
} from './firebaseClient';

const MAX_CLOUD_FRAMES_PER_SEQUENCE = 64;

export interface ContributorStatsRecord {
  ownerUid: string;
  signerAlias: string;
  sequenceCount: number;
  verifiedCount: number;
  isPublicResearchStat: boolean;
}

export interface SyncBatchSummary {
  uploaded: number;
  updated: number;
  skippedDuplicates: number;
  failed: number;
  errors: string[];
}

function sanitizeShortString(value: string, maxLen: number, fallback: string): string {
  const cleaned = value.trim().slice(0, maxLen);
  return cleaned.length > 0 ? cleaned : fallback;
}

function sanitizeSafeId(value: string): string {
  const cleaned = value.trim().replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, 128);
  return cleaned || `seq_${Date.now().toString(36)}`;
}

function downsampleFramesForCloud(frames: SequenceFrameRecord[]): SequenceFrameRecord[] {
  if (frames.length <= MAX_CLOUD_FRAMES_PER_SEQUENCE) {
    return frames;
  }
  const sampled: SequenceFrameRecord[] = [];
  const step = (frames.length - 1) / (MAX_CLOUD_FRAMES_PER_SEQUENCE - 1);
  for (let i = 0; i < MAX_CLOUD_FRAMES_PER_SEQUENCE; i += 1) {
    const srcIdx = Math.round(i * step);
    const frame = frames[Math.min(srcIdx, frames.length - 1)];
    sampled.push({
      ...frame,
      frameIndex: i,
    });
  }
  return sampled;
}

function compactFramesForFirestore(frames: SequenceFrameRecord[]) {
  const bounded = downsampleFramesForCloud(frames);
  return bounded.map((frame, idx) => ({
    frameIndex: idx,
    timestamp: frame.timestamp,
    relativeTimeMs: frame.relativeTimeMs,
    handCount: frame.handCount,
    handednessOrder: sanitizeShortString(frame.handednessOrder, 32, 'Unknown'),
    hands: frame.hands.slice(0, 2).map((hand: DatasetHandSample) => ({
      slotIndex: hand.slotIndex,
      handedness: hand.handedness,
      detectionScore: hand.detectionScore,
      visibilityScore: hand.visibilityScore,
      landmarks: hand.landmarks.slice(0, 21).map((pt) => ({
        x: Number(pt.x.toFixed(5)),
        y: Number(pt.y.toFixed(5)),
        z: Number(pt.z.toFixed(5)),
      })),
    })),
  }));
}

export function subscribeToAuthState(callback: (user: User | null) => void): () => void {
  return onAuthStateChanged(auth, callback);
}

export async function signInWithGoogleContributor(): Promise<User> {
  const result = await signInWithPopup(auth, googleProvider);
  return result.user;
}

export async function signOutContributor(): Promise<void> {
  await signOut(auth);
}

export async function syncPrivateContributorProfile(options: {
  preferredSignerId: string;
  consentAccepted: boolean;
  consentTimestamp: number | null;
}): Promise<void> {
  const user = auth.currentUser;
  if (!user || !user.emailVerified) return;

  const profilePath = `contributors/${user.uid}/private/info`;
  const profileRef = doc(db, 'contributors', user.uid, 'private', 'info');
  const safeSigner = sanitizeShortString(options.preferredSignerId, MAX_SIGNER_ID_LENGTH, 'signer_01');

  try {
    const existingSnap = await getDoc(profileRef);
    if (existingSnap.exists()) {
      await updateDoc(profileRef, {
        ...(user.email ? { email: user.email.slice(0, 200) } : {}),
        preferredSignerId: safeSigner,
        consentAccepted: Boolean(options.consentAccepted),
        consentTimestamp: options.consentTimestamp ?? null,
        updatedAt: serverTimestamp(),
      });
    } else {
      await setDoc(profileRef, {
        uid: user.uid,
        ...(user.email ? { email: user.email.slice(0, 200) } : {}),
        preferredSignerId: safeSigner,
        consentAccepted: Boolean(options.consentAccepted),
        consentTimestamp: options.consentTimestamp ?? null,
        createdAt: serverTimestamp(),
        updatedAt: serverTimestamp(),
      });
    }
  } catch (error) {
    handleFirestoreError(error, OperationType.WRITE, profilePath);
  }
}

export async function syncLocalSequencesToFirestore(
  localSequences: LandmarkSequenceRecord[],
  options: {
    shareAnonymizedResearch: boolean;
    signerAlias: string;
    consentAccepted: boolean;
    consentTimestamp: number | null;
  }
): Promise<SyncBatchSummary> {
  const user = auth.currentUser;
  if (!user) {
    throw new Error('Sign in with Google to synchronize local sequences to Firestore.');
  }
  if (!user.emailVerified) {
    throw new Error('Verified Google account email is required before uploading sequences.');
  }

  await syncPrivateContributorProfile({
    preferredSignerId: options.signerAlias,
    consentAccepted: options.consentAccepted,
    consentTimestamp: options.consentTimestamp,
  });

  // Load existing sequence IDs & dedupe hashes owned by this contributor (bounded quota-safe reads)
  const existingSeqIds = new Set<string>();
  const existingHashes = new Set<string>();

  try {
    const seqSnap = await getDocs(
      query(collection(db, 'sequences'), where('ownerUid', '==', user.uid), limit(500))
    );
    seqSnap.forEach((docSnap) => existingSeqIds.add(docSnap.id));
  } catch (error) {
    handleFirestoreError(error, OperationType.LIST, 'sequences');
  }

  try {
    const hashSnap = await getDocs(
      query(collection(db, 'sequenceHashes'), where('ownerUid', '==', user.uid), limit(500))
    );
    hashSnap.forEach((docSnap) => existingHashes.add(docSnap.id));
  } catch (error) {
    handleFirestoreError(error, OperationType.LIST, 'sequenceHashes');
  }

  const summary: SyncBatchSummary = {
    uploaded: 0,
    updated: 0,
    skippedDuplicates: 0,
    failed: 0,
    errors: [],
  };

  for (const seq of localSequences) {
    const safeSeqId = sanitizeSafeId(seq.sequenceId);
    const safeHash = sanitizeSafeId(seq.contentHash);
    const hashDocId = `${user.uid}_${safeHash}`;

    // Already uploaded previously -> update verification/label if pending-sync
    if (existingSeqIds.has(safeSeqId)) {
      if (seq.syncStatus !== 'synced') {
        const seqRef = doc(db, 'sequences', safeSeqId);
        try {
          await updateDoc(seqRef, {
            verificationStatus: seq.verificationStatus,
            verifiedBy: seq.verifiedBy ? sanitizeShortString(seq.verifiedBy, 64, 'reviewer') : null,
            verifiedAt: seq.verifiedAt ?? null,
            updatedAt: serverTimestamp(),
          });
          await datasetStorageService.saveSequence({
            ...seq,
            syncStatus: 'synced',
            cloudOwnerUid: user.uid,
          });
          summary.updated += 1;
        } catch (error) {
          summary.failed += 1;
          summary.errors.push(
            error instanceof Error ? error.message : `Failed to update ${safeSeqId}`
          );
        }
      }
      continue;
    }

    // Exact contentHash already exists under this contributor -> prevent duplicate upload
    if (existingHashes.has(hashDocId)) {
      summary.skippedDuplicates += 1;
      if (seq.syncStatus !== 'synced') {
        await datasetStorageService.saveSequence({
          ...seq,
          syncStatus: 'synced',
          cloudOwnerUid: user.uid,
        });
      }
      continue;
    }

    const compactFrames = compactFramesForFirestore(seq.frames);
    const seqQuality = seq.quality ?? evaluateSequenceQuality(seq.frames, seq.captureMode);

    const sequencePayload = {
      sequenceId: safeSeqId,
      ownerUid: user.uid,
      signerId: sanitizeShortString(seq.signerId, MAX_SIGNER_ID_LENGTH, 'signer_01'),
      sessionId: sanitizeShortString(seq.sessionId, 64, 'anon-session'),
      label: sanitizeShortString(seq.label, MAX_LABEL_LENGTH, 'unlabeled'),
      verificationStatus: seq.verificationStatus,
      captureMode: seq.captureMode,
      frameCount: compactFrames.length,
      durationMs: Math.max(0, Math.min(600000, seq.durationMs)),
      handCountMode: seq.handCountMode,
      dominantHandednessOrder: sanitizeShortString(seq.dominantHandednessOrder, 32, 'Unknown'),
      startedAt: seq.startedAt,
      endedAt: seq.endedAt,
      isoTimestamp: sanitizeShortString(seq.isoTimestamp, 40, new Date().toISOString()),
      contentHash: safeHash,
      duplicateOfId: seq.duplicateOfId ? sanitizeSafeId(seq.duplicateOfId) : null,
      isAnonymizedResearch: Boolean(options.shareAnonymizedResearch),
      qualityGrade: seqQuality.grade,
      qualityCompleteness: seqQuality.completenessScore,
      qualityVisibility: seqQuality.visibilityScore,
      qualityStability: seqQuality.stabilityScore,
      frames: compactFrames,
      verifiedBy: seq.verifiedBy ? sanitizeShortString(seq.verifiedBy, 64, 'reviewer') : null,
      verifiedAt: seq.verifiedAt ?? null,
      createdAt: serverTimestamp(),
      updatedAt: serverTimestamp(),
    };

    const hashPayload = {
      hashDocId,
      ownerUid: user.uid,
      sequenceId: safeSeqId,
      contentHash: safeHash,
      createdAt: serverTimestamp(),
    };

    try {
      const batch = writeBatch(db);
      batch.set(doc(db, 'sequenceHashes', hashDocId), hashPayload);
      batch.set(doc(db, 'sequences', safeSeqId), sequencePayload);
      await batch.commit();

      existingSeqIds.add(safeSeqId);
      existingHashes.add(hashDocId);
      await datasetStorageService.saveSequence({
        ...seq,
        syncStatus: 'synced',
        cloudOwnerUid: user.uid,
      });
      summary.uploaded += 1;
    } catch (error) {
      try {
        handleFirestoreError(error, OperationType.CREATE, `sequences/${safeSeqId}`);
      } catch (wrapped) {
        summary.failed += 1;
        summary.errors.push(wrapped instanceof Error ? wrapped.message : String(wrapped));
      }
    }
  }

  // Update non-PII contributor counter doc
  const statsPath = `contributorStats/${user.uid}`;
  const statsRef = doc(db, 'contributorStats', user.uid);
  const totalCount = existingSeqIds.size;
  const verifiedCount = localSequences.filter((s) => s.verificationStatus === 'verified').length;

  try {
    const statSnap = await getDoc(statsRef);
    const safeAlias = sanitizeShortString(options.signerAlias, MAX_SIGNER_ID_LENGTH, 'signer_01');
    if (statSnap.exists()) {
      await updateDoc(statsRef, {
        signerAlias: safeAlias,
        sequenceCount: totalCount,
        verifiedCount,
        isPublicResearchStat: Boolean(options.shareAnonymizedResearch),
        updatedAt: serverTimestamp(),
      });
    } else {
      await setDoc(statsRef, {
        ownerUid: user.uid,
        signerAlias: safeAlias,
        sequenceCount: totalCount,
        verifiedCount,
        isPublicResearchStat: Boolean(options.shareAnonymizedResearch),
        createdAt: serverTimestamp(),
        updatedAt: serverTimestamp(),
      });
    }
  } catch (error) {
    handleFirestoreError(error, OperationType.WRITE, statsPath);
  }

  return summary;
}

export async function deleteCloudSequenceIfOwned(sequence: LandmarkSequenceRecord): Promise<void> {
  const user = auth.currentUser;
  if (!user || !user.emailVerified) return;
  if (sequence.syncStatus !== 'synced' && sequence.cloudOwnerUid !== user.uid) return;

  const safeSeqId = sanitizeSafeId(sequence.sequenceId);
  const safeHash = sanitizeSafeId(sequence.contentHash);
  const hashDocId = `${user.uid}_${safeHash}`;

  try {
    const seqRef = doc(db, 'sequences', safeSeqId);
    const snap = await getDoc(seqRef);
    if (!snap.exists()) return;
    if (snap.data()?.ownerUid !== user.uid) return;

    const batch = writeBatch(db);
    batch.delete(seqRef);
    batch.delete(doc(db, 'sequenceHashes', hashDocId));
    await batch.commit();
  } catch (error) {
    handleFirestoreError(error, OperationType.DELETE, `sequences/${safeSeqId}`);
  }
}

export async function fetchPublicContributorStats(): Promise<ContributorStatsRecord[]> {
  if (!auth.currentUser) return [];
  try {
    const snap = await getDocs(
      query(
        collection(db, 'contributorStats'),
        where('isPublicResearchStat', '==', true),
        limit(100)
      )
    );
    const results: ContributorStatsRecord[] = [];
    snap.forEach((docSnap) => {
      const data = docSnap.data();
      results.push({
        ownerUid: String(data.ownerUid ?? docSnap.id),
        signerAlias: String(data.signerAlias ?? 'signer'),
        sequenceCount: Number(data.sequenceCount ?? 0),
        verifiedCount: Number(data.verifiedCount ?? 0),
        isPublicResearchStat: Boolean(data.isPublicResearchStat),
      });
    });
    return results;
  } catch (error) {
    handleFirestoreError(error, OperationType.LIST, 'contributorStats');
  }
}
