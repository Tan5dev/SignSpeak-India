# SignSpeak India — Firestore Security Specification

## 1. Data Invariants
1. **No Raw Video & Strict PII Isolation**: Landmark sequences (`/sequences/{sequenceId}`) and contributor research stats (`/contributorStats/{uid}`) NEVER store raw camera frames, emails, phone numbers, or addresses. Verified contributor emails live strictly inside `/contributors/{uid}/private/{profileId}` (`allow get` restricted to owner or verified admin; `allow list: if false`).
2. **Identity Integrity**: Every write requires `request.auth != null && request.auth.token.email_verified == true`. All document creates enforce `incoming().ownerUid == request.auth.uid` (or `incoming().uid == request.auth.uid`).
3. **Atomic Duplicate Prevention**: Creating `/sequences/{sequenceId}` requires `existsAfter(/databases/$(database)/documents/sequenceHashes/$(request.auth.uid + '_' + incoming().contentHash))` in the same Firestore batch, preventing duplicate sequence uploads and orphan locks.
4. **Immutable Core Lineage**: On update of a sequence, `ownerUid`, `sequenceId`, `contentHash`, and `createdAt` cannot be modified, and `updatedAt` must equal `request.time`.
5. **Bounded Anti-Denial-of-Wallet Shapes**: All document IDs match `^[a-zA-Z0-9_\-]+$` (`<= 128` chars), strings have explicit `.size()` bounds, and `frames` is bounded between `1` and `64` frames.
6. **Zero Blanket List Queries**: Every `allow list` clause evaluates `resource.data` directly against `request.auth.uid` or explicit `isAnonymizedResearch == true` / `isPublicResearchStat == true` flags.

## 2. Adversarial "Dirty Dozen" Payloads (Expected: PERMISSION_DENIED)
1. **Unauthenticated Sequence Create**: `auth: null`, `POST /sequences/seq_1` -> Denied (`isVerifiedUser()` fails).
2. **Unverified Email Spoof**: `auth: { uid: 'u1', token: { email: 'dell23050802@gmail.com', email_verified: false } }` -> Denied (`email_verified == true` enforced).
3. **Owner UID Spoofing**: `auth: { uid: 'u1', token: { email_verified: true } }`, payload `ownerUid: 'u2'` -> Denied (`ownerUid == request.auth.uid` fails).
4. **Ghost Field / Shadow Write**: Valid sequence create payload + `{ "isOfficialISL": true }` -> Denied (`hasOnly(...)` rejects undocumented key).
5. **Cross-User PII Read**: Authenticated user `'u2'` calls `GET /contributors/u1/private/info` -> Denied (`isOwner('u1')` fails).
6. **Private Profile List Enumeration**: Authenticated user `'u1'` calls `LIST /contributors/u1/private` -> Denied (`allow list: if false`).
7. **Orphan Sequence Without Dedupe Hash Lock**: Create `/sequences/seq_99` outside batch without creating `/sequenceHashes/u1_seqh_1234abcd` -> Denied (`existsAfter(...)` fails).
8. **Duplicate Upload Replay**: Re-create `/sequenceHashes/u1_seqh_1234abcd` -> Denied by Firestore `create` semantics (document already exists).
9. **Immutable ContentHash Mutation**: Update `/sequences/seq_1` changing `contentHash` or `createdAt` -> Denied (`affectedKeys().hasOnly(...)` & equality invariant fail).
10. **Client-Spoofed Timestamp**: Create `/sequences/seq_1` with `createdAt: 1700000000` instead of `serverTimestamp()` -> Denied (`createdAt == request.time` fails).
11. **Oversized Document / Resource Poisoning**: Create `/sequences/` + 500-char ID or `label` of 5,000 chars or `frames` array > 64 -> Denied (`isValidId` & `isValidSequenceDoc` size bounds fail).
12. **Blanket Sequence Scrape**: `LIST /sequences` without `where('ownerUid', '==', uid)` or `where('isAnonymizedResearch', '==', true)` -> Denied (rule-side `resource.data` enforcement fails query planning).
