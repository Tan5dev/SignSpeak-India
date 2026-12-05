# SignSpeak India

**SignSpeak India** is a research-oriented Indian Sign Language (ISL) communication and dataset platform built with React, TypeScript, Tailwind CSS, MediaPipe Tasks Vision, TensorFlow.js, Firebase Firestore/Authentication, Web Speech API, and a companion Python ML training pipeline (`ml_pipeline/`).

All webcam frames and 21-point dual-hand landmark extraction remain strictly inside the browser—no camera imagery is ever uploaded or sent to generative models.

---

## Core Architecture

1. **Browser Hand Tracking (`src/services/vision/HandTrackerService.ts` & `src/hooks/useHandTrackingCamera.ts`)**:
   - Captures up to **2 hands** (42 3D landmarks) locally via MediaPipe `HandLandmarker` (`public/mediapipe/`).
   - Shared across both **Live Translator** and **Dataset Collection** pages.
2. **Sequence Dataset Infrastructure (`src/pages/DatasetCollectionPage.tsx` & `src/services/dataset/`)**:
   - Captures multi-frame gesture sequences (`signspeak-isl-sequence-dataset-v2`) with deterministic wrist-centered, palm-scale normalization (`LandmarkNormalizer.ts`, 128-dim canonical vectors), handedness ordering, viewport visibility metrics, near-duplicate detection, quality grading, and verification status (`unverified`, `needs_review`, `verified`).
   - Persists locally offline inside IndexedDB (`signspeak_india_dataset_db` v2) with JSON & CSV export and anonymization/consent controls.
3. **Firebase Firestore & Auth Sync (`src/services/firebase/`, `firebase-blueprint.json`, `firestore.rules`)**:
   - Optional Google Authentication (`signInWithPopup`) with offline-first capture preserved.
   - Atomic batch uploads pairing `/sequences/{sequenceId}` with `/sequenceHashes/{uid}_{contentHash}` deduplication locks.
   - Strict PII isolation (`/contributors/{uid}/private/info`) and non-PII research contributor counters (`/contributorStats/{uid}`).
4. **Separate Python ML Pipeline (`ml_pipeline/`)**:
   - Preprocessing parity with `LandmarkNormalizer.ts` (`128`-dim features + sequence padding/masking + signer-independent `GroupShuffleSplit`).
   - Scikit-learn static baseline (`train_static_baseline.py`), TensorFlow/Keras `static_mlp`, `lstm`, and `gru` training (`train_temporal_model.py`), TF.js export (`export_tfjs.py`), and evaluation (`evaluate.py`).
5. **Live TensorFlow.js Integration & Continuous Architecture (`src/services/recognition/`)**:
   - `TfjsISLModel.ts`: Loads exported TF.js bundles (`model.json`, `*.bin`, `tfjs_metadata.json`) directly in the browser.
   - `ISLGestureRecognizer.ts`: Enforces confidence threshold rejection (`Unknown / Low Confidence`), temporal smoothing, cooldown suppression, and honest `"Landmarks detected – recognition model not connected"` state when no model is loaded.
   - `ContinuousISLArchitecture.ts`: Experimental kinetic motion-energy boundary detector, gloss segmentation buffer, uncertainty entropy tracking, and non-manual feature (face/pose) interfaces.
6. **Research Dashboard (`src/pages/ResearchDashboardPage.tsx`)**:
   - Displays local/synced sample coverage, contributor breakdown, active model version & latency, and imported `evaluation_report.json` confusion matrices and per-class Precision/Recall/F1 metrics without synthetic or fabricated scores.

---

## Local Setup & Verification

```bash
npm install
npm run lint     # tsc --noEmit
npm run build    # Vite production build
npx eslint firestore.rules
```

Development server:
```bash
npm run dev      # http://localhost:3000
```

---

## Python ML Training, Evaluation & TF.js Export Workflow

See `ml_pipeline/README.md` for full flags:

```bash
cd ml_pipeline
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Static baseline (Scikit-learn)
python -m isl_ml.train_static_baseline --dataset export.json --algo rf --version v0.1.0-rf

# 2. Temporal neural classifier (TensorFlow/Keras)
python -m isl_ml.train_temporal_model --dataset export.json --arch lstm --epochs 60 --version v0.1.0-lstm --verified-only

# 3. Evaluate & export report + confusion matrix
python -m isl_ml.evaluate --version-dir artifacts/v0.1.0-lstm

# 4. Export to TensorFlow.js bundle for browser inference
python -m isl_ml.export_tfjs --version-dir artifacts/v0.1.0-lstm
```

Upload the resulting `tfjs_bundle/` files (`model.json`, `*.bin`, `tfjs_metadata.json`) in **Live Translator -> Load TF.js Model**, and load `evaluation_report.json` in **Research -> Load evaluation_report.json**.

---

## Scientific Scope & Limitations
- No pre-trained ISL weights or accuracy metrics are claimed prior to collecting real labeled sequences and running the Python pipeline.
- Isolated sign classification and continuous motion boundary segmentation do not constitute full ISL-to-English grammatical translation (which requires non-manual facial/posture markers and SOV linguistic modeling).
