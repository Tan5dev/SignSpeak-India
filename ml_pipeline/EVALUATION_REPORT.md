# SignSpeak India — Experimental Evaluation Status

**Status**: `NOT_YET_EXECUTED_ON_DATASET`

No pre-trained ISL weights or fabricated accuracy metrics are shipped with this repository. All recognition metrics remain unmeasured until a contributor dataset recorded in SignSpeak India is exported and evaluated through the training pipeline.

## Measured Results (Current Build)
- **Dataset Collection & Validation**: Active in browser (IndexedDB v2 + Firebase Firestore sync).
- **Trained Sign Model Accuracy / F1 / Confusion Matrix**: Pending dataset export (`signspeak-isl-sequence-dataset-v2`) and execution of:
  1. `python -m isl_ml.train_static_baseline --dataset <export.json>`
  2. `python -m isl_ml.train_temporal_model --dataset <export.json> --arch lstm`
  3. `python -m isl_ml.evaluate --version-dir artifacts/<version>`

## How Measured Results Are Reported
Running `isl_ml.evaluate` generates:
- `artifacts/<version>/evaluation_report.json` (can be uploaded directly into the SignSpeak India **Research** dashboard tab)
- `artifacts/<version>/EVALUATION_REPORT.md` containing:
  - Accuracy, Macro Precision, Macro Recall, Macro F1, Weighted F1
  - Full confusion matrix and per-class support
  - Explicit flag (`signerIndependent: true | false`) indicating whether `>= 3` signers allowed true signer-independent testing
  - Measured single-sample inference latency (`meanMs`, `p95Ms`)

## Untested Capabilities
- Continuous multi-sign phrase segmentation accuracy beyond single-sign clips.
- Facial non-manual grammatical markers (eyebrow movement, head tilt, mouthing).
- Cross-lighting and unseen regional ISL dialect generalization until multi-signer data is evaluated.
