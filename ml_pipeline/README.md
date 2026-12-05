# SignSpeak India — ML Training & Evaluation Pipeline

This separate Python project trains, evaluates, and exports TensorFlow.js ISL gesture classifiers from exports produced by the SignSpeak India **Dataset Collection** page (`signspeak-isl-sequence-dataset-v2` JSON or CSV).

## Environment Setup
```bash
cd ml_pipeline
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 1. Train Static Baseline (Scikit-learn)
```bash
python -m isl_ml.train_static_baseline \
  --dataset path/to/signspeak_isl_sequences.json \
  --algo rf \
  --version v0.1.0-rf
```

## 2. Train Static or Temporal Neural Model (TensorFlow/Keras)
Static hand poses first (`--arch static_mlp`), or motion sequences (`--arch lstm` / `--arch gru`):
```bash
python -m isl_ml.train_temporal_model \
  --dataset path/to/signspeak_isl_sequences.json \
  --arch lstm \
  --epochs 60 \
  --version v0.1.0-lstm \
  --verified-only \
  --oversample
```

## 3. Evaluate on Held-Out Split
Produces `evaluation_report.json` (loadable inside SignSpeak India's **Research** dashboard) and `EVALUATION_REPORT.md`:
```bash
python -m isl_ml.evaluate --version-dir artifacts/v0.1.0-lstm
```

## 4. Export to TensorFlow.js for Browser Inference
Outputs `model.json`, weight shards (`*.bin`), and `tfjs_metadata.json`:
```bash
python -m isl_ml.export_tfjs --version-dir artifacts/v0.1.0-lstm
```
Upload the generated `tfjs_bundle/` files directly in **Live Translator -> Load Custom TF.js Model** (or host them under `public/models/<version>/`).
