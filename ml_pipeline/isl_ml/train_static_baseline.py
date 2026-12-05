"""Train a Scikit-learn baseline classifier on static/pooled 128-dim landmark features."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from isl_ml.preprocessing import (
    DEFAULT_MAX_SEQ_LEN,
    DUAL_HAND_FEATURE_DIM,
    build_static_features,
    load_dataset,
    oversample_minority_classes,
    split_dataset_signer_aware,
)


def build_estimator(algo: str, random_state: int = 42) -> Pipeline:
    if algo == "rf":
        clf = RandomForestClassifier(
            n_estimators=250,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        )
        return Pipeline([("clf", clf)])
    if algo == "logreg":
        clf = LogisticRegression(
            max_iter=1500,
            class_weight="balanced",
            random_state=random_state,
        )
        return Pipeline([("scaler", StandardScaler()), ("clf", clf)])
    if algo == "mlp":
        clf = MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            max_iter=400,
            early_stopping=True,
            random_state=random_state,
        )
        return Pipeline([("scaler", StandardScaler()), ("clf", clf)])
    raise ValueError(f"Unsupported baseline algorithm: {algo}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train static baseline ISL gesture classifier.")
    parser.add_argument("--dataset", required=True, help="Path to SignSpeak v2 JSON or CSV export.")
    parser.add_argument("--output-dir", default="artifacts", help="Directory for model versions.")
    parser.add_argument("--version", default="v0.1.0-static", help="Model version tag.")
    parser.add_argument("--algo", choices=["rf", "mlp", "logreg"], default="rf")
    parser.add_argument("--verified-only", action="store_true", help="Train strictly on verified sequences.")
    parser.add_argument("--oversample", action="store_true", help="Balance training fold via oversampling.")
    parser.add_argument("--max-seq-len", type=int, default=DEFAULT_MAX_SEQ_LEN)
    parser.add_argument("--category", choices=["ALL", "ISL_SIGN", "HAND_ACTION"], default="ISL_SIGN")
    args = parser.parse_args()

    dataset = load_dataset(
        args.dataset,
        max_seq_len=args.max_seq_len,
        verified_only=args.verified_only,
        category=args.category,
    )
    splits = split_dataset_signer_aware(dataset)

    X_train_static = build_static_features(splits.X_train, splits.mask_train, mode="mean_active")
    X_val_static = build_static_features(splits.X_val, splits.mask_val, mode="mean_active")
    X_test_static = build_static_features(splits.X_test, splits.mask_test, mode="mean_active")

    y_train = splits.y_train
    if args.oversample:
        X_train_static, y_train = oversample_minority_classes(X_train_static, y_train)

    pipeline = build_estimator(args.algo)
    pipeline.fit(X_train_static, y_train)

    val_preds = pipeline.predict(X_val_static)
    test_preds = pipeline.predict(X_test_static)

    version_dir = Path(args.output_dir) / args.version
    version_dir.mkdir(parents=True, exist_ok=True)

    model_path = version_dir / "static_baseline.joblib"
    joblib.dump(
        {
            "pipeline": pipeline,
            "labels": dataset.label_names,
            "category": args.category,
            "feature_dim": DUAL_HAND_FEATURE_DIM,
            "model_version": args.version,
            "algo": args.algo,
        },
        model_path,
    )

    manifest = {
        "modelVersion": args.version,
        "category": args.category,
        "modelType": f"sklearn_{args.algo}",
        "trainedAt": datetime.now(timezone.utc).isoformat(),
        "datasetPath": str(args.dataset),
        "verifiedOnly": bool(args.verified_only),
        "labels": dataset.label_names,
        "featureDim": DUAL_HAND_FEATURE_DIM,
        "sequenceCount": int(dataset.X_seq.shape[0]),
        "splitSizes": {
            "train": int(X_train_static.shape[0]),
            "val": int(X_val_static.shape[0]),
            "test": int(X_test_static.shape[0]),
        },
        "signerIndependent": splits.signer_independent,
        "splitNote": splits.split_note,
        "calibration": {
            "method": "uncalibrated",
            "temperature": 1.0,
            "calibratedAtEvaluation": False,
        },
        "validationMetrics": {
            "accuracy": float(round(accuracy_score(splits.y_val, val_preds), 4)),
            "macroF1": float(round(f1_score(splits.y_val, val_preds, average="macro", zero_division=0), 4)),
        },
        "testMetrics": {
            "accuracy": float(round(accuracy_score(splits.y_test, test_preds), 4)),
            "macroF1": float(round(f1_score(splits.y_test, test_preds, average="macro", zero_division=0), 4)),
        },
    }

    with (version_dir / "training_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    np.savez_compressed(
        version_dir / "test_split.npz",
        X_test=splits.X_test,
        y_test=splits.y_test,
        mask_test=splits.mask_test,
    )
    print(f"Saved static baseline to {model_path}")
    print(json.dumps(manifest["testMetrics"], indent=2))


if __name__ == "__main__":
    main()
