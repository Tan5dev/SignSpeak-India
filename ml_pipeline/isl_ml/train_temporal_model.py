"""Train a TensorFlow/Keras static MLP or temporal LSTM/GRU classifier for SignSpeak India."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import tensorflow as tf

from isl_ml.preprocessing import (
    DEFAULT_MAX_SEQ_LEN,
    DUAL_HAND_FEATURE_DIM,
    build_static_features,
    compute_balanced_class_weights,
    load_dataset,
    oversample_minority_classes,
    split_dataset_signer_aware,
)


def build_keras_model(
    arch: str,
    max_seq_len: int,
    feature_dim: int,
    num_classes: int,
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    if arch == "static_mlp":
        inputs = tf.keras.Input(shape=(feature_dim,), name="static_landmarks")
        x = tf.keras.layers.Dense(128, activation="relu", name="dense_1")(inputs)
        x = tf.keras.layers.Dropout(0.25, name="dropout_1")(x)
        x = tf.keras.layers.Dense(64, activation="relu", name="dense_2")(x)
        outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="class_probs")(x)
        model = tf.keras.Model(inputs=inputs, outputs=outputs, name="signspeak_static_mlp")
    else:
        inputs = tf.keras.Input(shape=(max_seq_len, feature_dim), name="landmark_sequence")
        x = tf.keras.layers.Masking(mask_value=0.0, name="padding_mask")(inputs)
        if arch == "gru":
            x = tf.keras.layers.GRU(64, return_sequences=True, dropout=0.2, name="gru_1")(x)
            x = tf.keras.layers.GRU(32, return_sequences=False, dropout=0.2, name="gru_2")(x)
        else:
            x = tf.keras.layers.LSTM(64, return_sequences=True, dropout=0.2, name="lstm_1")(x)
            x = tf.keras.layers.LSTM(32, return_sequences=False, dropout=0.2, name="lstm_2")(x)
        x = tf.keras.layers.Dense(64, activation="relu", name="dense_proj")(x)
        x = tf.keras.layers.Dropout(0.25, name="head_dropout")(x)
        outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="class_probs")(x)
        model = tf.keras.Model(inputs=inputs, outputs=outputs, name=f"signspeak_{arch}")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Keras static MLP or temporal LSTM/GRU ISL classifier.")
    parser.add_argument("--dataset", required=True, help="Path to SignSpeak v2 JSON or CSV export.")
    parser.add_argument("--output-dir", default="artifacts", help="Base output directory for versions.")
    parser.add_argument("--version", default="v0.1.0-temporal", help="Semantic model version tag.")
    parser.add_argument("--arch", choices=["lstm", "gru", "static_mlp"], default="lstm")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-seq-len", type=int, default=DEFAULT_MAX_SEQ_LEN)
    parser.add_argument("--verified-only", action="store_true")
    parser.add_argument("--oversample", action="store_true")
    parser.add_argument("--category", choices=["ALL", "ISL_SIGN", "HAND_ACTION"], default="ISL_SIGN")
    args = parser.parse_args()

    dataset = load_dataset(
        args.dataset,
        max_seq_len=args.max_seq_len,
        verified_only=args.verified_only,
        category=args.category,
    )
    splits = split_dataset_signer_aware(dataset)
    num_classes = len(dataset.label_names)

    is_static = args.arch == "static_mlp"
    X_train_raw = (
        build_static_features(splits.X_train, splits.mask_train) if is_static else splits.X_train
    )
    X_val = build_static_features(splits.X_val, splits.mask_val) if is_static else splits.X_val
    X_test = build_static_features(splits.X_test, splits.mask_test) if is_static else splits.X_test

    X_train, y_train = X_train_raw, splits.y_train
    if args.oversample:
        X_train, y_train = oversample_minority_classes(X_train, y_train)

    class_weights = compute_balanced_class_weights(y_train, num_classes=num_classes)
    model = build_keras_model(
        arch=args.arch,
        max_seq_len=args.max_seq_len,
        feature_dim=DUAL_HAND_FEATURE_DIM,
        num_classes=num_classes,
    )

    version_dir = Path(args.output_dir) / args.version
    ckpt_dir = version_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_keras_path = ckpt_dir / "best_model.keras"

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(best_keras_path),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.CSVLogger(str(version_dir / "training_history.csv")),
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, splits.y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=2,
    )

    saved_model_path = version_dir / "keras_model.keras"
    model.save(saved_model_path)

    np.savez_compressed(
        version_dir / "test_split.npz",
        X_test=X_test,
        y_test=splits.y_test,
        mask_test=splits.mask_test,
    )

    metadata = {
        "modelVersion": args.version,
        "category": args.category,
        "architecture": args.arch,
        "mode": "static" if is_static else "temporal",
        "labels": dataset.label_names,
        "maxSeqLen": 1 if is_static else args.max_seq_len,
        "featureDim": DUAL_HAND_FEATURE_DIM,
        "trainedAt": datetime.now(timezone.utc).isoformat(),
        "verifiedOnly": bool(args.verified_only),
        "signerIndependent": splits.signer_independent,
        "splitNote": splits.split_note,
        "calibration": {
            "method": "uncalibrated",
            "temperature": 1.0,
            "calibratedAtEvaluation": False,
        },
        "splitSizes": {
            "train": int(X_train.shape[0]),
            "val": int(X_val.shape[0]),
            "test": int(X_test.shape[0]),
        },
        "trainSigners": splits.train_signers,
        "valSigners": splits.val_signers,
        "testSigners": splits.test_signers,
        "epochsCompleted": len(history.history.get("loss", [])),
    }

    with (version_dir / "model_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved trained {args.arch} model to {saved_model_path}")


if __name__ == "__main__":
    main()
