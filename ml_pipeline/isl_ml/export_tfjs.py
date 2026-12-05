"""Export a trained Keras ISL model + SignSpeak TF.js metadata manifest."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import tensorflow as tf
import tensorflowjs as tfjs


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Keras ISL model to TensorFlow.js LayersModel.")
    parser.add_argument("--version-dir", required=True, help="Trained version directory (e.g., artifacts/v0.1.0-temporal).")
    parser.add_argument("--out-dir", default="", help="Optional custom output directory for tfjs_bundle.")
    args = parser.parse_args()

    version_dir = Path(args.version_dir)
    keras_path = version_dir / "keras_model.keras"
    best_path = version_dir / "checkpoints" / "best_model.keras"
    target_model_path = best_path if best_path.exists() else keras_path

    if not target_model_path.exists():
        raise FileNotFoundError(f"No Keras model found inside {version_dir}")

    meta_path = version_dir / "model_metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing model_metadata.json in {version_dir}")

    with meta_path.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    out_dir = Path(args.out_dir) if args.out_dir else (version_dir / "tfjs_bundle")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = tf.keras.models.load_model(target_model_path)
    tfjs.converters.save_keras_model(model, str(out_dir))

    # Write standardized browser loader manifest alongside model.json
    tfjs_manifest = {
        "schema": "signspeak-tfjs-manifest-v1",
        "modelVersion": metadata["modelVersion"],
        "category": metadata.get("category", "ISL_SIGN"),
        "architecture": metadata.get("architecture", "lstm"),
        "mode": metadata.get("mode", "temporal"),
        "labels": metadata["labels"],
        "maxSeqLen": int(metadata["maxSeqLen"]),
        "featureDim": int(metadata["featureDim"]),
        "trainedAt": metadata["trainedAt"],
        "signerIndependent": bool(metadata.get("signerIndependent", False)),
        "calibration": metadata.get(
            "calibration",
            {
                "method": "uncalibrated",
                "temperature": 1.0,
                "calibratedAtEvaluation": False,
            },
        ),
    }

    with (out_dir / "tfjs_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(tfjs_manifest, f, indent=2)

    print(f"Exported TensorFlow.js bundle to {out_dir}")
    print("Files generated:")
    for item in sorted(out_dir.iterdir()):
        print(f"  - {item.name}")


if __name__ == "__main__":
    main()
