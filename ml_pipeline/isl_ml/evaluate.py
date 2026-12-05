"""Evaluate trained Keras or Scikit-learn SignSpeak India models and generate reports."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from isl_ml.preprocessing import build_static_features


def benchmark_latency_ms(predict_fn: Any, X_sample: np.ndarray, runs: int = 100) -> Dict[str, float]:
    if X_sample.shape[0] == 0:
        return {"meanMs": 0.0, "p95Ms": 0.0}
    single = X_sample[0:1]
    # Warm-up pass
    _ = predict_fn(single)
    latencies: List[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = predict_fn(single)
        latencies.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(latencies, dtype=np.float64)
    return {
        "meanMs": float(round(float(np.mean(arr)), 3)),
        "p95Ms": float(round(float(np.percentile(arr, 95)), 3)),
    }


def render_markdown_report(report: Dict[str, Any]) -> str:
    overall = report["overallMetrics"]
    latency = report["inferenceLatency"]
    lines = [
        f"# SignSpeak India — Evaluation Report ({report['modelVersion']})",
        "",
        f"- **Evaluated At**: {report['evaluatedAt']}",
        f"- **Architecture**: `{report['architecture']}` ({report['mode']})",
        f"- **Test Samples**: {report['testSampleCount']}",
        f"- **Signer-Independent Test**: {'Yes' if report['signerIndependent'] else 'No (Stratified sequence fallback)'}",
        f"- **Split Note**: {report['splitNote']}",
        "",
        "## Measured Overall Metrics",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Accuracy | {overall['accuracy']:.4f} |",
        f"| Macro Precision | {overall['macroPrecision']:.4f} |",
        f"| Macro Recall | {overall['macroRecall']:.4f} |",
        f"| Macro F1-Score | {overall['macroF1']:.4f} |",
        f"| Weighted F1-Score | {overall['weightedF1']:.4f} |",
        f"| Single-Sample Mean Latency | {latency['meanMs']:.3f} ms |",
        f"| Single-Sample p95 Latency | {latency['p95Ms']:.3f} ms |",
        "",
        "## Per-Class Performance",
        "| Sign Label | Precision | Recall | F1-Score | Support |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in report["perClass"]:
        lines.append(
            f"| `{row['label']}` | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} | {row['support']} |"
        )

    lines.extend(["", "## Confusion Matrix (Rows = True, Cols = Predicted)", ""])
    labels = report["labels"]
    lines.append("| True \\ Pred | " + " | ".join(labels) + " |")
    lines.append("| --- | " + " | ".join(["---"] * len(labels)) + " |")
    for idx, row_vals in enumerate(report["confusionMatrix"]):
        lines.append(f"| `{labels[idx]}` | " + " | ".join(str(v) for v in row_vals) + " |")

    lines.extend(
        [
            "",
            "## Scope & Untested Boundaries",
            "- Metrics above reflect isolated sign sequences from the evaluated export only.",
            "- Continuous multi-sign sentence grammar, facial non-manual features, and unseen dialect variations remain unvalidated unless separately benchmarked.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SignSpeak India static or temporal model.")
    parser.add_argument("--version-dir", required=True, help="Trained version directory.")
    args = parser.parse_args()

    version_dir = Path(args.version_dir)
    test_path = version_dir / "test_split.npz"
    if not test_path.exists():
        raise FileNotFoundError(f"Missing {test_path}. Train a model first.")

    data = np.load(test_path)
    X_test = data["X_test"]
    y_test = data["y_test"]
    mask_test = data["mask_test"] if "mask_test" in data else None

    keras_best = version_dir / "checkpoints" / "best_model.keras"
    keras_final = version_dir / "keras_model.keras"
    joblib_path = version_dir / "static_baseline.joblib"

    if keras_best.exists() or keras_final.exists():
        import tensorflow as tf

        with (version_dir / "model_metadata.json").open("r", encoding="utf-8") as f:
            meta = json.load(f)
        target = keras_best if keras_best.exists() else keras_final
        model = tf.keras.models.load_model(target)
        probs = model.predict(X_test, verbose=0)
        y_pred = np.argmax(probs, axis=1)
        latency = benchmark_latency_ms(lambda x: model.predict(x, verbose=0), X_test)
        labels = meta["labels"]
        architecture = meta["architecture"]
        mode = meta["mode"]
        model_version = meta["modelVersion"]
        signer_ind = bool(meta.get("signerIndependent", False))
        split_note = str(meta.get("splitNote", ""))
    elif joblib_path.exists():
        bundle = joblib.load(joblib_path)
        pipeline = bundle["pipeline"]
        labels = bundle["labels"]
        with (version_dir / "training_manifest.json").open("r", encoding="utf-8") as f:
            meta = json.load(f)
        X_eval = build_static_features(X_test, mask_test) if X_test.ndim == 3 else X_test
        y_pred = pipeline.predict(X_eval)
        latency = benchmark_latency_ms(pipeline.predict, X_eval)
        architecture = meta["modelType"]
        mode = "static"
        model_version = meta["modelVersion"]
        signer_ind = bool(meta.get("signerIndependent", False))
        split_note = str(meta.get("splitNote", ""))
    else:
        raise FileNotFoundError(f"No trained model artifact found inside {version_dir}")

    acc = float(accuracy_score(y_test, y_pred))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )
    _, _, f1_weighted, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred, labels=list(range(len(labels))))
    cls_rep = classification_report(
        y_test, y_pred, labels=list(range(len(labels))), target_names=labels, output_dict=True, zero_division=0
    )

    per_class = []
    for label_name in labels:
        entry = cls_rep.get(label_name, {})
        per_class.append(
            {
                "label": label_name,
                "precision": float(round(entry.get("precision", 0.0), 4)),
                "recall": float(round(entry.get("recall", 0.0), 4)),
                "f1": float(round(entry.get("f1-score", 0.0), 4)),
                "support": int(entry.get("support", 0)),
            }
        )

    report = {
        "schema": "signspeak-evaluation-report-v1",
        "evaluatedAt": datetime.now(timezone.utc).isoformat(),
        "modelVersion": model_version,
        "architecture": architecture,
        "mode": mode,
        "testSampleCount": int(len(y_test)),
        "signerIndependent": signer_ind,
        "splitNote": split_note,
        "labels": labels,
        "overallMetrics": {
            "accuracy": float(round(acc, 4)),
            "macroPrecision": float(round(float(p_macro), 4)),
            "macroRecall": float(round(float(r_macro), 4)),
            "macroF1": float(round(float(f1_macro), 4)),
            "weightedF1": float(round(float(f1_weighted), 4)),
        },
        "inferenceLatency": latency,
        "perClass": per_class,
        "confusionMatrix": cm.tolist(),
    }

    json_out = version_dir / "evaluation_report.json"
    with json_out.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    md_out = version_dir / "EVALUATION_REPORT.md"
    md_out.write_text(render_markdown_report(report), encoding="utf-8")

    print(f"Evaluation written to {json_out} and {md_out}")


if __name__ == "__main__":
    main()
