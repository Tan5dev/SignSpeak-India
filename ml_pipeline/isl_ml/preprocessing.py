"""Canonical SignSpeak India ISL landmark preprocessing & sequence splitting.

Matches `/src/services/dataset/LandmarkNormalizer.ts` identically so training
features and live TensorFlow.js browser features share exact coordinate invariants.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.utils.class_weight import compute_class_weight

LANDMARKS_PER_HAND = 21
FEATURES_PER_HAND = LANDMARKS_PER_HAND * 3  # 63
DUAL_HAND_FEATURE_DIM = FEATURES_PER_HAND * 2 + 2  # 126 coords + 2 hand presence masks
DEFAULT_MAX_SEQ_LEN = 32


@dataclass
class PreparedSequenceDataset:
    X_seq: np.ndarray  # (N, max_seq_len, 128) float32
    y: np.ndarray  # (N,) int32 class index
    label_names: List[str]
    signer_ids: np.ndarray  # (N,) str
    sequence_ids: np.ndarray  # (N,) str
    verification_statuses: np.ndarray  # (N,) str
    frame_counts: np.ndarray  # (N,) int32


@dataclass
class DatasetSplits:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    train_signers: List[str]
    val_signers: List[str]
    test_signers: List[str]
    signer_independent: bool
    split_note: str


def normalize_single_hand_landmarks(landmarks: Sequence[Dict[str, float]]) -> np.ndarray:
    """Normalize 21 (x,y,z) points relative to wrist (idx 0) and middle-MCP scale (idx 9).

    Returns shape (21, 3) float32 array. Mirrors `normalizeSingleHandLandmarks` in TypeScript.
    """
    if len(landmarks) != LANDMARKS_PER_HAND:
        return np.zeros((0, 3), dtype=np.float32)

    pts = np.array(
        [[float(pt["x"]), float(pt["y"]), float(pt["z"])] for pt in landmarks],
        dtype=np.float32,
    )
    wrist = pts[0].copy()
    centered = pts - wrist

    palm_dist = float(np.linalg.norm(centered[9]))
    scale = palm_dist
    if not math.isfinite(scale) or scale < 1e-4:
        dists = np.linalg.norm(centered, axis=1)
        max_dist = float(np.max(dists)) if dists.size > 0 else 0.0
        scale = max_dist if max_dist > 1e-4 else 1.0

    normalized = centered / scale
    return np.round(normalized, 6).astype(np.float32)


def extract_canonical_feature_vector(hands: Sequence[Dict[str, Any]]) -> np.ndarray:
    """Convert 1 or 2 detected hands into a fixed 128-dim float32 vector.

    Layout:
      [0..62]   -> Left hand (or single non-Right hand) flattened (21 x 3)
      [63..125] -> Right hand flattened (21 x 3), zero-padded if absent
      [126]     -> Left/Slot-0 presence flag (1.0 or 0.0)
      [127]     -> Right/Slot-1 presence flag (1.0 or 0.0)
    """
    vec = np.zeros((DUAL_HAND_FEATURE_DIM,), dtype=np.float32)
    if not hands:
        return vec

    slot_left: Optional[np.ndarray] = None
    slot_right: Optional[np.ndarray] = None

    if len(hands) == 1:
        single = hands[0]
        norm = normalize_single_hand_landmarks(single.get("landmarks", []))
        if norm.shape == (LANDMARKS_PER_HAND, 3):
            if single.get("handedness") == "Right":
                slot_right = norm
            else:
                slot_left = norm
    else:
        def _sort_key(hand: Dict[str, Any]) -> Tuple[int, float]:
            hd = hand.get("handedness", "Unknown")
            rank = 0 if hd == "Left" else (1 if hd == "Right" else 2)
            wrist_x = float(hand["landmarks"][0]["x"]) if hand.get("landmarks") else 0.0
            return (rank, wrist_x)

        sorted_hands = sorted(list(hands[:2]), key=_sort_key)
        slot_left = normalize_single_hand_landmarks(sorted_hands[0].get("landmarks", []))
        slot_right = normalize_single_hand_landmarks(sorted_hands[1].get("landmarks", []))

    if slot_left is not None and slot_left.shape == (LANDMARKS_PER_HAND, 3):
        vec[0:FEATURES_PER_HAND] = slot_left.reshape(-1)
        vec[126] = 1.0

    if slot_right is not None and slot_right.shape == (LANDMARKS_PER_HAND, 3):
        vec[FEATURES_PER_HAND : FEATURES_PER_HAND * 2] = slot_right.reshape(-1)
        vec[127] = 1.0

    return vec


def pad_sequence_features(
    frame_vectors: Sequence[np.ndarray], max_seq_len: int = DEFAULT_MAX_SEQ_LEN
) -> np.ndarray:
    """Pad or evenly sample a sequence of 128-dim frames into (max_seq_len, 128)."""
    out = np.zeros((max_seq_len, DUAL_HAND_FEATURE_DIM), dtype=np.float32)
    n = len(frame_vectors)
    if n == 0:
        return out

    if n <= max_seq_len:
        for idx, fv in enumerate(frame_vectors):
            out[idx] = fv
    else:
        indices = np.linspace(0, n - 1, num=max_seq_len, dtype=int)
        for out_idx, src_idx in enumerate(indices):
            out[out_idx] = frame_vectors[int(src_idx)]
    return out


def _csv_dataframe_to_sequences(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Reconstruct v2 sequence dictionaries from SignSpeak CSV export."""
    sequences_map: Dict[str, Dict[str, Any]] = {}
    ordered_df = df.sort_values(by=["sequence_id", "frame_index"])

    for _, row in ordered_df.iterrows():
        seq_id = str(row["sequence_id"])
        hands: List[Dict[str, Any]] = []
        for slot in (0, 1):
            hd = row.get(f"hand{slot}_handedness")
            if pd.isna(hd) or not str(hd).strip():
                continue
            pts = []
            valid_hand = True
            for lm in range(LANDMARKS_PER_HAND):
                x = row.get(f"hand{slot}_lm{lm}_x")
                y = row.get(f"hand{slot}_lm{lm}_y")
                z = row.get(f"hand{slot}_lm{lm}_z")
                if pd.isna(x) or pd.isna(y) or pd.isna(z):
                    valid_hand = False
                    break
                pts.append({"x": float(x), "y": float(y), "z": float(z)})
            if valid_hand:
                hands.append(
                    {
                        "slotIndex": slot,
                        "handedness": str(hd).strip(),
                        "detectionScore": float(row.get(f"hand{slot}_score", 1.0) or 1.0),
                        "visibilityScore": float(row.get(f"hand{slot}_visibility", 1.0) or 1.0),
                        "landmarks": pts,
                    }
                )
        if not hands:
            continue

        frame_obj = {
            "frameIndex": int(row["frame_index"]),
            "timestamp": float(row["timestamp"]),
            "relativeTimeMs": float(row.get("relative_time_ms", 0.0)),
            "hands": hands,
        }
        if seq_id not in sequences_map:
            sequences_map[seq_id] = {
                "sequenceId": seq_id,
                "label": str(row["label"]).strip(),
                "verificationStatus": str(row.get("verification_status", "unverified")).strip(),
                "signerId": str(row.get("signer_id", "signer_01")).strip(),
                "frames": [],
            }
        sequences_map[seq_id]["frames"].append(frame_obj)

    return list(sequences_map.values())


def load_dataset(
    dataset_path: str | Path,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    verified_only: bool = False,
    min_samples_per_class: int = 2,
) -> PreparedSequenceDataset:
    """Load SignSpeak v2 JSON or CSV export and build canonical padded tensors."""
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
        raw_sequences = _csv_dataframe_to_sequences(df)
    else:
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, dict) and "sequences" in payload:
            raw_sequences = payload["sequences"]
        elif isinstance(payload, list):
            raw_sequences = payload
        else:
            raise ValueError(
                "Unsupported JSON schema. Expected SignSpeak v2 export with 'sequences' array."
            )

    filtered: List[Dict[str, Any]] = []
    for seq in raw_sequences:
        label = str(seq.get("label", "")).strip()
        if not label:
            continue
        if verified_only and seq.get("verificationStatus") != "verified":
            continue
        frames = seq.get("frames", [])
        if not frames:
            continue
        filtered.append(seq)

    if not filtered:
        raise ValueError(
            "No usable sequences found in dataset (check --verified-only filter or record samples first)."
        )

    # Filter out ultra-rare classes below min_samples_per_class so splits remain valid
    counts = pd.Series([str(s["label"]).strip() for s in filtered]).value_counts()
    valid_labels = set(counts[counts >= min_samples_per_class].index.tolist())
    filtered = [s for s in filtered if str(s["label"]).strip() in valid_labels]
    if len(valid_labels) < 2:
        raise ValueError(
            f"At least 2 distinct sign classes with >= {min_samples_per_class} sequences each are required for training."
        )

    label_names = sorted(valid_labels)
    label_to_idx = {name: i for i, name in enumerate(label_names)}

    X_list: List[np.ndarray] = []
    y_list: List[int] = []
    signer_list: List[str] = []
    seq_id_list: List[str] = []
    ver_list: List[str] = []
    frame_cnt_list: List[int] = []

    for seq in filtered:
        frame_vecs = [
            extract_canonical_feature_vector(frame.get("hands", []))
            for frame in seq["frames"]
        ]
        padded = pad_sequence_features(frame_vecs, max_seq_len=max_seq_len)
        X_list.append(padded)
        y_list.append(label_to_idx[str(seq["label"]).strip()])
        signer_list.append(str(seq.get("signerId", "unknown_signer")).strip() or "unknown_signer")
        seq_id_list.append(str(seq.get("sequenceId", seq.get("id", "seq"))))
        ver_list.append(str(seq.get("verificationStatus", "unverified")))
        frame_cnt_list.append(len(seq["frames"]))

    return PreparedSequenceDataset(
        X_seq=np.stack(X_list, axis=0).astype(np.float32),
        y=np.array(y_list, dtype=np.int32),
        label_names=label_names,
        signer_ids=np.array(signer_list),
        sequence_ids=np.array(seq_id_list),
        verification_statuses=np.array(ver_list),
        frame_counts=np.array(frame_cnt_list, dtype=np.int32),
    )


def build_static_features(X_seq: np.ndarray, mode: str = "mean_active") -> np.ndarray:
    """Collapse padded (N, T, 128) sequences into (N, 128) frame feature vectors for static baseline."""
    if mode == "middle_frame":
        out = np.zeros((X_seq.shape[0], X_seq.shape[2]), dtype=np.float32)
        for i in range(X_seq.shape[0]):
            active = np.where((X_seq[i, :, 126] > 0.5) | (X_seq[i, :, 127] > 0.5))[0]
            mid = active[len(active) // 2] if len(active) > 0 else 0
            out[i] = X_seq[i, mid]
        return out

    # Default: mean over active (non-padded) frames
    out = np.zeros((X_seq.shape[0], X_seq.shape[2]), dtype=np.float32)
    for i in range(X_seq.shape[0]):
        active = (X_seq[i, :, 126] > 0.5) | (X_seq[i, :, 127] > 0.5)
        if np.any(active):
            out[i] = np.mean(X_seq[i, active], axis=0)
        else:
            out[i] = X_seq[i, 0]
    return out


def split_dataset_signer_aware(
    dataset: PreparedSequenceDataset,
    test_size: float = 0.2,
    val_size: float = 0.15,
    random_state: int = 42,
) -> DatasetSplits:
    """Create signer-independent splits when >= 3 distinct signers exist; otherwise stratified fallback."""
    X = dataset.X_seq
    y = dataset.y
    groups = dataset.signer_ids
    unique_signers = sorted(set(groups.tolist()))

    if len(unique_signers) >= 3:
        gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_val_idx, test_idx = next(gss_test.split(X, y, groups))

        rel_val = val_size / max(1e-6, 1.0 - test_size)
        sub_groups = groups[train_val_idx]
        if len(set(sub_groups.tolist())) >= 2:
            gss_val = GroupShuffleSplit(n_splits=1, test_size=rel_val, random_state=random_state)
            tr_sub, va_sub = next(gss_val.split(X[train_val_idx], y[train_val_idx], sub_groups))
            train_idx = train_val_idx[tr_sub]
            val_idx = train_val_idx[va_sub]
            return DatasetSplits(
                X_train=X[train_idx],
                y_train=y[train_idx],
                X_val=X[val_idx],
                y_val=y[val_idx],
                X_test=X[test_idx],
                y_test=y[test_idx],
                train_signers=sorted(set(groups[train_idx].tolist())),
                val_signers=sorted(set(groups[val_idx].tolist())),
                test_signers=sorted(set(groups[test_idx].tolist())),
                signer_independent=True,
                split_note="True signer-independent GroupShuffleSplit across train/val/test.",
            )

    # Stratified sequence-level split fallback (clearly marked non-signer-independent)
    stratify_y = y if np.min(np.bincount(y)) >= 2 else None
    X_tv, X_test, y_tv, y_test, s_tv, s_test = train_test_split(
        X, y, groups, test_size=test_size, random_state=random_state, stratify=stratify_y
    )
    rel_val = val_size / max(1e-6, 1.0 - test_size)
    stratify_tv = y_tv if np.min(np.bincount(y_tv)) >= 2 else None
    X_train, X_val, y_train, y_val, s_train, s_val = train_test_split(
        X_tv, y_tv, s_tv, test_size=rel_val, random_state=random_state, stratify=stratify_tv
    )
    return DatasetSplits(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        train_signers=sorted(set(s_train.tolist())),
        val_signers=sorted(set(s_val.tolist())),
        test_signers=sorted(set(s_test.tolist())),
        signer_independent=False,
        split_note=(
            f"Only {len(unique_signers)} signer(s) present; fell back to sequence-level stratified split. "
            "Collect from >= 3 signers for signer-independent testing."
        ),
    )


def compute_balanced_class_weights(y_train: np.ndarray, num_classes: int) -> Dict[int, float]:
    """Compute balanced class weights safely for training folds."""
    classes = np.arange(num_classes)
    present = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=present, y=y_train)
    weight_map = {int(c): 1.0 for c in classes}
    for cls_id, w in zip(present, weights):
        weight_map[int(cls_id)] = float(round(float(w), 4))
    return weight_map


def oversample_minority_classes(
    X_train: np.ndarray, y_train: np.ndarray, random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """Optional training-only random oversampling to balance rare classes."""
    rng = np.random.default_rng(random_state)
    unique_classes, counts = np.unique(y_train, return_counts=True)
    max_count = int(np.max(counts))
    X_parts = [X_train]
    y_parts = [y_train]
    for cls_id, cnt in zip(unique_classes, counts):
        deficit = max_count - int(cnt)
        if deficit > 0:
            cls_indices = np.where(y_train == cls_id)[0]
            sampled = rng.choice(cls_indices, size=deficit, replace=True)
            X_parts.append(X_train[sampled])
            y_parts.append(y_train[sampled])
    return np.concatenate(X_parts, axis=0), np.concatenate(y_parts, axis=0)
