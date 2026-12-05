"""Canonical SignSpeak India ISL & Hand-Action landmark preprocessing & splitting.

Matches `/src/services/dataset/LandmarkNormalizer.ts` and
`/src/services/dataset/LandmarkValidator.ts` identically so training features,
temporal padding masks, semantic validation, and browser TF.js inputs share
exact invariants.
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
WRIST_TRAJECTORY_DIM = 6  # [leftDx, leftDy, leftDz, rightDx, rightDy, rightDz]
PRESENCE_MASK_DIM = 2  # [leftPresent, rightPresent]
LEGACY_DUAL_HAND_FEATURE_DIM = FEATURES_PER_HAND * 2 + PRESENCE_MASK_DIM  # 128
DUAL_HAND_FEATURE_DIM = (
    FEATURES_PER_HAND * 2 + WRIST_TRAJECTORY_DIM + PRESENCE_MASK_DIM
)  # 134
DEFAULT_MAX_SEQ_LEN = 30

MIN_IMAGE_COORD_TOLERANCE = -0.25
MAX_IMAGE_COORD_TOLERANCE = 1.25
VALID_CATEGORIES = {"ISL_SIGN", "HAND_ACTION"}
VALID_HANDEDNESS = {"Left", "Right", "Unknown"}
DISALLOWED_SHARED_SIGNER_IDS = {
    "signer_01",
    "default",
    "unknown",
    "test",
    "legacy-signer",
    "anon",
    "anonymous",
    "user",
    "guest",
}


@dataclass
class PreparedSequenceDataset:
    X_seq: np.ndarray  # (N, max_seq_len, 134) float32
    y: np.ndarray  # (N,) int32 class index
    label_names: List[str]
    categories: np.ndarray  # (N,) str ('ISL_SIGN' | 'HAND_ACTION')
    signer_ids: np.ndarray  # (N,) str
    sequence_ids: np.ndarray  # (N,) str
    verification_statuses: np.ndarray  # (N,) str
    frame_validity_mask: np.ndarray  # (N, max_seq_len) uint8 (1=valid, 0=padded)
    valid_frame_count: np.ndarray  # (N,) int32
    original_frame_count: np.ndarray  # (N,) int32
    original_sequence_duration: np.ndarray  # (N,) float32 ms


@dataclass
class DatasetSplits:
    X_train: np.ndarray
    y_train: np.ndarray
    mask_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    mask_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    mask_test: np.ndarray
    train_signers: List[str]
    val_signers: List[str]
    test_signers: List[str]
    signer_independent: bool
    split_note: str


def is_valid_landmark_point(pt: Any) -> bool:
    """Semantic validation matching `LandmarkValidator.ts`:
    - x, y, z must all be finite floats
    - x and y are normalized image coordinates within [-0.25, 1.25]
    - z is relative depth checked strictly for finiteness (not clamped to x/y bounds)
    """
    if not isinstance(pt, dict):
        return False
    try:
        x = float(pt["x"])
        y = float(pt["y"])
        z = float(pt["z"])
    except (KeyError, TypeError, ValueError):
        return False

    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        return False
    if (
        x < MIN_IMAGE_COORD_TOLERANCE
        or x > MAX_IMAGE_COORD_TOLERANCE
        or y < MIN_IMAGE_COORD_TOLERANCE
        or y > MAX_IMAGE_COORD_TOLERANCE
    ):
        return False
    return True


def assign_canonical_hand_slots(
    hands: Sequence[Dict[str, Any]],
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Deterministically assigns 1 or 2 hands into canonical (Left, Right) slots."""
    if not hands:
        return None, None
    if len(hands) == 1:
        single = hands[0]
        if single.get("handedness") == "Right":
            return None, single
        return single, None

    def _sort_key(hand: Dict[str, Any]) -> Tuple[int, float]:
        hd = hand.get("handedness", "Unknown")
        rank = 0 if hd == "Left" else (1 if hd == "Right" else 2)
        lms = hand.get("landmarks", [])
        wrist_x = float(lms[0]["x"]) if lms else 0.0
        return (rank, wrist_x)

    sorted_hands = sorted(list(hands[:2]), key=_sort_key)
    return sorted_hands[0], sorted_hands[1]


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


def extract_canonical_feature_vector(
    hands: Sequence[Dict[str, Any]],
    left_anchor: Optional[Tuple[float, float, float]] = None,
    right_anchor: Optional[Tuple[float, float, float]] = None,
    feature_dim: int = DUAL_HAND_FEATURE_DIM,
) -> np.ndarray:
    """Convert 1 or 2 detected hands into a canonical 134-dim (or legacy 128-dim) vector.

    134-dim Layout:
      [0..62]    -> Left hand local normalized (21 x 3)
      [63..125]  -> Right hand local normalized (21 x 3)
      [126..128] -> Left wrist trajectory relative to sequence anchor (dx, dy, dz)
      [129..131] -> Right wrist trajectory relative to sequence anchor (dx, dy, dz)
      [132]      -> Left/Slot-0 presence flag (1.0 or 0.0)
      [133]      -> Right/Slot-1 presence flag (1.0 or 0.0)
    """
    target_dim = (
        LEGACY_DUAL_HAND_FEATURE_DIM
        if feature_dim == LEGACY_DUAL_HAND_FEATURE_DIM
        else DUAL_HAND_FEATURE_DIM
    )
    vec = np.zeros((target_dim,), dtype=np.float32)
    if not hands:
        return vec

    left_hand, right_hand = assign_canonical_hand_slots(hands)

    if left_hand is not None:
        lms = left_hand.get("landmarks", [])
        norm_left = normalize_single_hand_landmarks(lms)
        if norm_left.shape == (LANDMARKS_PER_HAND, 3):
            vec[0:FEATURES_PER_HAND] = norm_left.reshape(-1)
            if target_dim == DUAL_HAND_FEATURE_DIM:
                wx, wy, wz = float(lms[0]["x"]), float(lms[0]["y"]), float(lms[0]["z"])
                ax, ay, az = left_anchor if left_anchor is not None else (wx, wy, wz)
                vec[126] = round(wx - ax, 6)
                vec[127] = round(wy - ay, 6)
                vec[128] = round(wz - az, 6)
                vec[132] = 1.0
            else:
                vec[126] = 1.0

    if right_hand is not None:
        lms = right_hand.get("landmarks", [])
        norm_right = normalize_single_hand_landmarks(lms)
        if norm_right.shape == (LANDMARKS_PER_HAND, 3):
            vec[FEATURES_PER_HAND : FEATURES_PER_HAND * 2] = norm_right.reshape(-1)
            if target_dim == DUAL_HAND_FEATURE_DIM:
                wx, wy, wz = float(lms[0]["x"]), float(lms[0]["y"]), float(lms[0]["z"])
                ax, ay, az = right_anchor if right_anchor is not None else (wx, wy, wz)
                vec[129] = round(wx - ax, 6)
                vec[130] = round(wy - ay, 6)
                vec[131] = round(wz - az, 6)
                vec[133] = 1.0
            else:
                vec[127] = 1.0

    return vec


def compute_uniform_resample_indices(source_len: int, target_len: int = DEFAULT_MAX_SEQ_LEN) -> List[int]:
    """Exact deterministic uniform resampling indices matching TypeScript integer floor math."""
    if source_len <= 0 or target_len <= 0:
        return []
    if target_len == 1:
        return [0]
    denom = target_len - 1
    span = source_len - 1
    return [min(source_len - 1, (t * span) // denom) for t in range(target_len)]


def normalize_sequence_to_window(
    frames: Sequence[Dict[str, Any]],
    timestamps: Optional[Sequence[float]] = None,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    feature_dim: int = DUAL_HAND_FEATURE_DIM,
) -> Dict[str, Any]:
    """Normalize variable-length sequence into fixed 30-frame (max_seq_len, 134) tensor
    with explicit padding metadata (`frame_validity_mask`, `valid_frame_count`,
    `original_frame_count`, `original_sequence_duration`).
    """
    target_dim = (
        LEGACY_DUAL_HAND_FEATURE_DIM
        if feature_dim == LEGACY_DUAL_HAND_FEATURE_DIM
        else DUAL_HAND_FEATURE_DIM
    )
    original_frame_count = len(frames)
    ts_list = (
        list(timestamps)
        if timestamps is not None
        else [float(f.get("timestamp", 0.0)) for f in frames]
    )
    original_sequence_duration = (
        float(max(0, round(ts_list[-1] - ts_list[0]))) if len(ts_list) >= 2 else 0.0
    )

    out = np.zeros((max_seq_len, target_dim), dtype=np.float32)
    mask = np.zeros((max_seq_len,), dtype=np.uint8)

    if original_frame_count == 0:
        return {
            "features": out,
            "frame_validity_mask": mask,
            "valid_frame_count": 0,
            "original_frame_count": 0,
            "original_sequence_duration": original_sequence_duration,
        }

    if original_frame_count <= max_seq_len:
        selected = list(frames)
    else:
        indices = compute_uniform_resample_indices(original_frame_count, max_seq_len)
        selected = [frames[idx] for idx in indices]

    valid_frame_count = len(selected)

    left_anchor: Optional[Tuple[float, float, float]] = None
    right_anchor: Optional[Tuple[float, float, float]] = None
    for frame in selected:
        lh, rh = assign_canonical_hand_slots(frame.get("hands", []))
        if left_anchor is None and lh is not None and lh.get("landmarks"):
            p0 = lh["landmarks"][0]
            left_anchor = (float(p0["x"]), float(p0["y"]), float(p0["z"]))
        if right_anchor is None and rh is not None and rh.get("landmarks"):
            p0 = rh["landmarks"][0]
            right_anchor = (float(p0["x"]), float(p0["y"]), float(p0["z"]))
        if left_anchor is not None and right_anchor is not None:
            break

    for t, frame in enumerate(selected):
        mask[t] = 1
        out[t] = extract_canonical_feature_vector(
            frame.get("hands", []),
            left_anchor=left_anchor,
            right_anchor=right_anchor,
            feature_dim=target_dim,
        )

    return {
        "features": out,
        "frame_validity_mask": mask,
        "valid_frame_count": valid_frame_count,
        "original_frame_count": original_frame_count,
        "original_sequence_duration": original_sequence_duration,
    }


def _csv_dataframe_to_sequences(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Reconstruct unified v2/v3 sequence dictionaries from SignSpeak CSV export."""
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
                pt = {"x": float(x), "y": float(y), "z": float(z)}
                if not is_valid_landmark_point(pt):
                    valid_hand = False
                    break
                pts.append(pt)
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
            raw_cat = str(row.get("category", "ISL_SIGN")).strip()
            cat = raw_cat if raw_cat in VALID_CATEGORIES else "ISL_SIGN"
            sequences_map[seq_id] = {
                "sequenceId": seq_id,
                "category": cat,
                "label": str(row["label"]).strip(),
                "verificationStatus": str(row.get("verification_status", "unverified")).strip(),
                "signerId": str(row.get("signer_id", "")).strip(),
                "frames": [],
            }
        sequences_map[seq_id]["frames"].append(frame_obj)

    return list(sequences_map.values())


def _is_valid_sequence_frames(frames: Sequence[Dict[str, Any]]) -> bool:
    if not frames:
        return False
    for frame in frames:
        ts = frame.get("timestamp")
        if not isinstance(ts, (int, float)) or not math.isfinite(float(ts)):
            return False
        hands = frame.get("hands", [])
        if not hands or len(hands) > 2:
            return False
        for hand in hands:
            if hand.get("handedness") not in VALID_HANDEDNESS:
                return False
            lms = hand.get("landmarks", [])
            if len(lms) != LANDMARKS_PER_HAND:
                return False
            if not all(is_valid_landmark_point(pt) for pt in lms):
                return False
    return True


def load_dataset(
    dataset_path: str | Path,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    verified_only: bool = False,
    min_samples_per_class: int = 2,
    category: Optional[str] = None,
) -> PreparedSequenceDataset:
    """Load SignSpeak v2/v3 JSON or CSV export and build canonical 30-frame masked tensors."""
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
                "Unsupported JSON schema. Expected SignSpeak v2/v3 export with 'sequences' array."
            )

    cat_filter = None if (category is None or category.upper() == "ALL") else category.upper()
    if cat_filter is not None and cat_filter not in VALID_CATEGORIES:
        raise ValueError(f"Unsupported category filter: {category}")

    filtered: List[Dict[str, Any]] = []
    seen_seq_ids = set()
    for seq in raw_sequences:
        seq_id = str(seq.get("sequenceId", seq.get("id", ""))).strip()
        if not seq_id or seq_id in seen_seq_ids:
            continue
        seq_cat = str(seq.get("category") or "ISL_SIGN").strip().upper()
        if seq_cat not in VALID_CATEGORIES:
            seq_cat = "ISL_SIGN"
        if cat_filter is not None and seq_cat != cat_filter:
            continue

        label = str(seq.get("label", "")).strip()
        if not label:
            continue
        if verified_only and seq.get("verificationStatus") != "verified":
            continue
        frames = seq.get("frames", [])
        if not _is_valid_sequence_frames(frames):
            continue

        seen_seq_ids.add(seq_id)
        seq_copy = dict(seq)
        seq_copy["category"] = seq_cat
        filtered.append(seq_copy)

    if not filtered:
        raise ValueError(
            "No usable sequences found in dataset (check category / --verified-only filters)."
        )

    counts = pd.Series([str(s["label"]).strip() for s in filtered]).value_counts()
    valid_labels = set(counts[counts >= min_samples_per_class].index.tolist())
    filtered = [s for s in filtered if str(s["label"]).strip() in valid_labels]
    if len(valid_labels) < 2:
        raise ValueError(
            f"At least 2 distinct sign classes with >= {min_samples_per_class} sequences each are required."
        )

    label_names = sorted(valid_labels)
    label_to_idx = {name: i for i, name in enumerate(label_names)}

    X_list: List[np.ndarray] = []
    y_list: List[int] = []
    cat_list: List[str] = []
    signer_list: List[str] = []
    seq_id_list: List[str] = []
    ver_list: List[str] = []
    mask_list: List[np.ndarray] = []
    valid_cnt_list: List[int] = []
    orig_cnt_list: List[int] = []
    orig_dur_list: List[float] = []

    for seq in filtered:
        ts = seq.get("timestamps")
        norm = normalize_sequence_to_window(
            seq["frames"],
            timestamps=ts,
            max_seq_len=max_seq_len,
            feature_dim=DUAL_HAND_FEATURE_DIM,
        )
        X_list.append(norm["features"])
        mask_list.append(norm["frame_validity_mask"])
        valid_cnt_list.append(int(norm["valid_frame_count"]))
        orig_cnt_list.append(int(seq.get("originalFrameCount", norm["original_frame_count"])))
        orig_dur_list.append(
            float(seq.get("originalSequenceDuration", norm["original_sequence_duration"]))
        )
        y_list.append(label_to_idx[str(seq["label"]).strip()])
        cat_list.append(seq["category"])
        signer_raw = str(seq.get("signerId", "")).strip()
        signer_list.append(signer_raw if signer_raw else f"missing_signer_{seq.get('sequenceId', 'x')}")
        seq_id_list.append(str(seq.get("sequenceId", seq.get("id", "seq"))))
        ver_list.append(str(seq.get("verificationStatus", "unverified")))

    return PreparedSequenceDataset(
        X_seq=np.stack(X_list, axis=0).astype(np.float32),
        y=np.array(y_list, dtype=np.int32),
        label_names=label_names,
        categories=np.array(cat_list),
        signer_ids=np.array(signer_list),
        sequence_ids=np.array(seq_id_list),
        verification_statuses=np.array(ver_list),
        frame_validity_mask=np.stack(mask_list, axis=0).astype(np.uint8),
        valid_frame_count=np.array(valid_cnt_list, dtype=np.int32),
        original_frame_count=np.array(orig_cnt_list, dtype=np.int32),
        original_sequence_duration=np.array(orig_dur_list, dtype=np.float32),
    )


def build_static_features(
    X_seq: np.ndarray,
    frame_validity_mask: Optional[np.ndarray] = None,
    mode: str = "mean_active",
) -> np.ndarray:
    """Collapse (N, T, 134) sequences into (N, 134) static feature vectors, strictly excluding padded frames."""
    left_idx = 132 if X_seq.shape[2] >= DUAL_HAND_FEATURE_DIM else 126
    right_idx = 133 if X_seq.shape[2] >= DUAL_HAND_FEATURE_DIM else 127

    out = np.zeros((X_seq.shape[0], X_seq.shape[2]), dtype=np.float32)
    for i in range(X_seq.shape[0]):
        hand_active = (X_seq[i, :, left_idx] > 0.5) | (X_seq[i, :, right_idx] > 0.5)
        if frame_validity_mask is not None:
            active_bool = hand_active & (frame_validity_mask[i] > 0)
        else:
            active_bool = hand_active

        if mode == "middle_frame":
            active_indices = np.where(active_bool)[0]
            mid = active_indices[len(active_indices) // 2] if len(active_indices) > 0 else 0
            out[i] = X_seq[i, mid]
        else:
            if np.any(active_bool):
                out[i] = np.mean(X_seq[i, active_bool], axis=0)
            else:
                out[i] = X_seq[i, 0]
    return out


def split_dataset_signer_aware(
    dataset: PreparedSequenceDataset,
    test_size: float = 0.2,
    val_size: float = 0.15,
    random_state: int = 42,
) -> DatasetSplits:
    """Create strict signer-independent train/val/test splits when >= 3 distinct non-placeholder signers exist."""
    X = dataset.X_seq
    y = dataset.y
    masks = dataset.frame_validity_mask
    groups = dataset.signer_ids
    unique_signers = sorted(set(groups.tolist()))
    valid_distinct_signers = [
        s
        for s in unique_signers
        if s.strip()
        and s.strip().lower() not in DISALLOWED_SHARED_SIGNER_IDS
        and not s.startswith("missing_signer_")
    ]

    if len(valid_distinct_signers) >= 3 and len(valid_distinct_signers) == len(unique_signers):
        gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_val_idx, test_idx = next(gss_test.split(X, y, groups))

        rel_val = val_size / max(1e-6, 1.0 - test_size)
        sub_groups = groups[train_val_idx]
        if len(set(sub_groups.tolist())) >= 2:
            gss_val = GroupShuffleSplit(n_splits=1, test_size=rel_val, random_state=random_state)
            tr_sub, va_sub = next(gss_val.split(X[train_val_idx], y[train_val_idx], sub_groups))
            train_idx = train_val_idx[tr_sub]
            val_idx = train_val_idx[va_sub]

            train_signers = sorted(set(groups[train_idx].tolist()))
            val_signers = sorted(set(groups[val_idx].tolist()))
            test_signers = sorted(set(groups[test_idx].tolist()))
            zero_overlap = (
                set(train_signers).isdisjoint(val_signers)
                and set(train_signers).isdisjoint(test_signers)
                and set(val_signers).isdisjoint(test_signers)
            )
            if zero_overlap and len(set(y[test_idx].tolist())) >= 2:
                return DatasetSplits(
                    X_train=X[train_idx],
                    y_train=y[train_idx],
                    mask_train=masks[train_idx],
                    X_val=X[val_idx],
                    y_val=y[val_idx],
                    mask_val=masks[val_idx],
                    X_test=X[test_idx],
                    y_test=y[test_idx],
                    mask_test=masks[test_idx],
                    train_signers=train_signers,
                    val_signers=val_signers,
                    test_signers=test_signers,
                    signer_independent=True,
                    split_note=(
                        f"True signer-independent GroupShuffleSplit across {len(valid_distinct_signers)} distinct signers "
                        "(zero signer overlap between train/val/test)."
                    ),
                )

    stratify_y = y if np.min(np.bincount(y)) >= 2 else None
    X_tv, X_test, y_tv, y_test, m_tv, m_test, s_tv, s_test = train_test_split(
        X,
        y,
        masks,
        groups,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_y,
    )
    rel_val = val_size / max(1e-6, 1.0 - test_size)
    stratify_tv = y_tv if np.min(np.bincount(y_tv)) >= 2 else None
    X_train, X_val, y_train, y_val, m_train, m_val, s_train, s_val = train_test_split(
        X_tv,
        y_tv,
        m_tv,
        s_tv,
        test_size=rel_val,
        random_state=random_state,
        stratify=stratify_tv,
    )
    return DatasetSplits(
        X_train=X_train,
        y_train=y_train,
        mask_train=m_train,
        X_val=X_val,
        y_val=y_val,
        mask_val=m_val,
        X_test=X_test,
        y_test=y_test,
        mask_test=m_test,
        train_signers=sorted(set(s_train.tolist())),
        val_signers=sorted(set(s_val.tolist())),
        test_signers=sorted(set(s_test.tolist())),
        signer_independent=False,
        split_note=(
            f"Not signer-independent ({len(valid_distinct_signers)} valid distinct signer(s) present); "
            "used sequence-level fallback split. Collect from >= 3 distinct non-placeholder signers for signer-independent claims."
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
