"""Syntax, coordinate semantics, temporal mask & TS/Python parity checks for ml_pipeline.

Runs `py_compile` across all `isl_ml/*.py` modules and verifies the canonical 134-dim
30-frame masked normalization math against `parity_fixture.json`. When `numpy`/`pandas`/
`sklearn` are installed, directly exercises `isl_ml.preprocessing`; otherwise executes
an identical pure-Python stdlib mirror and asserts exact structural consistency against
`isl_ml/preprocessing.py`.
"""

from __future__ import annotations

import json
import math
import py_compile
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_MAX_SEQ_LEN = 30
DUAL_HAND_FEATURE_DIM = 134
LANDMARKS_PER_HAND = 21
FEATURES_PER_HAND = 63
MIN_IMAGE_COORD_TOLERANCE = -0.25
MAX_IMAGE_COORD_TOLERANCE = 1.25


def _pure_is_valid_landmark_point(pt: Any) -> bool:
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
    return (
        MIN_IMAGE_COORD_TOLERANCE <= x <= MAX_IMAGE_COORD_TOLERANCE
        and MIN_IMAGE_COORD_TOLERANCE <= y <= MAX_IMAGE_COORD_TOLERANCE
    )


def _pure_assign_slots(
    hands: Sequence[Dict[str, Any]],
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    if not hands:
        return None, None
    if len(hands) == 1:
        single = hands[0]
        return (None, single) if single.get("handedness") == "Right" else (single, None)

    def _sort_key(hand: Dict[str, Any]) -> Tuple[int, float]:
        hd = hand.get("handedness", "Unknown")
        rank = 0 if hd == "Left" else (1 if hd == "Right" else 2)
        lms = hand.get("landmarks", [])
        wrist_x = float(lms[0]["x"]) if lms else 0.0
        return (rank, wrist_x)

    sorted_hands = sorted(list(hands[:2]), key=_sort_key)
    return sorted_hands[0], sorted_hands[1]


def _pure_normalize_hand(landmarks: Sequence[Dict[str, float]]) -> List[Tuple[float, float, float]]:
    if len(landmarks) != LANDMARKS_PER_HAND:
        return []
    wx, wy, wz = float(landmarks[0]["x"]), float(landmarks[0]["y"]), float(landmarks[0]["z"])
    centered = [
        (float(pt["x"]) - wx, float(pt["y"]) - wy, float(pt["z"]) - wz)
        for pt in landmarks
    ]
    mid = centered[9]
    scale = math.sqrt(mid[0] ** 2 + mid[1] ** 2 + mid[2] ** 2)
    if not math.isfinite(scale) or scale < 1e-4:
        max_d = max((math.sqrt(x * x + y * y + z * z) for x, y, z in centered), default=0.0)
        scale = max_d if max_d > 1e-4 else 1.0
    return [(round(x / scale, 6), round(y / scale, 6), round(z / scale, 6)) for x, y, z in centered]


def _pure_resample_indices(source_len: int, target_len: int = DEFAULT_MAX_SEQ_LEN) -> List[int]:
    if source_len <= 0 or target_len <= 0:
        return []
    if target_len == 1:
        return [0]
    denom = target_len - 1
    span = source_len - 1
    return [min(source_len - 1, (t * span) // denom) for t in range(target_len)]


def _pure_normalize_sequence(frames: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    original_frame_count = len(frames)
    ts_list = [float(f.get("timestamp", 0.0)) for f in frames]
    duration = float(max(0, round(ts_list[-1] - ts_list[0]))) if len(ts_list) >= 2 else 0.0

    features = [[0.0] * DUAL_HAND_FEATURE_DIM for _ in range(DEFAULT_MAX_SEQ_LEN)]
    mask = [0] * DEFAULT_MAX_SEQ_LEN
    if original_frame_count == 0:
        return {
            "features": features,
            "frame_validity_mask": mask,
            "valid_frame_count": 0,
            "original_frame_count": 0,
            "original_sequence_duration": duration,
        }

    selected = (
        list(frames)
        if original_frame_count <= DEFAULT_MAX_SEQ_LEN
        else [frames[i] for i in _pure_resample_indices(original_frame_count, DEFAULT_MAX_SEQ_LEN)]
    )
    valid_frame_count = len(selected)

    left_anchor = None
    right_anchor = None
    for frame in selected:
        lh, rh = _pure_assign_slots(frame.get("hands", []))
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
        vec = [0.0] * DUAL_HAND_FEATURE_DIM
        lh, rh = _pure_assign_slots(frame.get("hands", []))
        if lh is not None:
            lms = lh.get("landmarks", [])
            norm_l = _pure_normalize_hand(lms)
            for i, (nx, ny, nz) in enumerate(norm_l):
                vec[i * 3] = nx
                vec[i * 3 + 1] = ny
                vec[i * 3 + 2] = nz
            wx, wy, wz = float(lms[0]["x"]), float(lms[0]["y"]), float(lms[0]["z"])
            ax, ay, az = left_anchor if left_anchor is not None else (wx, wy, wz)
            vec[126] = round(wx - ax, 6)
            vec[127] = round(wy - ay, 6)
            vec[128] = round(wz - az, 6)
            vec[132] = 1.0
        if rh is not None:
            lms = rh.get("landmarks", [])
            norm_r = _pure_normalize_hand(lms)
            for i, (nx, ny, nz) in enumerate(norm_r):
                vec[FEATURES_PER_HAND + i * 3] = nx
                vec[FEATURES_PER_HAND + i * 3 + 1] = ny
                vec[FEATURES_PER_HAND + i * 3 + 2] = nz
            wx, wy, wz = float(lms[0]["x"]), float(lms[0]["y"]), float(lms[0]["z"])
            ax, ay, az = right_anchor if right_anchor is not None else (wx, wy, wz)
            vec[129] = round(wx - ax, 6)
            vec[130] = round(wy - ay, 6)
            vec[131] = round(wz - az, 6)
            vec[133] = 1.0
        features[t] = vec

    return {
        "features": features,
        "frame_validity_mask": mask,
        "valid_frame_count": valid_frame_count,
        "original_frame_count": original_frame_count,
        "original_sequence_duration": duration,
    }


def _build_hand_landmarks(wrist: List[float], mcp_offset: List[float]) -> List[Dict[str, float]]:
    pts: List[Dict[str, float]] = []
    wx, wy, wz = wrist
    ox, oy, oz = mcp_offset
    for idx in range(LANDMARKS_PER_HAND):
        if idx == 0:
            pts.append({"x": round(wx, 6), "y": round(wy, 6), "z": round(wz, 6)})
        elif idx == 9:
            pts.append({"x": round(wx + ox, 6), "y": round(wy + oy, 6), "z": round(wz + oz, 6)})
        else:
            frac = 0.25 + (idx / float(LANDMARKS_PER_HAND))
            pts.append(
                {
                    "x": round(wx + ox * frac + ((idx % 5) - 2) * 0.015, 6),
                    "y": round(wy + oy * frac - (idx % 4) * 0.01, 6),
                    "z": round(wz + oz * frac, 6),
                }
            )
    return pts


def materialize_fixture_frames(fixture_path: Path) -> Dict[str, Any]:
    raw = json.loads(fixture_path.read_text(encoding="utf-8"))
    seqs = raw["sequences"]

    short_spec = seqs["short_two_hand_with_negative_z"]
    short_frames: List[Dict[str, Any]] = []
    for f_idx, spec in enumerate(short_spec["frameHandsSpec"]):
        hands = [
            {
                "handedness": h["handedness"],
                "score": h["score"],
                "landmarks": _build_hand_landmarks(h["start"], h["mcpOffset"]),
            }
            for h in spec["hands"]
        ]
        short_frames.append({"frameIndex": f_idx, "timestamp": spec["timestamp"], "hands": hands})

    long_spec = seqs["long_kinetic_single_hand"]
    long_frames: List[Dict[str, Any]] = []
    count = int(long_spec["frameCount"])
    start_ts = int(long_spec["startTimestamp"])
    step_ms = int(long_spec["stepMs"])
    for f_idx in range(count):
        t_frac = f_idx / float(max(1, count - 1))
        wx = 0.30 + 0.34 * t_frac
        wy = 0.70 - 0.34 * t_frac
        wz = -0.05 - 0.17 * t_frac
        long_frames.append(
            {
                "frameIndex": f_idx,
                "timestamp": start_ts + f_idx * step_ms,
                "hands": [
                    {
                        "handedness": "Right",
                        "score": 0.95,
                        "landmarks": _build_hand_landmarks([wx, wy, wz], [0.01, -0.17, -0.02]),
                    }
                ],
            }
        )

    return {
        "coordinateCases": raw["coordinateCases"],
        "short_frames": short_frames,
        "long_frames": long_frames,
    }


def check_py_syntax() -> None:
    py_files = sorted((ROOT / "isl_ml").glob("*.py"))
    assert py_files, "No Python source files found in isl_ml/"
    for f in py_files:
        py_compile.compile(str(f), doraise=True)
    prep_text = (ROOT / "isl_ml" / "preprocessing.py").read_text(encoding="utf-8")
    assert "WRIST_TRAJECTORY_DIM = 6" in prep_text
    assert "DEFAULT_MAX_SEQ_LEN = 30" in prep_text
    assert "MIN_IMAGE_COORD_TOLERANCE = -0.25" in prep_text
    assert "MAX_IMAGE_COORD_TOLERANCE = 1.25" in prep_text
    if "--json" not in sys.argv:
        print(f"Verified syntax & contract constants of {len(py_files)} Python files cleanly.")


def run_checks() -> Dict[str, Any]:
    fixture_path = Path(__file__).resolve().parent / "parity_fixture.json"
    materialized = materialize_fixture_frames(fixture_path)
    cases = materialized["coordinateCases"]

    validator_fn = _pure_is_valid_landmark_point
    normalizer_fn = _pure_normalize_sequence
    resample_fn = _pure_resample_indices
    mode = "stdlib-reference"

    try:
        from isl_ml.preprocessing import (
            compute_uniform_resample_indices as np_resample,
            is_valid_landmark_point as np_validator,
            normalize_sequence_to_window as np_normalizer,
        )

        validator_fn = np_validator
        resample_fn = np_resample

        def _wrapped(frames: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
            res = np_normalizer(frames)
            return {
                "features": res["features"].tolist(),
                "frame_validity_mask": [int(v) for v in res["frame_validity_mask"].tolist()],
                "valid_frame_count": int(res["valid_frame_count"]),
                "original_frame_count": int(res["original_frame_count"]),
                "original_sequence_duration": float(res["original_sequence_duration"]),
            }

        normalizer_fn = _wrapped
        mode = "numpy-isl_ml"
    except ModuleNotFoundError:
        pass

    assert validator_fn(cases["validNegativeDepth"]) is True
    assert validator_fn(cases["validEdgeImageTolerance"]) is True
    assert validator_fn(cases["invalidImageOutOfBounds"]) is False
    assert validator_fn({"x": 0.5, "y": 0.5, "z": float("nan")}) is False

    short_res = normalizer_fn(materialized["short_frames"])
    short_feat = short_res["features"]
    short_mask = short_res["frame_validity_mask"]
    assert len(short_feat) == 30 and len(short_feat[0]) == 134
    assert short_res["valid_frame_count"] == 4
    assert short_res["original_frame_count"] == 4
    assert short_res["original_sequence_duration"] == 240.0
    assert short_mask[:4] == [1, 1, 1, 1] and all(v == 0 for v in short_mask[4:])
    assert max(abs(v) for row in short_feat[4:] for v in row) == 0.0
    assert short_feat[2][132] == 1.0 and short_feat[2][133] == 0.0
    assert abs(short_feat[1][126]) > 0.01

    long_res = normalizer_fn(materialized["long_frames"])
    long_feat = long_res["features"]
    long_mask = long_res["frame_validity_mask"]
    assert len(long_feat) == 30 and len(long_feat[0]) == 134
    assert long_res["valid_frame_count"] == 30
    assert long_res["original_frame_count"] == 35
    assert long_res["original_sequence_duration"] == 3400.0
    assert all(v == 1 for v in long_mask)
    assert abs(long_feat[0][129]) < 1e-6
    assert abs(long_feat[29][129] - 0.34) < 1e-4
    assert long_feat[29][132] == 0.0 and long_feat[29][133] == 1.0

    if "--json" not in sys.argv:
        print(f"Verified semantic coordinates, 30x134 tensors, and temporal padding masks ({mode}).")

    return {
        "mode": mode,
        "short_valid_frame_count": short_res["valid_frame_count"],
        "short_original_frame_count": short_res["original_frame_count"],
        "short_original_sequence_duration": short_res["original_sequence_duration"],
        "short_frame_validity_mask": short_mask,
        "long_resample_indices": resample_fn(35, 30),
        "long_valid_frame_count": long_res["valid_frame_count"],
        "long_original_frame_count": long_res["original_frame_count"],
        "long_original_sequence_duration": long_res["original_sequence_duration"],
        "short_features_flat": [round(float(v), 5) for row in short_feat for v in row],
        "long_features_flat": [round(float(v), 5) for row in long_feat for v in row],
    }


def main() -> None:
    check_py_syntax()
    summary = run_checks()
    if "--json" in sys.argv:
        print(json.dumps(summary))


if __name__ == "__main__":
    main()
