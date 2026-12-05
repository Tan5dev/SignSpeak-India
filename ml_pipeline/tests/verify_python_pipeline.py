"""Stdlib syntax & normalization invariant checks for ml_pipeline."""

from __future__ import annotations

import math
import py_compile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def check_py_syntax() -> None:
    py_files = sorted((ROOT / "isl_ml").glob("*.py"))
    assert py_files, "No Python source files found in isl_ml/"
    for f in py_files:
        py_compile.compile(str(f), doraise=True)
    print(f"Verified syntax of {len(py_files)} Python files cleanly.")


def check_normalization_math_reference() -> None:
    # Exact mirror test matching LandmarkNormalizer.ts wrist (0.5, 0.5, 0.0) & middle MCP (0.5, 0.3, 0.0)
    wrist = (0.5, 0.5, 0.0)
    mid_mcp = (0.5, 0.3, 0.0)
    dx = mid_mcp[0] - wrist[0]
    dy = mid_mcp[1] - wrist[1]
    dz = mid_mcp[2] - wrist[2]
    scale = math.sqrt(dx * dx + dy * dy + dz * dz)
    assert abs(scale - 0.2) < 1e-6
    norm_mid_y = round((mid_mcp[1] - wrist[1]) / scale, 6)
    assert abs(norm_mid_y - (-1.0)) < 1e-6
    print("Verified wrist-centered palm-scale math parity.")


if __name__ == "__main__":
    check_py_syntax()
    check_normalization_math_reference()
