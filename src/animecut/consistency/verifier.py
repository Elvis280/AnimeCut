"""Character consistency verification: checks reference supply, color/histogram drift, and continuity log."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _hsv_histogram(image_path: str | Path) -> np.ndarray | None:
    img = cv2.imread(str(image_path))
    if img is None:
        return None
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist


def verify_shot_consistency(shot: dict[str, Any], characters: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify reference asset presence and measure basic visual continuity against approved style refs."""
    if not shot.get("image_path") or not Path(shot["image_path"]).exists():
        return {"approved": False, "score": 0.0, "status": "missing_image", "notes": "Shot image missing"}

    expected_cids = shot.get("character_ids", [])
    if not expected_cids:
        return {"approved": True, "score": 1.0, "status": "no_character", "notes": "Environment-only shot"}

    refs = shot.get("reference_assets", [])
    if not refs:
        return {"approved": False, "score": 0.0, "status": "missing_ref", "notes": "Character reference not supplied"}

    shot_hist = _hsv_histogram(shot["image_path"])
    if shot_hist is None:
        return {"approved": False, "score": 0.0, "status": "corrupt_image", "notes": "Could not read shot image"}

    scores = []
    for ref in refs:
        if not Path(ref).exists():
            continue
        rhist = _hsv_histogram(ref)
        if rhist is not None:
            corr = float(cv2.compareHist(shot_hist, rhist, cv2.HISTCMP_CORREL))
            scores.append(max(0.0, min(1.0, (corr + 1.0) * 0.5)))

    avg_score = round(float(np.mean(scores)), 3) if scores else 0.0
    approved = avg_score >= 0.42  # Color-continuity threshold; does not claim face-ID proof
    status = "approved" if approved else "drift_warning"
    note = f"refs_checked={len(scores)} hist_continuity={avg_score:.3f}"
    return {"approved": approved, "score": avg_score, "status": status, "notes": note}
