"""Multi-factor visual consistency verifier (NOT HSV-only): ref check, edge structure, color, and style adherence."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from animecut.templates.registry import hex_to_bgr, load_template


def _hsv_histogram(image_path: str | Path) -> np.ndarray | None:
    img = cv2.imread(str(image_path))
    if img is None:
        return None
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist


def _edge_descriptor(image_path: str | Path) -> np.ndarray | None:
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    small = cv2.resize(img, (128, 160), interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    # 8x10 spatial edge-energy grid (normalized) — lightweight silhouette/structure signal
    grid = cv2.resize(mag, (8, 10), interpolation=cv2.INTER_AREA).flatten()
    norm = float(np.linalg.norm(grid)) + 1e-8
    return grid / norm


def _palette_adherence(image_path: str | Path, style_id: str) -> float:
    """Measure how closely dominant shot pixels align with the active template palette."""
    img = cv2.imread(str(image_path))
    if img is None:
        return 0.0
    try:
        tpl = load_template(style_id)
    except Exception:
        return 0.5
    pal_bgr = [
        np.array(hex_to_bgr(hx), dtype=np.float32)
        for group in ("background", "primary", "accent")
        for hx in tpl.get("palette", {}).get(group, [])
    ]
    if not pal_bgr:
        return 0.5
    small = cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA).reshape(-1, 3).astype(np.float32)
    dists = np.min([np.linalg.norm(small - c, axis=1) for c in pal_bgr], axis=0)
    # Normalize Euclidean BGR distance (max ~441) into [0, 1]
    mean_dist = float(np.mean(dists))
    return round(max(0.0, min(1.0, 1.0 - mean_dist / 220.0)), 3)


def verify_shot_consistency(shot: dict[str, Any], characters: list[dict[str, Any]]) -> dict[str, Any]:
    """Run multi-factor visual checks: reference presence, color continuity, edge structure, and style palette."""
    img_path = shot.get("image_path")
    if not img_path or not Path(img_path).exists():
        return {"approved": False, "score": 0.0, "status": "missing_image", "notes": "Shot image missing", "metrics": {}}

    style_score = _palette_adherence(img_path, shot.get("style_id", "anime"))
    expected_cids = shot.get("character_ids", [])
    if not expected_cids:
        return {
            "approved": True,
            "score": round(style_score, 3),
            "status": "no_character",
            "notes": f"environment-only; style_palette={style_score:.3f}",
            "metrics": {"style_palette": style_score},
        }

    refs = [r for r in shot.get("reference_assets", []) if r and Path(r).exists()]
    if not refs:
        return {
            "approved": False,
            "score": 0.0,
            "status": "missing_ref",
            "notes": "Character reference not supplied or missing on disk",
            "metrics": {"style_palette": style_score},
        }

    shot_hist = _hsv_histogram(img_path)
    shot_edge = _edge_descriptor(img_path)
    if shot_hist is None or shot_edge is None:
        return {"approved": False, "score": 0.0, "status": "corrupt_image", "notes": "Could not decode image", "metrics": {}}

    color_scores, edge_scores = [], []
    for ref in refs:
        rhist = _hsv_histogram(ref)
        redge = _edge_descriptor(ref)
        if rhist is not None:
            color_scores.append(max(0.0, min(1.0, (float(cv2.compareHist(shot_hist, rhist, cv2.HISTCMP_CORREL)) + 1.0) * 0.5)))
        if redge is not None:
            edge_scores.append(max(0.0, min(1.0, float(np.dot(shot_edge, redge)))))

    color_avg = round(float(np.mean(color_scores)), 3) if color_scores else 0.0
    edge_avg = round(float(np.mean(edge_scores)), 3) if edge_scores else 0.0
    # Weighted multi-factor score (explicitly NOT claimed as face-ID proof)
    total = round(0.45 * color_avg + 0.35 * edge_avg + 0.20 * style_score, 3)
    approved = total >= 0.42
    status = "approved" if approved else "drift_warning"
    note = f"color={color_avg:.3f} edge={edge_avg:.3f} style={style_score:.3f} (heuristic, not face-ID)"
    return {
        "approved": approved,
        "score": total,
        "status": status,
        "notes": note,
        "metrics": {"color_continuity": color_avg, "edge_structure": edge_avg, "style_palette": style_score},
    }
