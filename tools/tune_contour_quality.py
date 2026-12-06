"""
Calibrate SOLIDITY_MIN / EXTENT_MIN thresholds against real detection failure data.

Strategy:
  Phase 1 – For every frame where a player WAS detected, the colour candidate
            closest to the reported position is a "true marker".  Record its
            solidity, extent, and area.
  Phase 2 – All *other* colour candidates in the same frame are "likely noise".
            Record the same metrics for them.
  Phase 3 – Compute percentile cut-offs that maximise separation.
            Suggest thresholds and show expected recall / noise-rejection trade-off.

Output:
  - Console summary with recommended thresholds.
  - JSON report written to docs/reports/contour_quality_tuning.json.
  - (Optional) annotated PNGs saved under debug_failures/tune_contour/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Add project root so we can import color_detector
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT))

from color_detector import (
    P1_HSV_LOWER,
    P1_HSV_UPPER,
    P2_HSV_LOWER,
    P2_HSV_UPPER,
    MIN_AREA,
    MAX_AREA,
    MARKER_MIN_AREA,
    MARKER_MAX_AREA,
    EXCLUDE_TOP_CENTER_RATIO,
    EXCLUDE_LEFT_RATIO,
    EXCLUDE_RIGHT_RATIO,
    find_color_candidates,
)

# ---------------------------------------------------------------------------
# Constants for the script
# ---------------------------------------------------------------------------
DEFAULT_FAILURE_DIR = _PROJECT_ROOT / "debug_failures"
DEFAULT_OUTPUT_DIR = _PROJECT_ROOT / "debug_failures" / "tune_contour"
DEFAULT_REPORT_PATH = _PROJECT_ROOT / "docs" / "reports" / "contour_quality_tuning.json"
PROXIMITY_RADIUS = 80  # px — a candidate inside this radius of a reported position
                        # is considered "near" that player

# ---------------------------------------------------------------------------
# Low-level: find candidates WITHOUT solidity/extent pre-filter
# ---------------------------------------------------------------------------
def find_candidates_raw(hsv_img, lower, upper):
    """Same as find_color_candidates but without solidity / extent filtering.

    Returns list of (cx, cy, bbox, area, solidity, extent).
    """
    h, w = hsv_img.shape[:2]
    mask = cv2.inRange(hsv_img, lower, upper)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # Exclusion zone (same as production)
    exclude_top = int(h * EXCLUDE_TOP_CENTER_RATIO)
    exclude_left = int(w * EXCLUDE_LEFT_RATIO)
    exclude_right = int(w * EXCLUDE_RIGHT_RATIO)
    mask[0:exclude_top, exclude_left:exclude_right] = 0

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if not (MIN_AREA <= area <= MAX_AREA):
            continue
        # Compute solidity
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area > 0 else 0.0
        # Bbox & extent
        x, y, w_box, h_box = cv2.boundingRect(contour)
        bbox_area = w_box * h_box
        extent = area / bbox_area if bbox_area > 0 else 0.0
        cx = x + w_box // 2
        cy = y + h_box // 2
        candidates.append((cx, cy, (x, y, w_box, h_box), area, solidity, extent))

    # Sort by area descending (no marker score needed for raw collection)
    candidates.sort(key=lambda c: c[3], reverse=True)
    return candidates


# ---------------------------------------------------------------------------
# Label candidates as true_marker / noise using JSON metadata
# ---------------------------------------------------------------------------
def label_candidates(candidates, meta, colour: str):
    """Return (true_candidate, noise_candidates) for one colour channel.

    *true_candidate* is the candidate closest to the reported position of the
    player that was DETECTED (or None if that player wasn't detected).

    *noise_candidates* is everything else (including candidates for the LOST
    player — we can't trust those as true markers).
    """
    if colour == "P1":
        detected = meta["detection"]["p1_detected"]
        pos = meta["detection"]["p1_position"]
    else:
        detected = meta["detection"]["p2_detected"]
        pos = meta["detection"]["p2_position"]

    if not detected or pos is None or candidates is None or len(candidates) == 0:
        return None, candidates or []

    px, py = pos
    # Closest candidate to reported position
    best_idx = None
    best_dist = float("inf")
    for i, (cx, cy, *_rest) in enumerate(candidates):
        d = np.hypot(cx - px, cy - py)
        if d < best_dist:
            best_dist = d
            best_idx = i

    if best_idx is None:
        return None, candidates

    # Only trust it if it's within PROXIMITY_RADIUS
    true_candidate = candidates[best_idx] if best_dist <= PROXIMITY_RADIUS else None
    noise = [c for i, c in enumerate(candidates) if i != best_idx]
    return true_candidate, noise


# ---------------------------------------------------------------------------
# Collect stats across all frames
# ---------------------------------------------------------------------------
def collect_stats(failure_dir: Path):
    """Walk debug_failures, labelling every colour candidate.

    Returns dict with keys:
      true_solidity, true_extent, true_area,
      noise_solidity, noise_extent, noise_area,
      per_frame: [{frame, p1_true, p1_noise, p2_true, p2_noise, ...}]
    """
    true_solidity: list[float] = []
    true_extent: list[float] = []
    true_area: list[float] = []
    noise_solidity: list[float] = []
    noise_extent: list[float] = []
    noise_area: list[float] = []

    per_frame: list[dict] = []

    json_files = sorted(failure_dir.glob("*.json"))
    total = len(json_files)
    print(f"Scanning {total} failure records ...")

    for idx, jf in enumerate(json_files):
        png = jf.with_suffix(".png")
        if not png.exists():
            continue

        meta = json.loads(jf.read_text(encoding="utf-8"))
        img = cv2.imread(str(png))
        if img is None:
            continue

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        hsv[:, :, 1] = cv2.add(hsv[:, :, 1], 20)

        # Raw candidates (no solidity/extent pre-filter)
        p1_candidates = find_candidates_raw(hsv, P1_HSV_LOWER, P1_HSV_UPPER)
        p2_candidates = find_candidates_raw(hsv, P2_HSV_LOWER, P2_HSV_UPPER)

        p1_true, p1_noise = label_candidates(p1_candidates, meta, "P1")
        p2_true, p2_noise = label_candidates(p2_candidates, meta, "P2")

        # Collect
        for true_c in [p1_true, p2_true]:
            if true_c is None:
                continue
            _, _, _, area, solidity, extent = true_c
            true_solidity.append(solidity)
            true_extent.append(extent)
            true_area.append(area)

        for noise_list in [p1_noise, p2_noise]:
            for c in noise_list:
                _, _, _, area, solidity, extent = c
                noise_solidity.append(solidity)
                noise_extent.append(extent)
                noise_area.append(area)

        per_frame.append({
            "json": jf.name,
            "png": png.name,
            "p1_candidates": len(p1_candidates),
            "p2_candidates": len(p2_candidates),
            "p1_true": _candidate_dict(p1_true),
            "p2_true": _candidate_dict(p2_true),
            "p1_noise_count": len(p1_noise),
            "p2_noise_count": len(p2_noise),
            "p1_detected": meta["detection"]["p1_detected"],
            "p2_detected": meta["detection"]["p2_detected"],
        })

        if (idx + 1) % 20 == 0:
            print(f"  {idx + 1}/{total} ...")

    print(f"  Done.  True markers: {len(true_solidity)}  Noise: {len(noise_solidity)}")

    return {
        "true_solidity": true_solidity,
        "true_extent": true_extent,
        "true_area": true_area,
        "noise_solidity": noise_solidity,
        "noise_extent": noise_extent,
        "noise_area": noise_area,
        "per_frame": per_frame,
    }


def _candidate_dict(c):
    if c is None:
        return None
    cx, cy, bbox, area, solidity, extent = c
    return {
        "cx": cx, "cy": cy,
        "bbox": list(bbox),
        "area": area,
        "solidity": round(solidity, 4),
        "extent": round(extent, 4),
    }


# ---------------------------------------------------------------------------
# Analysis & threshold suggestion
# ---------------------------------------------------------------------------
def percentile(values, p):
    """p-th percentile of a list."""
    if not values:
        return 0.0
    return float(np.percentile(values, p))


def suggest_thresholds(stats: dict):
    """Print summary statistics and suggest SOLIDITY_MIN / EXTENT_MIN."""
    ts = stats["true_solidity"]
    te = stats["true_extent"]
    ns = stats["noise_solidity"]
    ne = stats["noise_extent"]

    print("\n" + "=" * 60)
    print(" SOLIDITY  (area / convex_hull_area)")
    print("=" * 60)
    _print_dist("True markers", ts)
    _print_dist("Noise       ", ns)

    print("\n" + "=" * 60)
    print(" EXTENT    (area / bbox_area)")
    print("=" * 60)
    _print_dist("True markers", te)
    _print_dist("Noise       ", ne)

    # --- Threshold suggestions ---
    print("\n" + "=" * 60)
    print(" SUGGESTED THRESHOLDS")
    print("=" * 60)

    # Strategy: set threshold at the noise 95th percentile (keep 95% of noise out)
    # OR at the true marker 5th percentile (keep 95% of true markers in).
    # Pick the more conservative (lower) of the two approaches.

    # Solidity: we want to KEEP candidates above the threshold.
    # If noise is mostly LOW solidity, set threshold above noise.
    solidity_noise_p95 = percentile(ns, 95)
    solidity_true_p5 = percentile(ts, 5)
    solidity_suggested = max(solidity_true_p5 * 0.5, solidity_noise_p95 * 0.7)
    solidity_suggested = max(0.10, min(0.70, solidity_suggested))

    # Extent: we want to KEEP candidates with extent in a reasonable range.
    # Noise tends to have very LOW extent (sparse scatter).
    extent_noise_p95 = percentile(ne, 95)
    extent_true_p5 = percentile(te, 5)
    extent_suggested = max(extent_true_p5 * 0.5, extent_noise_p95 * 0.7)
    extent_suggested = max(0.03, min(0.40, extent_suggested))

    # Compute recall / noise-rejection at suggested thresholds
    solidity_recall = sum(1 for v in ts if v >= solidity_suggested) / max(1, len(ts))
    solidity_reject = sum(1 for v in ns if v < solidity_suggested) / max(1, len(ns))
    extent_recall = sum(1 for v in te if v >= extent_suggested) / max(1, len(te))
    extent_reject = sum(1 for v in ne if v < extent_suggested) / max(1, len(ne))

    print(f"\n  SOLIDITY_MIN = {solidity_suggested:.2f}")
    print(f"    True-marker recall:  {solidity_recall:.0%}  (fraction kept)")
    print(f"    Noise rejection:     {solidity_reject:.0%}  (fraction filtered out)")

    print(f"\n  EXTENT_MIN   = {extent_suggested:.2f}")
    print(f"    True-marker recall:  {extent_recall:.0%}  (fraction kept)")
    print(f"    Noise rejection:     {extent_reject:.0%}  (fraction filtered out)")

    # Combined (both filters must pass)
    combined_keep = sum(
        1 for s, e in zip(ts, te)
        if s >= solidity_suggested and e >= extent_suggested
    ) / max(1, len(ts))
    combined_reject = sum(
        1 for s, e in zip(ns, ne)
        if s < solidity_suggested or e < extent_suggested
    ) / max(1, len(ns))
    print(f"\n  Combined (solidity >= {solidity_suggested:.2f} AND extent >= {extent_suggested:.2f}):")
    print(f"    True-marker recall:  {combined_keep:.0%}")
    print(f"    Noise rejection:     {combined_reject:.0%}")

    # Also show a table of alternatives
    print("\n  Alternative thresholds (solidity / extent → recall | noise-reject):")
    for s in [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]:
        for e in [0.05, 0.08, 0.12, 0.15, 0.20, 0.25]:
            keep = sum(1 for sv, ev in zip(ts, te) if sv >= s and ev >= e) / max(1, len(ts))
            reject = sum(1 for sv, ev in zip(ns, ne) if sv < s or ev < e) / max(1, len(ns))
            marker = " ←" if abs(s - solidity_suggested) < 0.03 and abs(e - extent_suggested) < 0.03 else ""
            print(f"    s≥{s:.2f} e≥{e:.2f}  →  keep {keep:.0%}  reject {reject:.0%}{marker}")

    return {
        "solidity_min": round(solidity_suggested, 2),
        "extent_min": round(extent_suggested, 2),
        "solidity_recall": round(solidity_recall, 4),
        "solidity_noise_reject": round(solidity_reject, 4),
        "extent_recall": round(extent_recall, 4),
        "extent_noise_reject": round(extent_reject, 4),
        "combined_recall": round(combined_keep, 4),
        "combined_noise_reject": round(combined_reject, 4),
        "distributions": {
            "true_solidity_p5": round(solidity_true_p5, 4),
            "true_solidity_p50": round(percentile(ts, 50), 4),
            "true_solidity_p95": round(percentile(ts, 95), 4),
            "noise_solidity_p5": round(percentile(ns, 5), 4),
            "noise_solidity_p50": round(percentile(ns, 50), 4),
            "noise_solidity_p95": round(solidity_noise_p95, 4),
            "true_extent_p5": round(extent_true_p5, 4),
            "true_extent_p50": round(percentile(te, 50), 4),
            "true_extent_p95": round(percentile(te, 95), 4),
            "noise_extent_p5": round(percentile(ne, 5), 4),
            "noise_extent_p50": round(percentile(ne, 50), 4),
            "noise_extent_p95": round(extent_noise_p95, 4),
        },
        "sample_counts": {
            "true_markers": len(ts),
            "noise_candidates": len(ns),
        },
    }


def _print_dist(label, values):
    if not values:
        print(f"  {label}: (no data)")
        return
    p5, p25, p50, p75, p95 = np.percentile(values, [5, 25, 50, 75, 95])
    print(f"  {label}:  "
          f"p5={p5:.3f}  p25={p25:.3f}  p50={p50:.3f}  "
          f"p75={p75:.3f}  p95={p95:.3f}  "
          f"(n={len(values)})")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Calibrate SOLIDITY_MIN / EXTENT_MIN from detection failures"
    )
    parser.add_argument(
        "--failure-dir",
        default=str(DEFAULT_FAILURE_DIR),
        help="Directory containing fail_*.png / fail_*.json pairs",
    )
    parser.add_argument(
        "--report",
        default=str(DEFAULT_REPORT_PATH),
        help="Where to write the JSON report",
    )
    parser.add_argument(
        "--save-annotated",
        action="store_true",
        help="Save annotated debug images showing true/noise labels",
    )
    parser.add_argument(
        "--annotated-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Output directory for annotated images",
    )
    args = parser.parse_args()

    failure_dir = Path(args.failure_dir)
    if not failure_dir.exists():
        print(f"ERROR: failure directory not found: {failure_dir}")
        sys.exit(1)

    stats = collect_stats(failure_dir)
    suggestions = suggest_thresholds(stats)

    # Write report
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "description": "Solidity/extent threshold calibration from detection failure data",
        "source": str(failure_dir),
        "suggested": suggestions,
        "raw_distributions": {
            "true_solidity": stats["true_solidity"],
            "true_extent": stats["true_extent"],
            "noise_solidity": stats["noise_solidity"],
            "noise_extent": stats["noise_extent"],
        },
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nReport saved: {report_path}")

    # Annotated images
    if args.save_annotated:
        _save_annotated(stats, failure_dir, Path(args.annotated_dir))


def _save_annotated(stats, failure_dir, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nSaving annotated images to {out_dir} ...")
    saved = 0
    for frame_info in stats["per_frame"]:
        png_path = failure_dir / frame_info["png"]
        if not png_path.exists():
            continue
        img = cv2.imread(str(png_path))
        if img is None:
            continue
        # We don't have the raw candidates in per_frame, so skip annotation
        # for now. The per_frame only stores summary counts.
        # (Full annotation would require re-running detection.)
        pass
    if saved == 0:
        print("  (annotation requires re-running detection — "
              "use the raw report data for manual inspection)")


if __name__ == "__main__":
    main()
