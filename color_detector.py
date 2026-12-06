"""
Color-based detection for P1/P2 markers with template verification.
Uses HSV color filtering to find candidates, then template matching to verify.
"""
import cv2
import numpy as np

# P1/P2 HSV tuned via offline dataset evaluation (307 samples, 2026-05-26).
# P1: tight H, wide-open S, moderate V floor to avoid dark background noise.
# P2: narrow H centred on cyan, wide-open S, moderate V floor.
P1_HSV_LOWER = np.array([0, 0, 129])
P1_HSV_UPPER = np.array([38, 255, 255])

P2_HSV_LOWER = np.array([86, 0, 126])
P2_HSV_UPPER = np.array([101, 255, 255])

# Expected area range for P1/P2 text (in pixels²)
# Increased max area for closer camera views
MIN_AREA = 30   # Was 50 - allow smaller detections
MAX_AREA = 3000 # Was 2000 - allow larger detections

# Dataset-sized text markers are much smaller than most environmental color
# blobs. These limits are used by color-only marker selection.
MARKER_MIN_AREA = 3
MARKER_MAX_AREA = 600
MARKER_PAIR_DISTANCE_PENALTY = 0.02

# Contour quality thresholds: text markers have high solidity (convex-ish)
# and moderate extent (fill a decent portion of their bounding box).
# Environmental noise (ground textures, spell effects) tends toward
# low solidity (scattered irregular shapes) or very low extent (sparse pixels).
SOLIDITY_MIN = 0.20   # area / convex_hull_area (tuned: keeps 98% true, rejects 7% noise) — below this is likely noise
EXTENT_MIN = 0.12      # area / bbox_area (tuned: keeps 99% true, rejects 11% noise) — below this is sparse scatter

# Patch size for template verification (around each candidate)
PATCH_MARGIN = 50  # Was 40 - larger search area

EXCLUDE_TOP_CENTER_RATIO = 0.12
EXCLUDE_LEFT_RATIO = 0.30
EXCLUDE_RIGHT_RATIO = 0.70

# Cached CLAHE instance (avoid recreating every frame)
_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

# Cached morphological kernel
_morph_kernel = np.ones((3, 3), np.uint8)


def draw_exclusion_zones(image_bgr):
    """Draw semi-transparent overlays showing all exclusion zones on a BGR image.
    Returns a copy of the image with zones drawn on it.
    """
    overlay = image_bgr.copy()
    h, w = overlay.shape[:2]
    alpha = 0.35

    # 1. Top-center — monster health bar (mask-level exclusion)
    t_top = int(h * EXCLUDE_TOP_CENTER_RATIO)
    t_left = int(w * EXCLUDE_LEFT_RATIO)
    t_right = int(w * EXCLUDE_RIGHT_RATIO)
    cv2.rectangle(overlay, (t_left, 0), (t_right, t_top), (0, 0, 255), -1)
    cv2.putText(overlay, "Monster HP", (t_left + 4, t_top - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    # 2. Bottom general (score-level)
    b_top = int(h * 0.84)
    cv2.rectangle(overlay, (0, b_top), (w, h), (0, 165, 255), -1)
    cv2.putText(overlay, "Bottom bar", (8, b_top + 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    # 3. Bottom-left chat panel (score-level)
    bl_top = int(h * 0.70)
    bl_right = int(w * 0.28)
    cv2.rectangle(overlay, (0, bl_top), (bl_right, h), (255, 0, 255), -1)
    cv2.putText(overlay, "Chat", (4, bl_top + 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    # 4. Bottom-right minimap (score-level)
    br_top = int(h * 0.72)
    br_left = int(w * 0.82)
    cv2.rectangle(overlay, (br_left, br_top), (w, h), (255, 255, 0), -1)
    cv2.putText(overlay, "Minimap", (br_left + 2, br_top + 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)

    blended = cv2.addWeighted(image_bgr, 1 - alpha, overlay, alpha, 0)
    return blended


def _shape_scale(frame_shape):
    h, w = frame_shape[:2]
    return max(1.0, min(h, w) / 640.0)


def _marker_shape_limits(frame_shape):
    scale = _shape_scale(frame_shape)
    return {
        "max_width": int(round(48 * scale)),
        "max_height": int(round(28 * scale)),
        "expected_area": 30.0 * scale * scale,
        "expected_height": 8.0 * scale,
        "max_extra_width": 28.0 * scale,
    }


def marker_candidate_score(candidate, frame_shape):
    """Score a color component by how marker-like it is."""
    if len(candidate) >= 6:
        cx, cy, bbox, area, solidity, extent = candidate
    else:
        # Backward compat: old 4-tuple format
        cx, cy, bbox, area = candidate
        solidity, extent = 0.5, 0.3  # neutral defaults
    x, y, w_box, h_box = bbox
    limits = _marker_shape_limits(frame_shape)
    h, w = frame_shape[:2]

    if area < MARKER_MIN_AREA or area > MARKER_MAX_AREA * _shape_scale(frame_shape) ** 2:
        return None
    if w_box < 2 or h_box < 2:
        return None
    if w_box > limits["max_width"] or h_box > limits["max_height"]:
        return None
    aspect = w_box / max(1, h_box)
    if aspect < 0.2 or aspect > 8.0:
        return None
    if cy > h * 0.84:
        return None
    # Exclude bottom-left chat panel (coloured text causes false P1/P2)
    if cy > h * 0.70 and cx < w * 0.28:
        return None
    # Exclude bottom-right minimap / quest tracker
    if cy > h * 0.72 and cx > w * 0.82:
        return None

    area_score = -abs(np.log(max(area, 1.0) / limits["expected_area"])) * 1.5
    height_score = -abs(h_box - limits["expected_height"]) * 0.7
    width_score = -max(0.0, w_box - limits["max_extra_width"]) * 0.25
    center_penalty = -0.001 * np.hypot(cx - w / 2, cy - h / 2)
    # Solidity: reward convex-ish shapes (text ~0.4-0.9). Heavy penalty below 0.4.
    solidity_score = (min(solidity, 0.85) - 0.35) * 1.5 if solidity >= 0.20 else -3.0
    # Extent: reward moderate fill ratio (text ~0.2-0.7). Penalize extremes.
    extent_score = -abs(extent - 0.40) * 3.0 if 0.10 <= extent <= 0.85 else -4.0
    return float(area_score + height_score + width_score + center_penalty + solidity_score + extent_score)


def rank_marker_candidates(candidates, frame_shape, limit=25):
    scored = []
    for candidate in candidates:
        score = marker_candidate_score(candidate, frame_shape)
        if score is not None:
            scored.append((score, candidate))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [candidate for _, candidate in scored[:limit]]


def _adaptive_template_limit(candidate_count):
    """Limit template checks while allowing a few extra candidates in noisy frames."""
    if candidate_count <= 0:
        return 0
    return min(12, max(5, int(np.ceil(np.sqrt(candidate_count)))))


def select_marker_pair(p1_candidates, p2_candidates, frame_shape):
    """Choose P1/P2 jointly so nearby marker pairs beat isolated false positives."""
    p1_ranked = rank_marker_candidates(p1_candidates, frame_shape)
    p2_ranked = rank_marker_candidates(p2_candidates, frame_shape)
    h, w = frame_shape[:2]

    if p1_ranked and p2_ranked:
        best = None
        for p1_candidate in p1_ranked:
            p1_score = marker_candidate_score(p1_candidate, frame_shape)
            if p1_score is None:
                continue
            for p2_candidate in p2_ranked:
                p2_score = marker_candidate_score(p2_candidate, frame_shape)
                if p2_score is None:
                    continue
                p1_x, p1_y = p1_candidate[0], p1_candidate[1]
                p2_x, p2_y = p2_candidate[0], p2_candidate[1]
                pair_distance = np.hypot(p1_x - p2_x, p1_y - p2_y)
                if pair_distance < 5 or pair_distance > w * 0.55:
                    continue

                mid_x = (p1_x + p2_x) / 2.0
                mid_y = (p1_y + p2_y) / 2.0
                pair_score = (
                    p1_score
                    + p2_score
                    - MARKER_PAIR_DISTANCE_PENALTY * pair_distance
                    - 0.002 * np.hypot(mid_x - w / 2, mid_y - h / 2)
                )
                if best is None or pair_score > best[0]:
                    best = (pair_score, p1_candidate, p2_candidate)
        if best is not None:
            return best[1], best[2]

    p1_candidate = p1_ranked[0] if p1_ranked else (p1_candidates[0] if p1_candidates else None)
    p2_candidate = p2_ranked[0] if p2_ranked else (p2_candidates[0] if p2_candidates else None)
    return p1_candidate, p2_candidate


def find_color_candidates(hsv_img, lower, upper, min_area=MIN_AREA, max_area=MAX_AREA, exclude_top_center=True):
    """
    Find candidate regions of a specific color.
    Returns list of (center_x, center_y, bounding_box, area) tuples sorted by marker score.

    Args:
        exclude_top_center: If True, excludes top-center region where monster health bar appears
    """
    h, w = hsv_img.shape[:2]
    mask = cv2.inRange(hsv_img, lower, upper)

    # Single CLOSE operation (dilate+erode) is sufficient for filling small gaps
    # Skipping OPEN saves ~1-2ms per frame vs OPEN+CLOSE combo
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _morph_kernel)

    # Exclusion zone: top-center region (monster health bar with fake P1/P2)
    if exclude_top_center:
        exclude_top = int(h * EXCLUDE_TOP_CENTER_RATIO)
        exclude_left = int(w * EXCLUDE_LEFT_RATIO)
        exclude_right = int(w * EXCLUDE_RIGHT_RATIO)
        mask[0:exclude_top, exclude_left:exclude_right] = 0

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if min_area <= area <= max_area:
            # Convex hull for solidity (area / hull_area)
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            solidity = area / hull_area if hull_area > 0 else 0.0
            # Bounding box extent (area / bbox_area)
            x, y, w_box, h_box = cv2.boundingRect(contour)
            bbox_area = w_box * h_box
            extent = area / bbox_area if bbox_area > 0 else 0.0
            # Pre-filter low-quality contours before scoring
            if solidity < SOLIDITY_MIN or extent < EXTENT_MIN:
                continue
            cx = x + w_box // 2
            cy = y + h_box // 2
            candidates.append((cx, cy, (x, y, w_box, h_box), area, solidity, extent))

    candidates.sort(key=lambda c: marker_candidate_score(c, hsv_img.shape[:2]) or -1e9, reverse=True)

    return candidates


def verify_with_template(img_gray, candidates, template, threshold=0.75, max_candidates=5):
    """
    Verify candidates using template matching.
    Returns best matching position or None.

    Only checks top max_candidates (pre-ranked by marker score) to avoid wasting time on noise.
    """
    if not candidates or template is None:
        return None, 0.0

    t_h, t_w = template.shape[:2]
    img_h, img_w = img_gray.shape[:2]

    best_pos = None
    best_score = 0.0

    # Candidates are already sorted by marker score from find_color_candidates.
    for cx, cy, bbox, area, *_ in candidates[:max_candidates]:
        # Extract patch around candidate
        x1 = max(0, cx - PATCH_MARGIN)
        y1 = max(0, cy - PATCH_MARGIN)
        x2 = min(img_w, cx + PATCH_MARGIN)
        y2 = min(img_h, cy + PATCH_MARGIN)

        if (x2 - x1) < t_w or (y2 - y1) < t_h:
            continue

        patch = img_gray[y1:y2, x1:x2]

        result = cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)

        if max_val > best_score and max_val >= threshold:
            best_score = max_val
            best_pos = (x1 + max_loc[0] + t_w // 2, y1 + max_loc[1] + t_h // 2)

    return best_pos, best_score


def _prepare_frame(img_bgr, apply_clahe=True):
    """
    Convert BGR frame to HSV and grayscale once.
    Returns (hsv, gray) — reuse these across detection calls to avoid redundant conversions.
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    hsv[:, :, 1] = cv2.add(hsv[:, :, 1], 0)  # Boost saturation for light backgrounds

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    if apply_clahe:
        gray = _clahe.apply(gray)

    return hsv, gray


def _detect_on_prepared(hsv, gray, template_p1, template_p2, threshold=0.55):
    """
    Core detection logic on pre-converted HSV and grayscale images.
    Avoids redundant color space conversions.
    """
    p1_pos, p1_score = None, 0.0
    p2_pos, p2_score = None, 0.0
    p1_candidates = []
    p2_candidates = []

    if template_p1 is not None:
        p1_candidates = find_color_candidates(hsv, P1_HSV_LOWER, P1_HSV_UPPER)
        p1_pos, p1_score = verify_with_template(gray, p1_candidates, template_p1, threshold, max_candidates=_adaptive_template_limit(len(p1_candidates)))

    if template_p2 is not None:
        p2_candidates = find_color_candidates(hsv, P2_HSV_LOWER, P2_HSV_UPPER)
        p2_pos, p2_score = verify_with_template(gray, p2_candidates, template_p2, threshold, max_candidates=_adaptive_template_limit(len(p2_candidates)))

    if (not p1_pos or not p2_pos) and (p1_candidates or p2_candidates):
        fallback_p1, fallback_p2 = select_marker_pair(p1_candidates, p2_candidates, gray.shape[:2])
        if not p1_pos and fallback_p1:
            p1_pos = (fallback_p1[0], fallback_p1[1])
            p1_score = max(p1_score, 1.0 / max(1, len(p1_candidates)))
        if not p2_pos and fallback_p2:
            p2_pos = (fallback_p2[0], fallback_p2[1])
            p2_score = max(p2_score, 1.0 / max(1, len(p2_candidates)))

    return p1_pos, p1_score, p2_pos, p2_score


def detect_hybrid(img_bgr, template_p1, template_p2, threshold=0.55):
    """
    Hybrid detection: color pre-filter + template verification.

    Args:
        img_bgr: BGR image
        template_p1: Grayscale template for P1
        template_p2: Grayscale template for P2
        threshold: Template matching threshold (lowered to 0.5 for light backgrounds)

    Returns:
        (p1_pos, p1_score, p2_pos, p2_score)
    """
    hsv, gray = _prepare_frame(img_bgr)
    return _detect_on_prepared(hsv, gray, template_p1, template_p2, threshold)


# Frame counter for conditional CLAHE (every N frames)
_clahe_frame_counter = 0
_clahe_interval = 5  # Apply CLAHE every 5 frames
_cached_gray_clahe = None


def detect_hybrid_roi(img_bgr, template_p1, template_p2, p1_prev=None, p2_prev=None, roi_size=300, threshold=0.55):
    """
    Optimized hybrid detection using ROI around previous positions.
    Single color space conversion for the entire frame; ROI detection uses array slicing.
    Falls back to full screen search only when both players are lost.
    """
    global _clahe_frame_counter, _cached_gray_clahe

    h, w = img_bgr.shape[:2]

    # Single conversion for the entire frame
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    hsv[:, :, 1] = cv2.add(hsv[:, :, 1], 0)

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Conditional CLAHE: apply every N frames, reuse cached result otherwise
    _clahe_frame_counter += 1
    if _clahe_frame_counter >= _clahe_interval or _cached_gray_clahe is None or _cached_gray_clahe.shape != gray.shape:
        _clahe_frame_counter = 0
        _cached_gray_clahe = _clahe.apply(gray)
    gray = _cached_gray_clahe

    # 1. Try ROI search for P1
    p1_pos, p1_score = None, 0.0
    if p1_prev:
        x1 = max(0, p1_prev[0] - roi_size // 2)
        y1 = max(0, p1_prev[1] - roi_size // 2)
        x2 = min(w, p1_prev[0] + roi_size // 2)
        y2 = min(h, p1_prev[1] + roi_size // 2)
        if x1 < x2 and y1 < y2:
            p1_candidates = find_color_candidates(hsv[y1:y2, x1:x2], P1_HSV_LOWER, P1_HSV_UPPER, exclude_top_center=False)
            p1_roi_pos, p1_score = verify_with_template(gray[y1:y2, x1:x2], p1_candidates, template_p1, threshold, max_candidates=_adaptive_template_limit(len(p1_candidates)))
            if p1_roi_pos:
                p1_pos = (x1 + p1_roi_pos[0], y1 + p1_roi_pos[1])

    # 2. Try ROI search for P2
    p2_pos, p2_score = None, 0.0
    if p2_prev:
        x1 = max(0, p2_prev[0] - roi_size // 2)
        y1 = max(0, p2_prev[1] - roi_size // 2)
        x2 = min(w, p2_prev[0] + roi_size // 2)
        y2 = min(h, p2_prev[1] + roi_size // 2)
        if x1 < x2 and y1 < y2:
            p2_candidates = find_color_candidates(hsv[y1:y2, x1:x2], P2_HSV_LOWER, P2_HSV_UPPER, exclude_top_center=False)
            p2_roi_pos, p2_score = verify_with_template(gray[y1:y2, x1:x2], p2_candidates, template_p2, threshold, max_candidates=_adaptive_template_limit(len(p2_candidates)))
            if p2_roi_pos:
                p2_pos = (x1 + p2_roi_pos[0], y1 + p2_roi_pos[1])

    # 3. Fallback to full screen only if both lost OR no previous positions
    if (not p1_pos and not p2_pos) or (not p1_prev and not p2_prev):
        f_p1, f_s1, f_p2, f_s2 = _detect_on_prepared(hsv, gray, template_p1, template_p2, threshold)
        if not p1_pos or (f_s1 and f_s1 > p1_score):
            p1_pos, p1_score = f_p1, f_s1
        if not p2_pos or (f_s2 and f_s2 > p2_score):
            p2_pos, p2_score = f_p2, f_s2

    return p1_pos, p1_score, p2_pos, p2_score

def detect_with_confidence(img_bgr):
    """Simple color-only detection with confidence (legacy)."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    hsv[:, :, 1] = cv2.add(hsv[:, :, 1], 0)
    
    p1_candidates = find_color_candidates(hsv, P1_HSV_LOWER, P1_HSV_UPPER, MARKER_MIN_AREA, MARKER_MAX_AREA)
    p2_candidates = find_color_candidates(hsv, P2_HSV_LOWER, P2_HSV_UPPER, MARKER_MIN_AREA, MARKER_MAX_AREA)
    p1_candidate, p2_candidate = select_marker_pair(p1_candidates, p2_candidates, img_bgr.shape[:2])

    p1_pos = (p1_candidate[0], p1_candidate[1]) if p1_candidate else None
    p2_pos = (p2_candidate[0], p2_candidate[1]) if p2_candidate else None
    
    # Confidence based on number of candidates (fewer = more confident)
    p1_conf = 1.0 / len(p1_candidates) if p1_candidates else 0.0
    p2_conf = 1.0 / len(p2_candidates) if p2_candidates else 0.0
    
    return p1_pos, p1_conf, p2_pos, p2_conf
