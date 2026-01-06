"""
Color-based detection for P1/P2 markers with template verification.
Uses HSV color filtering to find candidates, then template matching to verify.
"""
import cv2
import numpy as np

# P1 Yellow/Gold color range in HSV
# Based on exact HSL(58, 51%, 67%) → HSV center ~(29, 102, 214)
# H: 29±6, S: 80-150, V: 150-255
P1_HSV_LOWER = np.array([23, 80, 150])
P1_HSV_UPPER = np.array([35, 160, 255])

# P2 Blue/Cyan color range in HSV  
# Based on exact HSL(182, 57%, 62%) → HSV center ~(91, 132, 213)
# H: 91±6, S: 100-180, V: 150-255
P2_HSV_LOWER = np.array([85, 100, 150])
P2_HSV_UPPER = np.array([97, 180, 255])

# Expected area range for P1/P2 text (in pixels²)
# Increased max area for closer camera views
MIN_AREA = 30   # Was 50 - allow smaller detections
MAX_AREA = 3000 # Was 2000 - allow larger detections

# Patch size for template verification (around each candidate)
PATCH_MARGIN = 50  # Was 40 - larger search area


def find_color_candidates(hsv_img, lower, upper, min_area=MIN_AREA, max_area=MAX_AREA, exclude_top_center=True):
    """
    Find candidate regions of a specific color.
    Returns list of (center_x, center_y, bounding_box) tuples.
    
    Args:
        exclude_top_center: If True, excludes top-center region where monster health bar appears
    """
    h, w = hsv_img.shape[:2]
    mask = cv2.inRange(hsv_img, lower, upper)
    
    # Clean up
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    # Exclusion zone: top-center region (monster health bar with fake P1/P2)
    # This region is approximately: top 12% of height, center 40% of width
    if exclude_top_center:
        exclude_top = int(h * 0.12)      # Top 12% height
        exclude_left = int(w * 0.30)     # Left boundary (center 40%)
        exclude_right = int(w * 0.70)    # Right boundary
        mask[0:exclude_top, exclude_left:exclude_right] = 0
    
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if min_area <= area <= max_area:
            x, y, w_box, h_box = cv2.boundingRect(contour)
            cx = x + w_box // 2
            cy = y + h_box // 2
            candidates.append((cx, cy, (x, y, w_box, h_box), area))
    
    return candidates


def verify_with_template(img_gray, candidates, template, threshold=0.75):
    """
    Verify candidates using template matching.
    Returns best matching position or None.
    """
    if not candidates or template is None:
        return None, 0.0
    
    t_h, t_w = template.shape[:2]
    img_h, img_w = img_gray.shape[:2]
    
    best_pos = None
    best_score = 0.0
    
    for cx, cy, bbox, area in candidates:
        # Extract patch around candidate
        x1 = max(0, cx - PATCH_MARGIN)
        y1 = max(0, cy - PATCH_MARGIN)
        x2 = min(img_w, cx + PATCH_MARGIN)
        y2 = min(img_h, cy + PATCH_MARGIN)
        
        # Make sure patch is larger than template
        if (x2 - x1) < t_w or (y2 - y1) < t_h:
            continue
            
        patch = img_gray[y1:y2, x1:x2]
        
        # Template match
        result = cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)
        
        if max_val > best_score and max_val >= threshold:
            best_score = max_val
            # Convert local coordinates to global
            best_pos = (x1 + max_loc[0] + t_w // 2, y1 + max_loc[1] + t_h // 2)
    
    return best_pos, best_score


def detect_hybrid(img_bgr, template_p1, template_p2, threshold=0.5):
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
    # Enhance saturation for light backgrounds (helps with washed-out colors)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    hsv[:, :, 1] = cv2.add(hsv[:, :, 1], 20)  # Boost saturation slightly
    
    # Convert to grayscale for template matching
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    # Apply CLAHE for better contrast on light backgrounds
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    
    # Find color candidates
    p1_candidates = find_color_candidates(hsv, P1_HSV_LOWER, P1_HSV_UPPER)
    p2_candidates = find_color_candidates(hsv, P2_HSV_LOWER, P2_HSV_UPPER)
    
    # Verify with templates
    p1_pos, p1_score = verify_with_template(gray, p1_candidates, template_p1, threshold)
    p2_pos, p2_score = verify_with_template(gray, p2_candidates, template_p2, threshold)
    
    return p1_pos, p1_score, p2_pos, p2_score


def detect_hybrid_roi(img_bgr, template_p1, template_p2, p1_prev=None, p2_prev=None, roi_size=300, threshold=0.5):
    """
    Optimized hybrid detection using ROI around previous positions.
    If ROI search fails, falls back to full screen search.
    """
    h, w = img_bgr.shape[:2]
    
    # 1. Try ROI search for P1
    p1_pos, p1_score = None, 0.0
    if p1_prev:
        x1 = max(0, p1_prev[0] - roi_size // 2)
        y1 = max(0, p1_prev[1] - roi_size // 2)
        x2 = min(w, p1_prev[0] + roi_size // 2)
        y2 = min(h, p1_prev[1] + roi_size // 2)
        roi = img_bgr[y1:y2, x1:x2]
        # Recursively call with small ROI
        p1_roi, p1_s, _, _ = detect_hybrid(roi, template_p1, None, threshold)
        if p1_roi:
            p1_pos = (x1 + p1_roi[0], y1 + p1_roi[1])
            p1_score = p1_s
            
    # 2. Try ROI search for P2
    p2_pos, p2_score = None, 0.0
    if p2_prev:
        x1 = max(0, p2_prev[0] - roi_size // 2)
        y1 = max(0, p2_prev[1] - roi_size // 2)
        x2 = min(w, p2_prev[0] + roi_size // 2)
        y2 = min(h, p2_prev[1] + roi_size // 2)
        roi = img_bgr[y1:y2, x1:x2]
        _, _, p2_roi, p2_s = detect_hybrid(roi, None, template_p2, threshold)
        if p2_roi:
            p2_pos = (x1 + p2_roi[0], y1 + p2_roi[1])
            p2_score = p2_s

    # 3. Fallback to full screen ONLY if BOTH are missing (expensive operation)
    # If only one is missing, rely on ghosting in auto_follow.py
    # Lower threshold to 0.5 for ROI-based detection (more permissive when tracking)
    needs_p1_fallback = not p1_pos and p1_prev  # Had prev but lost it
    needs_p2_fallback = not p2_pos and p2_prev  # Had prev but lost it
    
    # Only do full-screen search if both are lost OR neither had previous position
    if (not p1_pos and not p2_pos) or (not p1_prev and not p2_prev):
        f_p1, f_s1, f_p2, f_s2 = detect_hybrid(img_bgr, template_p1, template_p2, threshold)
        if not p1_pos or (f_s1 and f_s1 > p1_score):
            p1_pos, p1_score = f_p1, f_s1
        if not p2_pos or (f_s2 and f_s2 > p2_score):
            p2_pos, p2_score = f_p2, f_s2
            
    return p1_pos, p1_score, p2_pos, p2_score


# Keep old functions for backward compatibility
def detect_p1_p2(img_bgr):
    """Simple color-only detection (legacy)."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    
    p1_candidates = find_color_candidates(hsv, P1_HSV_LOWER, P1_HSV_UPPER)
    p2_candidates = find_color_candidates(hsv, P2_HSV_LOWER, P2_HSV_UPPER)
    
    p1_pos = (p1_candidates[0][0], p1_candidates[0][1]) if p1_candidates else None
    p2_pos = (p2_candidates[0][0], p2_candidates[0][1]) if p2_candidates else None
    
    return p1_pos, p2_pos


def detect_with_confidence(img_bgr):
    """Simple color-only detection with confidence (legacy)."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    
    p1_candidates = find_color_candidates(hsv, P1_HSV_LOWER, P1_HSV_UPPER)
    p2_candidates = find_color_candidates(hsv, P2_HSV_LOWER, P2_HSV_UPPER)
    
    p1_pos = (p1_candidates[0][0], p1_candidates[0][1]) if p1_candidates else None
    p2_pos = (p2_candidates[0][0], p2_candidates[0][1]) if p2_candidates else None
    
    # Confidence based on number of candidates (fewer = more confident)
    p1_conf = 1.0 / len(p1_candidates) if p1_candidates else 0.0
    p2_conf = 1.0 / len(p2_candidates) if p2_candidates else 0.0
    
    return p1_pos, p1_conf, p2_pos, p2_conf
