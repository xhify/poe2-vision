"""
Color Matching Parameter Test Script
Tests different HSV color ranges and thresholds on failure images.
Helps find optimal parameters before applying to main program.
"""
import cv2
import numpy as np
import os
import glob
from datetime import datetime

# ========== ADJUSTABLE PARAMETERS ==========
# Modify these to test different values

# P1 Yellow color range in HSV
P1_H_LOW = 15
P1_H_HIGH = 50
P1_S_LOW = 40
P1_S_HIGH = 255
P1_V_LOW = 80
P1_V_HIGH = 255

# P2 Blue color range in HSV
P2_H_LOW = 80
P2_H_HIGH = 105
P2_S_LOW = 60
P2_S_HIGH = 255
P2_V_LOW = 60
P2_V_HIGH = 255

# Detection settings
MIN_AREA = 30
MAX_AREA = 3000
TEMPLATE_THRESHOLD = 0.55  # Try: 0.45, 0.50, 0.55, 0.60
SATURATION_BOOST = 20
PATCH_MARGIN = 50

# ============================================


def load_templates():
    """Load P1 and P2 templates"""
    t1 = cv2.imread("template_p1.png", cv2.IMREAD_GRAYSCALE)
    t2 = cv2.imread("template_p2.png", cv2.IMREAD_GRAYSCALE)
    if t1 is None or t2 is None:
        print("ERROR: Could not load templates!")
        return None, None
    return t1, t2


def find_color_candidates(hsv, lower, upper, h, w, exclude_top_center=True):
    """Find color candidates with exclusion zone"""
    mask = cv2.inRange(hsv, lower, upper)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    if exclude_top_center:
        exclude_top = int(h * 0.12)
        exclude_left = int(w * 0.30)
        exclude_right = int(w * 0.70)
        mask[0:exclude_top, exclude_left:exclude_right] = 0
    
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if MIN_AREA <= area <= MAX_AREA:
            x, y, w_box, h_box = cv2.boundingRect(contour)
            cx = x + w_box // 2
            cy = y + h_box // 2
            candidates.append((cx, cy, (x, y, w_box, h_box), area))
    
    return candidates


def verify_with_template(gray, candidates, template, threshold):
    """Verify candidates with template matching"""
    if not candidates or template is None:
        return None, 0.0
    
    t_h, t_w = template.shape[:2]
    img_h, img_w = gray.shape[:2]
    
    best_pos = None
    best_score = 0.0
    
    for cx, cy, bbox, area in candidates:
        x1 = max(0, cx - PATCH_MARGIN)
        y1 = max(0, cy - PATCH_MARGIN)
        x2 = min(img_w, cx + PATCH_MARGIN)
        y2 = min(img_h, cy + PATCH_MARGIN)
        
        if (x2 - x1) < t_w or (y2 - y1) < t_h:
            continue
            
        patch = gray[y1:y2, x1:x2]
        result = cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)
        
        if max_val > best_score and max_val >= threshold:
            best_score = max_val
            best_pos = (x1 + max_loc[0] + t_w // 2, y1 + max_loc[1] + t_h // 2)
    
    return best_pos, best_score


def test_detection(image_path, t1, t2):
    """Test detection on single image with current parameters"""
    img = cv2.imread(image_path)
    if img is None:
        return None, None, 0, 0
    
    h, w = img.shape[:2]
    
    # Apply saturation boost
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hsv[:, :, 1] = cv2.add(hsv[:, :, 1], SATURATION_BOOST)
    
    # Grayscale with CLAHE
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    
    # Build HSV ranges
    p1_lower = np.array([P1_H_LOW, P1_S_LOW, P1_V_LOW])
    p1_upper = np.array([P1_H_HIGH, P1_S_HIGH, P1_V_HIGH])
    p2_lower = np.array([P2_H_LOW, P2_S_LOW, P2_V_LOW])
    p2_upper = np.array([P2_H_HIGH, P2_S_HIGH, P2_V_HIGH])
    
    # Find candidates
    p1_candidates = find_color_candidates(hsv, p1_lower, p1_upper, h, w)
    p2_candidates = find_color_candidates(hsv, p2_lower, p2_upper, h, w)
    
    # Template verify
    p1_pos, p1_score = verify_with_template(gray, p1_candidates, t1, TEMPLATE_THRESHOLD)
    p2_pos, p2_score = verify_with_template(gray, p2_candidates, t2, TEMPLATE_THRESHOLD)
    
    return p1_pos, p2_pos, p1_score, p2_score


def main():
    print("=" * 70)
    print("  Color Matching Parameter Test")
    print("=" * 70)
    print(f"\n  Current Parameters:")
    print(f"    P1 HSV: [{P1_H_LOW}-{P1_H_HIGH}], S[{P1_S_LOW}-{P1_S_HIGH}], V[{P1_V_LOW}-{P1_V_HIGH}]")
    print(f"    P2 HSV: [{P2_H_LOW}-{P2_H_HIGH}], S[{P2_S_LOW}-{P2_S_HIGH}], V[{P2_V_LOW}-{P2_V_HIGH}]")
    print(f"    Template Threshold: {TEMPLATE_THRESHOLD}")
    print(f"    Area Range: {MIN_AREA}-{MAX_AREA}")
    print(f"    Saturation Boost: {SATURATION_BOOST}")
    print("-" * 70)
    
    # Load templates
    t1, t2 = load_templates()
    if t1 is None:
        return
    
    # Find test images
    images = glob.glob("debug_failures/*.png")
    if not images:
        print("No images found in debug_failures/")
        return
    
    print(f"\nTesting {len(images)} images...\n")
    
    p1_success = 0
    p2_success = 0
    both_success = 0
    
    for img_path in sorted(images):
        filename = os.path.basename(img_path)
        p1_pos, p2_pos, p1_score, p2_score = test_detection(img_path, t1, t2)
        
        p1_ok = p1_pos is not None
        p2_ok = p2_pos is not None
        
        if p1_ok: p1_success += 1
        if p2_ok: p2_success += 1
        if p1_ok and p2_ok: both_success += 1
        
        p1_s = f"P1:{p1_score:.2f}" if p1_ok else "P1:FAIL"
        p2_s = f"P2:{p2_score:.2f}" if p2_ok else "P2:FAIL"
        status = "✓ BOTH" if (p1_ok and p2_ok) else ("~ ONE" if (p1_ok or p2_ok) else "✗ NONE")
        
        print(f"  {status:8} | {p1_s:10} | {p2_s:10} | {filename}")
    
    # Summary
    print("\n" + "=" * 70)
    print("  RESULTS")
    print("=" * 70)
    print(f"  Images tested: {len(images)}")
    print(f"  P1 detected: {p1_success}/{len(images)} ({100*p1_success/len(images):.1f}%)")
    print(f"  P2 detected: {p2_success}/{len(images)} ({100*p2_success/len(images):.1f}%)")
    print(f"  Both detected: {both_success}/{len(images)} ({100*both_success/len(images):.1f}%)")
    print("=" * 70)
    
    print(f"\n  To apply these parameters, modify color_detector.py:")
    print(f"    P1_HSV_LOWER = np.array([{P1_H_LOW}, {P1_S_LOW}, {P1_V_LOW}])")
    print(f"    P1_HSV_UPPER = np.array([{P1_H_HIGH}, {P1_S_HIGH}, {P1_V_HIGH}])")
    print(f"    P2_HSV_LOWER = np.array([{P2_H_LOW}, {P2_S_LOW}, {P2_V_LOW}])")
    print(f"    P2_HSV_UPPER = np.array([{P2_H_HIGH}, {P2_S_HIGH}, {P2_V_HIGH}])")
    print(f"    threshold = {TEMPLATE_THRESHOLD}")


if __name__ == "__main__":
    main()
