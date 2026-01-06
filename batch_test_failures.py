"""
Batch test script to verify detection on all failure images.
Uses the improved parameters to see how many would now be detected.
"""
import cv2
import numpy as np
import os
import glob

# Current improved HSV ranges
P1_HSV_LOWER = np.array([15, 40, 80])
P1_HSV_UPPER = np.array([50, 255, 255])
P2_HSV_LOWER = np.array([80, 60, 60])
P2_HSV_UPPER = np.array([105, 255, 255])

MIN_AREA = 30
MAX_AREA = 3000
PATCH_MARGIN = 50
SAT_BOOST = 20
THRESHOLD = 0.45  # New lowered threshold


def find_color_candidates(hsv, lower, upper, h, w, exclude_top_center=True):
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


def verify_with_template(img_gray, candidates, template, threshold):
    if not candidates or template is None:
        return None, 0.0
    
    t_h, t_w = template.shape[:2]
    img_h, img_w = img_gray.shape[:2]
    
    best_pos = None
    best_score = 0.0
    
    for cx, cy, bbox, area in candidates:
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


def test_detection(image_path, t1, t2):
    """Test detection on a single image. Returns (p1_detected, p2_detected, p1_score, p2_score)"""
    img = cv2.imread(image_path)
    if img is None:
        return False, False, 0, 0
    
    h, w = img.shape[:2]
    
    # Apply saturation boost
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hsv[:, :, 1] = cv2.add(hsv[:, :, 1], SAT_BOOST)
    
    # Grayscale with CLAHE
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    
    # Find candidates
    p1_candidates = find_color_candidates(hsv, P1_HSV_LOWER, P1_HSV_UPPER, h, w)
    p2_candidates = find_color_candidates(hsv, P2_HSV_LOWER, P2_HSV_UPPER, h, w)
    
    # Verify with templates
    p1_pos, p1_score = verify_with_template(gray, p1_candidates, t1, THRESHOLD)
    p2_pos, p2_score = verify_with_template(gray, p2_candidates, t2, THRESHOLD)
    
    return p1_pos is not None, p2_pos is not None, p1_score, p2_score


def main():
    print("=" * 70)
    print("  Batch Detection Test on Failure Images")
    print("  Using: threshold=0.45, sat_boost=20, exclusion zone enabled")
    print("=" * 70)
    
    # Load templates
    t1 = cv2.imread("template_p1.png", cv2.IMREAD_GRAYSCALE)
    t2 = cv2.imread("template_p2.png", cv2.IMREAD_GRAYSCALE)
    
    if t1 is None or t2 is None:
        print("ERROR: Could not load templates!")
        return
    
    # Find all failure images
    failure_images = glob.glob("debug_failures/*.png")
    
    if not failure_images:
        print("No failure images found in debug_failures/")
        return
    
    print(f"\nTesting {len(failure_images)} images...\n")
    
    # Results
    p1_success = 0
    p2_success = 0
    both_success = 0
    results = []
    
    for img_path in sorted(failure_images):
        filename = os.path.basename(img_path)
        p1_ok, p2_ok, p1_score, p2_score = test_detection(img_path, t1, t2)
        
        # Check what was originally lost (from filename)
        was_p1_lost = "_P1" in filename
        was_p2_lost = "_P2" in filename
        
        # Would we now detect it?
        p1_fixed = was_p1_lost and p1_ok
        p2_fixed = was_p2_lost and p2_ok
        
        status = ""
        if p1_fixed or p2_fixed:
            status = "✓ FIXED"
        elif p1_ok or p2_ok:
            status = "~ PARTIAL"
        else:
            status = "✗ STILL FAIL"
        
        results.append((filename, p1_ok, p2_ok, p1_score, p2_score, status))
        
        if p1_ok:
            p1_success += 1
        if p2_ok:
            p2_success += 1
        if p1_ok and p2_ok:
            both_success += 1
        
        # Print result
        p1_s = f"P1:{p1_score:.2f}" if p1_ok else "P1:FAIL"
        p2_s = f"P2:{p2_score:.2f}" if p2_ok else "P2:FAIL"
        print(f"  {status:12} | {p1_s:10} | {p2_s:10} | {filename}")
    
    # Summary
    print("\n" + "=" * 70)
    print("  SUMMARY")
    print("=" * 70)
    print(f"  Total images tested: {len(failure_images)}")
    print(f"  P1 detected: {p1_success}/{len(failure_images)} ({100*p1_success/len(failure_images):.1f}%)")
    print(f"  P2 detected: {p2_success}/{len(failure_images)} ({100*p2_success/len(failure_images):.1f}%)")
    print(f"  Both detected: {both_success}/{len(failure_images)} ({100*both_success/len(failure_images):.1f}%)")
    
    fixed_count = sum(1 for r in results if "FIXED" in r[5])
    print(f"\n  Issues FIXED with new params: {fixed_count}/{len(failure_images)}")


if __name__ == "__main__":
    main()
