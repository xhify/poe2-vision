"""
Auto Parameter Optimizer
Automatically finds optimal HSV and threshold parameters by grid search on test images.
"""
import cv2
import numpy as np
import glob
import os
from itertools import product

# Load templates
t1 = cv2.imread("template_p1.png", cv2.IMREAD_GRAYSCALE)
t2 = cv2.imread("template_p2.png", cv2.IMREAD_GRAYSCALE)

def find_and_verify(gray, mask, template, threshold, min_area=30, max_area=3000):
    """Find candidates and verify with template matching"""
    if template is None:
        return None, 0.0
    
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    t_h, t_w = template.shape[:2]
    img_h, img_w = gray.shape[:2]
    
    best_pos = None
    best_score = 0.0
    
    for contour in contours:
        area = cv2.contourArea(contour)
        if min_area <= area <= max_area:
            x, y, w, h = cv2.boundingRect(contour)
            cx, cy = x + w // 2, y + h // 2
            
            x1 = max(0, cx - 50)
            y1 = max(0, cy - 50)
            x2 = min(img_w, cx + 50)
            y2 = min(img_h, cy + 50)
            
            if (x2 - x1) < t_w or (y2 - y1) < t_h:
                continue
            
            patch = gray[y1:y2, x1:x2]
            result = cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(result)
            
            if max_val > best_score and max_val >= threshold:
                best_score = max_val
                best_pos = (x1 + max_loc[0] + t_w // 2, y1 + max_loc[1] + t_h // 2)
    
    return best_pos, best_score


def test_params(images, params):
    """Test parameters on all images, return success rate"""
    p1_success = 0
    p2_success = 0
    both_success = 0
    
    for img in images:
        h, w = img.shape[:2]
        
        # Apply saturation boost
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        hsv[:, :, 1] = cv2.add(hsv[:, :, 1], params["sat_boost"])
        
        # Grayscale with CLAHE
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        
        # HSV ranges
        p1_lower = np.array([params["p1_h_low"], params["p1_s_low"], params["p1_v_low"]])
        p1_upper = np.array([params["p1_h_high"], 255, 255])
        p2_lower = np.array([params["p2_h_low"], params["p2_s_low"], params["p2_v_low"]])
        p2_upper = np.array([params["p2_h_high"], 255, 255])
        
        # Create masks
        p1_mask = cv2.inRange(hsv, p1_lower, p1_upper)
        p2_mask = cv2.inRange(hsv, p2_lower, p2_upper)
        
        # Exclusion zone
        exclude_top = int(h * 0.12)
        exclude_left = int(w * 0.30)
        exclude_right = int(w * 0.70)
        p1_mask[0:exclude_top, exclude_left:exclude_right] = 0
        p2_mask[0:exclude_top, exclude_left:exclude_right] = 0
        
        # Morphology
        kernel = np.ones((3, 3), np.uint8)
        p1_mask = cv2.morphologyEx(p1_mask, cv2.MORPH_OPEN, kernel)
        p1_mask = cv2.morphologyEx(p1_mask, cv2.MORPH_CLOSE, kernel)
        p2_mask = cv2.morphologyEx(p2_mask, cv2.MORPH_OPEN, kernel)
        p2_mask = cv2.morphologyEx(p2_mask, cv2.MORPH_CLOSE, kernel)
        
        # Verify
        p1_pos, _ = find_and_verify(gray, p1_mask, t1, params["threshold"])
        p2_pos, _ = find_and_verify(gray, p2_mask, t2, params["threshold"])
        
        if p1_pos: p1_success += 1
        if p2_pos: p2_success += 1
        if p1_pos and p2_pos: both_success += 1
    
    n = len(images)
    return {
        "p1_rate": p1_success / n if n > 0 else 0,
        "p2_rate": p2_success / n if n > 0 else 0,
        "both_rate": both_success / n if n > 0 else 0,
    }


def optimize():
    """Run grid search to find optimal parameters"""
    print("=" * 70)
    print("  Automatic Parameter Optimizer")
    print("=" * 70)
    
    # Load test images
    image_files = glob.glob("debug_failures/*.png")
    if not image_files:
        print("No images found in debug_failures/")
        return
    
    images = [cv2.imread(f) for f in image_files]
    images = [img for img in images if img is not None]
    print(f"Loaded {len(images)} test images\n")
    
    # Parameter search space (reduced for speed)
    search_space = {
        # P1 Yellow - search around known good values
        "p1_h_low": [10, 15, 20],
        "p1_h_high": [45, 50, 55],
        "p1_s_low": [30, 40, 50],
        "p1_v_low": [70, 80, 90],
        
        # P2 Blue - search around known good values
        "p2_h_low": [75, 80, 85],
        "p2_h_high": [100, 105, 110],
        "p2_s_low": [50, 60, 70],
        "p2_v_low": [50, 60, 70],
        
        # Detection
        "threshold": [0.40, 0.45, 0.50, 0.55],
        "sat_boost": [15, 20, 25],
    }
    
    # Calculate total combinations
    total = 1
    for v in search_space.values():
        total *= len(v)
    print(f"Testing {total} parameter combinations...\n")
    
    # Grid search
    best_params = None
    best_score = 0
    tested = 0
    
    keys = list(search_space.keys())
    values = list(search_space.values())
    
    for combo in product(*values):
        params = dict(zip(keys, combo))
        result = test_params(images, params)
        
        # Score: prioritize both_rate, then average of p1 and p2
        score = result["both_rate"] * 2 + result["p1_rate"] + result["p2_rate"]
        
        if score > best_score:
            best_score = score
            best_params = params.copy()
            best_result = result.copy()
            print(f"  New best! Both:{result['both_rate']*100:.1f}% P1:{result['p1_rate']*100:.1f}% P2:{result['p2_rate']*100:.1f}%")
        
        tested += 1
        if tested % 100 == 0:
            print(f"  Progress: {tested}/{total} ({100*tested/total:.1f}%)")
    
    # Print results
    print("\n" + "=" * 70)
    print("  OPTIMAL PARAMETERS FOUND")
    print("=" * 70)
    print(f"\n  Detection Rate:")
    print(f"    P1: {best_result['p1_rate']*100:.1f}%")
    print(f"    P2: {best_result['p2_rate']*100:.1f}%")
    print(f"    Both: {best_result['both_rate']*100:.1f}%")
    
    print(f"\n  Optimal Parameters:")
    print(f"    P1 H: {best_params['p1_h_low']}-{best_params['p1_h_high']}")
    print(f"    P1 S: {best_params['p1_s_low']}-255")
    print(f"    P1 V: {best_params['p1_v_low']}-255")
    print(f"    P2 H: {best_params['p2_h_low']}-{best_params['p2_h_high']}")
    print(f"    P2 S: {best_params['p2_s_low']}-255")
    print(f"    P2 V: {best_params['p2_v_low']}-255")
    print(f"    Threshold: {best_params['threshold']}")
    print(f"    Sat Boost: {best_params['sat_boost']}")
    
    # Generate code
    print("\n  Copy this to color_detector.py:")
    print("-" * 50)
    code = f"""
P1_HSV_LOWER = np.array([{best_params['p1_h_low']}, {best_params['p1_s_low']}, {best_params['p1_v_low']}])
P1_HSV_UPPER = np.array([{best_params['p1_h_high']}, 255, 255])
P2_HSV_LOWER = np.array([{best_params['p2_h_low']}, {best_params['p2_s_low']}, {best_params['p2_v_low']}])
P2_HSV_UPPER = np.array([{best_params['p2_h_high']}, 255, 255])

# In detect_hybrid:
hsv[:, :, 1] = cv2.add(hsv[:, :, 1], {best_params['sat_boost']})

# In auto_follow.py:
threshold = {best_params['threshold']}
"""
    print(code)
    print("-" * 50)
    print("=" * 70)


if __name__ == "__main__":
    optimize()
