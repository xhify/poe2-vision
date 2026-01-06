"""
Quick analysis script to check why P2 detection failed on a specific image.
"""
import cv2
import numpy as np
import sys

# Current HSV ranges from color_detector.py
P1_HSV_LOWER = np.array([15, 40, 80])
P1_HSV_UPPER = np.array([50, 255, 255])

P2_HSV_LOWER = np.array([80, 60, 60])
P2_HSV_UPPER = np.array([105, 255, 255])

def analyze_image(image_path):
    print(f"\n{'='*60}")
    print(f"Analyzing: {image_path}")
    print('='*60)
    
    img = cv2.imread(image_path)
    if img is None:
        print("ERROR: Failed to load image!")
        return
    
    h, w = img.shape[:2]
    print(f"Image size: {w}x{h}")
    
    # Convert to HSV
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # Apply saturation boost (as in detect_hybrid)
    hsv_boosted = hsv.copy()
    hsv_boosted[:, :, 1] = cv2.add(hsv_boosted[:, :, 1], 20)
    
    # Create masks
    p1_mask = cv2.inRange(hsv_boosted, P1_HSV_LOWER, P1_HSV_UPPER)
    p2_mask = cv2.inRange(hsv_boosted, P2_HSV_LOWER, P2_HSV_UPPER)
    
    # Apply exclusion zone
    exclude_top = int(h * 0.12)
    exclude_left = int(w * 0.30)
    exclude_right = int(w * 0.70)
    p1_mask[0:exclude_top, exclude_left:exclude_right] = 0
    p2_mask[0:exclude_top, exclude_left:exclude_right] = 0
    
    # Find contours
    kernel = np.ones((3, 3), np.uint8)
    p1_mask = cv2.morphologyEx(p1_mask, cv2.MORPH_OPEN, kernel)
    p1_mask = cv2.morphologyEx(p1_mask, cv2.MORPH_CLOSE, kernel)
    p2_mask = cv2.morphologyEx(p2_mask, cv2.MORPH_OPEN, kernel)
    p2_mask = cv2.morphologyEx(p2_mask, cv2.MORPH_CLOSE, kernel)
    
    p1_contours, _ = cv2.findContours(p1_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    p2_contours, _ = cv2.findContours(p2_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    print(f"\nP1 mask pixels: {np.sum(p1_mask > 0)}")
    print(f"P2 mask pixels: {np.sum(p2_mask > 0)}")
    print(f"P1 contours found: {len(p1_contours)}")
    print(f"P2 contours found: {len(p2_contours)}")
    
    # Analyze contours
    MIN_AREA = 30
    MAX_AREA = 3000
    
    print(f"\n--- P1 Candidates (area {MIN_AREA}-{MAX_AREA}) ---")
    p1_valid = 0
    for i, c in enumerate(p1_contours):
        area = cv2.contourArea(c)
        x, y, w_box, h_box = cv2.boundingRect(c)
        if MIN_AREA <= area <= MAX_AREA:
            p1_valid += 1
            print(f"  [{i}] Area={area:.0f} @ ({x},{y}) size={w_box}x{h_box}")
        elif area > 10:
            print(f"  [{i}] REJECTED Area={area:.0f} @ ({x},{y})")
    print(f"Valid P1 candidates: {p1_valid}")
    
    print(f"\n--- P2 Candidates (area {MIN_AREA}-{MAX_AREA}) ---")
    p2_valid = 0
    for i, c in enumerate(p2_contours):
        area = cv2.contourArea(c)
        x, y, w_box, h_box = cv2.boundingRect(c)
        if MIN_AREA <= area <= MAX_AREA:
            p2_valid += 1
            print(f"  [{i}] Area={area:.0f} @ ({x},{y}) size={w_box}x{h_box}")
        elif area > 10:
            print(f"  [{i}] REJECTED Area={area:.0f} @ ({x},{y})")
    print(f"Valid P2 candidates: {p2_valid}")
    
    # Save debug images
    result = img.copy()
    cv2.rectangle(result, (exclude_left, 0), (exclude_right, exclude_top), (0, 0, 255), 2)  # Exclusion zone
    
    for c in p1_contours:
        area = cv2.contourArea(c)
        if MIN_AREA <= area <= MAX_AREA:
            x, y, w_box, h_box = cv2.boundingRect(c)
            cv2.rectangle(result, (x, y), (x+w_box, y+h_box), (0, 255, 255), 2)
    
    for c in p2_contours:
        area = cv2.contourArea(c)
        if MIN_AREA <= area <= MAX_AREA:
            x, y, w_box, h_box = cv2.boundingRect(c)
            cv2.rectangle(result, (x, y), (x+w_box, y+h_box), (255, 255, 0), 2)
    
    cv2.imwrite("debug_analysis_result.png", result)
    cv2.imwrite("debug_analysis_p1_mask.png", p1_mask)
    cv2.imwrite("debug_analysis_p2_mask.png", p2_mask)
    print(f"\nSaved: debug_analysis_result.png, debug_analysis_p1_mask.png, debug_analysis_p2_mask.png")
    
    # Sample HSV values from center of image
    print(f"\n--- HSV Sample from P2 marker region (if visible) ---")
    # Try to find blue-ish regions
    blue_mask = cv2.inRange(hsv, np.array([70, 30, 30]), np.array([130, 255, 255]))
    blue_contours, _ = cv2.findContours(blue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    for c in blue_contours[:5]:  # First 5
        area = cv2.contourArea(c)
        if area > 20:
            x, y, w_box, h_box = cv2.boundingRect(c)
            cx, cy = x + w_box//2, y + h_box//2
            hsv_val = hsv[cy, cx]
            print(f"  Found blue region @ ({cx},{cy}): H={hsv_val[0]}, S={hsv_val[1]}, V={hsv_val[2]}")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        analyze_image(sys.argv[1])
    else:
        # Default to analyzing the specific failed image
        analyze_image("debug_failures/fail_20251231_235318_P2.png")
