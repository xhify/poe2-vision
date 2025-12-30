import cv2
import numpy as np

def detect_players(image_path="frame_poe2.png", t1_path="template_p1.png", t2_path="template_p2.png"):
    img_rgb = cv2.imread(image_path)
    if img_rgb is None:
        print(f"Error: {image_path} not found.")
        return

    img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_BGR2GRAY)
    
    templates = {'P1': t1_path, 'P2': t2_path}
    positions = {}

    for name, path in templates.items():
        template = cv2.imread(path, 0)
        if template is None:
            print(f"Error: {path} not found.")
            continue
            
        w, h = template.shape[::-1]
        
        res = cv2.matchTemplate(img_gray, template, cv2.TM_CCOEFF_NORMED)
        threshold = 0.8
        loc = np.where(res >= threshold)
        
        points = list(zip(*loc[::-1]))
        if points:
            # Take the best match (max value)
            min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)
            top_left = max_loc
            bottom_right = (top_left[0] + w, top_left[1] + h)
            center = (top_left[0] + w//2, top_left[1] + h//2)
            
            positions[name] = center
            print(f"Found {name} at {center} (Confidence: {max_val:.2f})")
            
            cv2.rectangle(img_rgb, top_left, bottom_right, (0, 0, 255), 2)
            cv2.putText(img_rgb, name, (top_left[0], top_left[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)
        else:
            print(f"{name} not found (Threshold: {threshold})")

    cv2.imwrite("debug_detection.png", img_rgb)
    print("Saved result to debug_detection.png")
    
    if 'P1' in positions and 'P2' in positions:
        p1 = positions['P1']
        p2 = positions['P2']
        dist = np.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)
        print(f"Distance P1-P2: {dist:.2f} pixels")
        
        # Vector P2 -> P1
        vec = (p1[0] - p2[0], p1[1] - p2[1])
        print(f"Vector to target: {vec}")

if __name__ == "__main__":
    detect_players()
