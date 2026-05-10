"""
Interactive HSV Parameter Tuner for P1/P2 Detection.
Use this script to find optimal color ranges for different game environments.

Usage:
    1. Run this script while the game is visible
    2. Adjust sliders to tune HSV ranges for P1 (Yellow) and P2 (Blue)
    3. Press 'S' to save the current parameters
    4. Press 'Q' to quit

The script captures the screen and shows:
    - Original image with detected markers
    - P1 color mask (yellow)
    - P2 color mask (blue)
"""
import cv2
import numpy as np
import mss
import pygetwindow as gw
import json
import os

# === DEFAULT PARAMETERS (will be loaded/saved from params.json) ===
DEFAULT_PARAMS = {
    # P1 Yellow
    "p1_h_low": 15,
    "p1_h_high": 50,
    "p1_s_low": 40,
    "p1_s_high": 255,
    "p1_v_low": 80,
    "p1_v_high": 255,
    # P2 Blue
    "p2_h_low": 80,
    "p2_h_high": 105,
    "p2_s_low": 60,
    "p2_s_high": 255,
    "p2_v_low": 60,
    "p2_v_high": 255,
    # Template matching
    "threshold": 50,  # 0-100, will be converted to 0.0-1.0
    # Saturation boost
    "sat_boost": 20,
}

PARAMS_FILE = "detection_params.json"


def load_params():
    """Load parameters from file or use defaults."""
    if os.path.exists(PARAMS_FILE):
        try:
            with open(PARAMS_FILE, 'r') as f:
                loaded = json.load(f)
                return {**DEFAULT_PARAMS, **loaded}
        except:
            pass
    return DEFAULT_PARAMS.copy()


def save_params(params):
    """Save current parameters to file."""
    with open(PARAMS_FILE, 'w') as f:
        json.dump(params, f, indent=2)
    print(f"[SAVED] Parameters saved to {PARAMS_FILE}")


def create_trackbars(window_name, params):
    """Create OpenCV trackbars for parameter adjustment."""
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 400, 600)
    
    # P1 Yellow trackbars
    cv2.createTrackbar("P1 H Low", window_name, params["p1_h_low"], 180, lambda x: None)
    cv2.createTrackbar("P1 H High", window_name, params["p1_h_high"], 180, lambda x: None)
    cv2.createTrackbar("P1 S Low", window_name, params["p1_s_low"], 255, lambda x: None)
    cv2.createTrackbar("P1 S High", window_name, params["p1_s_high"], 255, lambda x: None)
    cv2.createTrackbar("P1 V Low", window_name, params["p1_v_low"], 255, lambda x: None)
    cv2.createTrackbar("P1 V High", window_name, params["p1_v_high"], 255, lambda x: None)
    
    # P2 Blue trackbars
    cv2.createTrackbar("P2 H Low", window_name, params["p2_h_low"], 180, lambda x: None)
    cv2.createTrackbar("P2 H High", window_name, params["p2_h_high"], 180, lambda x: None)
    cv2.createTrackbar("P2 S Low", window_name, params["p2_s_low"], 255, lambda x: None)
    cv2.createTrackbar("P2 S High", window_name, params["p2_s_high"], 255, lambda x: None)
    cv2.createTrackbar("P2 V Low", window_name, params["p2_v_low"], 255, lambda x: None)
    cv2.createTrackbar("P2 V High", window_name, params["p2_v_high"], 255, lambda x: None)
    
    # Other settings
    cv2.createTrackbar("Threshold", window_name, params["threshold"], 100, lambda x: None)
    cv2.createTrackbar("Sat Boost", window_name, params["sat_boost"], 100, lambda x: None)


def get_trackbar_values(window_name):
    """Read all trackbar values."""
    return {
        "p1_h_low": cv2.getTrackbarPos("P1 H Low", window_name),
        "p1_h_high": cv2.getTrackbarPos("P1 H High", window_name),
        "p1_s_low": cv2.getTrackbarPos("P1 S Low", window_name),
        "p1_s_high": cv2.getTrackbarPos("P1 S High", window_name),
        "p1_v_low": cv2.getTrackbarPos("P1 V Low", window_name),
        "p1_v_high": cv2.getTrackbarPos("P1 V High", window_name),
        "p2_h_low": cv2.getTrackbarPos("P2 H Low", window_name),
        "p2_h_high": cv2.getTrackbarPos("P2 H High", window_name),
        "p2_s_low": cv2.getTrackbarPos("P2 S Low", window_name),
        "p2_s_high": cv2.getTrackbarPos("P2 S High", window_name),
        "p2_v_low": cv2.getTrackbarPos("P2 V Low", window_name),
        "p2_v_high": cv2.getTrackbarPos("P2 V High", window_name),
        "threshold": cv2.getTrackbarPos("Threshold", window_name),
        "sat_boost": cv2.getTrackbarPos("Sat Boost", window_name),
    }


def find_candidates(hsv, lower, upper, min_area=30, max_area=3000):
    """Find color candidate regions."""
    mask = cv2.inRange(hsv, lower, upper)
    
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if min_area <= area <= max_area:
            x, y, w, h = cv2.boundingRect(contour)
            cx = x + w // 2
            cy = y + h // 2
            candidates.append((cx, cy, (x, y, w, h), area))
    
    return candidates, mask


def get_game_window():
    """Find and return game window region."""
    try:
        windows = gw.getWindowsWithTitle('Path of Exile 2')
        if windows:
            win = windows[0]
            TITLE_BAR = 40
            BORDER = 8
            return {
                "top": int(win.top) + TITLE_BAR,
                "left": int(win.left) + BORDER,
                "width": int(win.width) - (BORDER * 2),
                "height": int(win.height) - TITLE_BAR - BORDER
            }
    except:
        pass
    
    # Fallback to primary monitor
    with mss.mss() as sct:
        mon = sct.monitors[1]
        return {"top": mon["top"], "left": mon["left"], 
                "width": mon["width"], "height": mon["height"]}


def main():
    print("=" * 60)
    print("  HSV Parameter Tuner for P1/P2 Detection")
    print("=" * 60)
    print("\nControls:")
    print("  S - Save current parameters")
    print("  R - Reset to defaults")
    print("  C - Capture current frame to file")
    print("  Q - Quit")
    print("-" * 60)
    
    params = load_params()
    monitor = get_game_window()
    print(f"Capture region: {monitor}")
    
    ctrl_window = "HSV Parameters"
    create_trackbars(ctrl_window, params)
    
    with mss.mss() as sct:
        while True:
            # Capture screen
            screenshot = sct.grab(monitor)
            img = np.array(screenshot)
            img_bgr = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            
            # Get current params
            params = get_trackbar_values(ctrl_window)
            
            # Apply saturation boost
            hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
            if params["sat_boost"] > 0:
                hsv[:, :, 1] = cv2.add(hsv[:, :, 1], params["sat_boost"])
            
            # P1 detection
            p1_lower = np.array([params["p1_h_low"], params["p1_s_low"], params["p1_v_low"]])
            p1_upper = np.array([params["p1_h_high"], params["p1_s_high"], params["p1_v_high"]])
            p1_candidates, p1_mask = find_candidates(hsv, p1_lower, p1_upper)
            
            # P2 detection
            p2_lower = np.array([params["p2_h_low"], params["p2_s_low"], params["p2_v_low"]])
            p2_upper = np.array([params["p2_h_high"], params["p2_s_high"], params["p2_v_high"]])
            p2_candidates, p2_mask = find_candidates(hsv, p2_lower, p2_upper)
            
            # Draw results on image
            result = img_bgr.copy()
            
            # Draw P1 candidates (Yellow box)
            for cx, cy, (x, y, w, h), area in p1_candidates:
                cv2.rectangle(result, (x, y), (x+w, y+h), (0, 255, 255), 2)
                cv2.putText(result, f"P1 ({area})", (x, y-5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            
            # Draw P2 candidates (Cyan box)
            for cx, cy, (x, y, w, h), area in p2_candidates:
                cv2.rectangle(result, (x, y), (x+w, y+h), (255, 255, 0), 2)
                cv2.putText(result, f"P2 ({area})", (x, y-5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            
            # Status text
            status = f"P1 candidates: {len(p1_candidates)} | P2 candidates: {len(p2_candidates)} | Threshold: {params['threshold']/100:.2f}"
            cv2.putText(result, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Resize for display
            scale = 0.6
            h, w = result.shape[:2]
            result_small = cv2.resize(result, (int(w*scale), int(h*scale)))
            p1_mask_small = cv2.resize(p1_mask, (int(w*scale)//2, int(h*scale)//2))
            p2_mask_small = cv2.resize(p2_mask, (int(w*scale)//2, int(h*scale)//2))
            
            # Show windows
            cv2.imshow("Detection Result", result_small)
            cv2.imshow("P1 Mask (Yellow)", p1_mask_small)
            cv2.imshow("P2 Mask (Blue)", p2_mask_small)
            
            # Handle keyboard input
            key = cv2.waitKey(30) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                save_params(params)
                print_code_snippet(params)
            elif key == ord('r'):
                params = DEFAULT_PARAMS.copy()
                # Reset trackbars (recreate window)
                cv2.destroyWindow(ctrl_window)
                create_trackbars(ctrl_window, params)
                print("[RESET] Parameters reset to defaults")
            elif key == ord('c'):
                cv2.imwrite("debug_tuner_capture.png", img_bgr)
                cv2.imwrite("debug_tuner_p1_mask.png", p1_mask)
                cv2.imwrite("debug_tuner_p2_mask.png", p2_mask)
                print("[CAPTURE] Saved debug images")
    
    cv2.destroyAllWindows()


def print_code_snippet(params):
    """Print code snippet to paste into color_detector.py"""
    print("\n" + "=" * 60)
    print("Copy this into color_detector.py:")
    print("=" * 60)
    print(f"""
# P1 Yellow/Gold color range in HSV
P1_HSV_LOWER = np.array([{params['p1_h_low']}, {params['p1_s_low']}, {params['p1_v_low']}])
P1_HSV_UPPER = np.array([{params['p1_h_high']}, {params['p1_s_high']}, {params['p1_v_high']}])

# P2 Blue/Cyan color range in HSV
P2_HSV_LOWER = np.array([{params['p2_h_low']}, {params['p2_s_low']}, {params['p2_v_low']}])
P2_HSV_UPPER = np.array([{params['p2_h_high']}, {params['p2_s_high']}, {params['p2_v_high']}])

# In detect_hybrid():
hsv[:, :, 1] = cv2.add(hsv[:, :, 1], {params['sat_boost']})  # Saturation boost
threshold = {params['threshold']/100:.2f}  # Template matching threshold
""")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
