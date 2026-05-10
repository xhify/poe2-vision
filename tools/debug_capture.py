import mss
import pygetwindow as gw
import cv2
import numpy as np
import time

def debug_capture():
    print("=== Debug Screen Capture Info ===")
    
    # 1. MSS Monitor Info
    with mss.mss() as sct:
        print(f"MSS Monitors: {sct.monitors}")
        
        # Capture full desktop (Monitor 0 is usually all monitors combined, 1 is primary)
        full_screenshot = sct.grab(sct.monitors[0])
        full_img = np.array(full_screenshot)
        full_img = cv2.cvtColor(full_img, cv2.COLOR_BGRA2BGR)
        cv2.imwrite("debug_desktop_full.png", full_img)
        print("Saved debug_desktop_full.png (All Monitors)")
        
        if len(sct.monitors) > 1:
            prim_screenshot = sct.grab(sct.monitors[1])
            prim_img = np.array(prim_screenshot)
            prim_img = cv2.cvtColor(prim_img, cv2.COLOR_BGRA2BGR)
            cv2.imwrite("debug_desktop_prim.png", prim_img)
            print("Saved debug_desktop_prim.png (Primary Monitor)")

    # 2. Window Info
    try:
        windows = gw.getWindowsWithTitle('Path of Exile 2')
        if not windows:
            print("ERROR: Window 'Path of Exile 2' not found!")
        else:
            for i, win in enumerate(windows):
                print(f"\nWindow {i}: '{win.title}'")
                print(f"  Geometry: left={win.left}, top={win.top}, width={win.width}, height={win.height}")
                print(f"  State: isMaximized={win.isMaximized}, isActive={win.isActive}, isMinimized={win.isMinimized}")
                
                # Draw rect on debug image if possible
                # This logic assumes single monitor for simplicity of drawing, but printing coords is enough for now.
                
                # Attempt to capture just this window area based on its reported coords
                if win.width > 0 and win.height > 0:
                    monitor = {"top": win.top, "left": win.left, "width": win.width, "height": win.height}
                    print(f"  Attempting capture with: {monitor}")
                    try:
                        with mss.mss() as sct:
                            roi_shot = sct.grab(monitor)
                            roi_img = np.array(roi_shot)
                            roi_img = cv2.cvtColor(roi_img, cv2.COLOR_BGRA2BGR)
                            cv2.imwrite(f"debug_window_{i}_crop.png", roi_img)
                            print(f"  Saved debug_window_{i}_crop.png")
                    except Exception as e:
                        print(f"  Capture failed: {e}")

    except Exception as e:
        print(f"Window detection error: {e}")

if __name__ == "__main__":
    debug_capture()
