import mss
import pygetwindow as gw
import cv2
import numpy as np
import time
import ctypes

try:
    ctypes.windll.user32.SetProcessDPIAware()
except Exception:
    pass

def capture_game_window():
    print("Looking for 'Path of Exile 2' window...")
    try:
        windows = gw.getWindowsWithTitle('Path of Exile 2')
        if not windows:
            print("Game window not found! Please open the game.")
            return False
            
        win = windows[0]
        # Match the bot's capture logic
        TITLE_BAR = 40
        BORDER = 8
        monitor = {
            "top": int(win.top) + TITLE_BAR,
            "left": int(win.left) + BORDER,
            "width": int(win.width) - (BORDER * 2),
            "height": int(win.height) - TITLE_BAR - BORDER
        }
        
        print(f"Capturing region: {monitor}")
        with mss.mss() as sct:
            screenshot = sct.grab(monitor)
            img = np.array(screenshot)
            
            # Convert BGRA to BGR
            if img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
                
            cv2.imwrite("frame_poe2.png", img)
            print("Success! Saved 'frame_poe2.png'.")
            return True
            
    except Exception as e:
        print(f"Error: {e}")
        return False

if __name__ == "__main__":
    time.sleep(1) # Give a moment
    capture_game_window()
