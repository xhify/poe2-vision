
import mss
import numpy as np
import cv2

with mss.mss() as sct:
    monitor = sct.monitors[1]
    screenshot = sct.grab(monitor)
    img = np.array(screenshot)
    print(f"MSS Image Shape: {img.shape}")
    
    try:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        print("COLOR_BGR2GRAY works on this shape.")
    except Exception as e:
        print(f"COLOR_BGR2GRAY failed: {e}")
        
    try:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        print("COLOR_BGR2HSV works on this shape.")
    except Exception as e:
         print(f"COLOR_BGR2HSV failed: {e}")
