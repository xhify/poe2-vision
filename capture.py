import mss 
import numpy as np 
import cv2
import pygetwindow as gw


class Poe2WindowNotFound(Exception):
    pass


def get_poe2_window():
    windows = gw.getWindowsWithTitle("Path of Exile 2")
    if not windows:
        raise Poe2WindowNotFound("Path of Exile 2 window not found.")
    

    win = windows[0]
    return win

def capture_frame():
    win  = get_poe2_window()

    left, top, width, height = win.left, win.top, win.width, win.height
    monitor = {"top": top, "left": left, "width": width, "height": height}

    with mss.mss() as sct:
        screenshot = sct.grab(monitor)
        frame = np.array(screenshot)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

    return frame
