import mss 
import numpy as np 
import cv2
import pygetwindow as gw
import pytesseract
import re

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

def ocr_number_roi(roi):
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray,None, fx=2, fy=2, interpolation = cv2.INTER_CUBIC)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    config = r"--psm 7 -c tessedit_char_whitelist=0123456789,/"
    text = pytesseract.image_to_string(thresh, config=config, lang='eng')
    return text.strip()

def capture_fullscreen():
    # 1. Get the primary monitor's dimensions
    windows  = gw.getWindowsWithTitle('Path of Exile 2')
    if not windows:
        raise Exception("Path of Exile 2 window not found.")
    
    win =  windows[0]
    if not win.isMaximized :                      
        print("Warning: The Path of Exile 2 window is not maximized. Capturing the current window size.") 
    left, top, width, height = win.left, win.top, win.width, win.height
    monitor = {"top": top, "left": left, "width": width, "height": height}
    print(f"Capturing fullscreen with dimensions: {monitor}")

    # 2. Capture the screen using msr
    with mss.mss() as sct:
        screenshot = sct.grab(monitor)
        frame = np.array(screenshot)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)  # Convert BGRA to BGR
    
    cv2.imwrite("frame_poe2.png", frame)
    print("Screenshot saved as frame_poe2.png")
    life_value = frame[910:930,100:230]  # Example ROI for life value
    shield_value = frame[940:960,100:230]  # Example ROI for shield value
    reserve_value = frame[965:985,170:230]  # Example ROI for reserve value
    
    cv2.imwrite("life_value.png", life_value)
    cv2.imwrite("shield_value.png", shield_value)
    cv2.imwrite("reserve_value.png", reserve_value)

    life_text = ocr_number_roi(life_value)
    shield_text = ocr_number_roi(shield_value)   
    reserve_text = ocr_number_roi(reserve_value)

    print(f"Life: {life_text}")
    print(f"Shield: {shield_text}")
    print(f"Reserve: {reserve_text}")

    def parse_pair(text):
        if not text:
            return 0,0
        s = text.strip().replace(" ","").replace("\n","")
        m = re.search(r"(\d[\d,]*)\s*/\s*(\d[\d,]*)", s)
        if m:
            cur_str, max_str = m.group(1), m.group(2)
            cur = int(cur_str.replace(',', ''))     
            maxv = int(max_str.replace(',', '')) 
            return cur, maxv
        
        m = re.search(r"(\d[\d,]*)", s)
        if m:
            cur_str = m.group(1)
            cur = int(cur_str.replace(',', '')) if cur_str.isdigit() else 0
            return cur, 0
        
        return 0,0
            
    life_cur, life_max = parse_pair(life_text)
    shield_cur, shield_max = parse_pair(shield_text)
    reserve_cur, reserve_max = parse_pair(reserve_text)

    print(f"Parsed Life: {life_cur}/{life_max}")
    print(f"Parsed Shield: {shield_cur}/{shield_max}")
    print(f"Parsed Reserve: {reserve_cur}/{reserve_max}")






if __name__ == "__main__":
    capture_fullscreen()
                         