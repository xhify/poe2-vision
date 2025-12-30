import cv2
import numpy as np

def test_matching_methods():
    print("Loading images...")
    img = cv2.imread("frame_poe2.png")
    t1 = cv2.imread("template_p1.png")
    t2 = cv2.imread("template_p2.png")
    
    if img is None or t1 is None or t2 is None:
        print("Missing images.")
        return

    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray_t1 = cv2.cvtColor(t1, cv2.COLOR_BGR2GRAY)
    gray_t2 = cv2.cvtColor(t2, cv2.COLOR_BGR2GRAY)

    print("\n--- Method 1: Standard Grayscale (Current) ---")
    for name, tpl in [('P1', gray_t1), ('P2', gray_t2)]:
        res = cv2.matchTemplate(gray_img, tpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        print(f"{name}: Confidence {max_val:.4f}")

    print("\n--- Method 2: Canny Edge Detection ---")
    # Apply Canny
    edge_img = cv2.Canny(gray_img, 50, 200)
    edge_t1 = cv2.Canny(gray_t1, 50, 200)
    edge_t2 = cv2.Canny(gray_t2, 50, 200)
    
    cv2.imwrite("debug_edges_full.png", edge_img)
    cv2.imwrite("debug_edges_t1.png", edge_t1)
    cv2.imwrite("debug_edges_t2.png", edge_t2)
    print("Saved debug edge images.")

    for name, tpl in [('P1', edge_t1), ('P2', edge_t2)]:
        res = cv2.matchTemplate(edge_img, tpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        print(f"{name}: Confidence {max_val:.4f}")
        
    print("\n--- Method 3: Thresholding (Bright Text) ---")
    # Assuming text is bright, threshold high
    _, thresh_img = cv2.threshold(gray_img, 200, 255, cv2.THRESH_BINARY)
    _, thresh_t1 = cv2.threshold(gray_t1, 200, 255, cv2.THRESH_BINARY)
    _, thresh_t2 = cv2.threshold(gray_t2, 200, 255, cv2.THRESH_BINARY)
    
    cv2.imwrite("debug_thresh_full.png", thresh_img)
    cv2.imwrite("debug_thresh_t1.png", thresh_t1)
    
    for name, tpl in [('P1', thresh_t1), ('P2', thresh_t2)]:
        res = cv2.matchTemplate(thresh_img, tpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        print(f"{name}: Confidence {max_val:.4f}")

if __name__ == "__main__":
    test_matching_methods()
