import pytesseract
import cv2

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
# 裁剪一块ROI示例
roi = cv2.imread("frame_poe2_roi.png")

gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
gray = cv2.resize(gray,None, fx=2, fy=2, interpolation = cv2.INTER_CUBIC)
gray = cv2.GaussianBlur(gray, (3,3), 0)
_, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
cv2.imshow("thresh", thresh)
cv2.waitKey(1000)
config = r"--psm 6 --oem 3-c tessedit_char_whitelist=0123456789,/:生命盾保留"
text = pytesseract.image_to_string(thresh, config=config, lang='chi_sim')
print(f"OCR Result: {text.strip()}")

