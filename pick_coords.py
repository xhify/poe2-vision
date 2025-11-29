import cv2

img = cv2.imread('frame_poe2.png')

if img is None:
    raise FileNotFoundError("frame_poe2.png not found.")


# 鼠标回调函数
def show_xy(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        print(f"Clicked at: x={x}, y={y}")

cv2.namedWindow("Image")
cv2.setMouseCallback("Image", show_xy)

while True:
    cv2.imshow("Image", img)
    key = cv2.waitKey(20) & 0xFF
    if key == 27:
        break

cv2.destroyAllWindows()
