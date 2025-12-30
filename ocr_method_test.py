import cv2


img = cv2.imread("life_value.png")

gray1 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
gray1 = cv2.resize(gray1,None, fx=2, fy=2, interpolation = cv2.INTER_CUBIC)
gray3 = cv2.GaussianBlur(gray1, (3,3), 0)
gray2 = cv2.GaussianBlur(gray1, (5,5), 0)

_, th1 = cv2.threshold(gray1, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
_, th2 = cv2.threshold(gray2, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
_, th3 = cv2.threshold(gray3, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
cv2.imwrite("th1.png", th1)
cv2.imwrite("th2.png", th2)                           
cv2.imwrite("th3.png", th3)