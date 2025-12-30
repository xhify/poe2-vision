import cv2
import os

# Global variables
img = None
roi_start = None
cropping = False
template_name = "template_p1.png"

def click_and_crop(event, x, y, flags, param):
    global roi_start, cropping, img, template_name

    # Check if a template for P1 already exists, then switch to P2
    # if os.path.exists("template_p1.png") and template_name == "template_p1.png":
    #    print("Template P1 exists. Next selection will be saved as template_p2.png")
    #    template_name = "template_p2.png"

    if event == cv2.EVENT_LBUTTONDOWN:
        roi_start = (x, y)
        cropping = True

    elif event == cv2.EVENT_LBUTTONUP:
        roi_start_x, roi_start_y = roi_start
        roi_end_x, roi_end_y = x, y
        cropping = False
        
        # Ensure coordinates are top-left to bottom-right
        x1 = min(roi_start_x, roi_end_x)
        y1 = min(roi_start_y, roi_end_y)
        x2 = max(roi_start_x, roi_end_x)
        y2 = max(roi_start_y, roi_end_y)

        if x2 - x1 > 5 and y2 - y1 > 5:
            roi = img[y1:y2, x1:x2]
            cv2.imshow("ROI", roi)
            cv2.imwrite(template_name, roi)
            print(f"Saved {template_name} from ({x1},{y1}) to ({x2},{y2})")
            
            # Draw rectangle on display
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.imshow("Image", img)

            # Switch to P2 for the next selection
            if template_name == "template_p1.png":
                template_name = "template_p2.png"
                print("Next selection will be saved as template_p2.png")

def main():
    global img
    img = cv2.imread("frame_poe2.png")
    if img is None:
        print("Error: frame_poe2.png not found!")
        return

    clone = img.copy()
    cv2.namedWindow("Image")
    cv2.setMouseCallback("Image", click_and_crop)

    print("Instructions:")
    print("1. Draw a box around the 'P1' label/icon.")
    print("2. It will auto-save as 'template_p1.png'.")
    print("3. Then draw a box around the 'P2' label/icon for 'template_p2.png'.")
    print("4. Press 'r' to reset image, 'q' to quit.")

    while True:
        cv2.imshow("Image", img)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("r"):
            img = clone.copy()
            print("Reset image.")
        elif key == ord("q"):
            break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
