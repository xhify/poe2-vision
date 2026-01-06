"""Test color detector accuracy on YOLO dataset with original wide HSV ranges."""
import os
import cv2
import glob
import numpy as np

# Load templates
template_p1 = cv2.imread('template_p1.png', cv2.IMREAD_GRAYSCALE)
template_p2 = cv2.imread('template_p2.png', cv2.IMREAD_GRAYSCALE)

# Original wider HSV ranges (before narrowing)
P1_HSV_LOWER_WIDE = np.array([15, 40, 80])
P1_HSV_UPPER_WIDE = np.array([50, 255, 255])
P2_HSV_LOWER_WIDE = np.array([80, 60, 60])
P2_HSV_UPPER_WIDE = np.array([105, 255, 255])

# Current narrow HSV ranges
P1_HSV_LOWER_NARROW = np.array([23, 80, 150])
P1_HSV_UPPER_NARROW = np.array([35, 160, 255])
P2_HSV_LOWER_NARROW = np.array([85, 100, 150])
P2_HSV_UPPER_NARROW = np.array([97, 180, 255])

def detect_simple(img_bgr, p1_lower, p1_upper, p2_lower, p2_upper):
    """Simple HSV color detection without template matching."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    
    # P1 mask
    p1_mask = cv2.inRange(hsv, p1_lower, p1_upper)
    p1_contours, _ = cv2.findContours(p1_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    p1_pos = None
    if p1_contours:
        largest = max(p1_contours, key=cv2.contourArea)
        if cv2.contourArea(largest) > 10:
            M = cv2.moments(largest)
            if M['m00'] > 0:
                p1_pos = (int(M['m10']/M['m00']), int(M['m01']/M['m00']))
    
    # P2 mask
    p2_mask = cv2.inRange(hsv, p2_lower, p2_upper)
    p2_contours, _ = cv2.findContours(p2_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    p2_pos = None
    if p2_contours:
        largest = max(p2_contours, key=cv2.contourArea)
        if cv2.contourArea(largest) > 10:
            M = cv2.moments(largest)
            if M['m00'] > 0:
                p2_pos = (int(M['m10']/M['m00']), int(M['m01']/M['m00']))
    
    return p1_pos, p2_pos

def load_yolo_labels(label_path, img_width, img_height):
    """Load YOLO format labels and convert to pixel coordinates."""
    labels = {'p1': [], 'p2': []}
    if not os.path.exists(label_path):
        return labels
    
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                class_id = int(parts[0])
                cx, cy = float(parts[1]), float(parts[2])
                px = int(cx * img_width)
                py = int(cy * img_height)
                
                if class_id == 0:
                    labels['p1'].append((px, py))
                elif class_id == 1:
                    labels['p2'].append((px, py))
    return labels

def test_with_ranges(name, p1_lower, p1_upper, p2_lower, p2_upper):
    train_images = glob.glob('yolo_dataset/train/images/*')
    val_images = glob.glob('yolo_dataset/valid/images/*')
    all_images = train_images + val_images
    
    p1_correct = 0
    p1_total = 0
    p2_correct = 0
    p2_total = 0
    distance_threshold = 50
    
    for img_path in all_images:
        img = cv2.imread(img_path)
        if img is None:
            continue
        h, w = img.shape[:2]
        
        img_name = os.path.basename(img_path)
        base_name = os.path.splitext(img_name)[0]
        if 'train' in img_path:
            label_path = f'yolo_dataset/train/labels/{base_name}.txt'
        else:
            label_path = f'yolo_dataset/valid/labels/{base_name}.txt'
        
        gt = load_yolo_labels(label_path, w, h)
        p1_pos, p2_pos = detect_simple(img, p1_lower, p1_upper, p2_lower, p2_upper)
        
        if len(gt['p1']) > 0:
            p1_total += 1
            if p1_pos is not None:
                for gt_pos in gt['p1']:
                    dist = ((p1_pos[0] - gt_pos[0])**2 + (p1_pos[1] - gt_pos[1])**2) ** 0.5
                    if dist < distance_threshold:
                        p1_correct += 1
                        break
        
        if len(gt['p2']) > 0:
            p2_total += 1
            if p2_pos is not None:
                for gt_pos in gt['p2']:
                    dist = ((p2_pos[0] - gt_pos[0])**2 + (p2_pos[1] - gt_pos[1])**2) ** 0.5
                    if dist < distance_threshold:
                        p2_correct += 1
                        break
    
    total_correct = p1_correct + p2_correct
    total_samples = p1_total + p2_total
    overall = total_correct/total_samples*100 if total_samples > 0 else 0
    
    print(f"\n{name}:")
    print(f"  P1: {p1_correct}/{p1_total} = {p1_correct/p1_total*100:.1f}%" if p1_total > 0 else "  P1: No samples")
    print(f"  P2: {p2_correct}/{p2_total} = {p2_correct/p2_total*100:.1f}%" if p2_total > 0 else "  P2: No samples")
    print(f"  Overall: {total_correct}/{total_samples} = {overall:.1f}%")
    return overall

if __name__ == '__main__':
    print("="*50)
    print("Color Detector Accuracy Comparison")
    print("="*50)
    print(f"Testing on {len(glob.glob('yolo_dataset/train/images/*')) + len(glob.glob('yolo_dataset/valid/images/*'))} images")
    
    wide_acc = test_with_ranges("Wide HSV Ranges (Original)", 
                                P1_HSV_LOWER_WIDE, P1_HSV_UPPER_WIDE,
                                P2_HSV_LOWER_WIDE, P2_HSV_UPPER_WIDE)
    
    narrow_acc = test_with_ranges("Narrow HSV Ranges (Current)",
                                  P1_HSV_LOWER_NARROW, P1_HSV_UPPER_NARROW,
                                  P2_HSV_LOWER_NARROW, P2_HSV_UPPER_NARROW)
    
    print("\n" + "="*50)
    print("Comparison with YOLO:")
    print("="*50)
    print(f"  Color (Wide):   {wide_acc:.1f}%")
    print(f"  Color (Narrow): {narrow_acc:.1f}%")
    print(f"  YOLOv11s:       73.7%")
    print("="*50)
