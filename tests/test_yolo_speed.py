
import cv2
import time
import numpy as np
from ultralytics import YOLO

# Mock a high-res game screenshot (1920x1080)
# Use random data to simulate an image
img_high_res = np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8)

# Load model (use the one we found)
model_path = "runs/poe2_yolo11n/weights/best.pt"
try:
    model = YOLO(model_path)
except:
    # Fallback to standard if custom not found, just for timing test
    model = YOLO("yolo11n.pt") 

print(f"Benchmarking with image shape: {img_high_res.shape}")
print("Warming up GPU...")
for _ in range(10):
    model(img_high_res, verbose=False, imgsz=640, half=True)

# Test 1: Standard Ultralytics Pipeline (Auto Resize)
start_time = time.time()
for _ in range(50):
    model(img_high_res, verbose=False, imgsz=640, half=True)
avg_time_standard = (time.time() - start_time) / 50 * 1000
print(f"Method 1 (Standard Auto-Resize): {avg_time_standard:.2f} ms")

# Test 2: Manual CV2 Resize + Inference
start_time = time.time()
for _ in range(50):
    # Manual Linear Resize (Distorted, fastest)
    img_small = cv2.resize(img_high_res, (640, 640), interpolation=cv2.INTER_LINEAR)
    # Inference on small image
    model(img_small, verbose=False, imgsz=640, half=True)
avg_time_manual = (time.time() - start_time) / 50 * 1000
print(f"Method 2 (Manual CV2 Resize): {avg_time_manual:.2f} ms")

# Test 3: Manual Resize + BGRA slicing (Simulate full pipeline optimization)
img_bgra = np.random.randint(0, 255, (1080, 1920, 4), dtype=np.uint8)
start_time = time.time()
for _ in range(50):
    # 1. Slice (faster than cvtColor?)
    img_bgr = img_bgra[:, :, :3] 
    # 2. Resize
    img_small = cv2.resize(img_bgr, (640, 640), interpolation=cv2.INTER_LINEAR)
    # 3. Inference
    model(img_small, verbose=False, imgsz=640, half=True)
avg_time_opt = (time.time() - start_time) / 50 * 1000
print(f"Method 3 (Slice + Resize): {avg_time_opt:.2f} ms")
