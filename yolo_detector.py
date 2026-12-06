"""
YOLO-based detection for P1/P2 markers.
Uses YOLOv11s model trained on game screenshots.
"""
import cv2
import numpy as np
from pathlib import Path

# Default model path
DEFAULT_MODEL_PATH = "runs/poe2_yolo11s/weights/best.pt"


def normalize_model_path(model_path=None):
    """Return the effective .pt model path for a selection value."""
    if model_path in (None, "", "Default"):
        return str(Path(DEFAULT_MODEL_PATH))
    return str(Path(model_path))


class YoloDetector:
    """YOLO-based P1/P2 detector."""
    
    def __init__(self, model_path=None):
        """
        Initialize YOLO detector.
        
        Args:
            model_path: Path to trained YOLO model (.pt file)
        """
        self.model = None
        self.model_path = normalize_model_path(model_path)
        self._load_model()
    
    def _load_model(self):
        """Load YOLO model."""
        try:
            from ultralytics import YOLO
            
            model_file = Path(self.model_path)
            if not model_file.exists():
                print(f"[YOLO] Model not found: {self.model_path}")
                print("[YOLO] Please train a model first using training/train_yolo.py")
                return False
            
            self.model = YOLO(str(model_file))
            print(f"[YOLO] Model loaded: {self.model_path}")
            return True
            
        except ImportError:
            print("[YOLO] ultralytics not installed. Run: pip install ultralytics")
            return False
        except Exception as e:
            print(f"[YOLO] Error loading model: {e}")
            return False
    
    def is_ready(self):
        """Check if model is loaded and ready."""
        return self.model is not None
    
    def detect(self, img_bgr, conf_threshold=0.5):
        """
        Detect P1 and P2 in image.
        
        Args:
            img_bgr: BGR image (numpy array)
            conf_threshold: Minimum confidence threshold
            
        Returns:
            (p1_pos, p1_conf, p2_pos, p2_conf)
            - p1_pos/p2_pos: (x, y) center coordinates or None
            - p1_conf/p2_conf: confidence score (0-1) or 0
        """
        if not self.is_ready():
            return None, 0.0, None, 0.0
        
        # Run inference
        # imgsz=640 ensures we don't process at full resolution (saves pre-process time)
        # half=True uses FP16 (faster on GPU)
        results = self.model(img_bgr, verbose=False, conf=conf_threshold, imgsz=640, half=True)
        
        p1_pos, p1_conf = None, 0.0
        p2_pos, p2_conf = None, 0.0
        
        if len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes
            img_h, img_w = img_bgr.shape[:2]
            
            # Filter threshold: ignore detections in top 15% of screen (monster HP bars)
            min_y_threshold = int(img_h * 0.15)
            
            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i].item())
                conf = boxes.conf[i].item()
                
                # Get center of bounding box
                x1, y1, x2, y2 = boxes.xyxy[i].tolist()
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                
                # Skip detections in top region (monster health bars)
                if cy < min_y_threshold:
                    continue
                
                # Class 0 = P1, Class 1 = P2
                if cls_id == 0 and conf > p1_conf:
                    p1_pos = (cx, cy)
                    p1_conf = conf
                elif cls_id == 1 and conf > p2_conf:
                    p2_pos = (cx, cy)
                    p2_conf = conf
        
        return p1_pos, p1_conf, p2_pos, p2_conf



def create_detector(model_path=None):
    """
    Create a detector for the requested model path.

    Prefer ONNX Runtime when a sibling .onnx file exists, otherwise fall back
    to the ultralytics PyTorch backend.
    """
    resolved_model_path = normalize_model_path(model_path)
    pt_path = Path(resolved_model_path)
    onnx_path = pt_path.with_suffix(".onnx")

    if onnx_path.exists():
        try:
            from onnx_detector import OnnxDetector

            detector = OnnxDetector(str(onnx_path))
            if detector.is_ready():
                return detector
            print("[YOLO] ONNX detector failed to load, falling back to PyTorch")
        except ImportError:
            print("[YOLO] onnx_detector not available, using PyTorch backend")

    return YoloDetector(resolved_model_path)
