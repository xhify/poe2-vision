"""
ONNX Runtime based P1/P2 detector.
Drop-in replacement for YoloDetector — same interface, no PyTorch dependency at runtime.
"""
import cv2
import numpy as np
from pathlib import Path


class OnnxDetector:
    """YOLO model inference via ONNX Runtime."""

    # Top region exclusion ratio (filters out monster health bars)
    TOP_EXCLUDE_RATIO = 0.15

    def __init__(self, model_path):
        self.model_path = str(model_path)
        self.session = None
        self.input_name = None
        self.input_shape = None  # (1, 3, H, W)
        self._load_model()

    def _load_model(self):
        try:
            import onnxruntime as ort

            # Prefer CUDA > DML > CPU
            providers = []
            available = ort.get_available_providers()
            if "CUDAExecutionProvider" in available:
                providers.append("CUDAExecutionProvider")
            if "DmlExecutionProvider" in available:
                providers.append("DmlExecutionProvider")
            providers.append("CPUExecutionProvider")

            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

            self.session = ort.InferenceSession(self.model_path, opts, providers=providers)
            meta = self.session.get_inputs()[0]
            self.input_name = meta.name
            self.input_shape = meta.shape  # [1, 3, 640, 640]
            print(f"[ONNX] Loaded: {self.model_path}  providers={self.session.get_providers()}")
            return True
        except ImportError:
            print("[ONNX] onnxruntime not installed. Run: pip install onnxruntime-gpu")
            return False
        except Exception as e:
            print(f"[ONNX] Error loading model: {e}")
            return False

    def is_ready(self):
        return self.session is not None

    # ------------------------------------------------------------------
    # Pre-processing: letterbox resize to (imgsz, imgsz)
    # ------------------------------------------------------------------
    def _preprocess(self, img_bgr):
        """Resize with letterbox padding, normalize, return blob + scale info."""
        in_h = int(self.input_shape[2]) if isinstance(self.input_shape[2], int) else 640
        in_w = int(self.input_shape[3]) if isinstance(self.input_shape[3], int) else in_h
        h0, w0 = img_bgr.shape[:2]
        scale = min(in_h / h0, in_w / w0)
        new_w, new_h = int(round(w0 * scale)), int(round(h0 * scale))
        pad_w, pad_h = (in_w - new_w) / 2, (in_h - new_h) / 2

        # INTER_AREA is faster for downscaling (which is the common case: 1080p -> 640/960)
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=interp)

        # Pre-allocate padded buffer and fill
        top = int(round(pad_h - 0.1))
        left = int(round(pad_w - 0.1))
        padded = np.full((in_h, in_w, 3), 114, dtype=np.uint8)
        padded[top:top + new_h, left:left + new_w] = resized

        # HWC BGR -> RGB, normalize, transpose to NCHW in one chain
        blob = padded[:, :, ::-1].astype(np.float32) / 255.0
        blob = np.ascontiguousarray(blob.transpose(2, 0, 1)[np.newaxis, ...])
        return blob, scale, (left, top)

    # ------------------------------------------------------------------
    # Post-processing: parse raw output, NMS, coordinate transform
    # ------------------------------------------------------------------
    def _postprocess(self, output, scale, pad, img_shape, conf_threshold, iou_threshold=0.45):
        """Parse YOLO11 `[1, 4+nc, N]` or YOLO26 end-to-end `[1, max_det, 6]` output."""
        pad_left, pad_top = pad
        img_h, img_w = img_shape[:2]

        # End-to-end NMS-free layout: [1, max_det, 6] -> [x1, y1, x2, y2, conf, cls_id]
        if output.ndim == 3 and output.shape[2] == 6 and output.shape[1] != 6:
            rows = output[0]
            mask = rows[:, 4] >= conf_threshold
            rows = rows[mask]
            if len(rows) == 0:
                return []
            results = []
            for x1, y1, x2, y2, conf, cls_id in rows:
                x1 = float(np.clip((x1 - pad_left) / scale, 0, img_w))
                y1 = float(np.clip((y1 - pad_top) / scale, 0, img_h))
                x2 = float(np.clip((x2 - pad_left) / scale, 0, img_w))
                y2 = float(np.clip((y2 - pad_top) / scale, 0, img_h))
                if x2 > x1 and y2 > y1:
                    results.append((int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)), float(conf), int(round(cls_id))))
            return results

        # output shape: [1, 4+num_classes, num_boxes] -> transpose to [num_boxes, 4+nc]
        preds = output[0].transpose(1, 0)  # [N, 6]

        # Split box coords and class scores
        boxes_xywh = preds[:, :4]
        scores = preds[:, 4:]  # [N, num_classes]

        # Get best class per box
        class_ids = scores.argmax(axis=1)
        confidences = scores[np.arange(len(scores)), class_ids]

        # Filter by confidence
        mask = confidences >= conf_threshold
        boxes_xywh = boxes_xywh[mask]
        confidences = confidences[mask]
        class_ids = class_ids[mask]

        if len(boxes_xywh) == 0:
            return []

        # xywh -> xyxy
        boxes_xyxy = np.zeros_like(boxes_xywh)
        boxes_xyxy[:, 0] = boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2
        boxes_xyxy[:, 1] = boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2
        boxes_xyxy[:, 2] = boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2
        boxes_xyxy[:, 3] = boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2

        # Remove padding and rescale to original image
        pad_left, pad_top = pad
        boxes_xyxy[:, [0, 2]] = (boxes_xyxy[:, [0, 2]] - pad_left) / scale
        boxes_xyxy[:, [1, 3]] = (boxes_xyxy[:, [1, 3]] - pad_top) / scale

        # Clip to image bounds
        img_h, img_w = img_shape[:2]
        boxes_xyxy[:, [0, 2]] = np.clip(boxes_xyxy[:, [0, 2]], 0, img_w)
        boxes_xyxy[:, [1, 3]] = np.clip(boxes_xyxy[:, [1, 3]], 0, img_h)

        # NMS per class
        results = []
        for cls in np.unique(class_ids):
            cls_mask = class_ids == cls
            cls_boxes = boxes_xyxy[cls_mask].astype(np.int32).tolist()
            cls_confs = confidences[cls_mask].tolist()
            indices = cv2.dnn.NMSBoxes(
                [(b[0], b[1], b[2] - b[0], b[3] - b[1]) for b in cls_boxes],
                cls_confs, conf_threshold, iou_threshold,
            )
            if len(indices) > 0:
                for i in indices.flatten():
                    results.append((*cls_boxes[i], cls_confs[i], int(cls)))

        return results

    # ------------------------------------------------------------------
    # Public API — matches YoloDetector.detect()
    # ------------------------------------------------------------------
    def detect(self, img_bgr, conf_threshold=0.5):
        """
        Detect P1 and P2.

        Returns:
            (p1_pos, p1_conf, p2_pos, p2_conf)
        """
        if not self.is_ready():
            return None, 0.0, None, 0.0

        blob, scale, pad = self._preprocess(img_bgr)
        raw = self.session.run(None, {self.input_name: blob})[0]  # [1, 6, N]
        detections = self._postprocess(raw, scale, pad, img_bgr.shape, conf_threshold)

        img_h = img_bgr.shape[0]
        min_y_threshold = int(img_h * self.TOP_EXCLUDE_RATIO)

        p1_pos, p1_conf = None, 0.0
        p2_pos, p2_conf = None, 0.0

        for x1, y1, x2, y2, conf, cls_id in detections:
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)

            if cy < min_y_threshold:
                continue

            if cls_id == 0 and conf > p1_conf:
                p1_pos = (cx, cy)
                p1_conf = conf
            elif cls_id == 1 and conf > p2_conf:
                p2_pos = (cx, cy)
                p2_conf = conf

        return p1_pos, p1_conf, p2_pos, p2_conf


# ---------------------------------------------------------------------------
