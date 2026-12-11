"""Dataset cleaning and semi-automatic X-AnyLabeling / YOLO pre-labeling tool.

Usage:
    python tools/prepare_training_dataset.py all
    python tools/prepare_training_dataset.py clean-jan
    python tools/prepare_training_dataset.py prelabel-may --conf 0.25
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = ("P1", "P2")


@dataclass(frozen=True)
class DetectedBox:
    """Single detected P1/P2 box in original image pixel coordinates."""

    cls_id: int
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def label(self) -> str:
        return CLASS_NAMES[self.cls_id]

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) * 0.5

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) * 0.5

    def to_yolo_line(self, img_w: int, img_h: int) -> str:
        cx = np.clip(self.cx / img_w, 0.0, 1.0)
        cy = np.clip(self.cy / img_h, 0.0, 1.0)
        bw = np.clip((self.x2 - self.x1) / img_w, 1e-6, 1.0)
        bh = np.clip((self.y2 - self.y1) / img_h, 1e-6, 1.0)
        return f"{self.cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def detect_active_vertical_bounds(img_bgr: np.ndarray) -> tuple[int, int]:
    """Return `(active_top_y, active_height)` after trimming solid black top/bottom bars.

    Falls back to `(0, height)` for full-bleed frames or all-black/loading screens.
    """
    h, w = img_bgr.shape[:2]
    if w == 0 or h < 64:
        return 0, h

    step = max(1, w // 32)
    row_means = img_bgr[:, ::step, :].mean(axis=(1, 2))
    max_top = h // 3
    min_bottom = (h * 2) // 3

    top = 0
    while top < max_top and row_means[top] < 8.0:
        top += 1

    bottom = h
    while bottom > min_bottom and row_means[bottom - 1] < 8.0:
        bottom -= 1

    if (top >= max_top and row_means[top] < 8.0) or (
        bottom <= min_bottom and row_means[bottom - 1] < 8.0
    ) or (bottom <= top + 64):
        return 0, h

    if top < 8:
        top = 0
    if h - bottom < 8:
        bottom = h
    return top, bottom - top


def active_top_exclude_y(img_bgr: np.ndarray, top_exclude_ratio: float = 0.15) -> float:
    """Compute effective top-exclusion Y coordinate anchored to the active gameplay viewport."""
    if top_exclude_ratio <= 0.0:
        return 0.0
    top, active_h = detect_active_vertical_bounds(img_bgr)
    return float(top) + float(active_h) * top_exclude_ratio


def inspect_frame_quality(img_bgr: np.ndarray) -> dict[str, Any]:
    """Measure active playable-area brightness to identify black/loading frames."""
    h, w = img_bgr.shape[:2]
    top, active_h = detect_active_vertical_bounds(img_bgr)

    # Sample the interior playable region (exclude top/bottom black bars and bottom HUD strip)
    y0 = min(h - 1, top + int(active_h * 0.06))
    y1 = max(y0 + 1, top + int(active_h * 0.78))
    x0 = int(w * 0.10)
    x1 = max(x0 + 1, int(w * 0.90))
    center = img_bgr[y0:y1, x0:x1]
    gray = cv2.cvtColor(center, cv2.COLOR_BGR2GRAY)

    center_mean = float(gray.mean())
    center_std = float(gray.std())
    center_dark_ratio = float((gray < 5).mean())
    is_black_or_loading = (center_dark_ratio >= 0.75) or (center_mean < 8.0)

    return {
        "width": w,
        "height": h,
        "active_top": top,
        "active_height": active_h,
        "center_mean": round(center_mean, 2),
        "center_std": round(center_std, 2),
        "center_dark_ratio": round(center_dark_ratio, 4),
        "is_black_or_loading": is_black_or_loading,
    }


def _box_iou(a: DetectedBox, b: DetectedBox) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a.x2 - a.x1) * max(0.0, a.y2 - a.y1)
    area_b = max(0.0, b.x2 - b.x1) * max(0.0, b.y2 - b.y1)
    union = area_a + area_b - inter
    return inter / union if union > 1e-6 else 0.0


def parse_yolo_boxes(
    output: np.ndarray,
    scale: float,
    pad: tuple[float, float],
    img_shape: tuple[int, int],
    *,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    min_y: float = 0.0,
    minimap_min_x: float = 0.0,
    minimap_max_y: float = 0.0,
) -> list[DetectedBox]:
    """Decode YOLO11 `[1, 4+nc, N]` or YOLO26 end-to-end `[1, max_det, 6]` output into best P1/P2 boxes."""
    h0, w0 = img_shape
    pad_w, pad_h = pad
    candidates: list[DetectedBox] = []

    if output.ndim == 3 and output.shape[2] == 6 and output.shape[1] != 6:
        rows = output[0]
        mask = rows[:, 4] >= conf_threshold
        for x1, y1, x2, y2, conf, cls_raw in rows[mask]:
            cls_id = int(round(float(cls_raw)))
            if cls_id not in (0, 1):
                continue
            bx1 = float(np.clip((float(x1) - pad_w) / scale, 0.0, w0))
            by1 = float(np.clip((float(y1) - pad_h) / scale, 0.0, h0))
            bx2 = float(np.clip((float(x2) - pad_w) / scale, 0.0, w0))
            by2 = float(np.clip((float(y2) - pad_h) / scale, 0.0, h0))
            if bx2 > bx1 and by2 > by1:
                candidates.append(DetectedBox(cls_id, float(conf), bx1, by1, bx2, by2))
        candidates.sort(key=lambda b: b.conf, reverse=True)
        kept = candidates
    else:
        preds = output[0].transpose(1, 0)  # [N, 4+nc]
        if preds.shape[1] < 6:
            return []

        scores = preds[:, 4:6]
        class_ids = scores.argmax(axis=1)
        confs = scores[np.arange(len(scores)), class_ids]
        mask = confs >= conf_threshold
        if not np.any(mask):
            return []

        boxes_xywh = preds[mask, :4]
        class_ids = class_ids[mask]
        confs = confs[mask]

        for (cx, cy, bw, bh), cls_id, conf in zip(boxes_xywh, class_ids, confs):
            x1 = float(np.clip((cx - bw * 0.5 - pad_w) / scale, 0.0, w0))
            y1 = float(np.clip((cy - bh * 0.5 - pad_h) / scale, 0.0, h0))
            x2 = float(np.clip((cx + bw * 0.5 - pad_w) / scale, 0.0, w0))
            y2 = float(np.clip((cy + bh * 0.5 - pad_h) / scale, 0.0, h0))
            candidates.append(DetectedBox(int(cls_id), float(conf), x1, y1, x2, y2))

        candidates.sort(key=lambda b: b.conf, reverse=True)

        kept = []
        for cand in candidates:
            if any(k.cls_id == cand.cls_id and _box_iou(k, cand) > iou_threshold for k in kept):
                continue
            kept.append(cand)

    best_per_class: dict[int, DetectedBox] = {}
    for b in kept:
        if b.cy < min_y:
            continue
        if minimap_min_x > 0.0 and b.cx >= minimap_min_x and b.cy <= minimap_max_y:
            continue
        if b.cls_id not in best_per_class:
            best_per_class[b.cls_id] = b
        if len(best_per_class) == 2:
            break

    return [best_per_class[c] for c in sorted(best_per_class)]


class OnnxBoxDetector:
    """ONNX Runtime box detector returning full `(x1, y1, x2, y2)` boxes for pre-labeling."""

    def __init__(self, model_path: Path):
        import onnxruntime as ort

        self.model_path = Path(model_path)
        available = ort.get_available_providers()
        providers = [
            p
            for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider")
            if p in available
        ] or ["CPUExecutionProvider"]
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(self.model_path), opts, providers=providers)
        meta = self.session.get_inputs()[0]
        self.input_name = meta.name
        self.imgsz = int(meta.shape[2]) if isinstance(meta.shape[2], int) else 640
        self.active_providers = self.session.get_providers()

    def detect_boxes(
        self,
        img_bgr: np.ndarray,
        *,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        top_exclude_ratio: float = 0.15,
    ) -> list[DetectedBox]:
        h0, w0 = img_bgr.shape[:2]
        scale = min(self.imgsz / h0, self.imgsz / w0)
        new_w, new_h = int(round(w0 * scale)), int(round(h0 * scale))
        pad_w = (self.imgsz - new_w) // 2
        pad_h = (self.imgsz - new_h) // 2

        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=interp)
        padded = np.full((self.imgsz, self.imgsz, 3), 114, dtype=np.uint8)
        padded[pad_h : pad_h + new_h, pad_w : pad_w + new_w] = resized

        blob = padded[:, :, ::-1].astype(np.float32) / 255.0
        blob = np.ascontiguousarray(blob.transpose(2, 0, 1)[np.newaxis, ...])

        out = self.session.run(None, {self.input_name: blob})[0]
        active_top, active_h = detect_active_vertical_bounds(img_bgr)
        min_y = float(active_top) + float(active_h) * top_exclude_ratio if top_exclude_ratio > 0.0 else 0.0
        mm_min_x = float(w0) * 0.80 if top_exclude_ratio > 0.0 else 0.0
        mm_max_y = float(active_top) + float(active_h) * 0.32 if top_exclude_ratio > 0.0 else 0.0
        return parse_yolo_boxes(
            out,
            scale,
            (float(pad_w), float(pad_h)),
            (h0, w0),
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            min_y=min_y,
            minimap_min_x=mm_min_x,
            minimap_max_y=mm_max_y,
        )


def build_xanylabeling_json(
    image_filename: str,
    img_w: int,
    img_h: int,
    boxes: list[DetectedBox],
    *,
    description: str = "",
) -> dict[str, Any]:
    """Create an X-AnyLabeling / LabelMe compatible annotation dictionary."""
    shapes = []
    for b in boxes:
        shapes.append(
            {
                "label": b.label,
                "score": round(b.conf, 4),
                "points": [
                    [round(b.x1, 2), round(b.y1, 2)],
                    [round(b.x2, 2), round(b.y2, 2)],
                ],
                "group_id": None,
                "description": "",
                "difficult": False,
                "shape_type": "rectangle",
                "flags": {},
                "attributes": {},
            }
        )
    return {
        "version": "2.4.4",
        "flags": {},
        "shapes": shapes,
        "imagePath": image_filename,
        "imageData": None,
        "imageHeight": int(img_h),
        "imageWidth": int(img_w),
        "description": description,
    }


def parse_yolo_label_lines(text: str) -> list[tuple[int, float, float, float, float]]:
    """Parse normalized YOLO label rows into `(cls_id, cx, cy, bw, bh)` tuples."""
    rows: list[tuple[int, float, float, float, float]] = []
    for raw in text.splitlines():
        parts = raw.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        cx, cy, bw, bh = (float(parts[i]) for i in range(1, 5))
        rows.append((cls_id, cx, cy, bw, bh))
    return rows


def filter_top_monster_labels(
    rows: list[tuple[int, float, float, float, float]],
    *,
    top_exclude_ratio: float = 0.15,
) -> tuple[list[tuple[int, float, float, float, float]], list[tuple[int, float, float, float, float]]]:
    """Split YOLO rows into `(kept, removed_top)` using normalized Y threshold."""
    kept, removed = [], []
    for row in rows:
        if row[2] < top_exclude_ratio:
            removed.append(row)
        else:
            kept.append(row)
    return kept, removed


def resolve_same_class_duplicates(
    rows: list[tuple[int, float, float, float, float]],
    model_boxes: list[DetectedBox],
    img_w: int,
    img_h: int,
    *,
    min_model_conf: float = 0.50,
    max_match_px: float = 25.0,
) -> tuple[list[tuple[int, float, float, float, float]], dict[str, Any] | None]:
    """Fix 2-box same-class labeling mistakes (e.g. two P1s and zero P2s) when model strongly confirms."""
    if len(rows) != 2 or rows[0][0] != rows[1][0]:
        return rows, None
    by_cls = {b.cls_id: b for b in model_boxes if b.conf >= min_model_conf}
    if 0 not in by_cls or 1 not in by_cls:
        return rows, None

    p0 = (rows[0][1] * img_w, rows[0][2] * img_h)
    p1 = (rows[1][1] * img_w, rows[1][2] * img_h)
    m0 = (by_cls[0].cx, by_cls[0].cy)
    m1 = (by_cls[1].cx, by_cls[1].cy)

    # Check both possible assignments (row0->P1, row1->P2) vs (row0->P2, row1->P1)
    d_direct = (float(np.hypot(p0[0] - m0[0], p0[1] - m0[1])), float(np.hypot(p1[0] - m1[0], p1[1] - m1[1])))
    d_swap = (float(np.hypot(p0[0] - m1[0], p0[1] - m1[1])), float(np.hypot(p1[0] - m0[0], p1[1] - m0[1])))

    if max(d_direct) <= max_match_px and max(d_direct) < max(d_swap):
        fixed = [(0, *rows[0][1:]), (1, *rows[1][1:])]
        changed_idx = 0 if rows[0][0] != 0 else 1
        info = {
            "original_class": CLASS_NAMES[rows[0][0]],
            "reassigned_box_index": changed_idx,
            "new_class": CLASS_NAMES[fixed[changed_idx][0]],
            "match_dist_px": [round(d_direct[0], 2), round(d_direct[1], 2)],
            "model_confs": {"P1": round(by_cls[0].conf, 3), "P2": round(by_cls[1].conf, 3)},
        }
        return fixed, info

    if max(d_swap) <= max_match_px and max(d_swap) < max(d_direct):
        fixed = [(1, *rows[0][1:]), (0, *rows[1][1:])]
        changed_idx = 0 if rows[0][0] != 1 else 1
        info = {
            "original_class": CLASS_NAMES[rows[0][0]],
            "reassigned_box_index": changed_idx,
            "new_class": CLASS_NAMES[fixed[changed_idx][0]],
            "match_dist_px": [round(d_swap[0], 2), round(d_swap[1], 2)],
            "model_confs": {"P1": round(by_cls[0].conf, 3), "P2": round(by_cls[1].conf, 3)},
        }
        return fixed, info

    return rows, None


def _link_or_copy(src: Path, dst: Path) -> None:
    """Create a hardlink on same-volume NTFS (zero extra disk usage), falling back to copy."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _format_yolo_rows(rows: list[tuple[int, float, float, float, float]]) -> str:
    return "\n".join(f"{c} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for c, cx, cy, bw, bh in rows) + (
        "\n" if rows else ""
    )


def clean_jan_dataset(
    *,
    fullres_root: Path,
    split_ref_root: Path,
    output_root: Path,
    model_path: Path | None = None,
    top_exclude_ratio: float = 0.15,
    auto_fix_duplicates: bool = True,
) -> dict[str, Any]:
    """Clean full-res Jan dataset: align train/valid/test splits, drop monster HP labels, fix/flag dup classes."""
    split_map: dict[str, str] = {}
    for split in ("train", "valid", "test"):
        img_dir = split_ref_root / split / "images"
        if not img_dir.exists():
            continue
        for p in img_dir.iterdir():
            if p.is_file():
                key = p.name.split("_png.rf.")[0]
                split_map[key] = split

    detector = OnnxBoxDetector(model_path) if (auto_fix_duplicates and model_path and model_path.exists()) else None

    src_images = sorted((fullres_root / "train" / "images").glob("*.*"))
    src_labels = fullres_root / "train" / "labels"

    split_counts = Counter()
    removed_top = Counter()
    kept_boxes = Counter()
    empty_after_clean = 0
    auto_fixed_records: list[dict[str, Any]] = []
    unresolved_duplicates: list[dict[str, Any]] = []

    for split in ("train", "valid", "test"):
        (output_root / split / "images").mkdir(parents=True, exist_ok=True)
        (output_root / split / "labels").mkdir(parents=True, exist_ok=True)

    for img_path in src_images:
        key = img_path.name.split("_png.rf.")[0]
        split = split_map.get(key, "train")
        lbl_path = src_labels / f"{img_path.stem}.txt"
        raw_rows = parse_yolo_label_lines(lbl_path.read_text(encoding="utf-8")) if lbl_path.exists() else []
        kept, dropped = filter_top_monster_labels(raw_rows, top_exclude_ratio=top_exclude_ratio)

        for r in dropped:
            removed_top[CLASS_NAMES[r[0]]] += 1

        # Check for same-class multi-box anomaly (e.g. 2x P1 / 0x P2)
        cls_counts = Counter(r[0] for r in kept)
        if any(v > 1 for v in cls_counts.values()):
            fixed_info = None
            if detector is not None and len(kept) == 2 and len(cls_counts) == 1:
                img = cv2.imread(str(img_path))
                if img is not None:
                    h, w = img.shape[:2]
                    model_boxes = detector.detect_boxes(
                        img, conf_threshold=0.25, iou_threshold=0.45, top_exclude_ratio=top_exclude_ratio
                    )
                    kept, fixed_info = resolve_same_class_duplicates(kept, model_boxes, w, h)
            if fixed_info is not None:
                auto_fixed_records.append({"split": split, "file": img_path.name, **fixed_info})
            else:
                unresolved_duplicates.append(
                    {"split": split, "file": img_path.name, "class_counts": dict(cls_counts)}
                )

        for r in kept:
            kept_boxes[CLASS_NAMES[r[0]]] += 1
        if not kept:
            empty_after_clean += 1

        dst_img = output_root / split / "images" / img_path.name
        dst_lbl = output_root / split / "labels" / f"{img_path.stem}.txt"
        _link_or_copy(img_path, dst_img)
        dst_lbl.write_text(_format_yolo_rows(kept), encoding="utf-8")
        split_counts[split] += 1

    # Write dataset metadata files
    (output_root / "classes.txt").write_text("\n".join(CLASS_NAMES) + "\n", encoding="utf-8")
    (output_root / "data.yaml").write_text(
        "train: train/images\n"
        "val: valid/images\n"
        "test: test/images\n\n"
        "nc: 2\n"
        "names: ['P1', 'P2']\n",
        encoding="utf-8",
    )

    report = {
        "source_fullres": str(fullres_root),
        "output_root": str(output_root),
        "top_exclude_ratio": top_exclude_ratio,
        "total_images": sum(split_counts.values()),
        "splits": dict(split_counts),
        "removed_top_monster_labels": dict(removed_top),
        "kept_character_labels": dict(kept_boxes),
        "empty_label_frames": empty_after_clean,
        "auto_fixed_duplicate_classes": auto_fixed_records,
        "unresolved_duplicate_classes": unresolved_duplicates,
    }
    (output_root / "cleaning_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def prelabel_may_samples(
    *,
    source_dirs: list[Path],
    output_root: Path,
    model_path: Path,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    top_exclude_ratio: float = 0.15,
    expected_height: int | None = 1448,
) -> dict[str, Any]:
    """Filter dirty May frames and generate YOLO + X-AnyLabeling pre-labels + review queues."""
    detector = OnnxBoxDetector(model_path)

    img_out_dir = output_root / "images"
    lbl_out_dir = output_root / "labels"
    queue_dir = output_root / "review_queues"
    for d in (img_out_dir, lbl_out_dir, queue_dir):
        d.mkdir(parents=True, exist_ok=True)

    rejected: list[dict[str, Any]] = []
    buckets: dict[str, list[str]] = {"both_detected": [], "partial_detected": [], "none_detected": []}
    det_counts = Counter()
    items_meta: list[dict[str, Any]] = []

    all_paths: list[Path] = []
    for sdir in source_dirs:
        if sdir.exists():
            all_paths.extend(sorted(sdir.glob("*.png")))

    for src_path in all_paths:
        img = cv2.imread(str(src_path))
        if img is None or img.size == 0:
            rejected.append({"source": str(src_path), "reason": "corrupt_unreadable"})
            continue

        q = inspect_frame_quality(img)
        if expected_height is not None and q["height"] != expected_height:
            rejected.append(
                {
                    "source": str(src_path),
                    "reason": f"legacy_resolution_{q['width']}x{q['height']}",
                }
            )
            continue
        if q["is_black_or_loading"]:
            rejected.append(
                {
                    "source": str(src_path),
                    "reason": f"black_or_loading(mean={q['center_mean']},dark={q['center_dark_ratio']:.1%})",
                }
            )
            continue

        boxes = detector.detect_boxes(
            img,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            top_exclude_ratio=top_exclude_ratio,
        )

        # Keep original filename cleanly when already prefixed (`fail_` / `auto_`)
        dst_name = src_path.name
        dst_img = img_out_dir / dst_name
        _link_or_copy(src_path, dst_img)

        # Write YOLO .txt
        yolo_lines = [b.to_yolo_line(q["width"], q["height"]) for b in boxes]
        (lbl_out_dir / f"{Path(dst_name).stem}.txt").write_text(
            "\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8"
        )

        # Write X-AnyLabeling .json sidecar right next to image for zero-friction opening
        xany = build_xanylabeling_json(
            dst_name,
            q["width"],
            q["height"],
            boxes,
            description=f"Pre-labeled by {model_path.parent.parent.name} @{conf_threshold:.2f}",
        )
        (img_out_dir / f"{Path(dst_name).stem}.json").write_text(
            json.dumps(xany, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        has_p1 = any(b.cls_id == 0 for b in boxes)
        has_p2 = any(b.cls_id == 1 for b in boxes)
        if has_p1:
            det_counts["P1"] += 1
        if has_p2:
            det_counts["P2"] += 1

        if has_p1 and has_p2:
            bucket = "both_detected"
        elif has_p1 or has_p2:
            bucket = "partial_detected"
        else:
            bucket = "none_detected"
        buckets[bucket].append(dst_name)
        items_meta.append(
            {
                "file": dst_name,
                "source": str(src_path),
                "bucket": bucket,
                "active_top": q["active_top"],
                "active_height": q["active_height"],
                "boxes": [
                    {
                        "label": b.label,
                        "conf": round(b.conf, 4),
                        "xyxy": [round(b.x1, 1), round(b.y1, 1), round(b.x2, 1), round(b.y2, 1)],
                    }
                    for b in boxes
                ],
            }
        )

    # Write classes.txt and prioritized review queues
    classes_text = "\n".join(CLASS_NAMES) + "\n"
    (output_root / "classes.txt").write_text(classes_text, encoding="utf-8")
    (lbl_out_dir / "classes.txt").write_text(classes_text, encoding="utf-8")
    for bname, files in buckets.items():
        (queue_dir / f"{bname}.txt").write_text(
            "\n".join(files) + ("\n" if files else ""), encoding="utf-8"
        )

    n_valid = len(items_meta)
    report = {
        "source_dirs": [str(d) for d in source_dirs],
        "output_root": str(output_root),
        "model_path": str(model_path),
        "providers": detector.active_providers,
        "conf_threshold": conf_threshold,
        "top_exclude_ratio": top_exclude_ratio,
        "total_scanned": len(all_paths),
        "valid_kept": n_valid,
        "rejected_count": len(rejected),
        "rejected": rejected,
        "prelabel_boxes": dict(det_counts),
        "buckets": {k: len(v) for k, v in buckets.items()},
        "items": items_meta,
    }
    (output_root / "prelabel_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    md_lines = [
        "# 5 月新样本筛选与半自动预标注报告",
        "",
        f"- 预标注模型：`{model_path}` (`conf={conf_threshold:.2f}`, `top_exclude={top_exclude_ratio:.2f}` 黑边感知)",
        f"- 扫描原图：**{len(all_paths)} 张** → 保留有效帧：**{n_valid} 张**，过滤脏帧：**{len(rejected)} 张**",
        f"- 自动预标注框数：**P1 = {det_counts['P1']}**，**P2 = {det_counts['P2']}**",
        "",
        "## 人工复核优先级队列",
        "",
        f"1. `review_queues/none_detected.txt`：**{len(buckets['none_detected'])} 张**（未检出，最高训练价值，需补画 2 框）",
        f"2. `review_queues/partial_detected.txt`：**{len(buckets['partial_detected'])} 张**（已检出 1 个目标，仅需补画 1 框）",
        f"3. `review_queues/both_detected.txt`：**{len(buckets['both_detected'])} 张**（双目标已预标，快速扫一眼确认即可）",
        "",
        "## X-AnyLabeling 打开方式",
        "",
        f"直接打开目录 `{img_out_dir}`，同目录已生成 `.json` 预标注文件与 `{output_root / 'classes.txt'}`。",
        "",
        "## 被自动过滤的脏帧清单",
        "",
    ]
    for r in rejected:
        md_lines.append(f"- `{Path(r['source']).name}`: {r['reason']}")
    (output_root / "prelabel_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Clean Jan dataset and pre-label May samples.")
    parser.add_argument(
        "command",
        nargs="?",
        default="all",
        choices=("all", "clean-jan", "prelabel-may"),
        help="Pipeline stage to execute (default: all)",
    )
    parser.add_argument(
        "--jan-fullres",
        type=Path,
        default=REPO_ROOT / "yolo_dataset" / "POE2.yolov11",
    )
    parser.add_argument(
        "--jan-splits",
        type=Path,
        default=REPO_ROOT / "yolo_dataset" / "POE2.v5i.yolov11",
    )
    parser.add_argument(
        "--cleaned-out",
        type=Path,
        default=REPO_ROOT / "yolo_dataset" / "poe2_cleaned_v2",
    )
    parser.add_argument(
        "--may-out",
        type=Path,
        default=REPO_ROOT / "yolo_dataset" / "may_prelabeled",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=REPO_ROOT / "runs" / "poe2_yolo11s_p2" / "weights" / "best.onnx",
    )
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--top-exclude", type=float, default=0.15)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command in ("all", "clean-jan"):
        rep = clean_jan_dataset(
            fullres_root=args.jan_fullres,
            split_ref_root=args.jan_splits,
            output_root=args.cleaned_out,
            model_path=args.model_path,
            top_exclude_ratio=args.top_exclude,
            auto_fix_duplicates=True,
        )
        print(
            f"[clean-jan] total={rep['total_images']} splits={rep['splits']} "
            f"removed_top={rep['removed_top_monster_labels']} kept={rep['kept_character_labels']} "
            f"auto_fixed_dups={len(rep['auto_fixed_duplicate_classes'])} "
            f"unresolved_dups={len(rep['unresolved_duplicate_classes'])}"
        )

    if args.command in ("all", "prelabel-may"):
        rep = prelabel_may_samples(
            source_dirs=[
                REPO_ROOT / "debug_failures",
                REPO_ROOT / "yolo_dataset" / "images" / "source",
            ],
            output_root=args.may_out,
            model_path=args.model_path,
            conf_threshold=args.conf,
            top_exclude_ratio=args.top_exclude,
        )
        print(
            f"[prelabel-may] scanned={rep['total_scanned']} kept={rep['valid_kept']} "
            f"rejected={rep['rejected_count']} boxes={rep['prelabel_boxes']} buckets={rep['buckets']}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
