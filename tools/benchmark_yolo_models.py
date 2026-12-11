"""Apples-to-apples ONNX benchmark across cleaned valid/test splits and May hard frames.

Usage:
    .venv\\Scripts\\python.exe tools/benchmark_yolo_models.py ^
        runs/poe2_yolo11s_p2/weights/best.onnx ^
        runs/poe2_yolo26s_960/weights/best.onnx ^
        runs/poe2_yolo26s_p2_960/weights/best.onnx
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

_RUNTIME_DIR = REPO_ROOT / "native" / "runtime"
if os.name == "nt" and _RUNTIME_DIR.exists():
    os.add_dll_directory(str(_RUNTIME_DIR))
    os.environ["PATH"] = str(_RUNTIME_DIR) + os.pathsep + os.environ.get("PATH", "")

from tools.prepare_training_dataset import OnnxBoxDetector, parse_yolo_label_lines


def eval_labeled_split(
    detector: OnnxBoxDetector,
    split_dir: Path,
    *,
    conf_threshold: float,
    dist_thresholds: tuple[float, ...] = (25.0, 50.0),
    top_exclude_ratio: float = 0.15,
) -> dict[str, Any]:
    img_dir = split_dir / "images"
    lbl_dir = split_dir / "labels"
    image_paths = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))

    stats: dict[float, dict[str, Any]] = {
        thr: {
            "p1": {"tp": 0, "fp": 0, "fn": 0, "errs": []},
            "p2": {"tp": 0, "fp": 0, "fn": 0, "errs": []},
            "both_gt": 0,
            "both_hit": 0,
        }
        for thr in dist_thresholds
    }
    latencies_ms: list[float] = []

    for idx, img_path in enumerate(image_paths):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        rows = parse_yolo_label_lines(lbl_path.read_text(encoding="utf-8")) if lbl_path.exists() else []
        gt_p1 = [(r[1] * w, r[2] * h) for r in rows if r[0] == 0]
        gt_p2 = [(r[1] * w, r[2] * h) for r in rows if r[0] == 1]

        t0 = time.perf_counter()
        boxes = detector.detect_boxes(img, conf_threshold=conf_threshold, top_exclude_ratio=top_exclude_ratio)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if idx >= 3:
            latencies_ms.append(dt_ms)

        pred_p1 = next(((b.cx, b.cy, b.conf) for b in boxes if b.cls_id == 0), None)
        pred_p2 = next(((b.cx, b.cy, b.conf) for b in boxes if b.cls_id == 1), None)

        for thr in dist_thresholds:
            st = stats[thr]
            p1_ok = False
            p2_ok = False

            if pred_p1 is not None:
                dists = [float(np.hypot(pred_p1[0] - gx, pred_p1[1] - gy)) for gx, gy in gt_p1]
                if dists and min(dists) <= thr:
                    st["p1"]["tp"] += 1
                    st["p1"]["errs"].append(min(dists))
                    p1_ok = True
                else:
                    st["p1"]["fp"] += 1
            elif gt_p1:
                st["p1"]["fn"] += 1

            if pred_p2 is not None:
                dists = [float(np.hypot(pred_p2[0] - gx, pred_p2[1] - gy)) for gx, gy in gt_p2]
                if dists and min(dists) <= thr:
                    st["p2"]["tp"] += 1
                    st["p2"]["errs"].append(min(dists))
                    p2_ok = True
                else:
                    st["p2"]["fp"] += 1
            elif gt_p2:
                st["p2"]["fn"] += 1

            if gt_p1 and gt_p2:
                st["both_gt"] += 1
                if p1_ok and p2_ok:
                    st["both_hit"] += 1

    def _summarize(cls_st: dict[str, Any]) -> dict[str, Any]:
        tp, fp, fn = cls_st["tp"], cls_st["fp"], cls_st["fn"]
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        mean_err = float(np.mean(cls_st["errs"])) if cls_st["errs"] else 0.0
        return {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
            "mean_err_px": round(mean_err, 2),
        }

    out: dict[str, Any] = {
        "samples": len(image_paths),
        "mean_ms": round(float(np.mean(latencies_ms)) if latencies_ms else 0.0, 2),
        "p95_ms": round(float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0, 2),
        "by_dist": {},
    }
    for thr in dist_thresholds:
        st = stats[thr]
        out["by_dist"][str(int(thr))] = {
            "p1": _summarize(st["p1"]),
            "p2": _summarize(st["p2"]),
            "both_gt": st["both_gt"],
            "both_hit": st["both_hit"],
            "both_hit_rate": round(st["both_hit"] / max(st["both_gt"], 1), 4),
        }
    return out


def eval_unlabeled_hard_set(
    detector: OnnxBoxDetector,
    img_dir: Path,
    *,
    conf_threshold: float,
    top_exclude_ratio: float = 0.15,
) -> dict[str, Any]:
    image_paths = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    p1_cnt = p2_cnt = both_cnt = partial_cnt = none_cnt = 0
    latencies_ms: list[float] = []
    for idx, img_path in enumerate(image_paths):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        t0 = time.perf_counter()
        boxes = detector.detect_boxes(img, conf_threshold=conf_threshold, top_exclude_ratio=top_exclude_ratio)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if idx >= 3:
            latencies_ms.append(dt_ms)
        has_p1 = any(b.cls_id == 0 for b in boxes)
        has_p2 = any(b.cls_id == 1 for b in boxes)
        p1_cnt += int(has_p1)
        p2_cnt += int(has_p2)
        if has_p1 and has_p2:
            both_cnt += 1
        elif has_p1 or has_p2:
            partial_cnt += 1
        else:
            none_cnt += 1

    n = max(len(image_paths), 1)
    return {
        "samples": len(image_paths),
        "p1_detected": p1_cnt,
        "p1_rate": round(p1_cnt / n, 4),
        "p2_detected": p2_cnt,
        "p2_rate": round(p2_cnt / n, 4),
        "both_detected": both_cnt,
        "both_rate": round(both_cnt / n, 4),
        "partial_detected": partial_cnt,
        "none_detected": none_cnt,
        "mean_ms": round(float(np.mean(latencies_ms)) if latencies_ms else 0.0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark ONNX YOLO models on PoE2 datasets.")
    parser.add_argument("models", nargs="+", type=Path, help="Paths to .onnx models to benchmark.")
    parser.add_argument("--dataset", type=Path, default=REPO_ROOT / "yolo_dataset" / "poe2_cleaned_v2")
    parser.add_argument("--may-dir", type=Path, default=REPO_ROOT / "yolo_dataset" / "may_prelabeled" / "images")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    results: list[dict[str, Any]] = []
    for mp in args.models:
        model_path = mp if mp.is_absolute() else (REPO_ROOT / mp)
        if not model_path.exists():
            print(f"[SKIP] Not found: {model_path}")
            continue
        det = OnnxBoxDetector(model_path)
        out_shape = det.session.get_outputs()[0].shape
        label = model_path.parent.parent.name if model_path.parent.name == "weights" else model_path.stem
        print(f"\n=== {label} | imgsz={det.imgsz} | out={out_shape} | providers={det.active_providers} ===")

        entry: dict[str, Any] = {
            "name": label,
            "path": str(model_path),
            "imgsz": det.imgsz,
            "output_shape": [int(x) if isinstance(x, int) else str(x) for x in out_shape],
            "providers": det.active_providers,
            "conf": args.conf,
        }

        for split in ("valid", "test"):
            sp_dir = args.dataset / split
            if (sp_dir / "images").exists():
                res = eval_labeled_split(det, sp_dir, conf_threshold=args.conf)
                entry[split] = res
                d25 = res["by_dist"]["25"]
                d50 = res["by_dist"]["50"]
                print(
                    f"  [{split:5s} n={res['samples']:2d}] @25px P1_F1={d25['p1']['f1']:.3f} (P={d25['p1']['precision']:.3f}/R={d25['p1']['recall']:.3f}) "
                    f"P2_F1={d25['p2']['f1']:.3f} (P={d25['p2']['precision']:.3f}/R={d25['p2']['recall']:.3f}) Both={d25['both_hit']}/{d25['both_gt']} ({d25['both_hit_rate']:.1%}) "
                    f"| @50px Both={d50['both_hit_rate']:.1%} | err=({d25['p1']['mean_err_px']}/{d25['p2']['mean_err_px']}px) | {res['mean_ms']:.2f}ms"
                )

        if args.may_dir.exists():
            may = eval_unlabeled_hard_set(det, args.may_dir, conf_threshold=args.conf)
            entry["may_hard"] = may
            print(
                f"  [may   n={may['samples']:3d}] P1={may['p1_detected']}/{may['samples']} ({may['p1_rate']:.1%}) "
                f"P2={may['p2_detected']}/{may['samples']} ({may['p2_rate']:.1%}) "
                f"Both={may['both_detected']} ({may['both_rate']:.1%}) Partial={may['partial_detected']} None={may['none_detected']} | {may['mean_ms']:.2f}ms"
            )

        results.append(entry)

    if args.out_json is not None:
        out_path = args.out_json if args.out_json.is_absolute() else (REPO_ROOT / args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved benchmark JSON -> {out_path}")


if __name__ == "__main__":
    main()
