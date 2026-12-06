"""Test P1/P2 detection against a locally saved labeled dataset.

Expected dataset layout is YOLO style:

    dataset/
      train/images/*.jpg
      train/labels/*.txt
      valid/images/*.jpg
      valid/labels/*.txt
      test/images/*.jpg
      test/labels/*.txt

Class 0 is P1 and class 1 is P2.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CLASS_NAMES = ("P1", "P2")
VALID_DETECTORS = {"all", "color", "hybrid", "yolo"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
DEFAULT_DATASET_ROOT = Path("yolo_dataset/POE2.v5i.yolov11")
DEFAULT_OUTPUT_DIR = Path("docs/reports/p1p2_detection_dataset")
DEFAULT_DISTANCE_THRESHOLD = 50.0

Point = tuple[int, int]
Prediction = dict[str, Point | float | None]
Detector = Callable[[object], dict[str, Prediction]]


def load_yolo_label_centers(label_path: Path, image_width: int, image_height: int) -> dict[str, list[Point]]:
    """Convert YOLO normalized labels into P1/P2 center points in pixels."""
    centers = {class_name: [] for class_name in CLASS_NAMES}
    if not label_path.exists():
        return centers

    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 5:
            continue

        class_id = int(float(parts[0]))
        if class_id < 0 or class_id >= len(CLASS_NAMES):
            continue

        center_x = int(round(float(parts[1]) * image_width))
        center_y = int(round(float(parts[2]) * image_height))
        centers[CLASS_NAMES[class_id]].append((center_x, center_y))

    return centers


def discover_samples(dataset_root: Path, splits: tuple[str, ...]) -> list[dict[str, object]]:
    """Find image/label pairs in a YOLO dataset."""
    samples: list[dict[str, object]] = []
    for split in splits:
        image_dir = dataset_root / split / "images"
        label_dir = dataset_root / split / "labels"
        if not image_dir.exists():
            continue

        for image_path in sorted(image_dir.iterdir()):
            if image_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            samples.append(
                {
                    "split": split,
                    "image_path": image_path,
                    "label_path": label_dir / f"{image_path.stem}.txt",
                }
            )
    return samples


def load_samples(dataset_root: Path, splits: tuple[str, ...]) -> list[dict[str, object]]:
    """Load images and ground-truth labels into memory."""
    import cv2

    loaded: list[dict[str, object]] = []
    for sample in discover_samples(dataset_root, splits):
        image_path = sample["image_path"]
        label_path = sample["label_path"]
        image = cv2.imread(str(image_path))
        if image is None:
            continue

        height, width = image.shape[:2]
        loaded.append(
            {
                **sample,
                "image": image,
                "gt": load_yolo_label_centers(label_path, width, height),
            }
        )
    return loaded


def distance(point_a: Point, point_b: Point) -> float:
    return math.hypot(point_a[0] - point_b[0], point_a[1] - point_b[1])


def score_class(prediction: Point | None, gt_points: list[Point], distance_threshold: float) -> dict[str, object]:
    """Score one class prediction against all ground-truth points for that class."""
    if prediction is None:
        return {"tp": 0, "fp": 0, "fn": 1 if gt_points else 0, "error_px": None, "nearest_error_px": None}

    if not gt_points:
        return {"tp": 0, "fp": 1, "fn": 0, "error_px": None, "nearest_error_px": None}

    best_error = min(distance(prediction, gt_point) for gt_point in gt_points)
    if best_error <= distance_threshold:
        return {"tp": 1, "fp": 0, "fn": 0, "error_px": best_error, "nearest_error_px": best_error}

    return {"tp": 0, "fp": 1, "fn": 1, "error_px": None, "nearest_error_px": best_error}


def _prediction_point(predictions: dict[str, Prediction], class_name: str) -> Point | None:
    point = predictions.get(class_name, {}).get("point")
    return point if isinstance(point, tuple) else None


def _has_match(point: Point | None, gt_points: list[Point], distance_threshold: float) -> bool:
    return point is not None and bool(gt_points) and min(distance(point, gt_point) for gt_point in gt_points) <= distance_threshold


def score_sample(
    predictions: dict[str, Prediction],
    ground_truth: dict[str, list[Point]],
    distance_threshold: float,
) -> dict[str, object]:
    """Score all P1/P2 predictions for one image."""
    class_scores = {}
    for class_name in CLASS_NAMES:
        prediction = predictions.get(class_name, {}).get("point")
        class_scores[class_name] = score_class(prediction, ground_truth[class_name], distance_threshold)

    both_hit = all(class_scores[class_name]["tp"] == 1 for class_name in CLASS_NAMES)
    p1_pred = _prediction_point(predictions, "P1")
    p2_pred = _prediction_point(predictions, "P2")
    swap_hit = (
        not both_hit
        and _has_match(p1_pred, ground_truth["P2"], distance_threshold)
        and _has_match(p2_pred, ground_truth["P1"], distance_threshold)
    )
    return {"classes": class_scores, "both_hit": both_hit, "swap_hit": swap_hit}


def _binary_metrics(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def _latency_metrics(latencies_ms: list[float]) -> dict[str, float]:
    if not latencies_ms:
        return {"mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "fps": 0.0}

    ordered = sorted(latencies_ms)
    if len(ordered) == 1:
        p95_ms = ordered[0]
    else:
        index = 0.95 * (len(ordered) - 1)
        low = int(math.floor(index))
        high = int(math.ceil(index))
        weight = index - low
        p95_ms = ordered[low] * (1 - weight) + ordered[high] * weight

    mean_ms = float(statistics.mean(ordered))
    return {
        "mean_ms": mean_ms,
        "median_ms": float(statistics.median(ordered)),
        "p95_ms": float(p95_ms),
        "fps": 1000.0 / mean_ms if mean_ms else 0.0,
    }


def summarize_algorithm(name: str, sample_results: list[dict[str, object]]) -> dict[str, object]:
    """Aggregate per-image scores for one detector."""
    class_summaries: dict[str, dict[str, object]] = {}
    for class_name in CLASS_NAMES:
        tp = sum(int(result["classes"][class_name]["tp"]) for result in sample_results)  # type: ignore[index]
        fp = sum(int(result["classes"][class_name]["fp"]) for result in sample_results)  # type: ignore[index]
        fn = sum(int(result["classes"][class_name]["fn"]) for result in sample_results)  # type: ignore[index]
        errors = [
            float(result["classes"][class_name]["error_px"])  # type: ignore[index]
            for result in sample_results
            if result["classes"][class_name]["error_px"] is not None  # type: ignore[index]
        ]
        class_summaries[class_name] = {
            **_binary_metrics(tp, fp, fn),
            "mean_error_px": float(statistics.mean(errors)) if errors else 0.0,
            "max_error_px": max(errors) if errors else 0.0,
        }

    both_hit_count = sum(1 for result in sample_results if result["both_hit"])
    swap_count = sum(1 for result in sample_results if result.get("swap_hit"))
    latencies = [float(result["latency_ms"]) for result in sample_results]
    sample_count = len(sample_results)
    return {
        "name": name,
        "sample_count": sample_count,
        "both_hit_count": both_hit_count,
        "both_hit_rate": both_hit_count / sample_count if sample_count else 0.0,
        "swap_count": swap_count,
        "swap_rate": swap_count / sample_count if sample_count else 0.0,
        "classes": class_summaries,
        "latency": _latency_metrics(latencies),
    }


def validate_detectors(detectors: list[str]) -> list[str]:
    """Validate detector names for CLI and local API callers."""
    if not detectors:
        raise ValueError("Select at least one detector.")
    invalid = sorted(set(detectors) - VALID_DETECTORS)
    if invalid:
        raise ValueError(f"Unknown detector(s): {', '.join(invalid)}")
    return detectors


def make_color_detector() -> Detector:
    """Build a color-only detector using the current HSV settings."""
    import cv2
    from color_detector import detect_with_confidence

    def detect(image_bgr: object) -> dict[str, Prediction]:
        p1_pos, p1_conf, p2_pos, p2_conf = detect_with_confidence(image_bgr)
        return {
            "P1": {"point": p1_pos, "score": float(p1_conf)},
            "P2": {"point": p2_pos, "score": float(p2_conf)},
        }

    _ = cv2  # Keep import errors local to detector construction.
    return detect


def make_hybrid_detector(template_p1: Path, template_p2: Path, threshold: float) -> Detector:
    """Build a color-plus-template detector."""
    import cv2
    from color_detector import detect_hybrid

    p1_template = cv2.imread(str(template_p1), cv2.IMREAD_GRAYSCALE)
    p2_template = cv2.imread(str(template_p2), cv2.IMREAD_GRAYSCALE)
    if p1_template is None or p2_template is None:
        raise FileNotFoundError(f"Could not load templates: {template_p1}, {template_p2}")

    def detect(image_bgr: object) -> dict[str, Prediction]:
        p1_pos, p1_score, p2_pos, p2_score = detect_hybrid(image_bgr, p1_template, p2_template, threshold)
        return {
            "P1": {"point": p1_pos, "score": float(p1_score)},
            "P2": {"point": p2_pos, "score": float(p2_score)},
        }

    return detect


def make_yolo_detector(model_path: Path | None, confidence: float) -> Detector:
    """Build a YOLO or ONNX-backed detector through yolo_detector.create_detector."""
    from yolo_detector import create_detector

    detector = create_detector(str(model_path) if model_path else None)
    if not detector.is_ready():
        raise RuntimeError(f"Detector is not ready for model: {model_path or 'default'}")

    def detect(image_bgr: object) -> dict[str, Prediction]:
        p1_pos, p1_score, p2_pos, p2_score = detector.detect(image_bgr, confidence)
        return {
            "P1": {"point": p1_pos, "score": float(p1_score)},
            "P2": {"point": p2_pos, "score": float(p2_score)},
        }

    return detect


def build_detectors(args: argparse.Namespace) -> dict[str, Detector]:
    """Create the detectors selected from command-line arguments."""
    selected = set(validate_detectors(list(args.detectors)))
    if "all" in selected:
        selected = {"color", "hybrid", "yolo"}

    detectors: dict[str, Detector] = {}
    if "color" in selected:
        detectors["color"] = make_color_detector()
    if "hybrid" in selected:
        detectors["hybrid"] = make_hybrid_detector(args.template_p1, args.template_p2, args.template_threshold)
    if "yolo" in selected:
        detectors["yolo"] = make_yolo_detector(args.model_path, args.confidence)
    return detectors


def evaluate_detector(
    name: str,
    detector: Detector,
    samples: list[dict[str, object]],
    distance_threshold: float,
    warmup: int,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Run one detector and return summary plus per-sample details."""
    for sample in samples[:warmup]:
        detector(sample["image"])

    details: list[dict[str, object]] = []
    scores: list[dict[str, object]] = []
    for sample in samples:
        started = time.perf_counter()
        predictions = detector(sample["image"])
        latency_ms = (time.perf_counter() - started) * 1000.0
        score = score_sample(predictions, sample["gt"], distance_threshold)  # type: ignore[arg-type]
        score["latency_ms"] = latency_ms
        scores.append(score)
        details.append(
            {
                "split": sample["split"],
                "image_path": str(sample["image_path"]),
                "label_path": str(sample["label_path"]),
                "ground_truth": sample["gt"],
                "predictions": predictions,
                "score": score,
            }
        )

    return summarize_algorithm(name, scores), details


def render_markdown_report(summary: dict[str, object]) -> str:
    """Render a compact Markdown report."""
    lines = [
        "# P1/P2 Detection Dataset Test",
        "",
        f"- Dataset: `{summary['dataset_root']}`",
        f"- Distance Threshold: `{summary['distance_threshold_px']} px`",
        "",
        "## Overall",
        "",
        "| Detector | Samples | Both Hit | Both Hit Rate | Swaps | Swap Rate | Mean ms | P95 ms | FPS |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    algorithms = summary["algorithms"]  # type: ignore[index]
    for detector_name, result in algorithms.items():
        latency = result["latency"]
        lines.append(
            "| "
            f"{detector_name} | "
            f"{result['sample_count']} | "
            f"{result['both_hit_count']} | "
            f"{result['both_hit_rate']:.3f} | "
            f"{result.get('swap_count', 0)} | "
            f"{result.get('swap_rate', 0.0):.3f} | "
            f"{latency['mean_ms']:.2f} | "
            f"{latency['p95_ms']:.2f} | "
            f"{latency['fps']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Per Class",
            "",
            "| Detector | Class | Precision | Recall | F1 | Mean Error px | TP | FP | FN |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for detector_name, result in algorithms.items():
        for class_name in CLASS_NAMES:
            metrics = result["classes"][class_name]
            lines.append(
                "| "
                f"{detector_name} | "
                f"{class_name} | "
                f"{metrics['precision']:.3f} | "
                f"{metrics['recall']:.3f} | "
                f"{metrics['f1']:.3f} | "
                f"{metrics['mean_error_px']:.2f} | "
                f"{metrics['tp']} | "
                f"{metrics['fp']} | "
                f"{metrics['fn']} |"
            )

    return "\n".join(lines) + "\n"


def save_reports(summary: dict[str, object], details: dict[str, object], output_dir: Path) -> tuple[Path, Path, Path]:
    """Write JSON detail, JSON summary, and Markdown summary."""
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_json = output_dir / "summary.json"
    details_json = output_dir / "details.json"
    markdown = output_dir / "summary.md"
    summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    details_json.write_text(json.dumps(details, indent=2, ensure_ascii=False), encoding="utf-8")
    markdown.write_text(render_markdown_report(summary), encoding="utf-8")
    return summary_json, details_json, markdown


def check_quality_gates(
    summary: dict[str, object],
    *,
    both_hit_rate: float | None = None,
    p1_recall: float | None = None,
    p2_recall: float | None = None,
    min_f1: float | None = None,
) -> list[str]:
    """Return human-readable failures for configured detection quality gates."""
    failures: list[str] = []
    algorithms = summary["algorithms"]  # type: ignore[index]
    for detector_name, result in algorithms.items():
        if both_hit_rate is not None and result["both_hit_rate"] < both_hit_rate:
            failures.append(f"{detector_name} both_hit_rate {result['both_hit_rate']:.3f} < {both_hit_rate:.3f}")

        classes = result["classes"]
        recall_thresholds = {"P1": p1_recall, "P2": p2_recall}
        for class_name in CLASS_NAMES:
            metrics = classes[class_name]
            recall_threshold = recall_thresholds[class_name]
            if recall_threshold is not None and metrics["recall"] < recall_threshold:
                failures.append(f"{detector_name} {class_name} recall {metrics['recall']:.3f} < {recall_threshold:.3f}")
            if min_f1 is not None and metrics["f1"] < min_f1:
                failures.append(f"{detector_name} {class_name} f1 {metrics['f1']:.3f} < {min_f1:.3f}")
    return failures


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--splits", nargs="+", default=["train", "valid", "test"])
    parser.add_argument("--detectors", nargs="+", default=["color", "hybrid"], choices=["all", "color", "hybrid", "yolo"])
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--template-p1", type=Path, default=Path("template_p1.png"))
    parser.add_argument("--template-p2", type=Path, default=Path("template_p2.png"))
    parser.add_argument("--template-threshold", type=float, default=0.5)
    parser.add_argument("--confidence", type=float, default=0.4)
    parser.add_argument("--distance-threshold", type=float, default=DEFAULT_DISTANCE_THRESHOLD)
    parser.add_argument("--fail-under-both-hit-rate", type=float, default=None)
    parser.add_argument("--fail-under-p1-recall", type=float, default=None)
    parser.add_argument("--fail-under-p2-recall", type=float, default=None)
    parser.add_argument("--fail-under-f1", type=float, default=None)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    samples = load_samples(args.dataset_root, tuple(args.splits))
    if not samples:
        print(f"No labeled samples found under: {args.dataset_root}", file=sys.stderr)
        return 2

    detectors = build_detectors(args)
    summaries: dict[str, object] = {}
    details: dict[str, object] = {}
    for name, detector in detectors.items():
        summary, detector_details = evaluate_detector(name, detector, samples, args.distance_threshold, args.warmup)
        summaries[name] = summary
        details[name] = detector_details

    report = {
        "dataset_root": str(args.dataset_root),
        "splits": list(args.splits),
        "distance_threshold_px": args.distance_threshold,
        "sample_count": len(samples),
        "algorithms": summaries,
    }
    summary_json, details_json, markdown = save_reports(report, details, args.output_dir)

    print(render_markdown_report(report))
    print(f"Saved summary JSON: {summary_json}")
    print(f"Saved details JSON: {details_json}")
    print(f"Saved Markdown: {markdown}")
    failures = check_quality_gates(
        report,
        both_hit_rate=args.fail_under_both_hit_rate,
        p1_recall=args.fail_under_p1_recall,
        p2_recall=args.fail_under_p2_recall,
        min_f1=args.fail_under_f1,
    )
    if failures:
        print("Quality gate failed:", file=sys.stderr)
        for failure in failures:
            print(f"- {failure}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
