"""Benchmark classical detectors against the labeled YOLO dataset."""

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


Point = tuple[int, int]
Prediction = dict[str, Point | float | None]
Sample = dict[str, object]

CLASS_NAMES = ("P1", "P2")
DEFAULT_DATASET_ROOT = Path("yolo_dataset/POE2.v5i.yolov11")
DEFAULT_DISTANCE_THRESHOLD = 50.0
DEFAULT_TEMPLATE_THRESHOLD = 0.55
DEFAULT_OUTPUT_DIR = Path("docs/reports")


def load_label_centers(label_path: Path, image_width: int, image_height: int) -> dict[str, list[Point]]:
    """Convert YOLO label centers into pixel coordinates."""
    centers = {name: [] for name in CLASS_NAMES}
    if not label_path.exists():
        return centers

    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 5:
            continue

        class_id = int(parts[0])
        if class_id < 0 or class_id >= len(CLASS_NAMES):
            continue

        center_x = int(round(float(parts[1]) * image_width))
        center_y = int(round(float(parts[2]) * image_height))
        centers[CLASS_NAMES[class_id]].append((center_x, center_y))

    return centers


def discover_dataset_samples(dataset_root: Path, splits: tuple[str, ...] = ("train", "valid", "test")) -> list[Sample]:
    """Collect image/label pairs from the YOLO dataset layout."""
    samples: list[Sample] = []
    for split in splits:
        image_dir = dataset_root / split / "images"
        label_dir = dataset_root / split / "labels"
        if not image_dir.exists():
            continue

        for image_path in sorted(image_dir.iterdir()):
            if image_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp"}:
                continue
            label_path = label_dir / f"{image_path.stem}.txt"
            samples.append(
                {
                    "split": split,
                    "image_path": image_path,
                    "label_path": label_path,
                }
            )
    return samples


def euclidean_distance(point_a: Point, point_b: Point) -> float:
    return math.hypot(point_a[0] - point_b[0], point_a[1] - point_b[1])


def score_prediction(prediction: Point | None, gt_points: list[Point], distance_threshold: float) -> dict[str, int | float | None]:
    """Score a single prediction against zero or more ground-truth points."""
    if prediction is None:
        return {"tp": 0, "fp": 0, "fn": 0 if not gt_points else 1, "distance": None}

    if not gt_points:
        return {"tp": 0, "fp": 1, "fn": 0, "distance": None}

    best_distance = min(euclidean_distance(prediction, gt_point) for gt_point in gt_points)
    if best_distance <= distance_threshold:
        return {"tp": 1, "fp": 0, "fn": 0, "distance": best_distance}

    return {"tp": 0, "fp": 1, "fn": 1, "distance": None}


def summarize_binary_metrics(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    """Compute precision/recall/F1 from aggregate counts."""
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def summarize_timings(timings_seconds: list[float]) -> dict[str, float]:
    """Summarize detector latency statistics."""
    if not timings_seconds:
        return {"mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "fps": 0.0}

    timings_ms = sorted(value * 1000.0 for value in timings_seconds)
    mean_ms = float(statistics.mean(timings_ms))

    if len(timings_ms) == 1:
        p95_ms = timings_ms[0]
    else:
        index = 0.95 * (len(timings_ms) - 1)
        lower_index = int(math.floor(index))
        upper_index = int(math.ceil(index))
        weight = index - lower_index
        p95_ms = timings_ms[lower_index] * (1 - weight) + timings_ms[upper_index] * weight

    return {
        "mean_ms": mean_ms,
        "median_ms": float(statistics.median(timings_ms)),
        "p95_ms": float(p95_ms),
        "fps": 1000.0 / mean_ms if mean_ms else 0.0,
    }


def _import_cv2():
    import cv2

    return cv2


def _import_color_detector():
    from color_detector import (
        P1_HSV_LOWER,
        P1_HSV_UPPER,
        P2_HSV_LOWER,
        P2_HSV_UPPER,
        find_color_candidates,
    )

    return {
        "P1_HSV_LOWER": P1_HSV_LOWER,
        "P1_HSV_UPPER": P1_HSV_UPPER,
        "P2_HSV_LOWER": P2_HSV_LOWER,
        "P2_HSV_UPPER": P2_HSV_UPPER,
        "find_color_candidates": find_color_candidates,
    }


def detect_color_cc(image_bgr: np.ndarray) -> dict[str, Prediction]:
    """Pure color segmentation plus contour selection."""
    cv2 = _import_cv2()
    color_detector = _import_color_detector()
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    hsv[:, :, 1] = cv2.add(hsv[:, :, 1], 20)

    predictions: dict[str, Prediction] = {}
    for class_name, lower, upper in (
        ("P1", color_detector["P1_HSV_LOWER"], color_detector["P1_HSV_UPPER"]),
        ("P2", color_detector["P2_HSV_LOWER"], color_detector["P2_HSV_UPPER"]),
    ):
        candidates = color_detector["find_color_candidates"](hsv, lower, upper)
        if candidates:
            center_x, center_y, _, area = candidates[0]
            predictions[class_name] = {"point": (center_x, center_y), "score": float(area)}
        else:
            predictions[class_name] = {"point": None, "score": 0.0}
    return predictions


def build_template_full_detector(
    template_p1_path: Path,
    template_p2_path: Path,
    threshold: float = DEFAULT_TEMPLATE_THRESHOLD,
) -> Callable[[np.ndarray], dict[str, Prediction]]:
    """Create a full-frame template matching detector."""
    cv2 = _import_cv2()
    template_p1 = cv2.imread(str(template_p1_path), cv2.IMREAD_GRAYSCALE)
    template_p2 = cv2.imread(str(template_p2_path), cv2.IMREAD_GRAYSCALE)
    if template_p1 is None or template_p2 is None:
        raise FileNotFoundError("Could not load template_p1.png or template_p2.png")

    templates = {"P1": template_p1, "P2": template_p2}

    def detect(image_bgr: np.ndarray) -> dict[str, Prediction]:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        results: dict[str, Prediction] = {}
        for class_name, template in templates.items():
            match_result = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
            _, max_value, _, max_location = cv2.minMaxLoc(match_result)
            if max_value >= threshold:
                t_h, t_w = template.shape[:2]
                results[class_name] = {
                    "point": (max_location[0] + t_w // 2, max_location[1] + t_h // 2),
                    "score": float(max_value),
                }
            else:
                results[class_name] = {"point": None, "score": float(max_value)}
        return results

    return detect


def benchmark_detector(
    name: str,
    detector: Callable[[np.ndarray], dict[str, Prediction]],
    samples: list[Sample],
    distance_threshold: float,
    warmup: int = 3,
) -> dict[str, object]:
    """Benchmark one detector on preloaded dataset samples."""
    per_class_counts = {class_name: {"tp": 0, "fp": 0, "fn": 0} for class_name in CLASS_NAMES}
    timings: list[float] = []
    failure_examples: list[dict[str, object]] = []

    for sample in samples[:warmup]:
        detector(sample["image"])  # type: ignore[index]

    for sample in samples:
        image = sample["image"]  # type: ignore[index]
        gt = sample["gt"]  # type: ignore[index]

        started_at = time.perf_counter()
        predictions = detector(image)
        timings.append(time.perf_counter() - started_at)

        for class_name in CLASS_NAMES:
            predicted_point = predictions[class_name]["point"]  # type: ignore[index]
            gt_points = gt[class_name]  # type: ignore[index]
            score = score_prediction(predicted_point, gt_points, distance_threshold)

            per_class_counts[class_name]["tp"] += int(score["tp"])
            per_class_counts[class_name]["fp"] += int(score["fp"])
            per_class_counts[class_name]["fn"] += int(score["fn"])

            if score["tp"] == 0 and (score["fp"] or score["fn"]):
                failure_examples.append(
                    {
                        "algorithm": name,
                        "split": sample["split"],
                        "image_path": str(sample["image_path"]),
                        "class_name": class_name,
                        "prediction": predicted_point,
                        "gt_points": gt_points,
                        "score": predictions[class_name]["score"],
                    }
                )

    class_metrics = {
        class_name: summarize_binary_metrics(**per_class_counts[class_name]) for class_name in CLASS_NAMES
    }

    overall_counts = {
        "tp": sum(per_class_counts[class_name]["tp"] for class_name in CLASS_NAMES),
        "fp": sum(per_class_counts[class_name]["fp"] for class_name in CLASS_NAMES),
        "fn": sum(per_class_counts[class_name]["fn"] for class_name in CLASS_NAMES),
    }

    return {
        "name": name,
        "images_evaluated": len(samples),
        "class_metrics": class_metrics,
        "overall": summarize_binary_metrics(**overall_counts),
        "timing": summarize_timings(timings),
        "failure_examples": failure_examples[:20],
    }


def preload_samples(dataset_root: Path, splits: tuple[str, ...]) -> list[Sample]:
    """Load dataset images and labels into memory to isolate detector runtime."""
    cv2 = _import_cv2()
    samples = discover_dataset_samples(dataset_root, splits=splits)
    loaded_samples: list[Sample] = []
    for sample in samples:
        image_path = sample["image_path"]  # type: ignore[index]
        label_path = sample["label_path"]  # type: ignore[index]

        image = cv2.imread(str(image_path))
        if image is None:
            continue

        height, width = image.shape[:2]
        loaded_samples.append(
            {
                **sample,
                "image": image,
                "gt": load_label_centers(label_path, width, height),
            }
        )
    return loaded_samples


def render_markdown_report(summary: dict[str, object]) -> str:
    """Render a compact Markdown benchmark report."""
    lines = [
        "# Classical Detector Benchmark",
        "",
        f"- Dataset: `{summary['dataset_root']}`",
        f"- Splits: `{', '.join(summary['splits'])}`",
        f"- Distance Threshold: `{summary['distance_threshold_px']} px`",
        "",
        "## Accuracy",
        "",
        "| Algorithm | Precision | Recall | F1 | TP | FP | FN |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    algorithms = summary["algorithms"]  # type: ignore[index]
    for algorithm_name, result in algorithms.items():
        overall = result["overall"]
        lines.append(
            "| "
            f"{algorithm_name} | "
            f"{overall['precision']:.3f} | "
            f"{overall['recall']:.3f} | "
            f"{overall['f1']:.3f} | "
            f"{overall['tp']} | "
            f"{overall['fp']} | "
            f"{overall['fn']} |"
        )

    lines.extend(
        [
            "",
            "## Latency",
            "",
            "| Algorithm | Mean (ms) | Median (ms) | P95 (ms) | FPS |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )

    for algorithm_name, result in algorithms.items():
        timing = result["timing"]
        lines.append(
            "| "
            f"{algorithm_name} | "
            f"{timing['mean_ms']:.2f} | "
            f"{timing['median_ms']:.2f} | "
            f"{timing['p95_ms']:.2f} | "
            f"{timing['fps']:.2f} |"
        )

    for algorithm_name, result in algorithms.items():
        lines.extend(
            [
                "",
                f"## {algorithm_name}",
                "",
                "| Class | Precision | Recall | F1 | TP | FP | FN |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for class_name in CLASS_NAMES:
            class_metrics = result["class_metrics"][class_name]
            lines.append(
                "| "
                f"{class_name} | "
                f"{class_metrics['precision']:.3f} | "
                f"{class_metrics['recall']:.3f} | "
                f"{class_metrics['f1']:.3f} | "
                f"{class_metrics['tp']} | "
                f"{class_metrics['fp']} | "
                f"{class_metrics['fn']} |"
            )

    return "\n".join(lines) + "\n"


def run_benchmark(
    dataset_root: Path,
    splits: tuple[str, ...],
    distance_threshold: float,
    template_threshold: float,
) -> dict[str, object]:
    """Run both classical detectors on the selected dataset splits."""
    samples = preload_samples(dataset_root, splits)
    template_detector = build_template_full_detector(
        Path("template_p1.png"),
        Path("template_p2.png"),
        threshold=template_threshold,
    )

    results = {
        "color_cc": benchmark_detector("color_cc", detect_color_cc, samples, distance_threshold),
        "template_full": benchmark_detector("template_full", template_detector, samples, distance_threshold),
    }

    return {
        "dataset_root": str(dataset_root),
        "splits": list(splits),
        "distance_threshold_px": distance_threshold,
        "template_threshold": template_threshold,
        "sample_count": len(samples),
        "algorithms": results,
    }


def save_outputs(summary: dict[str, object], output_dir: Path) -> tuple[Path, Path]:
    """Persist JSON and Markdown reports."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "classical_detector_benchmark.json"
    markdown_path = output_dir / "classical_detector_benchmark.md"

    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    markdown_path.write_text(render_markdown_report(summary), encoding="utf-8")
    return json_path, markdown_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--splits", nargs="+", default=["train", "valid", "test"])
    parser.add_argument("--distance-threshold", type=float, default=DEFAULT_DISTANCE_THRESHOLD)
    parser.add_argument("--template-threshold", type=float, default=DEFAULT_TEMPLATE_THRESHOLD)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = run_benchmark(
        dataset_root=args.dataset_root,
        splits=tuple(args.splits),
        distance_threshold=args.distance_threshold,
        template_threshold=args.template_threshold,
    )
    json_path, markdown_path = save_outputs(summary, args.output_dir)

    print(render_markdown_report(summary))
    print(f"Saved JSON report to: {json_path}")
    print(f"Saved Markdown report to: {markdown_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
