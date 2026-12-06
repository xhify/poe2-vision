"""Replay saved unlabeled samples through P1/P2 detectors.

This tool is for images captured by the GUI sample recorder or by failure
auto-save. Unlike ``test_p1p2_detection_dataset.py``, it does not require YOLO
label files; it reports detection presence, confidence, and latency so saved
samples can be inspected immediately after collection.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import test_p1p2_detection_dataset as evaluator


IMAGE_SUFFIXES = evaluator.IMAGE_SUFFIXES
DEFAULT_SAMPLE_DIRS = (Path("yolo_dataset/images/source"), Path("debug_failures"))
DEFAULT_OUTPUT_ROOT = Path("docs/reports/saved_sample_replay")

Point = tuple[int, int]
Prediction = dict[str, Point | float | None]
Detector = Callable[[object], dict[str, Prediction]]
Sample = dict[str, Any]


def _read_metadata(metadata_path: Path) -> dict[str, Any]:
    if not metadata_path.exists():
        return {}
    try:
        loaded = json.loads(metadata_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"metadata_error": str(exc)}
    return loaded if isinstance(loaded, dict) else {"metadata_value": loaded}


def discover_saved_samples(sample_dirs: list[Path] | tuple[Path, ...]) -> list[Sample]:
    """Find saved image samples and optional same-stem JSON sidecars."""
    samples: list[Sample] = []
    seen: set[Path] = set()

    for sample_dir in sample_dirs:
        root = Path(sample_dir)
        if not root.exists():
            continue

        for image_path in sorted(root.rglob("*")):
            if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            resolved = image_path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)

            metadata_path = image_path.with_suffix(".json")
            samples.append(
                {
                    "image_path": image_path,
                    "metadata_path": metadata_path if metadata_path.exists() else None,
                    "metadata": _read_metadata(metadata_path),
                }
            )

    return samples


def load_saved_samples(sample_dirs: list[Path] | tuple[Path, ...], limit: int | None = None) -> list[Sample]:
    """Load discovered samples into memory for detector replay."""
    import cv2

    loaded: list[Sample] = []
    for sample in discover_saved_samples(sample_dirs):
        image = cv2.imread(str(sample["image_path"]))
        if image is None:
            continue
        loaded.append({**sample, "image": image})
        if limit is not None and len(loaded) >= limit:
            break
    return loaded


def _latency_metrics(latencies_ms: list[float]) -> dict[str, float]:
    if not latencies_ms:
        return {"mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "fps": 0.0}

    ordered = sorted(latencies_ms)
    mean_ms = float(statistics.mean(ordered))
    if len(ordered) == 1:
        p95_ms = ordered[0]
    else:
        index = 0.95 * (len(ordered) - 1)
        low = int(index)
        high = min(low + 1, len(ordered) - 1)
        weight = index - low
        p95_ms = ordered[low] * (1 - weight) + ordered[high] * weight
    return {
        "mean_ms": mean_ms,
        "median_ms": float(statistics.median(ordered)),
        "p95_ms": float(p95_ms),
        "fps": 1000.0 / mean_ms if mean_ms else 0.0,
    }


def _point_to_json(point: Any) -> list[int] | None:
    if isinstance(point, tuple) and len(point) == 2:
        return [int(point[0]), int(point[1])]
    if isinstance(point, list) and len(point) == 2:
        return [int(point[0]), int(point[1])]
    return None


def _normalize_predictions(predictions: dict[str, Prediction]) -> dict[str, dict[str, Any]]:
    normalized: dict[str, dict[str, Any]] = {}
    for class_name in evaluator.CLASS_NAMES:
        prediction = predictions.get(class_name, {})
        point = _point_to_json(prediction.get("point"))
        score = prediction.get("score")
        normalized[class_name] = {
            "point": point,
            "score": float(score) if isinstance(score, (int, float)) else 0.0,
            "detected": point is not None,
        }
    return normalized


def _summarize_detector(name: str, sample_results: list[dict[str, Any]]) -> dict[str, Any]:
    sample_count = len(sample_results)
    p1_detected = sum(1 for result in sample_results if result["predictions"]["P1"]["detected"])
    p2_detected = sum(1 for result in sample_results if result["predictions"]["P2"]["detected"])
    both_detected = sum(
        1
        for result in sample_results
        if result["predictions"]["P1"]["detected"] and result["predictions"]["P2"]["detected"]
    )
    latencies = [float(result["latency_ms"]) for result in sample_results]
    return {
        "name": name,
        "sample_count": sample_count,
        "p1_detected_count": p1_detected,
        "p2_detected_count": p2_detected,
        "both_detected_count": both_detected,
        "p1_detect_rate": p1_detected / sample_count if sample_count else 0.0,
        "p2_detect_rate": p2_detected / sample_count if sample_count else 0.0,
        "both_detect_rate": both_detected / sample_count if sample_count else 0.0,
        "latency": _latency_metrics(latencies),
    }


def evaluate_saved_samples(
    detectors: dict[str, Detector],
    samples: list[Sample],
    *,
    warmup: int = 0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run detectors over unlabeled samples and summarize detection rates."""
    summaries: dict[str, Any] = {}
    details: dict[str, Any] = {}

    for name, detector in detectors.items():
        for sample in samples[:warmup]:
            detector(sample["image"])

        detector_details: list[dict[str, Any]] = []
        for sample in samples:
            started = time.perf_counter()
            raw_predictions = detector(sample["image"])
            latency_ms = (time.perf_counter() - started) * 1000.0
            predictions = _normalize_predictions(raw_predictions)
            detector_details.append(
                {
                    "image_path": str(sample["image_path"]),
                    "metadata_path": str(sample["metadata_path"]) if sample.get("metadata_path") else None,
                    "metadata": sample.get("metadata", {}),
                    "predictions": predictions,
                    "latency_ms": latency_ms,
                    "both_detected": predictions["P1"]["detected"] and predictions["P2"]["detected"],
                }
            )

        summaries[name] = _summarize_detector(name, detector_details)
        details[name] = detector_details

    summary = {
        "sample_count": len(samples),
        "detectors": summaries,
    }
    return summary, details


def render_replay_markdown(summary: dict[str, Any]) -> str:
    """Render a compact Markdown summary for unlabeled sample replay."""
    lines = [
        "# Saved Sample Replay",
        "",
        f"- Samples: `{summary['sample_count']}`",
    ]
    if "sample_dirs" in summary:
        lines.append(f"- Sample Dirs: `{', '.join(summary['sample_dirs'])}`")
    lines.extend(
        [
            "",
            "| Detector | Samples | P1 Detected | P2 Detected | Both Detected | Both Rate | Mean ms | P95 ms | FPS |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for detector_name, result in summary["detectors"].items():
        latency = result["latency"]
        lines.append(
            "| "
            f"{detector_name} | "
            f"{result['sample_count']} | "
            f"{result['p1_detected_count']} | "
            f"{result['p2_detected_count']} | "
            f"{result['both_detected_count']} | "
            f"{result['both_detect_rate']:.3f} | "
            f"{latency['mean_ms']:.2f} | "
            f"{latency['p95_ms']:.2f} | "
            f"{latency['fps']:.2f} |"
        )
    return "\n".join(lines) + "\n"


def save_replay_reports(
    summary: dict[str, Any],
    details: dict[str, Any],
    output_dir: Path,
) -> tuple[Path, Path, Path]:
    """Write replay summary JSON, details JSON, and Markdown report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_json = output_dir / "summary.json"
    details_json = output_dir / "details.json"
    markdown = output_dir / "summary.md"
    summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    details_json.write_text(json.dumps(details, indent=2, ensure_ascii=False), encoding="utf-8")
    markdown.write_text(render_replay_markdown(summary), encoding="utf-8")
    return summary_json, details_json, markdown


def _default_output_dir() -> Path:
    return DEFAULT_OUTPUT_ROOT / time.strftime("%Y%m%d_%H%M%S")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample_dirs", nargs="*", type=Path, default=list(DEFAULT_SAMPLE_DIRS))
    parser.add_argument("--detectors", nargs="+", default=["color", "hybrid"], choices=["all", "color", "hybrid", "yolo"])
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--template-p1", type=Path, default=Path("template_p1.png"))
    parser.add_argument("--template-p2", type=Path, default=Path("template_p2.png"))
    parser.add_argument("--template-threshold", type=float, default=0.5)
    parser.add_argument("--confidence", type=float, default=0.4)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    samples = load_saved_samples(args.sample_dirs, limit=args.limit)
    if not samples:
        print(f"No saved sample images found under: {', '.join(str(path) for path in args.sample_dirs)}", file=sys.stderr)
        return 2

    detectors = evaluator.build_detectors(args)
    summary, details = evaluate_saved_samples(detectors, samples, warmup=args.warmup)
    summary["sample_dirs"] = [str(path) for path in args.sample_dirs]
    summary["output_dir"] = str(args.output_dir or _default_output_dir())

    output_dir = Path(summary["output_dir"])
    summary_json, details_json, markdown = save_replay_reports(summary, details, output_dir)

    print(render_replay_markdown(summary))
    print(f"Saved summary JSON: {summary_json}")
    print(f"Saved details JSON: {details_json}")
    print(f"Saved Markdown: {markdown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
