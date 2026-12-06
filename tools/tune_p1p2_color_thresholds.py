"""Search HSV thresholds for the color P1/P2 detector on a YOLO dataset."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import color_detector
import test_p1p2_detection_dataset as evaluator


@dataclass(frozen=True)
class HsvRange:
    lower: tuple[int, int, int]
    upper: tuple[int, int, int]


@dataclass(frozen=True)
class ThresholdProfile:
    p1: HsvRange
    p2: HsvRange


def default_threshold_grid() -> list[ThresholdProfile]:
    """Return a compact grid around the measured P1/P2 marker HSV ranges."""
    profiles = []
    for p1_h_low in (10, 15, 20):
        for p1_h_high in (45, 50, 55):
            for p1_v_low in (70, 80):
                for p2_h_low in (70, 75, 80):
                    for p2_h_high in (105, 110, 115):
                        for p2_v_low in (55, 65):
                            profiles.append(
                                ThresholdProfile(
                                    p1=HsvRange((p1_h_low, 40, p1_v_low), (p1_h_high, 255, 255)),
                                    p2=HsvRange((p2_h_low, 50, p2_v_low), (p2_h_high, 255, 255)),
                                )
                            )
    return profiles


def profile_id(profile: ThresholdProfile) -> str:
    return (
        f"p1_{profile.p1.lower[0]}-{profile.p1.upper[0]}_"
        f"{profile.p1.lower[1]}-{profile.p1.upper[1]}_"
        f"{profile.p1.lower[2]}-{profile.p1.upper[2]}__"
        f"p2_{profile.p2.lower[0]}-{profile.p2.upper[0]}_"
        f"{profile.p2.lower[1]}-{profile.p2.upper[1]}_"
        f"{profile.p2.lower[2]}-{profile.p2.upper[2]}"
    )


def load_tuning_samples(dataset_root: Path, splits: tuple[str, ...]) -> list[dict[str, object]]:
    samples = []
    for sample in evaluator.load_samples(dataset_root, splits):
        image = sample["image"]
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        hsv[:, :, 1] = cv2.add(hsv[:, :, 1], 20)
        samples.append({**sample, "hsv": hsv})
    return samples


def detect_profile(profile: ThresholdProfile, hsv: np.ndarray) -> dict[str, evaluator.Prediction]:
    p1_candidates = color_detector.find_color_candidates(
        hsv,
        np.array(profile.p1.lower),
        np.array(profile.p1.upper),
        color_detector.MARKER_MIN_AREA,
        color_detector.MARKER_MAX_AREA,
    )
    p2_candidates = color_detector.find_color_candidates(
        hsv,
        np.array(profile.p2.lower),
        np.array(profile.p2.upper),
        color_detector.MARKER_MIN_AREA,
        color_detector.MARKER_MAX_AREA,
    )
    p1_candidate, p2_candidate = color_detector.select_marker_pair(p1_candidates, p2_candidates, hsv.shape[:2])
    p1_score = 1.0 / len(p1_candidates) if p1_candidates else 0.0
    p2_score = 1.0 / len(p2_candidates) if p2_candidates else 0.0
    return {
        "P1": {"point": (p1_candidate[0], p1_candidate[1]) if p1_candidate else None, "score": p1_score},
        "P2": {"point": (p2_candidate[0], p2_candidate[1]) if p2_candidate else None, "score": p2_score},
    }


def tuning_score(summary: dict[str, object]) -> float:
    """Rank threshold profiles. Higher is better."""
    p1 = summary["classes"]["P1"]  # type: ignore[index]
    p2 = summary["classes"]["P2"]  # type: ignore[index]
    return (
        float(summary["both_hit_count"]) * 10.0
        + float(p1["tp"])
        + float(p2["tp"])
        - float(summary.get("swap_count", 0)) * 2.0
    )


def evaluate_profile(profile: ThresholdProfile, samples: list[dict[str, object]]) -> dict[str, object]:
    scores = []
    started = time.perf_counter()
    for sample in samples:
        predictions = detect_profile(profile, sample["hsv"])  # type: ignore[arg-type]
        score = evaluator.score_sample(predictions, sample["gt"], evaluator.DEFAULT_DISTANCE_THRESHOLD)  # type: ignore[arg-type]
        score["latency_ms"] = 0.0
        scores.append(score)

    summary = evaluator.summarize_algorithm(profile_id(profile), scores)
    summary["profile"] = asdict(profile)
    summary["tuning_score"] = tuning_score(summary)
    summary["search_ms"] = (time.perf_counter() - started) * 1000.0
    return summary


def choose_best(results: Iterable[dict[str, object]]) -> dict[str, object]:
    return max(
        results,
        key=lambda item: (
            float(item["tuning_score"]),
            float(item["both_hit_rate"]),
            float(item["classes"]["P1"]["recall"]),  # type: ignore[index]
            float(item["classes"]["P2"]["recall"]),  # type: ignore[index]
            -float(item.get("swap_rate", 0.0)),
        ),
    )


def render_markdown(report: dict[str, object]) -> str:
    lines = [
        "# P1/P2 Color Threshold Tuning",
        "",
        f"- Dataset: `{report['dataset_root']}`",
        f"- Splits: `{', '.join(report['splits'])}`",
        f"- Profiles Tested: `{report['profile_count']}`",
        "",
        "## Best Profile",
        "",
    ]
    best = report["best"]
    lines.extend(
        [
            f"- Profile: `{best['name']}`",
            f"- P1 HSV: `{best['profile']['p1']['lower']} -> {best['profile']['p1']['upper']}`",
            f"- P2 HSV: `{best['profile']['p2']['lower']} -> {best['profile']['p2']['upper']}`",
            f"- Both Hit Rate: `{best['both_hit_rate']:.3f}`",
            f"- P1 Recall: `{best['classes']['P1']['recall']:.3f}`",
            f"- P2 Recall: `{best['classes']['P2']['recall']:.3f}`",
            "",
            "## Top Profiles",
            "",
            "| Rank | Profile | Both Hit | Both Rate | P1 Recall | P2 Recall | Swaps | Score |",
            "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for index, result in enumerate(report["top"], start=1):
        lines.append(
            "| "
            f"{index} | "
            f"{result['name']} | "
            f"{result['both_hit_count']} | "
            f"{result['both_hit_rate']:.3f} | "
            f"{result['classes']['P1']['recall']:.3f} | "
            f"{result['classes']['P2']['recall']:.3f} | "
            f"{result.get('swap_count', 0)} | "
            f"{result['tuning_score']:.1f} |"
        )
    return "\n".join(lines) + "\n"


def save_report(report: dict[str, object], output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "threshold_tuning.json"
    markdown_path = output_dir / "threshold_tuning.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, markdown_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=evaluator.DEFAULT_DATASET_ROOT)
    parser.add_argument("--splits", nargs="+", default=["valid"])
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--output-dir", type=Path, default=Path("docs/reports/p1p2_color_threshold_tuning"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    samples = load_tuning_samples(args.dataset_root, tuple(args.splits))
    if not samples:
        print(f"No labeled samples found under: {args.dataset_root}", file=sys.stderr)
        return 2

    profiles = default_threshold_grid()
    results = [evaluate_profile(profile, samples) for profile in profiles]
    results.sort(
        key=lambda item: (
            float(item["tuning_score"]),
            float(item["both_hit_rate"]),
            float(item["classes"]["P1"]["recall"]),  # type: ignore[index]
            float(item["classes"]["P2"]["recall"]),  # type: ignore[index]
        ),
        reverse=True,
    )
    report = {
        "dataset_root": str(args.dataset_root),
        "splits": list(args.splits),
        "profile_count": len(profiles),
        "sample_count": len(samples),
        "best": choose_best(results),
        "top": results[: args.top],
    }
    json_path, markdown_path = save_report(report, args.output_dir)
    print(render_markdown(report))
    print(f"Saved JSON: {json_path}")
    print(f"Saved Markdown: {markdown_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
