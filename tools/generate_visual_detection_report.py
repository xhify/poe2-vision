"""Generate a visual HTML report for classical detector evaluation."""

from __future__ import annotations

import argparse
import colorsys
import json
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CLASS_COLORS_BGR = {
    "P1": (0, 215, 255),
    "P2": (255, 255, 0),
}

DEFAULT_OUTPUT_DIR = Path("docs/reports/visual_detection_report")


def hsv_bounds_to_hex(lower: list[int] | tuple[int, int, int], upper: list[int] | tuple[int, int, int]) -> str:
    """Convert an OpenCV HSV range into a representative display color."""
    h_mid = (float(lower[0]) + float(upper[0])) / 2.0
    s_mid = (float(lower[1]) + float(upper[1])) / 2.0
    v_mid = (float(lower[2]) + float(upper[2])) / 2.0

    r, g, b = colorsys.hsv_to_rgb((h_mid * 2.0) / 360.0, s_mid / 255.0, v_mid / 255.0)
    return "#{:02x}{:02x}{:02x}".format(int(round(r * 255)), int(round(g * 255)), int(round(b * 255)))


def select_sample_image_paths(summary: dict[str, object], all_samples: list[dict[str, object]], sample_count: int) -> list[Path]:
    """Prefer benchmark failure examples, then fill with dataset samples."""
    selected: list[Path] = []
    seen: set[Path] = set()

    algorithms = summary.get("algorithms", {})
    if isinstance(algorithms, dict):
        for result in algorithms.values():
            if not isinstance(result, dict):
                continue
            for failure in result.get("failure_examples", []):
                if not isinstance(failure, dict):
                    continue
                image_path = Path(failure["image_path"])
                if image_path not in seen:
                    selected.append(image_path)
                    seen.add(image_path)
                if len(selected) >= sample_count:
                    return selected

    for sample in all_samples:
        image_path = Path(sample["image_path"])
        if image_path not in seen:
            selected.append(image_path)
            seen.add(image_path)
        if len(selected) >= sample_count:
            break

    return selected


def select_samples_by_outcome(
    sample_results: list[dict[str, object]],
    algorithm_name: str,
    per_group: int,
) -> dict[str, list[Path]]:
    """Pick successful and failed samples for one algorithm."""
    success: list[Path] = []
    failure: list[Path] = []

    for sample in sample_results:
        algorithm_results = sample.get("algorithm_results", {})
        if not isinstance(algorithm_results, dict):
            continue
        result = algorithm_results.get(algorithm_name)
        if not isinstance(result, dict):
            continue

        image_path = Path(sample["image_path"])
        status = result.get("status")
        if status == "success" and len(success) < per_group:
            success.append(image_path)
        elif status == "failure" and len(failure) < per_group:
            failure.append(image_path)

        if len(success) >= per_group and len(failure) >= per_group:
            break

    return {"success": success, "failure": failure}


def render_html_report(context: dict[str, object]) -> str:
    """Render the static HTML report."""
    metrics_rows = "\n".join(
        (
            "<tr>"
            f"<td>{row['algorithm']}</td>"
            f"<td>{row['precision']}</td>"
            f"<td>{row['recall']}</td>"
            f"<td>{row['f1']}</td>"
            f"<td>{row['mean_ms']}</td>"
            f"<td>{row['fps']}</td>"
            "</tr>"
        )
        for row in context["metrics_rows"]
    )

    color_cards = "\n".join(
        (
            "<article class='card color-card'>"
            f"<img src='{card['image_path']}' alt='{card['label']} color swatch'>"
            f"<h3>{card['label']}</h3>"
            f"<p class='hex'>{card['hex']}</p>"
            f"<p>{card['range_text']}</p>"
            "</article>"
        )
        for card in context["color_cards"]
    )

    template_cards = "\n".join(
        (
            "<article class='card template-card'>"
            f"<img src='{card['image_path']}' alt='{card['label']}'>"
            f"<h3>{card['label']}</h3>"
            "</article>"
        )
        for card in context["template_cards"]
    )

    dataset_gallery = "\n".join(
        (
            "<figure class='gallery-item'>"
            f"<img src='{item['image_path']}' alt='{item['label']}'>"
            f"<figcaption>{item['label']}</figcaption>"
            "</figure>"
        )
        for item in context["dataset_gallery"]
    )

    def _render_panel_card(card: dict[str, object]) -> str:
        return (
            "<section class='comparison-card'>"
            f"<h4>{card['title']}</h4>"
            "<div class='panel-grid'>"
            + "".join(
                (
                    "<figure class='panel'>"
                    f"<img src='{panel['image_path']}' alt='{panel['label']}'>"
                    f"<figcaption>{panel['label']}</figcaption>"
                    "</figure>"
                )
                for panel in card["panels"]
            )
            + "</div></section>"
        )

    comparison_sections = []
    for group in context["comparison_cards"]:
        success_cards = group["success_cards"]
        failure_cards = group["failure_cards"]
        success_html = (
            "".join(_render_panel_card(card) for card in success_cards)
            if success_cards
            else "<p class='empty-state'>No successful samples found for this algorithm.</p>"
        )
        failure_html = (
            "".join(_render_panel_card(card) for card in failure_cards)
            if failure_cards
            else "<p class='empty-state'>No failed samples found for this algorithm.</p>"
        )
        comparison_sections.append(
            "<section class='algorithm-block'>"
            f"<h3>{group['algorithm']}</h3>"
            "<div class='outcome-grid'>"
            "<div class='outcome-column'>"
            "<h4>Successful Samples</h4>"
            f"{success_html}"
            "</div>"
            "<div class='outcome-column'>"
            "<h4>Failed Samples</h4>"
            f"{failure_html}"
            "</div>"
            "</div>"
            "</section>"
        )

    comparison_cards = "\n".join(comparison_sections)

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{context['title']}</title>
  <style>
    :root {{
      --bg: #f3efe5;
      --ink: #1d1b18;
      --panel: #fffaf2;
      --line: #cdbf9f;
      --accent: #77592f;
      --muted: #5a5348;
      --shadow: 0 18px 45px rgba(71, 47, 11, 0.12);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
      background:
        radial-gradient(circle at top left, rgba(245, 213, 122, 0.28), transparent 35%),
        radial-gradient(circle at top right, rgba(94, 208, 224, 0.22), transparent 30%),
        linear-gradient(180deg, #f8f3e8 0%, var(--bg) 100%);
      color: var(--ink);
    }}
    header {{
      padding: 56px 6vw 30px;
    }}
    h1 {{
      margin: 0 0 12px;
      font-size: clamp(2rem, 4vw, 3.4rem);
      letter-spacing: 0.02em;
    }}
    .subtitle {{
      max-width: 860px;
      color: var(--muted);
      line-height: 1.7;
      font-size: 1.05rem;
    }}
    main {{
      padding: 0 6vw 56px;
      display: grid;
      gap: 28px;
    }}
    section {{
      background: rgba(255, 250, 242, 0.9);
      border: 1px solid rgba(119, 89, 47, 0.18);
      border-radius: 26px;
      box-shadow: var(--shadow);
      padding: 28px;
      backdrop-filter: blur(6px);
    }}
    h2 {{
      margin: 0 0 14px;
      font-size: 1.5rem;
    }}
    p {{
      line-height: 1.65;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      overflow: hidden;
      border-radius: 18px;
      background: rgba(255,255,255,0.72);
    }}
    th, td {{
      padding: 12px 14px;
      border-bottom: 1px solid rgba(119, 89, 47, 0.12);
      text-align: left;
    }}
    th {{
      background: rgba(119, 89, 47, 0.08);
    }}
    .card-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 18px;
    }}
    .card {{
      border: 1px solid rgba(119, 89, 47, 0.16);
      border-radius: 22px;
      padding: 18px;
      background: rgba(255,255,255,0.82);
    }}
    .card img {{
      width: 100%;
      border-radius: 16px;
      border: 1px solid rgba(119, 89, 47, 0.12);
      background: #fff;
      image-rendering: pixelated;
    }}
    .hex {{
      font-family: Consolas, monospace;
      font-size: 0.95rem;
      color: var(--accent);
    }}
    .gallery {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 16px;
    }}
    .gallery-item, .panel {{
      margin: 0;
    }}
    .gallery-item img, .panel img {{
      width: 100%;
      display: block;
      border-radius: 18px;
      border: 1px solid rgba(119, 89, 47, 0.14);
      background: #131313;
    }}
    figcaption {{
      margin-top: 8px;
      color: var(--muted);
      font-size: 0.95rem;
    }}
    .comparison-stack {{
      display: grid;
      gap: 20px;
    }}
    .algorithm-block {{
      border-top: 1px solid rgba(119, 89, 47, 0.14);
      padding-top: 18px;
      margin-top: 14px;
    }}
    .algorithm-block:first-child {{
      border-top: none;
      padding-top: 0;
      margin-top: 0;
    }}
    .outcome-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
      gap: 20px;
    }}
    .outcome-column {{
      display: grid;
      gap: 16px;
      align-content: start;
    }}
    .comparison-card {{
      padding: 0;
      background: transparent;
      border: none;
      box-shadow: none;
    }}
    .comparison-card h4 {{
      margin: 0 0 10px;
    }}
    .panel-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 14px;
    }}
    .meta {{
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      margin-top: 10px;
    }}
    .chip {{
      background: rgba(119, 89, 47, 0.08);
      color: var(--accent);
      border: 1px solid rgba(119, 89, 47, 0.14);
      border-radius: 999px;
      padding: 8px 12px;
      font-size: 0.9rem;
    }}
    .empty-state {{
      margin: 0;
      padding: 16px 18px;
      border-radius: 14px;
      background: rgba(119, 89, 47, 0.06);
      color: var(--muted);
    }}
  </style>
</head>
<body>
  <header>
    <h1>{context['title']}</h1>
    <p class="subtitle">
      这份报告会直接展示当前经典算法评测里使用的标准颜色、标准模板、数据集原图，以及颜色分割和纯模板匹配在真实样本上的可视化识别结果。
    </p>
    <div class="meta">
      <span class="chip">Dataset: {context['dataset_root']}</span>
      <span class="chip">Detailed Samples: {context['sample_count']}</span>
    </div>
  </header>
  <main>
    <section>
      <h2>Metrics Overview</h2>
      <table>
        <thead>
          <tr>
            <th>Algorithm</th>
            <th>Precision</th>
            <th>Recall</th>
            <th>F1</th>
            <th>Mean ms</th>
            <th>FPS</th>
          </tr>
        </thead>
        <tbody>
          {metrics_rows}
        </tbody>
      </table>
    </section>

    <section>
      <h2>Standard Colors</h2>
      <div class="card-grid">
        {color_cards}
      </div>
    </section>

    <section>
      <h2>Standard Templates</h2>
      <div class="card-grid">
        {template_cards}
      </div>
    </section>

    <section>
      <h2>Dataset Samples</h2>
      <div class="gallery">
        {dataset_gallery}
      </div>
    </section>

    <section>
      <h2>Detection Results</h2>
      <div class="comparison-stack">
        {comparison_cards}
      </div>
    </section>
  </main>
</body>
</html>
"""


def _import_cv2():
    import cv2

    return cv2


def _import_benchmark_helpers():
    from tools.benchmark_classical_detectors import (
        build_template_full_detector,
        detect_color_cc,
        discover_dataset_samples,
        load_label_centers,
        run_benchmark,
        score_prediction,
    )

    return {
        "build_template_full_detector": build_template_full_detector,
        "detect_color_cc": detect_color_cc,
        "discover_dataset_samples": discover_dataset_samples,
        "load_label_centers": load_label_centers,
        "run_benchmark": run_benchmark,
        "score_prediction": score_prediction,
    }


def load_yolo_boxes(label_path: Path, image_width: int, image_height: int) -> list[dict[str, object]]:
    boxes: list[dict[str, object]] = []
    if not label_path.exists():
        return boxes

    class_names = ("P1", "P2")
    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 5:
            continue
        class_id = int(parts[0])
        if class_id < 0 or class_id >= len(class_names):
            continue
        cx = float(parts[1]) * image_width
        cy = float(parts[2]) * image_height
        box_w = float(parts[3]) * image_width
        box_h = float(parts[4]) * image_height
        x1 = int(round(cx - box_w / 2.0))
        y1 = int(round(cy - box_h / 2.0))
        x2 = int(round(cx + box_w / 2.0))
        y2 = int(round(cy + box_h / 2.0))
        boxes.append(
            {
                "class_name": class_names[class_id],
                "box": (x1, y1, x2, y2),
                "center": (int(round(cx)), int(round(cy))),
            }
        )
    return boxes


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _resize_for_report(image, max_width: int = 640):
    cv2 = _import_cv2()
    height, width = image.shape[:2]
    if width <= max_width:
        return image
    scale = max_width / float(width)
    return cv2.resize(image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)


def draw_ground_truth_overlay(image, boxes: list[dict[str, object]]):
    cv2 = _import_cv2()
    canvas = image.copy()
    for item in boxes:
        class_name = item["class_name"]
        color = CLASS_COLORS_BGR[class_name]
        x1, y1, x2, y2 = item["box"]
        center_x, center_y = item["center"]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.circle(canvas, (center_x, center_y), 4, color, -1)
        cv2.putText(canvas, f"GT {class_name}", (x1, max(18, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
    return canvas


def run_color_debug(image):
    cv2 = _import_cv2()
    from color_detector import P1_HSV_LOWER, P1_HSV_UPPER, P2_HSV_LOWER, P2_HSV_UPPER, find_color_candidates

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hsv[:, :, 1] = cv2.add(hsv[:, :, 1], 20)

    p1_candidates = find_color_candidates(hsv, P1_HSV_LOWER, P1_HSV_UPPER)
    p2_candidates = find_color_candidates(hsv, P2_HSV_LOWER, P2_HSV_UPPER)

    p1_mask = cv2.inRange(hsv, P1_HSV_LOWER, P1_HSV_UPPER)
    p2_mask = cv2.inRange(hsv, P2_HSV_LOWER, P2_HSV_UPPER)

    mask_canvas = image.copy()
    mask_canvas[:] = (20, 20, 20)
    mask_canvas[p1_mask > 0] = CLASS_COLORS_BGR["P1"]
    mask_canvas[p2_mask > 0] = CLASS_COLORS_BGR["P2"]
    mask_visual = cv2.addWeighted(_resize_for_report(image), 0.25, _resize_for_report(mask_canvas), 0.75, 0)

    overlay = image.copy()
    for class_name, candidates in (("P1", p1_candidates), ("P2", p2_candidates)):
        color = CLASS_COLORS_BGR[class_name]
        for index, candidate in enumerate(candidates[:3]):
            center_x, center_y, (x, y, w_box, h_box), area = candidate
            thickness = 3 if index == 0 else 1
            cv2.rectangle(overlay, (x, y), (x + w_box, y + h_box), color, thickness)
            cv2.circle(overlay, (center_x, center_y), 5 if index == 0 else 3, color, -1)
            if index == 0:
                cv2.putText(
                    overlay,
                    f"{class_name} area={int(area)}",
                    (x, max(18, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    color,
                    2,
                )
    return overlay, mask_visual


def build_template_assets(template_p1_path: Path, template_p2_path: Path, assets_dir: Path) -> list[dict[str, str]]:
    cv2 = _import_cv2()
    cards = []
    for label, template_path in (("P1 Template", template_p1_path), ("P2 Template", template_p2_path)):
        image = cv2.imread(str(template_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        enlarged = cv2.resize(image, None, fx=12, fy=12, interpolation=cv2.INTER_NEAREST)
        output_name = f"{template_path.stem}_display.png"
        output_path = assets_dir / output_name
        cv2.imwrite(str(output_path), enlarged)
        cards.append({"label": label, "image_path": f"assets/{output_name}"})
    return cards


def build_color_assets(assets_dir: Path) -> list[dict[str, str]]:
    cv2 = _import_cv2()
    import numpy as np

    from color_detector import P1_HSV_LOWER, P1_HSV_UPPER, P2_HSV_LOWER, P2_HSV_UPPER

    cards = []
    for label, lower, upper in (
        ("P1", P1_HSV_LOWER.tolist(), P1_HSV_UPPER.tolist()),
        ("P2", P2_HSV_LOWER.tolist(), P2_HSV_UPPER.tolist()),
    ):
        hex_color = hsv_bounds_to_hex(lower, upper)
        bgr = tuple(int(hex_color[i : i + 2], 16) for i in (5, 3, 1))
        swatch = 255 * np.ones((240, 320, 3), dtype=np.uint8)
        swatch[:] = bgr
        cv2.putText(swatch, label, (24, 62), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (25, 25, 25), 3)
        cv2.putText(
            swatch,
            f"H[{lower[0]}-{upper[0]}] S[{lower[1]}-{upper[1]}] V[{lower[2]}-{upper[2]}]",
            (24, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (25, 25, 25),
            2,
        )
        cv2.rectangle(swatch, (16, 16), (304, 224), (25, 25, 25), 2)
        output_name = f"{label.lower()}_standard_color.png"
        cv2.imwrite(str(assets_dir / output_name), swatch)
        cards.append(
            {
                "label": label,
                "hex": hex_color,
                "range_text": f"H[{lower[0]}-{upper[0]}] S[{lower[1]}-{upper[1]}] V[{lower[2]}-{upper[2]}]",
                "image_path": f"assets/{output_name}",
            }
        )
    return cards


def draw_template_overlay(image, templates: dict[str, object], threshold: float):
    cv2 = _import_cv2()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    overlay = image.copy()
    for class_name, template in templates.items():
        color = CLASS_COLORS_BGR[class_name]
        result = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
        _, max_value, _, max_location = cv2.minMaxLoc(result)
        template_height, template_width = template.shape[:2]
        x1, y1 = max_location
        x2, y2 = x1 + template_width, y1 + template_height
        thickness = 3 if max_value >= threshold else 1
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, thickness)
        label = f"{class_name} score={max_value:.2f}"
        if max_value < threshold:
            label += f" < {threshold:.2f}"
        cv2.putText(overlay, label, (x1, max(18, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return overlay


def save_report_image(image, path: Path):
    cv2 = _import_cv2()
    cv2.imwrite(str(path), _resize_for_report(image))


def build_metrics_rows(summary: dict[str, object]) -> list[dict[str, str]]:
    rows = []
    algorithms = summary["algorithms"]
    for algorithm_name, result in algorithms.items():
        overall = result["overall"]
        timing = result["timing"]
        rows.append(
            {
                "algorithm": algorithm_name,
                "precision": f"{overall['precision']:.3f}",
                "recall": f"{overall['recall']:.3f}",
                "f1": f"{overall['f1']:.3f}",
                "mean_ms": f"{timing['mean_ms']:.2f}",
                "fps": f"{timing['fps']:.2f}",
            }
        )
    return rows


def evaluate_sample_outcomes(
    dataset_root: Path,
    summary: dict[str, object],
    template_p1_path: Path,
    template_p2_path: Path,
) -> list[dict[str, object]]:
    """Evaluate each sample once to classify success/failure per algorithm."""
    cv2 = _import_cv2()
    benchmark = _import_benchmark_helpers()
    samples = benchmark["discover_dataset_samples"](dataset_root, splits=tuple(summary["splits"]))
    template_detector = benchmark["build_template_full_detector"](
        template_p1_path,
        template_p2_path,
        threshold=float(summary["template_threshold"]),
    )

    evaluated_samples: list[dict[str, object]] = []
    for sample in samples:
        image_path = Path(sample["image_path"])
        label_path = Path(sample["label_path"])
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        height, width = image.shape[:2]
        gt_centers = benchmark["load_label_centers"](label_path, width, height)

        algorithm_results = {}
        for algorithm_name, detector in (
            ("color_cc", benchmark["detect_color_cc"]),
            ("template_full", template_detector),
        ):
            predictions = detector(image)
            class_scores = {}
            all_ok = True
            has_targets = False
            for class_name in ("P1", "P2"):
                gt_points = gt_centers[class_name]
                if gt_points:
                    has_targets = True
                result = benchmark["score_prediction"](
                    predictions[class_name]["point"],
                    gt_points,
                    float(summary["distance_threshold_px"]),
                )
                class_scores[class_name] = result
                if gt_points and result["tp"] != 1:
                    all_ok = False
            status = "success" if has_targets and all_ok else "failure"
            algorithm_results[algorithm_name] = {"status": status, "class_scores": class_scores}

        evaluated_samples.append(
            {
                "image_path": image_path,
                "label_path": label_path,
                "algorithm_results": algorithm_results,
            }
        )

    return evaluated_samples


def build_algorithm_card(
    image_path: Path,
    label_path: Path,
    algorithm_name: str,
    template_images: dict[str, object],
    template_threshold: float,
    assets_dir: Path,
    output_prefix: str,
) -> dict[str, object] | None:
    cv2 = _import_cv2()
    image = cv2.imread(str(image_path))
    if image is None:
        return None

    height, width = image.shape[:2]
    gt_boxes = load_yolo_boxes(label_path, width, height)
    gt_overlay = draw_ground_truth_overlay(image, gt_boxes)
    original_name = f"{output_prefix}_original.jpg"
    gt_name = f"{output_prefix}_gt.jpg"
    save_report_image(image, assets_dir / original_name)
    save_report_image(gt_overlay, assets_dir / gt_name)

    if algorithm_name == "color_cc":
        detection_overlay, mask_overlay = run_color_debug(image)
        detection_name = f"{output_prefix}_color_overlay.jpg"
        mask_name = f"{output_prefix}_color_mask.jpg"
        save_report_image(detection_overlay, assets_dir / detection_name)
        save_report_image(mask_overlay, assets_dir / mask_name)
        panels = [
            {"label": "Original", "image_path": f"assets/{original_name}"},
            {"label": "Ground Truth", "image_path": f"assets/{gt_name}"},
            {"label": "Color Detection", "image_path": f"assets/{detection_name}"},
            {"label": "Color Mask", "image_path": f"assets/{mask_name}"},
        ]
    else:
        template_overlay = draw_template_overlay(image, template_images, template_threshold)
        detection_name = f"{output_prefix}_template_overlay.jpg"
        save_report_image(template_overlay, assets_dir / detection_name)
        panels = [
            {"label": "Original", "image_path": f"assets/{original_name}"},
            {"label": "Ground Truth", "image_path": f"assets/{gt_name}"},
            {"label": "Template Matching", "image_path": f"assets/{detection_name}"},
        ]

    return {"title": image_path.name, "panels": panels}


def build_visual_assets(
    dataset_root: Path,
    summary: dict[str, object],
    template_p1_path: Path,
    template_p2_path: Path,
    output_dir: Path,
    sample_count: int,
    gallery_count: int,
) -> dict[str, object]:
    cv2 = _import_cv2()
    benchmark = _import_benchmark_helpers()

    assets_dir = ensure_dir(output_dir / "assets")
    all_samples = benchmark["discover_dataset_samples"](dataset_root, splits=tuple(summary["splits"]))
    sample_map = {Path(sample["image_path"]): sample for sample in all_samples}
    evaluated_samples = evaluate_sample_outcomes(
        dataset_root=dataset_root,
        summary=summary,
        template_p1_path=template_p1_path,
        template_p2_path=template_p2_path,
    )
    gallery_paths = [Path(sample["image_path"]) for sample in all_samples[:gallery_count]]

    template_images = {
        "P1": cv2.imread(str(template_p1_path), cv2.IMREAD_GRAYSCALE),
        "P2": cv2.imread(str(template_p2_path), cv2.IMREAD_GRAYSCALE),
    }
    if template_images["P1"] is None or template_images["P2"] is None:
        raise FileNotFoundError("Template images could not be loaded")

    color_cards = build_color_assets(assets_dir)
    template_cards = build_template_assets(template_p1_path, template_p2_path, assets_dir)

    dataset_gallery = []
    for index, image_path in enumerate(gallery_paths, start=1):
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        output_name = f"dataset_gallery_{index:02d}.jpg"
        save_report_image(image, assets_dir / output_name)
        dataset_gallery.append({"label": image_path.name, "image_path": f"assets/{output_name}"})

    comparison_cards = []
    for algorithm_name in ("color_cc", "template_full"):
        grouped = select_samples_by_outcome(
            evaluated_samples,
            algorithm_name,
            per_group=sample_count,
        )

        success_cards = []
        for index, image_path in enumerate(grouped["success"], start=1):
            sample = sample_map.get(image_path)
            if sample is None:
                continue
            card = build_algorithm_card(
                image_path=image_path,
                label_path=Path(sample["label_path"]),
                algorithm_name=algorithm_name,
                template_images=template_images,
                template_threshold=float(summary["template_threshold"]),
                assets_dir=assets_dir,
                output_prefix=f"{algorithm_name}_success_{index:02d}",
            )
            if card is not None:
                success_cards.append(card)

        failure_cards = []
        for index, image_path in enumerate(grouped["failure"], start=1):
            sample = sample_map.get(image_path)
            if sample is None:
                continue
            card = build_algorithm_card(
                image_path=image_path,
                label_path=Path(sample["label_path"]),
                algorithm_name=algorithm_name,
                template_images=template_images,
                template_threshold=float(summary["template_threshold"]),
                assets_dir=assets_dir,
                output_prefix=f"{algorithm_name}_failure_{index:02d}",
            )
            if card is not None:
                failure_cards.append(card)

        comparison_cards.append(
            {
                "algorithm": algorithm_name,
                "success_cards": success_cards,
                "failure_cards": failure_cards,
            }
        )

    return {
        "color_cards": color_cards,
        "template_cards": template_cards,
        "dataset_gallery": dataset_gallery,
        "comparison_cards": comparison_cards,
    }


def load_or_create_summary(
    benchmark_json: Path | None,
    dataset_root: Path,
    splits: tuple[str, ...],
    distance_threshold: float,
    template_threshold: float,
) -> dict[str, object]:
    if benchmark_json is not None:
        return json.loads(benchmark_json.read_text(encoding="utf-8"))

    benchmark = _import_benchmark_helpers()
    return benchmark["run_benchmark"](dataset_root, splits, distance_threshold, template_threshold)


def save_summary_copy(summary: dict[str, object], output_dir: Path) -> None:
    (output_dir / "benchmark_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


def generate_report(
    dataset_root: Path,
    output_dir: Path,
    template_p1_path: Path,
    template_p2_path: Path,
    benchmark_json: Path | None,
    sample_count: int,
    gallery_count: int,
    splits: tuple[str, ...],
    distance_threshold: float,
    template_threshold: float,
) -> Path:
    summary = load_or_create_summary(benchmark_json, dataset_root, splits, distance_threshold, template_threshold)
    ensure_dir(output_dir)
    save_summary_copy(summary, output_dir)

    visual_assets = build_visual_assets(
        dataset_root=dataset_root,
        summary=summary,
        template_p1_path=template_p1_path,
        template_p2_path=template_p2_path,
        output_dir=output_dir,
        sample_count=sample_count,
        gallery_count=gallery_count,
    )

    html = render_html_report(
        {
            "title": "Visual Detection Report",
            "dataset_root": str(dataset_root),
            "sample_count": sample_count,
            "metrics_rows": build_metrics_rows(summary),
            **visual_assets,
        }
    )
    html_path = output_dir / "index.html"
    html_path.write_text(html, encoding="utf-8")
    return html_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("yolo_dataset/POE2.v5i.yolov11"))
    parser.add_argument("--benchmark-json", type=Path, default=Path("docs/reports/classical_detector_benchmark.json"))
    parser.add_argument("--template-p1", type=Path, default=Path("template_p1.png"))
    parser.add_argument("--template-p2", type=Path, default=Path("template_p2.png"))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--sample-count", type=int, default=6)
    parser.add_argument("--gallery-count", type=int, default=8)
    parser.add_argument("--splits", nargs="+", default=["train", "valid", "test"])
    parser.add_argument("--distance-threshold", type=float, default=50.0)
    parser.add_argument("--template-threshold", type=float, default=0.55)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    benchmark_json = args.benchmark_json if args.benchmark_json.exists() else None
    html_path = generate_report(
        dataset_root=args.dataset_root,
        output_dir=args.output_dir,
        template_p1_path=args.template_p1,
        template_p2_path=args.template_p2,
        benchmark_json=benchmark_json,
        sample_count=args.sample_count,
        gallery_count=args.gallery_count,
        splits=tuple(args.splits),
        distance_threshold=args.distance_threshold,
        template_threshold=args.template_threshold,
    )
    print(f"Visual report written to: {html_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
