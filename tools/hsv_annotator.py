"""
HSV Range Calibrator — annotate P1/P2 marker positions on live-capture
screenshots to derive data-driven HSV thresholds for color_detector.py.

Usage:
    python tools/hsv_annotator.py                          # annotate debug_failures/
    python tools/hsv_annotator.py --dir my_screenshots/     # custom folder

Controls:
    Left Click   = mark P1 (golden/yellow arrow marker)
    Right Click  = mark P2 (cyan/blue arrow marker)
    Space        = next image
    S            = skip this image (no usable markers)
    Z            = undo last mark on this image
    Q / Esc      = finish and print calibrated thresholds

Annotations are saved incrementally to hsv_annotations.json after
every click — you can quit at any time and resume later.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ANNOTATIONS_FILE = REPO_ROOT / "hsv_annotations.json"
DEFAULT_REPORT_PATH = REPO_ROOT / "docs" / "reports" / "hsv_calibration.json"
DISPLAY_MAX_W = 1400
DISPLAY_MAX_H = 900
SAMPLE_WINDOW = 3  # half-size of the sampling patch around click


# ── helpers ──────────────────────────────────────────────────────────
def _sample_patch(hsv, cx, cy, radius=SAMPLE_WINDOW):
    """Return {h_mean, h_min, h_max, s_mean, ..., v_max} for a patch."""
    h_img, w_img = hsv.shape[:2]
    x1 = max(0, cx - radius)
    y1 = max(0, cy - radius)
    x2 = min(w_img, cx + radius + 1)
    y2 = min(h_img, cy + radius + 1)
    patch = hsv[y1:y2, x1:x2]
    return {
        "h_mean": float(np.mean(patch[:, :, 0])),
        "h_min": float(np.min(patch[:, :, 0])),
        "h_max": float(np.max(patch[:, :, 0])),
        "s_mean": float(np.mean(patch[:, :, 1])),
        "s_min": float(np.min(patch[:, :, 1])),
        "s_max": float(np.max(patch[:, :, 1])),
        "v_mean": float(np.mean(patch[:, :, 2])),
        "v_min": float(np.min(patch[:, :, 2])),
        "v_max": float(np.max(patch[:, :, 2])),
    }


# ── annotator ────────────────────────────────────────────────────────
class HSVAnnotator:
    def __init__(self, image_dir: Path, annotations_path: Path):
        self.image_dir = image_dir
        self.annotations_path = annotations_path
        self.window = "HSV Calibrator  |  L:P1  R:P2  Spc:next  S:skip  Z:undo  Q:finish"

        # Per-image annotations:  { "relative/path.png": {"p1": [...], "p2": [...]} }
        self.annotations: dict[str, dict[str, list[dict]]] = defaultdict(
            lambda: {"p1": [], "p2": []}
        )

        # Display state
        self.orig_image: np.ndarray | None = None
        self.display_image: np.ndarray | None = None
        self.current_path: str = ""
        self.scale: float = 1.0
        self.offset_x: int = 0
        self.offset_y: int = 0

        # Stats
        self.total_images = 0
        self.current_index = 0
        self._load_existing()

    # ── load / save ────────────────────────────────────────────────
    def _load_existing(self):
        if self.annotations_path.exists():
            try:
                saved = json.loads(self.annotations_path.read_text("utf-8"))
                # saved is { "path": {"p1": [...], "p2": [...]} }
                for path, marks in saved.items():
                    self.annotations[path]["p1"] = marks.get("p1", [])
                    self.annotations[path]["p2"] = marks.get("p2", [])
                total_marks = sum(
                    len(v["p1"]) + len(v["p2"]) for v in self.annotations.values()
                )
                print(f"Loaded {len(self.annotations)} annotated images "
                      f"({total_marks} marks) from {self.annotations_path}")
            except Exception as e:
                print(f"Warning: could not load annotations: {e}")

    def _save(self):
        """Write annotations to disk (incremental — called after every click)."""
        self.annotations_path.parent.mkdir(parents=True, exist_ok=True)
        self.annotations_path.write_text(
            json.dumps(dict(self.annotations), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    # ── coordinate mapping ─────────────────────────────────────────
    def _display_to_original(self, dx, dy):
        """Map display-space click to original-image coordinates."""
        ox = int((dx - self.offset_x) / self.scale)
        oy = int((dy - self.offset_y) / self.scale)
        return ox, oy

    # ── mouse callback ─────────────────────────────────────────────
    def _on_mouse(self, event, x, y, flags, param):
        if self.orig_image is None:
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            self._mark(x, y, "p1")
        elif event == cv2.EVENT_RBUTTONDOWN:
            self._mark(x, y, "p2")

    def _mark(self, dx, dy, marker_type):
        ox, oy = self._display_to_original(dx, dy)
        hsv = cv2.cvtColor(self.orig_image, cv2.COLOR_BGR2HSV)
        sample = _sample_patch(hsv, ox, oy)
        point = {"x": ox, "y": oy, **sample}
        self.annotations[self.current_path][marker_type].append(point)
        self._save()

        # Visual feedback on display
        color = (0, 255, 255) if marker_type == "p1" else (255, 255, 0)
        label = f"{marker_type.upper()} H:{sample['h_mean']:.0f}"
        cv2.circle(self.display_image, (dx, dy), 12, color, 2)
        cv2.putText(
            self.display_image, label, (dx + 18, dy),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1,
        )
        cv2.imshow(self.window, self.display_image)
        print(f"  [{marker_type.upper()}] ({ox},{oy})  "
              f"H={sample['h_mean']:.0f} S={sample['s_mean']:.0f} V={sample['v_mean']:.0f}")

    # ── per-image display ──────────────────────────────────────────
    def _show_image(self, img_path: Path):
        self.current_path = str(img_path.relative_to(self.image_dir))
        self.orig_image = cv2.imread(str(img_path))
        if self.orig_image is None:
            return

        h, w = self.orig_image.shape[:2]
        self.scale = min(DISPLAY_MAX_W / w, DISPLAY_MAX_H / h, 1.0)
        new_w = int(w * self.scale)
        new_h = int(h * self.scale)
        self.offset_x = 0
        self.offset_y = 0

        display = cv2.resize(self.orig_image, (new_w, new_h))

        # Redraw existing marks for this image
        for mark in self.annotations[self.current_path].get("p1", []):
            dx = int(mark["x"] * self.scale + self.offset_x)
            dy = int(mark["y"] * self.scale + self.offset_y)
            cv2.circle(display, (dx, dy), 12, (0, 255, 255), 2)
        for mark in self.annotations[self.current_path].get("p2", []):
            dx = int(mark["x"] * self.scale + self.offset_x)
            dy = int(mark["y"] * self.scale + self.offset_y)
            cv2.circle(display, (dx, dy), 12, (255, 255, 0), 2)

        # Progress bar
        p1_count = len(self.annotations[self.current_path]["p1"])
        p2_count = len(self.annotations[self.current_path]["p2"])
        status = (
            f"[{self.current_index}/{self.total_images}]  {img_path.name}  "
            f"| P1:{p1_count}  P2:{p2_count}"
        )
        cv2.putText(
            display, status, (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2,
        )

        self.display_image = display
        cv2.imshow(self.window, display)

    # ── main loop ──────────────────────────────────────────────────
    def run(self):
        images = sorted(
            p for p in self.image_dir.glob("*.png")
            if p.suffix.lower() == ".png"
        )
        if not images:
            print(f"No PNG images found in {self.image_dir}")
            return

        self.total_images = len(images)

        # Count already-complete images (both P1 and P2 marked at least once)
        complete = sum(
            1 for p in images
            if len(self.annotations.get(str(p.relative_to(self.image_dir)), {}).get("p1", [])) > 0
            and len(self.annotations.get(str(p.relative_to(self.image_dir)), {}).get("p2", [])) > 0
        )
        total_marks = sum(
            len(v["p1"]) + len(v["p2"]) for v in self.annotations.values()
        )

        print("=" * 65)
        print("  HSV Range Calibrator")
        print("=" * 65)
        print(f"  Images: {self.total_images}  |  Annotated: {complete} complete  |  "
              f"Marks: {total_marks}")
        print()
        print("  L-click = P1 (gold)    R-click = P2 (cyan)")
        print("  Space   = next image   S = skip   Z = undo   Q = finish")
        print("-" * 65)

        cv2.namedWindow(self.window)
        cv2.setMouseCallback(self.window, self._on_mouse)

        for i, img_path in enumerate(images):
            self.current_index = i + 1
            self._show_image(img_path)

            while True:
                key = cv2.waitKey(0) & 0xFF
                if key == ord(" "):   # next
                    break
                elif key == ord("s") or key == ord("S"):  # skip
                    print(f"  Skipped: {img_path.name}")
                    break
                elif key == ord("z") or key == ord("Z"):  # undo
                    self._undo_last()
                    self._show_image(img_path)
                elif key == ord("q") or key == ord("Q") or key == 27:  # quit / Esc
                    cv2.destroyAllWindows()
                    self._print_results()
                    return

        cv2.destroyAllWindows()
        self._print_results()

    def _undo_last(self):
        """Remove the most recent mark on the current image."""
        marks_p1 = self.annotations[self.current_path]["p1"]
        marks_p2 = self.annotations[self.current_path]["p2"]
        if marks_p2:
            removed = marks_p2.pop()
            print(f"  Undo P2 at ({removed['x']},{removed['y']})")
        elif marks_p1:
            removed = marks_p1.pop()
            print(f"  Undo P1 at ({removed['x']},{removed['y']})")
        else:
            print("  Nothing to undo")
        self._save()

    # ── results ────────────────────────────────────────────────────
    def _print_results(self):
        p1_h, p1_s, p1_v = [], [], []
        p2_h, p2_s, p2_v = [], [], []

        for path, marks in self.annotations.items():
            for m in marks["p1"]:
                p1_h.append(m["h_mean"])
                p1_s.append(m["s_mean"])
                p1_v.append(m["v_mean"])
            for m in marks["p2"]:
                p2_h.append(m["h_mean"])
                p2_s.append(m["s_mean"])
                p2_v.append(m["v_mean"])

        print("\n" + "=" * 65)
        print("  CALIBRATED HSV THRESHOLDS")
        print("=" * 65)

        results: dict[str, dict] = {}

        if p1_h:
            h_low = int(np.percentile(p1_h, 5) - 8)
            h_high = int(np.percentile(p1_h, 95) + 8)
            s_low = int(np.percentile(p1_s, 5) - 15)
            v_low = int(np.percentile(p1_v, 5) - 15)
            h_low = max(0, h_low)
            h_high = min(180, h_high)
            s_low = max(0, s_low)
            v_low = max(0, v_low)

            print(f"\n  P1 (golden) — {len(p1_h)} samples from "
                  f"{sum(1 for v in self.annotations.values() if v['p1'])} images")
            print(f"    H:  p5={np.percentile(p1_h,5):.0f}  "
                  f"p50={np.percentile(p1_h,50):.0f}  "
                  f"p95={np.percentile(p1_h,95):.0f}")
            print(f"    S:  p5={np.percentile(p1_s,5):.0f}  "
                  f"p50={np.percentile(p1_s,50):.0f}  "
                  f"p95={np.percentile(p1_s,95):.0f}")
            print(f"    V:  p5={np.percentile(p1_v,5):.0f}  "
                  f"p50={np.percentile(p1_v,50):.0f}  "
                  f"p95={np.percentile(p1_v,95):.0f}")

            results["p1"] = {
                "samples": len(p1_h),
                "h_low": h_low, "h_high": h_high,
                "s_low": s_low, "v_low": v_low,
                "distributions": {
                    "h": _dist(p1_h), "s": _dist(p1_s), "v": _dist(p1_v),
                },
            }

        if p2_h:
            h_low2 = int(np.percentile(p2_h, 5) - 8)
            h_high2 = int(np.percentile(p2_h, 95) + 8)
            s_low2 = int(np.percentile(p2_s, 5) - 15)
            v_low2 = int(np.percentile(p2_v, 5) - 15)
            h_low2 = max(0, h_low2)
            h_high2 = min(180, h_high2)
            s_low2 = max(0, s_low2)
            v_low2 = max(0, v_low2)

            print(f"\n  P2 (cyan) — {len(p2_h)} samples from "
                  f"{sum(1 for v in self.annotations.values() if v['p2'])} images")
            print(f"    H:  p5={np.percentile(p2_h,5):.0f}  "
                  f"p50={np.percentile(p2_h,50):.0f}  "
                  f"p95={np.percentile(p2_h,95):.0f}")
            print(f"    S:  p5={np.percentile(p2_s,5):.0f}  "
                  f"p50={np.percentile(p2_s,50):.0f}  "
                  f"p95={np.percentile(p2_s,95):.0f}")
            print(f"    V:  p5={np.percentile(p2_v,5):.0f}  "
                  f"p50={np.percentile(p2_v,50):.0f}  "
                  f"p95={np.percentile(p2_v,95):.0f}")

            results["p2"] = {
                "samples": len(p2_h),
                "h_low": h_low2, "h_high": h_high2,
                "s_low": s_low2, "v_low": v_low2,
                "distributions": {
                    "h": _dist(p2_h), "s": _dist(p2_s), "v": _dist(p2_v),
                },
            }

        # Print copy-paste code
        if results:
            print("\n" + "-" * 65)
            print("  Copy to color_detector.py:")
            print("-" * 65)
            for pid in ("p1", "p2"):
                if pid in results:
                    r = results[pid]
                    key = pid.upper()
                    print(f"{key}_HSV_LOWER = np.array([{r['h_low']}, {r['s_low']}, {r['v_low']}])")
                    print(f"{key}_HSV_UPPER = np.array([{r['h_high']}, 255, 255])")
            print("-" * 65)

        # Save report
        report = {
            "description": "HSV thresholds calibrated from manual annotations on live-capture screenshots",
            "source": str(self.image_dir),
            "total_images": self.total_images,
            "annotated_images": len(self.annotations),
            "thresholds": results,
        }
        DEFAULT_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_REPORT_PATH.write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8",
        )
        print(f"\n  Report saved: {DEFAULT_REPORT_PATH}")
        print(f"  Annotations:  {self.annotations_path}")
        print("=" * 65)


def _dist(values):
    return {
        "p5": round(float(np.percentile(values, 5)), 1),
        "p25": round(float(np.percentile(values, 25)), 1),
        "p50": round(float(np.percentile(values, 50)), 1),
        "p75": round(float(np.percentile(values, 75)), 1),
        "p95": round(float(np.percentile(values, 95)), 1),
    }


# ── cli ─────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="HSV calibrator — click P1/P2 markers on screenshots"
    )
    parser.add_argument(
        "--dir", default=str(REPO_ROOT / "debug_failures"),
        help="Directory containing PNG screenshots",
    )
    parser.add_argument(
        "--output", default=str(DEFAULT_ANNOTATIONS_FILE),
        help="Path for incremental annotations JSON",
    )
    args = parser.parse_args()

    image_dir = Path(args.dir)
    if not image_dir.exists():
        print(f"ERROR: directory not found: {image_dir}")
        sys.exit(1)

    annotator = HSVAnnotator(image_dir, Path(args.output))
    annotator.run()


if __name__ == "__main__":
    main()
