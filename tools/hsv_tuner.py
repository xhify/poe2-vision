"""
Multi-image HSV threshold tuner.
Load several screenshots and tune HSV ranges with trackbars while seeing
the mask across ALL images simultaneously — find parameters that work
across different game scenes, not just one.

Usage:
    python tools/hsv_tuner.py                          # use debug_failures/*.png
    python tools/hsv_tuner.py --dir my_screenshots/     # custom folder
    python tools/hsv_tuner.py --files a.png b.png       # specific files

Controls:
    Trackbars: adjust H/S/V lower/upper bounds for P1 (gold) and P2 (cyan)
    Keys:
      1 / 2     = switch between P1 and P2 trackbar panels
      S         = save current thresholds to hsv_tuner_params.json
      L         = load previously saved thresholds
      R         = reset to defaults
      Q / Esc   = quit
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

# ── Default ranges (current color_detector.py values) ──────────────
DEFAULT_P1 = {"h_low": 12, "h_high": 65, "s_low": 40, "s_high": 255, "v_low": 80, "v_high": 255}
DEFAULT_P2 = {"h_low": 65, "h_high": 110, "s_low": 50, "s_high": 255, "v_low": 55, "v_high": 255}
SAT_BOOST = 20

# Display
THUMB_MAX_W = 480
PANEL_W = 400
WIN_NAME = "HSV Tuner  |  1/2=P1/P2  S=save  L=load  R=reset  Q=quit"


# ── State ───────────────────────────────────────────────────────────
class HsvTuner:
    def __init__(self, image_paths: list[Path]):
        self.image_paths = image_paths
        self.images: list[np.ndarray] = []
        self.hsv_images: list[np.ndarray] = []
        self.thumbs: list[np.ndarray] = []
        self.thumb_hsv: list[np.ndarray] = []

        self.active_panel = "p1"  # "p1" or "p2"
        self.params = {"p1": dict(DEFAULT_P1), "p2": dict(DEFAULT_P2)}

        self._load_images()
        self._create_trackbars()

    # ── load ──────────────────────────────────────────────────────
    def _load_images(self):
        for p in self.image_paths:
            img = cv2.imread(str(p))
            if img is None:
                continue
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            hsv[:, :, 1] = cv2.add(hsv[:, :, 1], SAT_BOOST)

            # Thumbnail for display
            h, w = img.shape[:2]
            scale = THUMB_MAX_W / w
            thumb = cv2.resize(img, (THUMB_MAX_W, int(h * scale)))
            thumb_hsv = cv2.resize(hsv, (THUMB_MAX_W, int(h * scale)))

            self.images.append(img)
            self.hsv_images.append(hsv)
            self.thumbs.append(thumb)
            self.thumbs_hsv.append(thumb_hsv)

        print(f"Loaded {len(self.images)} images")

    # ── trackbars ─────────────────────────────────────────────────
    def _create_trackbars(self):
        cv2.namedWindow(WIN_NAME)
        # P1 trackbars
        cv2.createTrackbar("P1 H low", WIN_NAME, DEFAULT_P1["h_low"], 180, self._on_trackbar)
        cv2.createTrackbar("P1 H high", WIN_NAME, DEFAULT_P1["h_high"], 180, self._on_trackbar)
        cv2.createTrackbar("P1 S low", WIN_NAME, DEFAULT_P1["s_low"], 255, self._on_trackbar)
        cv2.createTrackbar("P1 S high", WIN_NAME, DEFAULT_P1["s_high"], 255, self._on_trackbar)
        cv2.createTrackbar("P1 V low", WIN_NAME, DEFAULT_P1["v_low"], 255, self._on_trackbar)
        cv2.createTrackbar("P1 V high", WIN_NAME, DEFAULT_P1["v_high"], 255, self._on_trackbar)
        # P2 trackbars
        cv2.createTrackbar("P2 H low", WIN_NAME, DEFAULT_P2["h_low"], 180, self._on_trackbar)
        cv2.createTrackbar("P2 H high", WIN_NAME, DEFAULT_P2["h_high"], 180, self._on_trackbar)
        cv2.createTrackbar("P2 S low", WIN_NAME, DEFAULT_P2["s_low"], 255, self._on_trackbar)
        cv2.createTrackbar("P2 S high", WIN_NAME, DEFAULT_P2["s_high"], 255, self._on_trackbar)
        cv2.createTrackbar("P2 V low", WIN_NAME, DEFAULT_P2["v_low"], 255, self._on_trackbar)
        cv2.createTrackbar("P2 V high", WIN_NAME, DEFAULT_P2["v_high"], 255, self._on_trackbar)
        print("Trackbars created. Drag to tune. Press 1/2 to switch P1/P2 view.")

    def _read_params(self):
        self.params["p1"] = {
            "h_low": cv2.getTrackbarPos("P1 H low", WIN_NAME),
            "h_high": cv2.getTrackbarPos("P1 H high", WIN_NAME),
            "s_low": cv2.getTrackbarPos("P1 S low", WIN_NAME),
            "s_high": cv2.getTrackbarPos("P1 S high", WIN_NAME),
            "v_low": cv2.getTrackbarPos("P1 V low", WIN_NAME),
            "v_high": cv2.getTrackbarPos("P1 V high", WIN_NAME),
        }
        self.params["p2"] = {
            "h_low": cv2.getTrackbarPos("P2 H low", WIN_NAME),
            "h_high": cv2.getTrackbarPos("P2 H high", WIN_NAME),
            "s_low": cv2.getTrackbarPos("P2 S low", WIN_NAME),
            "s_high": cv2.getTrackbarPos("P2 S high", WIN_NAME),
            "v_low": cv2.getTrackbarPos("P2 V low", WIN_NAME),
            "v_high": cv2.getTrackbarPos("P2 V high", WIN_NAME),
        }

    def _on_trackbar(self, val):
        pass  # handled in render loop

    # ── render ────────────────────────────────────────────────────
    def _build_composite(self):
        """Build a composite image: all thumbnails side-by-side with mask overlay."""
        self._read_params()
        active = self.params[self.active_panel]
        lower = np.array([active["h_low"], active["s_low"], active["v_low"]])
        upper = np.array([active["h_high"], active["s_high"], active["v_high"]])

        rows = []
        for thumb, thumb_hsv in zip(self.thumbs, self.thumbs_hsv):
            mask = cv2.inRange(thumb_hsv, lower, upper)
            mask_color = np.zeros_like(thumb)
            if self.active_panel == "p1":
                mask_color[mask > 0] = (0, 255, 255)   # yellow overlay
            else:
                mask_color[mask > 0] = (255, 255, 0)    # cyan overlay

            overlay = cv2.addWeighted(thumb, 0.5, mask_color, 0.5, 0)
            # Stack: original | mask (white) | overlay
            mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            row = np.hstack([thumb, mask_bgr, overlay])
            rows.append(row)

        # Pad to equal width
        max_w = max(r.shape[1] for r in rows) if rows else 800
        padded = []
        for r in rows:
            if r.shape[1] < max_w:
                pad = np.zeros((r.shape[0], max_w - r.shape[1], 3), dtype=np.uint8)
                r = np.hstack([r, pad])
            padded.append(r)

        composite = np.vstack(padded) if padded else np.zeros((100, max_w, 3), dtype=np.uint8)

        # Info bar at top
        bar = np.zeros((60, composite.shape[1], 3), dtype=np.uint8)
        color_name = "P1 (gold)" if self.active_panel == "p1" else "P2 (cyan)"
        p = self.params[self.active_panel]
        info = (
            f"{color_name}  |  "
            f"H:[{p['h_low']}-{p['h_high']}]  "
            f"S:[{p['s_low']}-{p['s_high']}]  "
            f"V:[{p['v_low']}-{p['v_high']}]  |  "
            f"{len(self.images)} images"
        )
        cv2.putText(bar, info, (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

        return np.vstack([bar, composite])

    # ── main loop ─────────────────────────────────────────────────
    def run(self):
        print("\n  Drag trackbars to tune. 1/2=switch P1/P2  S=save  L=load  R=reset  Q=quit")
        while True:
            composite = self._build_composite()
            cv2.imshow(WIN_NAME, composite)

            key = cv2.waitKey(50) & 0xFF
            if key == ord("1"):
                self.active_panel = "p1"
                print("  Switched to P1 (gold)")
            elif key == ord("2"):
                self.active_panel = "p2"
                print("  Switched to P2 (cyan)")
            elif key == ord("s") or key == ord("S"):
                self._save()
            elif key == ord("l") or key == ord("L"):
                self._load()
            elif key == ord("r") or key == ord("R"):
                self._reset()
            elif key == ord("q") or key == ord("Q") or key == 27:
                break

        cv2.destroyAllWindows()

    # ── save / load / reset ───────────────────────────────────────
    def _save(self):
        self._read_params()
        path = REPO_ROOT / "hsv_tuner_params.json"
        path.write_text(json.dumps(self.params, indent=2))
        print(f"  Saved to {path}")

    def _load(self):
        path = REPO_ROOT / "hsv_tuner_params.json"
        if not path.exists():
            print("  No saved params found")
            return
        saved = json.loads(path.read_text())
        for panel in ("p1", "p2"):
            if panel in saved:
                self.params[panel] = saved[panel]
                p = saved[panel]
                prefix = panel.upper()
                cv2.setTrackbarPos(f"{prefix} H low", WIN_NAME, p["h_low"])
                cv2.setTrackbarPos(f"{prefix} H high", WIN_NAME, p["h_high"])
                cv2.setTrackbarPos(f"{prefix} S low", WIN_NAME, p["s_low"])
                cv2.setTrackbarPos(f"{prefix} S high", WIN_NAME, p["s_high"])
                cv2.setTrackbarPos(f"{prefix} V low", WIN_NAME, p["v_low"])
                cv2.setTrackbarPos(f"{prefix} V high", WIN_NAME, p["v_high"])
        print(f"  Loaded from {path}")

    def _reset(self):
        self.params = {"p1": dict(DEFAULT_P1), "p2": dict(DEFAULT_P2)}
        for panel, defaults in [("p1", DEFAULT_P1), ("p2", DEFAULT_P2)]:
            prefix = panel.upper()
            for k, v in defaults.items():
                label = f"{prefix} {k.replace('_',' ')}"
                cv2.setTrackbarPos(label, WIN_NAME, v)
        print("  Reset to defaults")


# ── CLI ─────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Multi-image HSV tuner")
    parser.add_argument("--dir", help="Directory of PNG screenshots")
    parser.add_argument("--files", nargs="*", help="Specific PNG files")
    args = parser.parse_args()

    if args.files:
        paths = [Path(f) for f in args.files]
    elif args.dir:
        paths = sorted(Path(args.dir).glob("*.png"))
    else:
        # Default: first 20 from debug_failures
        paths = sorted(Path("debug_failures").glob("*.png"))[:20]

    if not paths:
        print("No images found. Use --dir or --files.")
        sys.exit(1)

    tuner = HsvTuner(paths)
    tuner.run()


if __name__ == "__main__":
    main()
