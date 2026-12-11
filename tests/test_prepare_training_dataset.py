import unittest
import numpy as np

from tools.prepare_training_dataset import (
    DetectedBox,
    active_top_exclude_y,
    build_xanylabeling_json,
    detect_active_vertical_bounds,
    filter_top_monster_labels,
    inspect_frame_quality,
    parse_yolo_boxes,
    resolve_same_class_duplicates,
)


class PrepareTrainingDatasetTests(unittest.TestCase):
    def test_detect_active_vertical_bounds_handles_full_letterbox_and_black(self):
        full = np.full((240, 320, 3), 70, dtype=np.uint8)
        self.assertEqual(detect_active_vertical_bounds(full), (0, 240))
        self.assertAlmostEqual(active_top_exclude_y(full, 0.15), 36.0, places=3)

        letterboxed = np.zeros((240, 320, 3), dtype=np.uint8)
        letterboxed[30:210, :] = 85
        self.assertEqual(detect_active_vertical_bounds(letterboxed), (30, 180))
        self.assertAlmostEqual(active_top_exclude_y(letterboxed, 0.15), 30.0 + 180.0 * 0.15, places=3)

        all_black = np.zeros((240, 320, 3), dtype=np.uint8)
        self.assertEqual(detect_active_vertical_bounds(all_black), (0, 240))

    def test_inspect_frame_quality_distinguishes_loading_from_dim_gameplay(self):
        # Loading screen: top/bottom bars + black world + bright bottom HUD strip
        loading = np.zeros((300, 400, 3), dtype=np.uint8)
        loading[235:265, :] = 120  # bright HUD orbs/bar
        q_load = inspect_frame_quality(loading)
        self.assertTrue(q_load["is_black_or_loading"])

        # Dim gameplay dungeon (mean ~22, non-black world)
        dim = np.full((300, 400, 3), 22, dtype=np.uint8)
        dim[:36, :] = 0
        dim[264:, :] = 0
        q_dim = inspect_frame_quality(dim)
        self.assertFalse(q_dim["is_black_or_loading"])
        self.assertEqual(q_dim["active_top"], 36)

    def test_filter_top_monster_labels_removes_only_top_band(self):
        rows = [
            (0, 0.31, 0.034, 0.012, 0.016),  # monster HP bar P1
            (1, 0.68, 0.034, 0.012, 0.016),  # monster HP bar P2
            (0, 0.50, 0.420, 0.011, 0.016),  # real P1
            (1, 0.54, 0.490, 0.012, 0.015),  # real P2
        ]
        kept, removed = filter_top_monster_labels(rows, top_exclude_ratio=0.15)
        self.assertEqual(len(kept), 2)
        self.assertEqual(len(removed), 2)
        self.assertTrue(all(r[2] >= 0.15 for r in kept))

    def test_resolve_same_class_duplicates_fixes_confirmed_swap(self):
        # Both labeled as P1, while model strongly detects box0=P2 and box1=P1
        rows = [
            (0, 826 / 1926, 684 / 1208, 22 / 1926, 19 / 1208),
            (0, 1104 / 1926, 217 / 1208, 21 / 1926, 19 / 1208),
        ]
        model_boxes = [
            DetectedBox(0, 0.76, 1094.0, 204.0, 1116.0, 222.0),
            DetectedBox(1, 0.68, 813.0, 670.0, 836.0, 688.0),
        ]
        fixed, info = resolve_same_class_duplicates(rows, model_boxes, 1926, 1208)
        self.assertIsNotNone(info)
        self.assertEqual([r[0] for r in fixed], [1, 0])

    def test_parse_yolo_boxes_applies_nms_and_min_y(self):
        # Output shape [1, 6, 4]:
        #   0: monster HP bar P1 at y=250 (excluded by min_y=340)
        #   1: minimap P2 dot at (1700, 385) (excluded by minimap corner)
        #   2: true P1 at (400, 600)
        #   3: true P2 at (450, 650)
        out = np.zeros((1, 6, 4), dtype=np.float32)
        out[0, 0, :] = [300.0, 1700.0, 400.0, 450.0]
        out[0, 1, :] = [250.0, 385.0, 600.0, 650.0]
        out[0, 2, :] = [24.0, 20.0, 24.0, 24.0]
        out[0, 3, :] = [20.0, 20.0, 20.0, 20.0]
        out[0, 4, :] = [0.99, 0.01, 0.72, 0.02]
        out[0, 5, :] = [0.01, 0.78, 0.03, 0.81]

        boxes = parse_yolo_boxes(
            out,
            scale=1.0,
            pad=(0.0, 0.0),
            img_shape=(1448, 1926),
            conf_threshold=0.25,
            min_y=340.0,
            minimap_min_x=1926.0 * 0.80,
            minimap_max_y=180.0 + 1088.0 * 0.32,
        )
        self.assertEqual(len(boxes), 2)
        self.assertEqual(boxes[0].cls_id, 0)
        self.assertAlmostEqual(boxes[0].cy, 600.0, places=2)
        self.assertEqual(boxes[1].cls_id, 1)
        self.assertAlmostEqual(boxes[1].cy, 650.0, places=2)

    def test_parse_yolo_boxes_supports_yolo26_end2end_layout(self):
        # Output shape [1, 300, 6]: [x1, y1, x2, y2, conf, cls_id]
        out = np.zeros((1, 300, 6), dtype=np.float32)
        # Excluded top monster HP bar P1 (cy=250 < min_y=340)
        out[0, 0] = [288.0, 240.0, 312.0, 260.0, 0.99, 0.0]
        # Excluded top-right minimap P2
        out[0, 1] = [1690.0, 375.0, 1710.0, 395.0, 0.92, 1.0]
        # Real P1 at (400, 600)
        out[0, 2] = [388.0, 590.0, 412.0, 610.0, 0.84, 0.0]
        # Real P2 at (450, 650) + lower-conf duplicate
        out[0, 3] = [438.0, 640.0, 462.0, 660.0, 0.79, 1.0]
        out[0, 4] = [435.0, 638.0, 465.0, 662.0, 0.52, 1.0]

        boxes = parse_yolo_boxes(
            out,
            scale=1.0,
            pad=(0.0, 0.0),
            img_shape=(1448, 1926),
            conf_threshold=0.25,
            min_y=340.0,
            minimap_min_x=1926.0 * 0.80,
            minimap_max_y=180.0 + 1088.0 * 0.32,
        )
        self.assertEqual(len(boxes), 2)
        self.assertEqual(boxes[0].cls_id, 0)
        self.assertAlmostEqual(boxes[0].cy, 600.0, places=2)
        self.assertAlmostEqual(boxes[0].conf, 0.84, places=2)
        self.assertEqual(boxes[1].cls_id, 1)
        self.assertAlmostEqual(boxes[1].cy, 650.0, places=2)
        self.assertAlmostEqual(boxes[1].conf, 0.79, places=2)

    def test_build_xanylabeling_json_schema(self):
        boxes = [DetectedBox(0, 0.71234, 100.2, 200.4, 124.6, 220.8)]
        doc = build_xanylabeling_json("sample.png", 1926, 1448, boxes)
        self.assertEqual(doc["imagePath"], "sample.png")
        self.assertIsNone(doc["imageData"])
        self.assertEqual(doc["imageWidth"], 1926)
        self.assertEqual(doc["imageHeight"], 1448)
        self.assertEqual(len(doc["shapes"]), 1)
        s = doc["shapes"][0]
        self.assertEqual(s["label"], "P1")
        self.assertEqual(s["shape_type"], "rectangle")
        self.assertEqual(s["points"], [[100.2, 200.4], [124.6, 220.8]])


if __name__ == "__main__":
    unittest.main()
