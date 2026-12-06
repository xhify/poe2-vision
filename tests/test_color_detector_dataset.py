import unittest
from pathlib import Path

import cv2

from color_detector import detect_hybrid, detect_with_confidence
from tools.test_p1p2_detection_dataset import load_yolo_label_centers, score_sample


class ColorDetectorDatasetRegressionTests(unittest.TestCase):
    def _load_known_sample(self):
        repo_root = Path(__file__).resolve().parents[1]
        image_path = (
            repo_root
            / "yolo_dataset"
            / "POE2.v5i.yolov11"
            / "valid"
            / "images"
            / "frame_20260105_192044_0000_png.rf.ff6cd48ba961fad0c92bbe3e31f12888.jpg"
        )
        label_path = image_path.parents[1] / "labels" / f"{image_path.stem}.txt"
        image = cv2.imread(str(image_path))
        self.assertIsNotNone(image)
        height, width = image.shape[:2]
        return repo_root, image, load_yolo_label_centers(label_path, width, height)

    def test_color_detector_hits_known_valid_p1_p2_pair(self):
        _, image, ground_truth = self._load_known_sample()

        p1_pos, p1_score, p2_pos, p2_score = detect_with_confidence(image)
        result = score_sample(
            {
                "P1": {"point": p1_pos, "score": p1_score},
                "P2": {"point": p2_pos, "score": p2_score},
            },
            ground_truth,
            distance_threshold=50.0,
        )

        self.assertTrue(result["both_hit"], f"predicted P1={p1_pos}, P2={p2_pos}, score={result}")

    def test_hybrid_detector_falls_back_to_color_pair_when_templates_are_mismatched(self):
        repo_root, image, ground_truth = self._load_known_sample()
        template_p1 = cv2.imread(str(repo_root / "template_p1.png"), cv2.IMREAD_GRAYSCALE)
        template_p2 = cv2.imread(str(repo_root / "template_p2.png"), cv2.IMREAD_GRAYSCALE)
        self.assertIsNotNone(template_p1)
        self.assertIsNotNone(template_p2)

        p1_pos, p1_score, p2_pos, p2_score = detect_hybrid(image, template_p1, template_p2, threshold=0.5)
        result = score_sample(
            {
                "P1": {"point": p1_pos, "score": p1_score},
                "P2": {"point": p2_pos, "score": p2_score},
            },
            ground_truth,
            distance_threshold=50.0,
        )

        self.assertTrue(result["both_hit"], f"predicted P1={p1_pos}, P2={p2_pos}, score={result}")


if __name__ == "__main__":
    unittest.main()
