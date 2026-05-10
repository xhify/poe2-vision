import importlib.util
import unittest
from pathlib import Path


def _load_report_module():
    module_path = Path(__file__).resolve().parents[1] / "tools" / "generate_visual_detection_report.py"
    spec = importlib.util.spec_from_file_location("generate_visual_detection_report", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class VisualDetectionReportTests(unittest.TestCase):
    def test_hsv_bounds_to_hex_returns_display_color(self):
        report = _load_report_module()

        p1_hex = report.hsv_bounds_to_hex([23, 80, 150], [35, 160, 255])
        p2_hex = report.hsv_bounds_to_hex([85, 100, 150], [97, 180, 255])

        self.assertTrue(p1_hex.startswith("#"))
        self.assertTrue(p2_hex.startswith("#"))
        self.assertEqual(len(p1_hex), 7)
        self.assertEqual(len(p2_hex), 7)
        self.assertNotEqual(p1_hex, p2_hex)

    def test_select_sample_image_paths_prefers_failures_and_deduplicates(self):
        report = _load_report_module()

        dataset_root = Path("dataset")
        all_samples = [
            {"image_path": dataset_root / "train" / "images" / "a.jpg"},
            {"image_path": dataset_root / "train" / "images" / "b.jpg"},
            {"image_path": dataset_root / "train" / "images" / "c.jpg"},
        ]
        summary = {
            "algorithms": {
                "color_cc": {
                    "failure_examples": [
                        {"image_path": str(dataset_root / "train" / "images" / "b.jpg")},
                        {"image_path": str(dataset_root / "train" / "images" / "a.jpg")},
                    ]
                },
                "template_full": {
                    "failure_examples": [
                        {"image_path": str(dataset_root / "train" / "images" / "b.jpg")},
                    ]
                },
            }
        }

        selected = report.select_sample_image_paths(summary, all_samples, sample_count=3)

        self.assertEqual(
            selected,
            [
                dataset_root / "train" / "images" / "b.jpg",
                dataset_root / "train" / "images" / "a.jpg",
                dataset_root / "train" / "images" / "c.jpg",
            ],
        )

    def test_select_samples_by_outcome_groups_success_and_failure(self):
        report = _load_report_module()

        sample_results = [
            {
                "image_path": Path("dataset/train/images/a.jpg"),
                "algorithm_results": {
                    "color_cc": {"status": "success"},
                    "template_full": {"status": "failure"},
                },
            },
            {
                "image_path": Path("dataset/train/images/b.jpg"),
                "algorithm_results": {
                    "color_cc": {"status": "failure"},
                    "template_full": {"status": "failure"},
                },
            },
            {
                "image_path": Path("dataset/train/images/c.jpg"),
                "algorithm_results": {
                    "color_cc": {"status": "success"},
                    "template_full": {"status": "success"},
                },
            },
        ]

        grouped = report.select_samples_by_outcome(sample_results, "color_cc", per_group=2)

        self.assertEqual(grouped["success"], [Path("dataset/train/images/a.jpg"), Path("dataset/train/images/c.jpg")])
        self.assertEqual(grouped["failure"], [Path("dataset/train/images/b.jpg")])

    def test_render_html_report_contains_visual_sections(self):
        report = _load_report_module()

        html = report.render_html_report(
            {
                "title": "Visual Detection Report",
                "dataset_root": "dataset",
                "sample_count": 2,
                "metrics_rows": [
                    {
                        "algorithm": "color_cc",
                        "precision": "0.049",
                        "recall": "0.016",
                        "f1": "0.024",
                        "mean_ms": "3.37",
                        "fps": "296.36",
                    }
                ],
                "color_cards": [
                    {"label": "P1", "hex": "#e8d15f", "range_text": "H[23-35] S[80-160] V[150-255]", "image_path": "assets/p1.png"},
                    {"label": "P2", "hex": "#58d9e8", "range_text": "H[85-97] S[100-180] V[150-255]", "image_path": "assets/p2.png"},
                ],
                "template_cards": [
                    {"label": "P1 Template", "image_path": "assets/template_p1.png"},
                    {"label": "P2 Template", "image_path": "assets/template_p2.png"},
                ],
                "dataset_gallery": [
                    {"label": "Sample A", "image_path": "assets/original_a.jpg"},
                ],
                "comparison_cards": [
                    {
                        "algorithm": "color_cc",
                        "success_cards": [
                            {
                                "title": "Success 1",
                                "panels": [
                                    {"label": "Original", "image_path": "assets/sample1_original.jpg"},
                                    {"label": "GT", "image_path": "assets/sample1_gt.jpg"},
                                    {"label": "Color", "image_path": "assets/sample1_color.jpg"},
                                ],
                            }
                        ],
                        "failure_cards": [
                            {
                                "title": "Failure 1",
                                "panels": [
                                    {"label": "Original", "image_path": "assets/sample1_original.jpg"},
                                    {"label": "GT", "image_path": "assets/sample1_gt.jpg"},
                                    {"label": "Template", "image_path": "assets/sample1_template.jpg"},
                                ],
                            }
                        ],
                    }
                ],
            }
        )

        self.assertIn("Standard Colors", html)
        self.assertIn("Standard Templates", html)
        self.assertIn("Dataset Samples", html)
        self.assertIn("Detection Results", html)
        self.assertIn("Successful Samples", html)
        self.assertIn("Failed Samples", html)
        self.assertIn("assets/sample1_template.jpg", html)


if __name__ == "__main__":
    unittest.main()
