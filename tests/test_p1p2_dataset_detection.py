import importlib.util
import unittest
from pathlib import Path
from shutil import rmtree


def _load_module():
    module_path = Path(__file__).resolve().parents[1] / "tools" / "test_p1p2_detection_dataset.py"
    spec = importlib.util.spec_from_file_location("test_p1p2_detection_dataset", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class P1P2DatasetDetectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp_root = Path(__file__).resolve().parents[1] / "tmp_test_p1p2_detection"
        if self.tmp_root.exists():
            rmtree(self.tmp_root)
        self.tmp_root.mkdir()

    def tearDown(self):
        if self.tmp_root.exists():
            rmtree(self.tmp_root)

    def test_load_yolo_labels_converts_class_centers(self):
        bench = _load_module()
        label_path = self.tmp_root / "frame.txt"
        label_path.write_text(
            "0 0.500 0.250 0.100 0.200\n"
            "1 0.125 0.750 0.050 0.100\n",
            encoding="utf-8",
        )

        labels = bench.load_yolo_label_centers(label_path, image_width=800, image_height=400)

        self.assertEqual(labels["P1"], [(400, 100)])
        self.assertEqual(labels["P2"], [(100, 300)])

    def test_score_sample_records_per_class_and_both_hit(self):
        bench = _load_module()
        gt = {"P1": [(100, 100)], "P2": [(300, 100)]}
        predictions = {
            "P1": {"point": (103, 104), "score": 0.90},
            "P2": {"point": (380, 100), "score": 0.80},
        }

        result = bench.score_sample(predictions, gt, distance_threshold=10.0)

        self.assertEqual(result["classes"]["P1"]["tp"], 1)
        self.assertEqual(result["classes"]["P1"]["fp"], 0)
        self.assertEqual(result["classes"]["P1"]["fn"], 0)
        self.assertAlmostEqual(result["classes"]["P1"]["error_px"], 5.0)
        self.assertEqual(result["classes"]["P2"]["tp"], 0)
        self.assertEqual(result["classes"]["P2"]["fp"], 1)
        self.assertEqual(result["classes"]["P2"]["fn"], 1)
        self.assertFalse(result["both_hit"])
        self.assertFalse(result["swap_hit"])

    def test_score_class_keeps_nearest_error_for_far_miss(self):
        bench = _load_module()

        result = bench.score_class((125, 100), [(100, 100)], distance_threshold=10.0)

        self.assertEqual(result["tp"], 0)
        self.assertEqual(result["fp"], 1)
        self.assertEqual(result["fn"], 1)
        self.assertIsNone(result["error_px"])
        self.assertAlmostEqual(result["nearest_error_px"], 25.0)

    def test_score_sample_marks_swapped_p1_p2_predictions(self):
        bench = _load_module()
        gt = {"P1": [(100, 100)], "P2": [(300, 100)]}
        predictions = {
            "P1": {"point": (298, 101), "score": 0.80},
            "P2": {"point": (102, 99), "score": 0.82},
        }

        result = bench.score_sample(predictions, gt, distance_threshold=5.0)

        self.assertFalse(result["both_hit"])
        self.assertTrue(result["swap_hit"])

    def test_summarize_results_includes_simultaneous_hit_rate(self):
        bench = _load_module()
        sample_results = [
            {
                "classes": {
                    "P1": {"tp": 1, "fp": 0, "fn": 0, "error_px": 2.0},
                    "P2": {"tp": 1, "fp": 0, "fn": 0, "error_px": 3.0},
                },
                "both_hit": True,
                "swap_hit": False,
                "latency_ms": 4.0,
            },
            {
                "classes": {
                    "P1": {"tp": 0, "fp": 1, "fn": 1, "error_px": None},
                    "P2": {"tp": 1, "fp": 0, "fn": 0, "error_px": 5.0},
                },
                "both_hit": False,
                "swap_hit": True,
                "latency_ms": 6.0,
            },
        ]

        summary = bench.summarize_algorithm("color", sample_results)

        self.assertEqual(summary["sample_count"], 2)
        self.assertEqual(summary["both_hit_count"], 1)
        self.assertAlmostEqual(summary["both_hit_rate"], 0.5)
        self.assertEqual(summary["swap_count"], 1)
        self.assertAlmostEqual(summary["swap_rate"], 0.5)
        self.assertAlmostEqual(summary["classes"]["P1"]["recall"], 0.5)
        self.assertAlmostEqual(summary["classes"]["P2"]["recall"], 1.0)
        self.assertAlmostEqual(summary["latency"]["mean_ms"], 5.0)

    def test_render_markdown_report_contains_p1_p2_metrics(self):
        bench = _load_module()
        report = bench.render_markdown_report(
            {
                "dataset_root": "dataset",
                "distance_threshold_px": 50.0,
                "algorithms": {
                    "color": {
                        "sample_count": 2,
                        "both_hit_count": 1,
                        "both_hit_rate": 0.5,
                        "swap_count": 1,
                        "swap_rate": 0.5,
                        "latency": {"mean_ms": 5.0, "p95_ms": 6.0, "fps": 200.0},
                        "classes": {
                            "P1": {"precision": 1.0, "recall": 0.5, "f1": 0.667, "mean_error_px": 2.0, "tp": 1, "fp": 0, "fn": 1},
                            "P2": {"precision": 1.0, "recall": 1.0, "f1": 1.0, "mean_error_px": 4.0, "tp": 2, "fp": 0, "fn": 0},
                        },
                    }
                },
            }
        )

        self.assertIn("# P1/P2 Detection Dataset Test", report)
        self.assertIn("| color | 2 | 1 | 0.500 | 1 | 0.500 |", report)
        self.assertIn("| color | P1 |", report)
        self.assertIn("| color | P2 |", report)

    def test_quality_gates_report_under_threshold_metrics(self):
        bench = _load_module()
        summary = {
            "algorithms": {
                "color": {
                    "both_hit_rate": 0.60,
                    "classes": {
                        "P1": {"recall": 0.70, "f1": 0.80},
                        "P2": {"recall": 0.95, "f1": 0.90},
                    },
                }
            }
        }

        failures = bench.check_quality_gates(
            summary,
            both_hit_rate=0.75,
            p1_recall=0.80,
            p2_recall=0.90,
            min_f1=0.85,
        )

        self.assertEqual(len(failures), 3)
        self.assertIn("color both_hit_rate 0.600 < 0.750", failures)
        self.assertIn("color P1 recall 0.700 < 0.800", failures)
        self.assertIn("color P1 f1 0.800 < 0.850", failures)


if __name__ == "__main__":
    unittest.main()
