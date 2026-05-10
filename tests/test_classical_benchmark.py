import importlib.util
import unittest
from pathlib import Path
from shutil import rmtree


def _load_benchmark_module():
    module_path = Path(__file__).resolve().parents[1] / "tools" / "benchmark_classical_detectors.py"
    spec = importlib.util.spec_from_file_location("benchmark_classical_detectors", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class ClassicalBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self._tmp_root = Path(__file__).resolve().parents[1] / "tmp_test_classical_benchmark"
        if self._tmp_root.exists():
            rmtree(self._tmp_root)
        self._tmp_root.mkdir(parents=True)

    def tearDown(self):
        if self._tmp_root.exists():
            rmtree(self._tmp_root)

    def test_load_label_centers_converts_yolo_coordinates(self):
        bench = _load_benchmark_module()
        label_path = self._tmp_root / "sample.txt"
        label_path.write_text("0 0.50 0.25 0.10 0.10\n1 0.20 0.75 0.10 0.10\n", encoding="utf-8")

        centers = bench.load_label_centers(label_path, image_width=200, image_height=100)

        self.assertEqual(centers["P1"], [(100, 25)])
        self.assertEqual(centers["P2"], [(40, 75)])

    def test_discover_dataset_samples_uses_yolo_layout(self):
        bench = _load_benchmark_module()
        root = self._tmp_root / "dataset"
        (root / "train" / "images").mkdir(parents=True)
        (root / "train" / "labels").mkdir(parents=True)
        (root / "valid" / "images").mkdir(parents=True)
        (root / "valid" / "labels").mkdir(parents=True)
        (root / "data.yaml").write_text(
            "train: train/images\nval: valid/images\nnc: 2\nnames: ['P1', 'P2']\n",
            encoding="utf-8",
        )
        image_path = root / "train" / "images" / "frame_001.png"
        image_path.write_bytes(b"fake-image")
        label_path = root / "train" / "labels" / "frame_001.txt"
        label_path.write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")

        samples = bench.discover_dataset_samples(root, splits=("train",))

        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0]["split"], "train")
        self.assertEqual(samples[0]["image_path"], image_path)
        self.assertEqual(samples[0]["label_path"], label_path)

    def test_score_prediction_counts_tp_fp_fn(self):
        bench = _load_benchmark_module()

        matched = bench.score_prediction((102, 99), [(100, 100)], distance_threshold=5.0)
        missed = bench.score_prediction((140, 100), [(100, 100)], distance_threshold=10.0)
        false_alarm = bench.score_prediction((10, 10), [], distance_threshold=10.0)

        self.assertEqual(matched["tp"], 1)
        self.assertEqual(matched["fp"], 0)
        self.assertEqual(matched["fn"], 0)
        self.assertAlmostEqual(matched["distance"], 2.2360679, places=4)

        self.assertEqual(missed["tp"], 0)
        self.assertEqual(missed["fp"], 1)
        self.assertEqual(missed["fn"], 1)
        self.assertIsNone(missed["distance"])

        self.assertEqual(false_alarm["tp"], 0)
        self.assertEqual(false_alarm["fp"], 1)
        self.assertEqual(false_alarm["fn"], 0)

    def test_summarize_metrics_and_timings(self):
        bench = _load_benchmark_module()

        metrics = bench.summarize_binary_metrics(tp=3, fp=1, fn=2)
        timings = bench.summarize_timings([0.010, 0.020, 0.030])

        self.assertAlmostEqual(metrics["precision"], 0.75)
        self.assertAlmostEqual(metrics["recall"], 0.60)
        self.assertAlmostEqual(metrics["f1"], 2 * 0.75 * 0.60 / (0.75 + 0.60))

        self.assertAlmostEqual(timings["mean_ms"], 20.0)
        self.assertAlmostEqual(timings["median_ms"], 20.0)
        self.assertAlmostEqual(timings["p95_ms"], 29.0)
        self.assertAlmostEqual(timings["fps"], 50.0)

    def test_render_markdown_report_includes_accuracy_and_latency_sections(self):
        bench = _load_benchmark_module()
        report = bench.render_markdown_report(
            {
                "dataset_root": "F:/dataset",
                "splits": ["train", "valid", "test"],
                "distance_threshold_px": 50.0,
                "algorithms": {
                    "color_cc": {
                        "overall": {"precision": 0.8, "recall": 0.7, "f1": 0.7467, "tp": 8, "fp": 2, "fn": 3},
                        "class_metrics": {
                            "P1": {"precision": 0.9, "recall": 0.8, "f1": 0.8471, "tp": 4, "fp": 1, "fn": 1},
                            "P2": {"precision": 0.7, "recall": 0.6, "f1": 0.6462, "tp": 4, "fp": 1, "fn": 2},
                        },
                        "timing": {"mean_ms": 4.0, "median_ms": 3.5, "p95_ms": 6.0, "fps": 250.0},
                    },
                    "template_full": {
                        "overall": {"precision": 0.3, "recall": 0.2, "f1": 0.24, "tp": 3, "fp": 7, "fn": 9},
                        "class_metrics": {
                            "P1": {"precision": 0.4, "recall": 0.3, "f1": 0.3429, "tp": 2, "fp": 3, "fn": 5},
                            "P2": {"precision": 0.2, "recall": 0.1, "f1": 0.1333, "tp": 1, "fp": 4, "fn": 4},
                        },
                        "timing": {"mean_ms": 60.0, "median_ms": 58.0, "p95_ms": 75.0, "fps": 16.7},
                    },
                },
            }
        )

        self.assertIn("# Classical Detector Benchmark", report)
        self.assertIn("## Accuracy", report)
        self.assertIn("## Latency", report)
        self.assertIn("color_cc", report)
        self.assertIn("template_full", report)


if __name__ == "__main__":
    unittest.main()
