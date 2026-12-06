import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


def _load_module():
    module_path = Path(__file__).resolve().parents[1] / "tools" / "replay_saved_samples.py"
    spec = importlib.util.spec_from_file_location("replay_saved_samples", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class SavedSampleReplayTests(unittest.TestCase):
    def test_discover_saved_samples_reads_images_and_metadata(self):
        replay = _load_module()
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image_path = root / "sample.png"
            image_path.write_bytes(b"png")
            metadata_path = root / "sample.json"
            metadata_path.write_text(
                json.dumps({"capture": {"target": "monitor:1"}}),
                encoding="utf-8",
            )
            (root / "ignore.txt").write_text("not an image", encoding="utf-8")

            samples = replay.discover_saved_samples([root])

        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0]["image_path"], image_path)
        self.assertEqual(samples[0]["metadata_path"], metadata_path)
        self.assertEqual(samples[0]["metadata"]["capture"]["target"], "monitor:1")

    def test_evaluate_saved_samples_summarizes_unlabeled_detection_rates(self):
        replay = _load_module()
        samples = [
            {"image_path": Path("a.png"), "metadata_path": None, "metadata": {}, "image": object()},
            {"image_path": Path("b.png"), "metadata_path": None, "metadata": {}, "image": object()},
        ]

        def fake_detector(_image):
            if not hasattr(fake_detector, "calls"):
                fake_detector.calls = 0
            fake_detector.calls += 1
            if fake_detector.calls == 1:
                return {
                    "P1": {"point": (10, 20), "score": 0.8},
                    "P2": {"point": None, "score": 0.0},
                }
            return {
                "P1": {"point": (11, 21), "score": 0.7},
                "P2": {"point": (30, 40), "score": 0.9},
            }

        summary, details = replay.evaluate_saved_samples(
            {"fake": fake_detector},
            samples,
            warmup=0,
        )

        self.assertEqual(summary["sample_count"], 2)
        self.assertEqual(summary["detectors"]["fake"]["p1_detected_count"], 2)
        self.assertEqual(summary["detectors"]["fake"]["p2_detected_count"], 1)
        self.assertEqual(summary["detectors"]["fake"]["both_detected_count"], 1)
        self.assertEqual(summary["detectors"]["fake"]["both_detect_rate"], 0.5)
        self.assertEqual(len(details["fake"]), 2)
        self.assertEqual(details["fake"][0]["predictions"]["P1"]["point"], [10, 20])

    def test_save_reports_writes_summary_details_and_markdown(self):
        replay = _load_module()
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir) / "report"
            summary = {
                "sample_dirs": ["samples"],
                "sample_count": 1,
                "detectors": {
                    "fake": {
                        "sample_count": 1,
                        "p1_detected_count": 1,
                        "p2_detected_count": 0,
                        "both_detected_count": 0,
                        "p1_detect_rate": 1.0,
                        "p2_detect_rate": 0.0,
                        "both_detect_rate": 0.0,
                        "latency": {"mean_ms": 1.2, "p95_ms": 1.2, "fps": 833.33},
                    }
                },
            }
            details = {"fake": []}

            summary_json, details_json, markdown = replay.save_replay_reports(summary, details, output_dir)

            self.assertTrue(summary_json.exists())
            self.assertTrue(details_json.exists())
            self.assertTrue(markdown.exists())
            self.assertIn("Saved Sample Replay", markdown.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
