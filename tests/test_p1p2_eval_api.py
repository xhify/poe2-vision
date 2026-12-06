import importlib.util
import unittest
from pathlib import Path
from shutil import rmtree


def _load_module():
    module_path = Path(__file__).resolve().parents[1] / "tools" / "p1p2_eval_api.py"
    spec = importlib.util.spec_from_file_location("p1p2_eval_api", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class P1P2EvalApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp_root = Path(__file__).resolve().parents[1] / "tmp_test_p1p2_eval_api"
        if self.tmp_root.exists():
            rmtree(self.tmp_root)
        self.tmp_root.mkdir()

    def tearDown(self):
        if self.tmp_root.exists():
            rmtree(self.tmp_root)

    def test_describe_dataset_counts_available_splits(self):
        api = _load_module()
        dataset = self.tmp_root / "dataset"
        for split, image_count, label_count in (("train", 2, 1), ("valid", 1, 1)):
            (dataset / split / "images").mkdir(parents=True)
            (dataset / split / "labels").mkdir(parents=True)
            for index in range(image_count):
                (dataset / split / "images" / f"frame_{index}.jpg").write_bytes(b"image")
            for index in range(label_count):
                (dataset / split / "labels" / f"frame_{index}.txt").write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")

        result = api.describe_dataset(dataset)

        self.assertEqual(result["dataset_root"], str(dataset))
        self.assertTrue(result["exists"])
        self.assertEqual(result["splits"]["train"]["images"], 2)
        self.assertEqual(result["splits"]["train"]["labels"], 1)
        self.assertEqual(result["splits"]["valid"]["images"], 1)
        self.assertEqual(result["splits"]["test"]["images"], 0)

    def test_build_eval_args_normalizes_payload_defaults(self):
        api = _load_module()

        args = api.build_eval_args(
            {
                "datasetRoot": "yolo_dataset/POE2.v5i.yolov11",
                "splits": ["valid"],
                "detectors": ["color", "hybrid"],
                "distanceThreshold": "42",
                "templateThreshold": "0.61",
                "confidence": "0.37",
            }
        )

        self.assertEqual(args.dataset_root, Path("yolo_dataset/POE2.v5i.yolov11"))
        self.assertEqual(args.splits, ["valid"])
        self.assertEqual(args.detectors, ["color", "hybrid"])
        self.assertEqual(args.distance_threshold, 42.0)
        self.assertEqual(args.template_threshold, 0.61)
        self.assertEqual(args.confidence, 0.37)
        self.assertEqual(args.template_p1, Path("template_p1.png"))
        self.assertEqual(args.template_p2, Path("template_p2.png"))

    def test_build_eval_args_rejects_empty_detector_selection(self):
        api = _load_module()

        with self.assertRaises(ValueError):
            api.build_eval_args({"detectors": []})

    def test_build_eval_args_rejects_unknown_detector_selection(self):
        api = _load_module()

        with self.assertRaises(ValueError):
            api.build_eval_args({"detectors": ["color", "bogus"]})

    def test_resolve_image_path_rejects_project_external_paths(self):
        api = _load_module()

        with self.assertRaises(ValueError):
            api.resolve_project_file(Path("C:/Windows/win.ini"))


if __name__ == "__main__":
    unittest.main()
