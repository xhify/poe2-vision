import importlib.util
import sys
import unittest
from pathlib import Path


def _load_module():
    module_path = Path(__file__).resolve().parents[1] / "tools" / "tune_p1p2_color_thresholds.py"
    spec = importlib.util.spec_from_file_location("tune_p1p2_color_thresholds", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class P1P2ThresholdTuningTests(unittest.TestCase):
    def test_default_grid_contains_current_profile(self):
        tuner = _load_module()
        profiles = tuner.default_threshold_grid()
        ids = {tuner.profile_id(profile) for profile in profiles}

        self.assertIn("p1_15-45_40-255_80-255__p2_75-110_50-255_55-255", ids)

    def test_choose_best_prioritizes_both_hit_before_single_class_recall(self):
        tuner = _load_module()
        lower_single_class = {
            "name": "single-class",
            "both_hit_count": 0,
            "both_hit_rate": 0.0,
            "swap_count": 0,
            "swap_rate": 0.0,
            "classes": {
                "P1": {"tp": 10, "recall": 1.0},
                "P2": {"tp": 0, "recall": 0.0},
            },
        }
        better_pair = {
            "name": "paired",
            "both_hit_count": 1,
            "both_hit_rate": 0.1,
            "swap_count": 0,
            "swap_rate": 0.0,
            "classes": {
                "P1": {"tp": 1, "recall": 0.1},
                "P2": {"tp": 1, "recall": 0.1},
            },
        }
        lower_single_class["tuning_score"] = tuner.tuning_score(lower_single_class)
        better_pair["tuning_score"] = tuner.tuning_score(better_pair)

        self.assertEqual(tuner.choose_best([lower_single_class, better_pair])["name"], "paired")

    def test_render_markdown_includes_best_thresholds(self):
        tuner = _load_module()
        profile = tuner.ThresholdProfile(
            p1=tuner.HsvRange((15, 40, 80), (45, 255, 255)),
            p2=tuner.HsvRange((75, 50, 55), (110, 255, 255)),
        )
        result = {
            "name": tuner.profile_id(profile),
            "profile": {
                "p1": {"lower": profile.p1.lower, "upper": profile.p1.upper},
                "p2": {"lower": profile.p2.lower, "upper": profile.p2.upper},
            },
            "both_hit_count": 1,
            "both_hit_rate": 0.5,
            "swap_count": 0,
            "classes": {
                "P1": {"recall": 0.5},
                "P2": {"recall": 0.5},
            },
            "tuning_score": 12.0,
        }
        report = {
            "dataset_root": "dataset",
            "splits": ["valid"],
            "profile_count": 1,
            "best": result,
            "top": [result],
        }

        markdown = tuner.render_markdown(report)

        self.assertIn("# P1/P2 Color Threshold Tuning", markdown)
        self.assertIn("P1 HSV", markdown)
        self.assertIn("p1_15-45_40-255_80-255__p2_75-110_50-255_55-255", markdown)


if __name__ == "__main__":
    unittest.main()
