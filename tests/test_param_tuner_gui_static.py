import unittest
from pathlib import Path


class ParamTunerGuiStaticTests(unittest.TestCase):
    def test_image_tuner_auto_updates_without_screen_capture(self):
        source = (Path(__file__).resolve().parents[1] / "tools" / "param_tuner_gui.py").read_text(
            encoding="utf-8"
        )

        self.assertNotIn("import mss", source)
        self.assertNotIn("pygetwindow", source)
        self.assertIn("def _schedule_auto_detection", source)
        self.assertIn("def _set_auto_update_enabled", source)

    def test_panel_images_are_resized_from_widget_size(self):
        source = (Path(__file__).resolve().parents[1] / "tools" / "param_tuner_gui.py").read_text(
            encoding="utf-8"
        )

        self.assertIn("def _on_panel_resize", source)
        self.assertIn("panel.winfo_width()", source)
        self.assertIn("self._panel_images", source)
        self.assertNotIn("420 / max(1, w)", source)


if __name__ == "__main__":
    unittest.main()
