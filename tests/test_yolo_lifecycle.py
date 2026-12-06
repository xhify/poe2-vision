import importlib
import json
import sys
import threading
import time
import types
import unittest
import tempfile
from pathlib import Path
from unittest import mock


def _install_platform_stubs():
    numpy_module = types.ModuleType("numpy")
    class _Matrix(list):
        def __mul__(self, other):
            return _Matrix([[cell * other for cell in row] for row in self])

        __rmul__ = __mul__

    numpy_module.array = lambda value, dtype=None: value
    numpy_module.eye = lambda size, dtype=None: _Matrix([[1 if i == j else 0 for j in range(size)] for i in range(size)])
    numpy_module.float32 = float
    numpy_module.ndarray = object
    numpy_module.uint8 = int
    numpy_module.ones = lambda shape, dtype=None: [[1] * shape[1] for _ in range(shape[0])]
    numpy_module.sqrt = lambda value: value ** 0.5
    sys.modules["numpy"] = numpy_module

    cv2_module = types.ModuleType("cv2")
    class _FakeImage:
        def __init__(self, shape):
            self.shape = shape

    cv2_module.imread = lambda _path: _FakeImage((10, 10, 3))
    cv2_module.cvtColor = lambda image, _code: image
    cv2_module.threshold = lambda image, _thresh, _maxval, _method: (None, image)
    cv2_module.imwrite = lambda _path, _image: True
    cv2_module.COLOR_BGR2GRAY = 0
    cv2_module.COLOR_BGRA2BGR = 1
    cv2_module.THRESH_BINARY = 2
    cv2_module.KalmanFilter = lambda *_args, **_kwargs: types.SimpleNamespace(
        transitionMatrix=None,
        measurementMatrix=None,
        processNoiseCov=None,
        measurementNoiseCov=None,
        errorCovPost=None,
        statePost=None,
        predict=lambda: [[0], [0], [0], [0]],
        correct=lambda _meas: [[0], [0], [0], [0]],
    )
    cv2_module.createCLAHE = lambda **_kwargs: types.SimpleNamespace(
        apply=lambda image: image
    )
    cv2_module.dnn = types.SimpleNamespace(NMSBoxes=lambda *_args, **_kwargs: [])
    sys.modules["cv2"] = cv2_module

    inputs_module = types.ModuleType("inputs")
    inputs_module.devices = types.SimpleNamespace(gamepads=[])

    class _DeviceManager:
        def __init__(self):
            self.gamepads = []

    inputs_module.DeviceManager = _DeviceManager
    sys.modules["inputs"] = inputs_module

    pygetwindow_module = types.ModuleType("pygetwindow")
    pygetwindow_module.getWindowsWithTitle = lambda _title: []
    pygetwindow_module.getAllWindows = lambda: []
    sys.modules["pygetwindow"] = pygetwindow_module

    vgamepad_module = types.ModuleType("vgamepad")

    class _Gamepad:
        def update(self):
            return None

        def left_joystick(self, **_kwargs):
            return None

        def left_trigger(self, **_kwargs):
            return None

        def right_trigger(self, **_kwargs):
            return None

        def press_button(self, *_args, **_kwargs):
            return None

        def release_button(self, *_args, **_kwargs):
            return None

    vgamepad_module.VX360Gamepad = _Gamepad
    vgamepad_module.XUSB_BUTTON = types.SimpleNamespace(
        XUSB_GAMEPAD_A=1,
        XUSB_GAMEPAD_B=2,
        XUSB_GAMEPAD_X=3,
        XUSB_GAMEPAD_Y=4,
        XUSB_GAMEPAD_START=5,
        XUSB_GAMEPAD_BACK=6,
        XUSB_GAMEPAD_LEFT_SHOULDER=7,
        XUSB_GAMEPAD_RIGHT_SHOULDER=8,
        XUSB_GAMEPAD_LEFT_THUMB=9,
        XUSB_GAMEPAD_RIGHT_THUMB=10,
        XUSB_GAMEPAD_DPAD_LEFT=11,
        XUSB_GAMEPAD_DPAD_RIGHT=12,
        XUSB_GAMEPAD_DPAD_UP=13,
        XUSB_GAMEPAD_DPAD_DOWN=14,
    )
    sys.modules["vgamepad"] = vgamepad_module

    class _MSSContext:
        monitors = [None, {"top": 0, "left": 0, "width": 1920, "height": 1080}]

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    mss_module = types.ModuleType("mss")
    mss_module.mss = lambda: _MSSContext()
    sys.modules["mss"] = mss_module

    overlay_module = types.ModuleType("overlay")

    class _GameOverlay:
        def __init__(self, *_args, **_kwargs):
            return None

        def start(self):
            return None

        def stop(self):
            return None

        def update_state(self, *_args, **_kwargs):
            return None

    overlay_module.GameOverlay = _GameOverlay
    sys.modules["overlay"] = overlay_module

    pil_module = types.ModuleType("PIL")
    image_module = types.ModuleType("PIL.Image")
    image_module.fromarray = lambda array: array
    imagetk_module = types.ModuleType("PIL.ImageTk")
    imagetk_module.PhotoImage = lambda image: image
    pil_module.Image = image_module
    pil_module.ImageTk = imagetk_module
    sys.modules["PIL"] = pil_module
    sys.modules["PIL.Image"] = image_module
    sys.modules["PIL.ImageTk"] = imagetk_module

    ctk_module = types.ModuleType("customtkinter")
    ctk_module.CTk = type("CTk", (), {})
    ctk_module.CTkFrame = type("CTkFrame", (), {})
    ctk_module.CTkLabel = type("CTkLabel", (), {})
    ctk_module.CTkButton = type("CTkButton", (), {})
    ctk_module.CTkScrollableFrame = type("CTkScrollableFrame", (), {})
    ctk_module.CTkComboBox = type("CTkComboBox", (), {})
    ctk_module.CTkSlider = type("CTkSlider", (), {})
    ctk_module.CTkSwitch = type("CTkSwitch", (), {})
    ctk_module.CTkTextbox = type("CTkTextbox", (), {})
    ctk_module.CTkCanvas = type("CTkCanvas", (), {})
    ctk_module.set_appearance_mode = lambda *_args, **_kwargs: None
    ctk_module.set_default_color_theme = lambda *_args, **_kwargs: None
    sys.modules["customtkinter"] = ctk_module


_install_platform_stubs()
auto_follow = importlib.import_module("auto_follow")
gui = importlib.import_module("gui")
settings_manager = importlib.import_module("settings_manager")
yolo_detector = importlib.import_module("yolo_detector")


class _SettingsStub:
    def __init__(self, values):
        self.values = values

    def get(self, key, default=None):
        return self.values.get(key, default)

    def set(self, key, value, auto_save=True):
        self.values[key] = value


class _BotStub:
    def __init__(self):
        self.config = None
        self.debug_enabled = None
        self.auto_save_failures = None
        self.overlay_enabled = None
        self.detection_mode_calls = []
        self.capture_backend_calls = []
        self.capture_target_calls = []

    def update_config(self, config):
        self.config = config

    def set_debug_enabled(self, enabled):
        self.debug_enabled = enabled

    def set_auto_save_failures(self, enabled):
        self.auto_save_failures = enabled

    def set_overlay_enabled(self, enabled):
        self.overlay_enabled = enabled

    def set_detection_mode(self, mode, model_path=None):
        self.detection_mode_calls.append((mode, model_path))

    def set_capture_backend(self, backend):
        self.capture_backend_calls.append(backend)

    def set_capture_target(self, target):
        self.capture_target_calls.append(target)


class _LogCapture:
    def __init__(self):
        self.messages = []

    def __call__(self, message):
        self.messages.append(message)


class _LabelStub:
    def __init__(self):
        self.configure_calls = []

    def configure(self, **kwargs):
        self.configure_calls.append(kwargs)


class _FrameStub:
    shape = (720, 1280, 3)
    dtype = "uint8"

    def __init__(self, payload=b"frame"):
        self.payload = payload

    def tobytes(self):
        return self.payload


class _CaptureBotStub:
    def __init__(self, frame):
        self.frame = frame
        self.state = auto_follow.BotState(
            running=True,
            detection_mode="yolo",
            active_capture_backend="dxcam",
            yolo_ready=True,
            has_capture=True,
        )

    def get_state(self):
        return self.state

    def get_last_frame(self):
        return self.frame


class _ReadyDetector:
    def __init__(self, model_path):
        self.model_path = model_path

    def is_ready(self):
        return True


class YoloLifecycleTests(unittest.TestCase):
    def test_default_settings_include_capture_backend(self):
        self.assertEqual(settings_manager.DEFAULT_SETTINGS["capture_backend"], "dxcam")

    def test_normalize_capture_backend_defaults_and_casefolds(self):
        self.assertEqual(auto_follow.normalize_capture_backend(None), "dxcam")
        self.assertEqual(auto_follow.normalize_capture_backend("MSS"), "mss")
        self.assertEqual(auto_follow.normalize_capture_backend("invalid"), "dxcam")

    def test_capture_thread_falls_back_to_mss_when_dxcam_unavailable(self):
        with mock.patch.object(auto_follow, "DXCAM_AVAILABLE", False, create=True):
            with mock.patch.object(auto_follow, "dxcam", None, create=True):
                capture = auto_follow.CaptureThread(
                    {"top": 0, "left": 0, "width": 1920, "height": 1080},
                    backend="dxcam",
                )

                ensured = capture._ensure_backend()

        self.assertTrue(ensured)
        self.assertEqual(capture._active_backend, "mss")
        self.assertIsNone(capture._camera)
        self.assertIsNotNone(capture._sct)

    def test_dxcam_grab_failure_releases_camera_and_falls_back_to_mss(self):
        stop_calls = []

        class _FakeDxcamCamera:
            def grab(self):
                raise RuntimeError("dxcam grab failed")

            def stop(self):
                stop_calls.append("stop")

        class _FakeDxcamModule:
            def create(self, **_kwargs):
                return _FakeDxcamCamera()

        class _FakeMSSContext:
            def __init__(self):
                self.grab_calls = []

            def grab(self, monitor):
                self.grab_calls.append(monitor)
                return types.SimpleNamespace(shape=(10, 10, 4))

            def close(self):
                return None

        fake_sct = _FakeMSSContext()

        with mock.patch.object(auto_follow, "DXCAM_AVAILABLE", True, create=True):
            with mock.patch.object(auto_follow, "dxcam", _FakeDxcamModule(), create=True):
                with mock.patch.object(auto_follow.mss, "mss", return_value=fake_sct):
                    capture = auto_follow.CaptureThread(
                        {"top": 0, "left": 0, "width": 1920, "height": 1080},
                        backend="dxcam",
                    )

                    frame = capture._grab_frame()

                    self.assertIsNone(frame)
                    self.assertEqual(stop_calls, ["stop"])
                    self.assertEqual(capture._active_backend, "mss")
                    self.assertIsNone(capture._camera)

                    ensured = capture._ensure_backend()

        self.assertTrue(ensured)
        self.assertIs(capture._sct, fake_sct)
        self.assertEqual(capture._active_backend, "mss")

    def test_dxcam_grab_uses_monitor_region(self):
        grab_regions = []

        class _FakeDxcamCamera:
            def grab(self, region=None):
                grab_regions.append(region)
                return types.SimpleNamespace(shape=(10, 10, 3))

            def stop(self):
                return None

        class _FakeDxcamModule:
            def create(self, **_kwargs):
                return _FakeDxcamCamera()

        monitor = {"top": 20, "left": 10, "width": 300, "height": 200}

        with mock.patch.object(auto_follow, "DXCAM_AVAILABLE", True, create=True):
            with mock.patch.object(auto_follow, "dxcam", _FakeDxcamModule(), create=True):
                with mock.patch.object(auto_follow.cv2, "COLOR_RGB2BGR", 99, create=True):
                    capture = auto_follow.CaptureThread(monitor, backend="dxcam")

                    frame = capture._grab_frame()

        self.assertIsNotNone(frame)
        self.assertEqual(grab_regions, [(10, 20, 310, 220)])

    def test_capture_thread_initializes_mss_on_capture_thread(self):
        main_thread_id = threading.get_ident()
        constructor_threads = []

        class _FakeMSSContext:
            def grab(self, monitor):
                return types.SimpleNamespace(shape=(10, 10, 4))

            def close(self):
                return None

        def fake_mss_ctor():
            constructor_threads.append(threading.get_ident())
            if threading.get_ident() == main_thread_id:
                raise AssertionError("mss initialized on caller thread")
            return _FakeMSSContext()

        with mock.patch.object(auto_follow, "DXCAM_AVAILABLE", False, create=True):
            with mock.patch.object(auto_follow, "dxcam", None, create=True):
                with mock.patch.object(auto_follow.mss, "mss", side_effect=fake_mss_ctor):
                    capture = auto_follow.CaptureThread(
                        {"top": 0, "left": 0, "width": 1920, "height": 1080},
                        backend="dxcam",
                    )

                    started = capture.start()
                    time.sleep(0.05)
                    capture.stop()

        self.assertTrue(started)
        self.assertEqual(len(constructor_threads), 1)
        self.assertNotEqual(constructor_threads[0], main_thread_id)

    def test_capture_thread_timeout_does_not_abort_delayed_success(self):
        original_timeout = auto_follow.CaptureThread.STARTUP_TIMEOUT_SEC

        def slow_success(self):
            time.sleep(0.05)
            self._active_backend = "mss"
            return True

        capture = auto_follow.CaptureThread(
            {"top": 0, "left": 0, "width": 1920, "height": 1080},
            backend="dxcam",
        )

        try:
            auto_follow.CaptureThread.STARTUP_TIMEOUT_SEC = 0.01
            with mock.patch.object(auto_follow.CaptureThread, "_ensure_backend", slow_success):
                started = capture.start()
                time.sleep(0.08)

            self.assertTrue(started)
            self.assertTrue(capture._startup_ok)
            self.assertTrue(capture.thread is not None)
        finally:
            auto_follow.CaptureThread.STARTUP_TIMEOUT_SEC = original_timeout
            capture.stop()

    def test_real_follower_bot_applies_capture_backend_to_running_thread(self):
        class _FakeCaptureThread:
            def __init__(self, *_args, **_kwargs):
                self.backend = _kwargs.get("backend")
                self.log_callback = _kwargs.get("log_callback")
                self._active_backend = "mss"
                self.set_backend_calls = []
                self.started = False
                self.running = True

            def set_backend(self, backend):
                self.set_backend_calls.append(backend)
                self.backend = backend
                self._active_backend = backend

            def start(self):
                self.started = True

            def stop(self):
                self.running = False

            def get_last_frame(self):
                return None

            def get_frame(self):
                return None

        bot = auto_follow.FollowerBot()
        try:
            bot.capture_thread = _FakeCaptureThread(backend="dxcam", log_callback=bot._log)

            state = bot.get_state()
            self.assertEqual(state.active_capture_backend, "mss")

            bot.set_capture_backend("mss")

            self.assertEqual(bot.capture_backend, "mss")
            self.assertEqual(bot.active_capture_backend, "mss")
            self.assertEqual(bot.capture_thread.set_backend_calls, ["mss"])
            self.assertEqual(bot.get_state().active_capture_backend, "mss")

            bot.set_capture_backend("invalid")

            self.assertEqual(bot.capture_backend, "dxcam")
            self.assertEqual(bot.active_capture_backend, "dxcam")
            self.assertEqual(bot.capture_thread.set_backend_calls, ["mss", "dxcam"])
            self.assertEqual(bot.get_state().active_capture_backend, "dxcam")
        finally:
            bot.stop()

    def test_real_follower_bot_tracks_capture_backend_state(self):
        bot = auto_follow.FollowerBot()
        try:
            self.assertEqual(bot.get_state().active_capture_backend, "mss")

            bot.set_capture_backend("mss")
            self.assertEqual(bot.get_state().active_capture_backend, "mss")

            bot.set_capture_backend("not-a-real-backend")
            state = bot.get_state()
            self.assertEqual(state.active_capture_backend, "dxcam")
            self.assertEqual(bot.capture_backend, "dxcam")
        finally:
            bot.stop()

    def test_follower_bot_does_not_report_running_when_capture_start_fails(self):
        log_messages = []

        class _FailingCaptureThread:
            def __init__(self, monitor, backend="dxcam", log_callback=None):
                self.monitor = monitor
                self.backend = backend
                self.log_callback = log_callback
                self._active_backend = "mss"
                self.running = False
                self.start_calls = 0
                self.stop_calls = 0

            def start(self):
                self.start_calls += 1
                return False

            def stop(self):
                self.stop_calls += 1
                self.running = False

        bot = auto_follow.FollowerBot()
        bot.on_log(log_messages.append)
        try:
            with mock.patch.object(auto_follow, "CaptureThread", _FailingCaptureThread):
                with mock.patch.object(auto_follow.FollowerBot, "_setup_monitor", return_value=True):
                    bot.monitor = {"top": 0, "left": 0, "width": 100, "height": 100}
                    bot.start()

            self.assertFalse(bot.running)
            self.assertIsNone(bot.thread)
            self.assertIsNone(bot.capture_thread)
            self.assertFalse(bot.get_state().running)
            self.assertTrue(
                any("截图初始化失败" in message for message in log_messages),
                log_messages,
            )
        finally:
            bot.stop()

    def test_follower_bot_does_not_fallback_to_primary_monitor_when_game_missing(self):
        log_messages = []

        bot = auto_follow.FollowerBot()
        bot.on_log(log_messages.append)
        try:
            self.assertIsNone(bot.monitor)

            bot.start()

            self.assertFalse(bot.running)
            self.assertIsNone(bot.thread)
            self.assertIsNone(bot.capture_thread)
            self.assertTrue(
                any("游戏窗口未找到" in message for message in log_messages),
                log_messages,
            )
        finally:
            bot.stop()

    def test_format_status_log_includes_capture_and_detect_timings(self):
        bot = auto_follow.FollowerBot.__new__(auto_follow.FollowerBot)

        log_line = auto_follow.FollowerBot._format_status_log(
            bot,
            active_backend="dxcam",
            capture_ms=4.2,
            detect_ms=12.6,
            p1_conf=0.47,
            p2_conf=0.00,
        )

        self.assertIn("截图:DXCAM", log_line)
        self.assertIn("Capture:4.2ms", log_line)
        self.assertIn("Detect:12.6ms", log_line)
        self.assertIn("P1:0.47", log_line)
        self.assertIn("P2:0.00", log_line)

    def test_apply_settings_restores_saved_yolo_model_path(self):
        app = gui.App.__new__(gui.App)
        app.settings = _SettingsStub(
            {
                "follow_distance": 150,
                "smooth_factor": 0.15,
                "random_noise": 3000,
                "threshold": 150,
                "override_threshold": 3000,
                "override_cooldown": 1.5,
                "override_blend": 0.5,
                "debug_enabled": False,
                "auto_save_failures": True,
                "overlay_enabled": False,
                "detection_mode": "yolo",
                "yolo_model_path": "runs/custom/weights/best.pt",
                "capture_backend": "dxcam",
                "capture_target": "auto",
            }
        )
        app.bot = _BotStub()

        gui.App._apply_settings_to_bot(app)

        self.assertEqual(
            app.bot.detection_mode_calls,
            [("yolo", "runs/custom/weights/best.pt")],
        )
        self.assertEqual(app.bot.capture_backend_calls, ["dxcam"])
        self.assertEqual(app.bot.capture_target_calls, ["auto"])

    def test_capture_backend_change_updates_bot_settings_and_logs(self):
        app = gui.App.__new__(gui.App)
        app.settings = _SettingsStub({"capture_backend": "dxcam"})
        app.bot = _BotStub()
        app._append_log = _LogCapture()

        gui.App._on_capture_backend_change(app, "mss")

        self.assertEqual(app.bot.capture_backend_calls, ["mss"])
        self.assertEqual(app.settings.values["capture_backend"], "mss")
        self.assertTrue(
            any("mss" in message.lower() for message in app._append_log.messages),
            app._append_log.messages,
        )

    def test_capture_target_change_updates_bot_settings_and_logs(self):
        app = gui.App.__new__(gui.App)
        app.settings = _SettingsStub({"capture_target": "auto"})
        app.bot = _BotStub()
        app._append_log = _LogCapture()
        app.capture_target_options = {
            "显示器 1: 1920x1080+0+0": "monitor:1",
        }

        gui.App._on_capture_target_change(app, "显示器 1: 1920x1080+0+0")

        self.assertEqual(app.bot.capture_target_calls, ["monitor:1"])
        self.assertEqual(app.settings.values["capture_target"], "monitor:1")
        self.assertTrue(
            any("显示器 1" in message for message in app._append_log.messages),
            app._append_log.messages,
        )

    def test_apply_settings_restores_saved_capture_target(self):
        app = gui.App.__new__(gui.App)
        app.settings = _SettingsStub(
            {
                "follow_distance": 150,
                "smooth_factor": 0.15,
                "random_noise": 3000,
                "threshold": 150,
                "override_threshold": 3000,
                "override_cooldown": 1.5,
                "override_blend": 0.5,
                "debug_enabled": False,
                "auto_save_failures": True,
                "overlay_enabled": False,
                "detection_mode": "color",
                "capture_backend": "dxcam",
                "capture_target": "monitor:1",
            }
        )
        app.bot = _BotStub()

        gui.App._apply_settings_to_bot(app)

        self.assertEqual(app.bot.capture_target_calls, ["monitor:1"])

    def test_gui_yolo_capture_writes_metadata_sidecar(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            app = gui.App.__new__(gui.App)
            app.yolo_base = tmpdir
            app.timed_capture_count = 0
            app.bot = _CaptureBotStub(_FrameStub())
            app.settings = _SettingsStub(
                {
                    "capture_target": "monitor:1",
                    "timed_capture_interval": 2.0,
                    "yolo_model_path": "runs/custom/weights/best.pt",
                }
            )
            app.lbl_capture_count = _LabelStub()
            app._append_log = _LogCapture()

            def fake_imwrite(path, _frame):
                Path(path).parent.mkdir(parents=True, exist_ok=True)
                Path(path).write_bytes(b"png")
                return True

            with mock.patch.object(gui.cv2, "imwrite", side_effect=fake_imwrite):
                gui.App._save_yolo_frame(app, prefix="auto")

            metadata_files = list((Path(tmpdir) / "images" / "source").glob("*.json"))
            self.assertEqual(len(metadata_files), 1)

            metadata = json.loads(metadata_files[0].read_text(encoding="utf-8"))
            self.assertEqual(metadata["source"]["kind"], "yolo_capture")
            self.assertEqual(metadata["source"]["prefix"], "auto")
            self.assertEqual(metadata["capture"]["target"], "monitor:1")
            self.assertEqual(metadata["capture"]["backend"], "dxcam")
            self.assertEqual(metadata["detection"]["mode"], "yolo")
            self.assertEqual(metadata["detection"]["model_path"], "runs/custom/weights/best.pt")
            self.assertEqual(metadata["frame"]["shape"], [720, 1280, 3])

    def test_gui_timed_capture_skips_duplicate_frames(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            app = gui.App.__new__(gui.App)
            app.yolo_base = tmpdir
            app.timed_capture_count = 0
            app.bot = _CaptureBotStub(_FrameStub(b"same-frame"))
            app.settings = _SettingsStub(
                {
                    "capture_target": "monitor:1",
                    "timed_capture_interval": 2.0,
                    "yolo_model_path": "Default",
                }
            )
            app.lbl_capture_count = _LabelStub()
            app._append_log = _LogCapture()

            writes = []

            def fake_imwrite(path, _frame):
                writes.append(path)
                Path(path).parent.mkdir(parents=True, exist_ok=True)
                Path(path).write_bytes(b"png")
                return True

            with mock.patch.object(gui.cv2, "imwrite", side_effect=fake_imwrite):
                gui.App._save_yolo_frame(app, prefix="auto")
                gui.App._save_yolo_frame(app, prefix="auto")

            self.assertEqual(len(writes), 1)
            self.assertEqual(app.timed_capture_count, 1)
            self.assertTrue(
                any("Skipped duplicate" in message for message in app._append_log.messages),
                app._append_log.messages,
            )

    def test_detection_failure_save_writes_metadata_sidecar(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            bot = auto_follow.FollowerBot()
            try:
                bot._failure_save_dir = tmpdir
                bot.detection_mode = "color"
                bot.capture_target = "monitor:1"
                bot.active_capture_backend = "mss"

                def fake_imwrite(path, _frame):
                    Path(path).parent.mkdir(parents=True, exist_ok=True)
                    Path(path).write_bytes(b"png")
                    return True

                with mock.patch.object(auto_follow.cv2, "imwrite", side_effect=fake_imwrite):
                    result = bot._save_detection_failure(
                        _FrameStub(),
                        lost_who=["P1"],
                        p1_conf=0.12,
                        p2_conf=0.91,
                        p1_detected=False,
                        p2_detected=True,
                    )

                self.assertTrue(result.saved)
                metadata_files = list(Path(tmpdir).glob("*.json"))
                self.assertEqual(len(metadata_files), 1)

                metadata = json.loads(metadata_files[0].read_text(encoding="utf-8"))
                self.assertEqual(metadata["source"]["kind"], "detection_failure")
                self.assertEqual(metadata["failure"]["lost_players"], ["P1"])
                self.assertEqual(metadata["capture"]["target"], "monitor:1")
                self.assertEqual(metadata["capture"]["backend"], "mss")
                self.assertEqual(metadata["detection"]["mode"], "color")
                self.assertEqual(metadata["detection"]["p1_confidence"], 0.12)
                self.assertEqual(metadata["detection"]["p2_detected"], True)
            finally:
                bot.stop()

    def test_setup_monitor_uses_selected_monitor_target(self):
        bot = auto_follow.FollowerBot()
        try:
            bot.set_capture_target("monitor:1")

            self.assertTrue(bot._setup_monitor())

            self.assertEqual(bot.monitor, {"top": 0, "left": 0, "width": 1920, "height": 1080})
        finally:
            bot.stop()

    def test_setup_monitor_uses_selected_window_target(self):
        fake_window = types.SimpleNamespace(
            title="Remote Game",
            left=100,
            top=200,
            width=1280,
            height=720,
        )
        with mock.patch.object(auto_follow.gw, "getWindowsWithTitle", return_value=[fake_window]):
            bot = auto_follow.FollowerBot()
            try:
                bot.set_capture_target("window:Remote Game")

                self.assertTrue(bot._setup_monitor())

                self.assertEqual(
                    bot.monitor,
                    {"top": 240, "left": 108, "width": 1264, "height": 672},
                )
            finally:
                bot.stop()

    def test_stale_yolo_load_is_ignored(self):
        bot = auto_follow.FollowerBot.__new__(auto_follow.FollowerBot)
        bot._yolo_lock = threading.RLock()
        bot._yolo_request_id = 2
        bot._yolo_loading_model_path = "runs/new/weights/best.pt"
        bot._requested_yolo_model_path = "runs/new/weights/best.pt"
        bot.yolo_detector = None
        bot.detection_mode = "color"

        applied = auto_follow.FollowerBot._finish_yolo_load(
            bot,
            _ReadyDetector("runs/old/weights/best.pt"),
            "runs/old/weights/best.pt",
            request_id=1,
        )

        self.assertFalse(applied)
        self.assertIsNone(bot.yolo_detector)
        self.assertEqual(bot.detection_mode, "color")
        self.assertEqual(bot._yolo_loading_model_path, "runs/new/weights/best.pt")

    def test_create_detector_prefers_onnx_when_available(self):
        pt_path = Path("runs/custom/weights/best.pt")
        onnx_path = pt_path.with_suffix(".onnx")

        fake_module = types.ModuleType("onnx_detector")

        class FakeOnnxDetector:
            def __init__(self, model_path):
                self.model_path = str(model_path)

            def is_ready(self):
                return True

        fake_module.OnnxDetector = FakeOnnxDetector

        def fake_exists(path_obj):
            return str(path_obj) == str(onnx_path)

        with mock.patch.dict(sys.modules, {"onnx_detector": fake_module}):
            with mock.patch.object(yolo_detector.Path, "exists", fake_exists):
                with mock.patch.object(
                    yolo_detector,
                    "YoloDetector",
                    side_effect=AssertionError("should not fall back to PyTorch"),
                ):
                    detector = yolo_detector.create_detector(str(pt_path))

        self.assertIsInstance(detector, FakeOnnxDetector)
        self.assertEqual(detector.model_path, str(onnx_path))


if __name__ == "__main__":
    unittest.main()
