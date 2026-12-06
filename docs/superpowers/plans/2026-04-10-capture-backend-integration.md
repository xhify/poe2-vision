# Capture Backend Integration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将 `dxcam/mss` 双截图后端、运行时切换和自动回退能力完整接入当前 `master`，并保持现有 `BotState` / GUI 重构不被破坏。

**Architecture:** 通过在 `CaptureThread` 内部引入“首选后端 + 实际后端 + 生命周期切换”结构实现双后端支持，由 `FollowerBot` 管理首选值和对外状态，由 GUI 负责设置下发与日志提示。测试继续沿用 `tests/test_yolo_lifecycle.py` 的平台 stub 模式，避免依赖真实桌面截图环境。

**Tech Stack:** Python 3.11, CustomTkinter, `mss`, `dxcam`, `unittest`, `unittest.mock`

---

### Task 1: 建立设置与状态契约

**Files:**
- Modify: `F:\poe_tools\poe2-vision\tests\test_yolo_lifecycle.py`
- Modify: `F:\poe_tools\poe2-vision\settings_manager.py`
- Modify: `F:\poe_tools\poe2-vision\bot_state.py`
- Modify: `F:\poe_tools\poe2-vision\gui.py`

- [ ] **Step 1: 在 `tests/test_yolo_lifecycle.py` 中先写失败测试**

```python
class _BotStub:
    def __init__(self):
        self.config = None
        self.debug_enabled = None
        self.auto_save_failures = None
        self.overlay_enabled = None
        self.detection_mode_calls = []
        self.capture_backend_calls = []

    def update_config(self, config):
        self.config = config

    def set_capture_backend(self, backend):
        self.capture_backend_calls.append(backend)

    def set_debug_enabled(self, enabled):
        self.debug_enabled = enabled

    def set_auto_save_failures(self, enabled):
        self.auto_save_failures = enabled

    def set_overlay_enabled(self, enabled):
        self.overlay_enabled = enabled

    def set_detection_mode(self, mode, model_path=None):
        self.detection_mode_calls.append((mode, model_path))


class YoloLifecycleTests(unittest.TestCase):
    def test_default_settings_include_capture_backend(self):
        self.assertEqual(
            importlib.import_module("settings_manager").DEFAULT_SETTINGS["capture_backend"],
            "dxcam",
        )

    def test_apply_settings_restores_saved_capture_backend(self):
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
                "capture_backend": "mss",
                "detection_mode": "color",
            }
        )
        app.bot = _BotStub()

        gui.App._apply_settings_to_bot(app)

        self.assertEqual(app.bot.capture_backend_calls, ["mss"])
```

- [ ] **Step 2: 运行测试确认按预期失败**

Run: `python -m unittest tests.test_yolo_lifecycle.YoloLifecycleTests.test_default_settings_include_capture_backend tests.test_yolo_lifecycle.YoloLifecycleTests.test_apply_settings_restores_saved_capture_backend -v`  
Expected: `test_default_settings_include_capture_backend` 因缺少 `capture_backend` 失败，`test_apply_settings_restores_saved_capture_backend` 因 `set_capture_backend` 未被调用失败。

- [ ] **Step 3: 以最小改动实现设置与状态契约**

```python
# settings_manager.py
DEFAULT_SETTINGS = {
    "threshold": 150,
    "follow_distance": 150,
    "smooth_factor": 0.15,
    "random_noise": 3000,
    "override_threshold": 3000,
    "override_cooldown": 1.5,
    "override_blend": 0.5,
    "controller_index": 0,
    "overlay_enabled": False,
    "debug_enabled": False,
    "auto_save_failures": True,
    "capture_backend": "dxcam",
}


# bot_state.py
@dataclass(frozen=True)
class BotState:
    running: bool = False
    detection_mode: str = "color"
    gamepad_connected: bool = False
    yolo_ready: bool = False
    has_capture: bool = False
    override_active: bool = False
    active_capture_backend: str = "mss"


class BotController(Protocol):
    def start(self, controller_index: Optional[int] = None) -> None: ...
    def stop(self) -> None: ...
    def get_state(self) -> BotState: ...
    def get_last_frame(self) -> Optional[np.ndarray]: ...
    def update_config(self, config: BotConfig) -> None: ...
    def set_detection_mode(self, mode: str, model_path: Optional[str] = None) -> bool: ...
    def set_capture_backend(self, backend: str) -> None: ...
    def set_overlay_enabled(self, enabled: bool) -> None: ...
    def set_debug_enabled(self, enabled: bool) -> None: ...
    def set_auto_save_failures(self, enabled: bool) -> None: ...


# gui.py
def _apply_settings_to_bot(self):
    from bot_state import BotConfig

    config = BotConfig(
        follow_distance=self.settings.get("follow_distance", 150),
        smooth_factor=self.settings.get("smooth_factor", 0.15),
        random_noise=self.settings.get("random_noise", 3000),
        threshold=self.settings.get("threshold", 150),
        override_threshold=self.settings.get("override_threshold", 3000),
        override_cooldown=self.settings.get("override_cooldown", 1.5),
        override_blend=self.settings.get("override_blend", 0.5),
    )
    self.bot.update_config(config=config)
    self.bot.set_capture_backend(self.settings.get("capture_backend", "dxcam"))
    self.bot.set_debug_enabled(self.settings.get("debug_enabled", False))
    self.bot.set_auto_save_failures(self.settings.get("auto_save_failures", True))
    self.bot.set_overlay_enabled(self.settings.get("overlay_enabled", False))
    detection_mode = self.settings.get("detection_mode", "color")
    model_path = None
    if detection_mode == "yolo":
        saved_model = self.settings.get("yolo_model_path", "Default")
        if saved_model and saved_model != "Default":
            model_path = saved_model
    self.bot.set_detection_mode(detection_mode, model_path)
```

- [ ] **Step 4: 重新运行测试确认通过**

Run: `python -m unittest tests.test_yolo_lifecycle.YoloLifecycleTests.test_default_settings_include_capture_backend tests.test_yolo_lifecycle.YoloLifecycleTests.test_apply_settings_restores_saved_capture_backend -v`  
Expected: 2 tests `OK`.

- [ ] **Step 5: 提交这一组契约改动**

```bash
git add tests/test_yolo_lifecycle.py settings_manager.py bot_state.py gui.py
git commit -m "test: cover capture backend settings contract"
```

### Task 2: 为 CaptureThread 加入双后端初始化与回退

**Files:**
- Modify: `F:\poe_tools\poe2-vision\tests\test_yolo_lifecycle.py`
- Modify: `F:\poe_tools\poe2-vision\auto_follow.py`

- [ ] **Step 1: 先为后端规范化和 `dxcam -> mss` 回退写失败测试**

```python
class YoloLifecycleTests(unittest.TestCase):
    def test_normalize_capture_backend_invalid_defaults_to_dxcam(self):
        self.assertEqual(auto_follow.normalize_capture_backend(None), "dxcam")
        self.assertEqual(auto_follow.normalize_capture_backend("MSS"), "mss")
        self.assertEqual(auto_follow.normalize_capture_backend("invalid"), "dxcam")

    def test_capture_thread_falls_back_to_mss_when_dxcam_unavailable(self):
        capture = auto_follow.CaptureThread(
            {"top": 0, "left": 0, "width": 1920, "height": 1080},
            backend="dxcam",
            log_callback=None,
        )

        with mock.patch.object(auto_follow, "DXCAM_AVAILABLE", False):
            ok = capture._ensure_backend()

        self.assertTrue(ok)
        self.assertEqual(capture._active_backend, "mss")
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m unittest tests.test_yolo_lifecycle.YoloLifecycleTests.test_normalize_capture_backend_invalid_defaults_to_dxcam tests.test_yolo_lifecycle.YoloLifecycleTests.test_capture_thread_falls_back_to_mss_when_dxcam_unavailable -v`  
Expected: 因 `normalize_capture_backend` 不存在、`CaptureThread.__init__()` 不接受 `backend` 参数而失败。

- [ ] **Step 3: 在 `auto_follow.py` 中实现最小双后端生命周期**

```python
try:
    import dxcam
    DXCAM_AVAILABLE = True
except ImportError:
    dxcam = None
    DXCAM_AVAILABLE = False


def normalize_capture_backend(backend):
    value = (backend or "dxcam").lower()
    return value if value in ("dxcam", "mss") else "dxcam"


class CaptureThread:
    def __init__(self, monitor, backend="dxcam", log_callback=None):
        self.monitor = monitor
        self.backend = normalize_capture_backend(backend)
        self.log_callback = log_callback
        self.running = False
        self.thread = None
        self.frame_queue = queue.Queue(maxsize=2)
        self._last_frame = None
        self._camera = None
        self._sct = None
        self._active_backend = None

    def _log(self, message):
        if self.log_callback:
            self.log_callback(message)

    def _close_backend(self):
        if self._camera is not None:
            try:
                self._camera.stop()
            except Exception:
                pass
            self._camera = None
        if self._sct is not None:
            try:
                self._sct.close()
            except Exception:
                pass
            self._sct = None

    def _init_dxcam(self):
        if not DXCAM_AVAILABLE:
            return False
        left = int(self.monitor["left"])
        top = int(self.monitor["top"])
        region = (
            left,
            top,
            left + int(self.monitor["width"]),
            top + int(self.monitor["height"]),
        )
        self._camera = dxcam.create(output_color="RGB")
        self._camera.start(region=region, target_fps=60, video_mode=True)
        self._active_backend = "dxcam"
        return True

    def _init_mss(self):
        self._sct = mss.mss()
        self._active_backend = "mss"
        return True

    def _ensure_backend(self):
        if self._active_backend == "dxcam" and self._camera is not None:
            return True
        if self._active_backend == "mss" and self._sct is not None:
            return True

        self._close_backend()
        preferred = normalize_capture_backend(self.backend)
        if preferred == "dxcam":
            try:
                if self._init_dxcam():
                    return True
            except Exception:
                self._close_backend()
        return self._init_mss()

    def _grab_frame(self):
        if self._active_backend == "dxcam" and self._camera is not None:
            frame = self._camera.get_latest_frame()
            if frame is None:
                return None
            return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        if self._active_backend == "mss" and self._sct is not None:
            screenshot = self._sct.grab(self.monitor)
            img = np.array(screenshot)
            if img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            return img
        return None
```

- [ ] **Step 4: 重新运行测试确认通过**

Run: `python -m unittest tests.test_yolo_lifecycle.YoloLifecycleTests.test_normalize_capture_backend_invalid_defaults_to_dxcam tests.test_yolo_lifecycle.YoloLifecycleTests.test_capture_thread_falls_back_to_mss_when_dxcam_unavailable -v`  
Expected: 2 tests `OK`.

- [ ] **Step 5: 提交双后端初始化与回退能力**

```bash
git add tests/test_yolo_lifecycle.py auto_follow.py
git commit -m "feat: add capture thread backend fallback"
```

### Task 3: 将首选后端与实际后端接入 FollowerBot

**Files:**
- Modify: `F:\poe_tools\poe2-vision\tests\test_yolo_lifecycle.py`
- Modify: `F:\poe_tools\poe2-vision\auto_follow.py`

- [ ] **Step 1: 先写 FollowerBot 状态与运行时切换的失败测试**

```python
class _CaptureThreadStub:
    def __init__(self):
        self.backend = "dxcam"
        self._active_backend = "mss"
        self.switch_calls = []
        self.running = True

    def set_backend(self, backend):
        self.backend = backend
        self.switch_calls.append(backend)


class YoloLifecycleTests(unittest.TestCase):
    def test_get_state_exposes_active_capture_backend(self):
        bot = auto_follow.FollowerBot.__new__(auto_follow.FollowerBot)
        bot.running = True
        bot.detection_mode = "color"
        bot._override_cooldown = 0
        bot._yolo_lock = threading.RLock()
        bot.yolo_detector = None
        bot.capture_thread = _CaptureThreadStub()
        bot.active_capture_backend = "mss"
        bot.is_gamepad_connected = lambda: True

        state = auto_follow.FollowerBot.get_state(bot)

        self.assertEqual(state.active_capture_backend, "mss")

    def test_set_capture_backend_updates_running_capture_thread(self):
        bot = auto_follow.FollowerBot.__new__(auto_follow.FollowerBot)
        bot.capture_backend = "dxcam"
        bot.active_capture_backend = "dxcam"
        bot.capture_thread = _CaptureThreadStub()

        auto_follow.FollowerBot.set_capture_backend(bot, "mss")

        self.assertEqual(bot.capture_backend, "mss")
        self.assertEqual(bot.capture_thread.switch_calls, ["mss"])
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m unittest tests.test_yolo_lifecycle.YoloLifecycleTests.test_get_state_exposes_active_capture_backend tests.test_yolo_lifecycle.YoloLifecycleTests.test_set_capture_backend_updates_running_capture_thread -v`  
Expected: `BotState` 中缺少 `active_capture_backend` 值或 `FollowerBot.set_capture_backend()` 不存在而失败。

- [ ] **Step 3: 在 `auto_follow.py` 中接入 FollowerBot 状态与切换逻辑**

```python
class CaptureThread:
    def set_backend(self, backend):
        self.backend = normalize_capture_backend(backend)
        self._active_backend = None


class FollowerBot:
    def __init__(self):
        # ...
        self.capture_backend = "dxcam"
        self.active_capture_backend = "mss"
        # ...

    def get_state(self) -> BotState:
        active_backend = self.active_capture_backend
        if self.capture_thread and getattr(self.capture_thread, "_active_backend", None):
            active_backend = self.capture_thread._active_backend
        return BotState(
            running=self.running,
            detection_mode=self.detection_mode,
            gamepad_connected=self.is_gamepad_connected(),
            yolo_ready=self._yolo_is_ready(),
            has_capture=self.capture_thread is not None and self.capture_thread.running if self.capture_thread else False,
            override_active=self._override_cooldown > 0,
            active_capture_backend=active_backend,
        )

    def set_capture_backend(self, backend):
        normalized = normalize_capture_backend(backend)
        self.capture_backend = normalized
        if self.capture_thread:
            self.capture_thread.set_backend(normalized)
            self.active_capture_backend = getattr(self.capture_thread, "_active_backend", None) or normalized
        else:
            self.active_capture_backend = normalized

    def start(self, controller_index=None):
        if not self.running:
            self.running = True
            # ...
            if self.monitor:
                self.capture_thread = CaptureThread(
                    self.monitor,
                    backend=self.capture_backend,
                    log_callback=self._log,
                )
                self.capture_thread.start()
                self.active_capture_backend = self.capture_backend
            # ...

    def _loop(self):
        # ...
        if self.capture_thread and getattr(self.capture_thread, "_active_backend", None):
            self.active_capture_backend = self.capture_thread._active_backend
        # ...
        if self.gui_callback:
            log_msg = None
            if fps_counter % 30 == 0:
                log_msg = (
                    f"截图:{self.active_capture_backend.upper()} | "
                    f"Detect:{t_detect*1000:.1f}ms | P1:{p1_conf:.2f} P2:{p2_conf:.2f}"
                )
```

- [ ] **Step 4: 重新运行测试确认通过**

Run: `python -m unittest tests.test_yolo_lifecycle.YoloLifecycleTests.test_get_state_exposes_active_capture_backend tests.test_yolo_lifecycle.YoloLifecycleTests.test_set_capture_backend_updates_running_capture_thread -v`  
Expected: 2 tests `OK`.

- [ ] **Step 5: 提交 FollowerBot 后端状态与切换逻辑**

```bash
git add tests/test_yolo_lifecycle.py auto_follow.py
git commit -m "feat: wire capture backend state through bot"
```

### Task 4: 在 GUI 中暴露后端切换入口

**Files:**
- Modify: `F:\poe_tools\poe2-vision\tests\test_yolo_lifecycle.py`
- Modify: `F:\poe_tools\poe2-vision\gui.py`

- [ ] **Step 1: 先写 GUI 运行时切换的失败测试**

```python
class _SettingsRecorder:
    def __init__(self):
        self.values = {}

    def set(self, key, value, auto_save=True):
        self.values[key] = value

    def get(self, key, default=None):
        return self.values.get(key, default)


class YoloLifecycleTests(unittest.TestCase):
    def test_capture_backend_change_updates_bot_settings_and_log(self):
        app = gui.App.__new__(gui.App)
        app.bot = _BotStub()
        app.settings = _SettingsRecorder()
        messages = []
        app._append_log = messages.append

        gui.App._on_capture_backend_change(app, "mss")

        self.assertEqual(app.bot.capture_backend_calls, ["mss"])
        self.assertEqual(app.settings.values["capture_backend"], "mss")
        self.assertIn("截图后端切换为: MSS", messages[-1])
```

- [ ] **Step 2: 运行测试确认失败**

Run: `python -m unittest tests.test_yolo_lifecycle.YoloLifecycleTests.test_capture_backend_change_updates_bot_settings_and_log -v`  
Expected: 因 `_on_capture_backend_change()` 不存在而失败。

- [ ] **Step 3: 在 `gui.py` 中加入控件、回调与状态展示**

```python
# 在 __init__ 中的设置面板区域加入
self.lbl_capture_backend = ctk.CTkLabel(
    self.frame_settings,
    text="截图后端 (Capture Backend):",
    font=Fonts.BODY,
)
self.lbl_capture_backend.grid(row=26, column=0, padx=10, pady=(10, 0), sticky="w")

self.combo_capture_backend = ctk.CTkComboBox(
    self.frame_settings,
    values=["dxcam", "mss"],
    command=self._on_capture_backend_change,
)
self.combo_capture_backend.grid(row=27, column=0, padx=10, pady=(0, 15), sticky="ew")
self.combo_capture_backend.set(self.settings.get("capture_backend", "dxcam"))


def _on_detection_update(self, frame, p1_pos, p1_conf, p2_pos, p2_conf, direction, log_msg=None):
    def update_ui():
        try:
            self._fps_counter += 1
            if time.time() - self._fps_timer >= 1.0:
                self._current_fps = self._fps_counter
                self._fps_counter = 0
                self._fps_timer = time.time()

            state = self.bot.get_state()
            p1_str = f"({p1_pos[0]},{p1_pos[1]})" if p1_pos else "--"
            p2_str = f"({p2_pos[0]},{p2_pos[1]})" if p2_pos else "--"
            self.lbl_detection_info.configure(
                text=(
                    f"P1: {p1_str} | P2: {p2_str} | "
                    f"CAP: {state.active_capture_backend.upper()} | FPS: {self._current_fps:.0f}"
                )
            )
            if frame is not None:
                self._draw_visualization(frame, p1_pos, p2_pos, direction)
            if log_msg:
                self._append_log(log_msg)
        except Exception as e:
            logger.warning(f"UI update error: {e}")

    self.after(0, update_ui)


def _on_capture_backend_change(self, choice):
    backend = (choice or "dxcam").lower()
    self.bot.set_capture_backend(backend)
    self.settings.set("capture_backend", backend)
    self._append_log(f"截图后端切换为: {backend.upper()}")
```

- [ ] **Step 4: 重新运行测试确认通过**

Run: `python -m unittest tests.test_yolo_lifecycle.YoloLifecycleTests.test_capture_backend_change_updates_bot_settings_and_log -v`  
Expected: 1 test `OK`.

- [ ] **Step 5: 提交 GUI 集成**

```bash
git add tests/test_yolo_lifecycle.py gui.py
git commit -m "feat: expose capture backend selector in gui"
```

### Task 5: 更新依赖、样例配置并完成验证

**Files:**
- Modify: `F:\poe_tools\poe2-vision\pyproject.toml`
- Modify: `F:\poe_tools\poe2-vision\environment.yml`
- Modify: `F:\poe_tools\poe2-vision\settings.json`
- Modify: `F:\poe_tools\poe2-vision\auto_follow.py`

- [ ] **Step 1: 先运行检查命令确认依赖与配置尚未完整接入**

Run: `rg -n "dxcam|capture_backend" pyproject.toml environment.yml settings.json auto_follow.py`  
Expected: `settings.json` / 依赖清单缺少完整的 `dxcam` 与 `capture_backend` 配置，`auto_follow.py` 中也还没有最终的运行时异常回退日志。

- [ ] **Step 2: 在依赖与样例配置中补齐最终内容**

```toml
# pyproject.toml
dependencies = [
    "customtkinter>=5.2.2",
    "dxcam>=0.0.5",
    "inputs>=0.5",
    "mss>=10.1.0",
    "numpy>=2.3.5",
    "opencv-python>=4.11.0.86",
    "packaging>=25.0",
    "pillow>=12.0.0",
    "pygetwindow>=0.0.9",
    "pytesseract>=0.3.13",
    "pywin32>=311",
    "vgamepad>=0.1.0",
]
```

```yaml
# environment.yml
- pip:
  - customtkinter>=5.2.2
  - dxcam>=0.0.5
  - inputs>=0.5
  - mss>=10.0.0
  - pygetwindow>=0.0.9
  - pytesseract>=0.3.13
  - pywin32>=306
  - vgamepad>=0.1.0
```

```json
// settings.json
{
  "threshold": 150,
  "follow_distance": 150,
  "smooth_factor": 0.15,
  "random_noise": 3000,
  "override_threshold": 3000,
  "override_cooldown": 1.5,
  "override_blend": 0.5,
  "controller_index": 1,
  "overlay_enabled": false,
  "debug_enabled": false,
  "auto_save_failures": false,
  "capture_backend": "dxcam",
  "yolo_model_path": "runs\\poe2_yolo11s_p2\\weights\\best.pt",
  "detection_mode": "yolo",
  "timed_capture_interval": 10.0
}
```

```python
# auto_follow.py 中补齐运行时切换日志与回退日志
def _capture_loop(self):
    while self.running:
        try:
            if not self._ensure_backend():
                time.sleep(0.1)
                continue

            img = self._grab_frame()
            if img is None:
                time.sleep(0.005)
                continue

            if self.frame_queue.full():
                try:
                    self.frame_queue.get_nowait()
                except queue.Empty:
                    pass
            self.frame_queue.put(img)
        except Exception as e:
            if self._active_backend == "dxcam":
                self._log(f"dxcam 截图异常，切换到 MSS: {e}")
                self.backend = "mss"
            else:
                logger.error(f"Capture error: {e}")
            self._close_backend()
            self._active_backend = None
            time.sleep(0.1)
        time.sleep(0.015)
```

- [ ] **Step 3: 跑完整的针对性测试**

Run: `python -m unittest tests.test_yolo_lifecycle -v`  
Expected: 所有 `tests.test_yolo_lifecycle` 用例通过，新增 capture backend 用例也全部通过。

- [ ] **Step 4: 做静态核对，确认 UI 文案与依赖声明到位**

Run: `rg -n "截图后端|Capture Backend|dxcam>=0.0.5|capture_backend" gui.py pyproject.toml environment.yml settings.json bot_state.py auto_follow.py`  
Expected: 能看到 GUI 控件文案、状态字段、依赖声明、配置默认值和后端日志都已出现。

- [ ] **Step 5: 提交最终集成结果**

```bash
git add pyproject.toml environment.yml settings.json auto_follow.py gui.py bot_state.py settings_manager.py tests/test_yolo_lifecycle.py
git commit -m "feat: add capture backend switching support"
```
