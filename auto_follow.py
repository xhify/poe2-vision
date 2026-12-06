import cv2
import numpy as np
import mss
import vgamepad as vg
import time
import ctypes
import pygetwindow as gw
import random
import threading
import queue
import logging
from bot_state import BotState, BotConfig

try:
    import dxcam
    DXCAM_AVAILABLE = True
except ImportError:
    dxcam = None
    DXCAM_AVAILABLE = False

# Setup debug logging to file
logging.basicConfig(
    filename='debug_log.txt',
    level=logging.DEBUG,
    format='%(asctime)s.%(msecs)03d | %(message)s',
    datefmt='%H:%M:%S',
    filemode='w'  # Overwrite each run
)
logger = logging.getLogger('AutoFollow')
from gamepad_reader import GamepadReader
from overlay import GameOverlay
from sample_recorder import SampleRecorder
from tracker import KalmanTracker

# Color-based detection (fast)
from color_detector import detect_hybrid_roi, draw_exclusion_zones

# YOLO-based detection (accurate)
try:
    from yolo_detector import create_detector, normalize_model_path
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    create_detector = None
    normalize_model_path = lambda model_path=None: model_path
    logger.warning("[YOLO] yolo_detector not available")


def normalize_capture_backend(backend):
    """Normalize capture backend names and fall back to dxcam."""
    normalized = str(backend).lower() if backend is not None else "dxcam"
    if normalized not in ("dxcam", "mss"):
        return "dxcam"
    return normalized


def normalize_capture_target(target):
    """Normalize capture target ids: auto, monitor:N, or window:title."""
    value = str(target or "auto").strip()
    lower_value = value.lower()
    if lower_value == "auto":
        return "auto"
    if lower_value.startswith("monitor:"):
        try:
            monitor_index = int(value.split(":", 1)[1])
        except ValueError:
            return "auto"
        return f"monitor:{monitor_index}" if monitor_index > 0 else "auto"
    if lower_value.startswith("window:"):
        title = value.split(":", 1)[1].strip()
        return f"window:{title}" if title else "auto"
    return "auto"


def _window_to_monitor(win):
    TITLE_BAR = 40
    BORDER = 8
    return {
        "top": int(win.top) + TITLE_BAR,
        "left": int(win.left) + BORDER,
        "width": int(win.width) - (BORDER * 2),
        "height": int(win.height) - TITLE_BAR - BORDER
    }


def list_capture_targets():
    """Return available capture targets as (target_id, display_label) pairs."""
    targets = [("auto", "自动查找 POE2")]

    try:
        for win in gw.getAllWindows():
            title = str(getattr(win, "title", "")).strip()
            width = int(getattr(win, "width", 0) or 0)
            height = int(getattr(win, "height", 0) or 0)
            if title and width > 0 and height > 0:
                targets.append((f"window:{title}", f"窗口: {title}"))
    except Exception as exc:
        logger.warning(f"List windows failed: {exc}")

    try:
        with mss.mss() as sct:
            for idx, monitor in enumerate(sct.monitors[1:], start=1):
                label = (
                    f"显示器 {idx}: {monitor['width']}x{monitor['height']}"
                    f"+{monitor['left']}+{monitor['top']}"
                )
                targets.append((f"monitor:{idx}", label))
    except Exception as exc:
        logger.warning(f"List monitors failed: {exc}")

    return targets


class CaptureThread:
    """Separate thread for screen capture to improve performance."""
    STARTUP_TIMEOUT_SEC = 1.0
    
    def __init__(self, monitor, backend="dxcam", log_callback=None):
        self.monitor = monitor
        self.running = False
        self.thread = None
        self.frame_queue = queue.Queue(maxsize=2)  # Keep only latest 2 frames
        self._last_frame = None  # Store last frame for manual capture
        self.last_capture_ms = 0.0
        self.backend = normalize_capture_backend(backend)
        self.log_callback = log_callback
        self._camera = None
        self._sct = None
        self._active_backend = "mss"
        self._startup_event = None
        self._startup_ok = False

    def _log(self, message):
        if self.log_callback:
            try:
                self.log_callback(message)
            except Exception:
                pass

    def set_backend(self, backend):
        """Update the preferred backend for future capture attempts."""
        normalized = normalize_capture_backend(backend)
        if normalized != self.backend:
            self._close_backend_resources()
        self.backend = normalized
        if normalized == "mss" and self._active_backend == "dxcam":
            self._active_backend = "mss"

    def _close_backend_resources(self, backend=None):
        """Release backend resources without changing capture policy."""
        target = backend or self._active_backend
        if target == "dxcam":
            if self._camera is not None:
                try:
                    stop = getattr(self._camera, "stop", None)
                    if callable(stop):
                        stop()
                except Exception:
                    pass
                self._camera = None
        elif target == "mss":
            if self._sct is not None:
                try:
                    self._sct.close()
                except Exception:
                    pass
                self._sct = None

    def _ensure_backend(self):
        """Initialize or reuse the preferred capture backend."""
        if self._active_backend == "dxcam" and self._camera is not None:
            return True
        if self._active_backend == "mss" and self._sct is not None:
            return True

        preferred = normalize_capture_backend(self.backend)

        if preferred == "dxcam" and not DXCAM_AVAILABLE:
            self._log("DXCAM 不可用，回退到 MSS")
        if preferred == "dxcam" and DXCAM_AVAILABLE and dxcam is not None:
            if self._camera is None:
                try:
                    self._camera = dxcam.create(output_color="RGB")
                except Exception as exc:
                    self._camera = None
                    self._log(f"DXCAM 初始化失败，回退到 MSS: {exc}")
            if self._camera is not None:
                self._active_backend = "dxcam"
                return True

        if self._sct is None:
            try:
                self._sct = mss.mss()
            except Exception as exc:
                self._sct = None
                self._log(f"MSS 初始化失败: {exc}")
                return False

        self._active_backend = "mss"
        return True

    def _dxcam_region(self):
        """Return dxcam region tuple (left, top, right, bottom)."""
        if not self.monitor:
            return None
        left = int(self.monitor["left"])
        top = int(self.monitor["top"])
        right = left + int(self.monitor["width"])
        bottom = top + int(self.monitor["height"])
        return (left, top, right, bottom)

    def _grab_frame(self):
        """Grab a single frame from the active backend."""
        if not self._ensure_backend():
            return None

        try:
            if self._active_backend == "dxcam" and self._camera is not None:
                frame = self._camera.grab(region=self._dxcam_region())
                if frame is None:
                    return None
                img = np.array(frame)
                if len(img.shape) == 3 and img.shape[2] == 3:
                    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                return img

            if self._sct is None:
                return None

            screenshot = self._sct.grab(self.monitor)
            img = np.array(screenshot)
            # Convert BGRA (MSS default) to BGR once here
            if len(img.shape) == 3 and img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            return img
        except Exception as e:
            self._log(f"截图异常: {e}")
            if self._active_backend == "dxcam":
                self._close_backend_resources("dxcam")
                self.backend = "mss"
                self._active_backend = "mss"
                self._log("DXCAM 截图异常，已回退到 MSS")
                self._ensure_backend()
            else:
                self._close_backend_resources("mss")
            return None
        
    def start(self):
        if self.running:
            return True
        self.running = True
        self._startup_ok = False
        self._startup_event = threading.Event()
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()
        if not self._startup_event.wait(timeout=self.STARTUP_TIMEOUT_SEC):
            self._log("截图后端初始化较慢，继续等待")
            return True
        if not self._startup_ok:
            self.running = False
            if self.thread:
                self.thread.join(timeout=0.5)
                self.thread = None
            self._log("Capture backend initialization failed")
            return False
        return True
        
    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=0.5)
        self._close_backend_resources("dxcam")
        self._close_backend_resources("mss")
            
    def get_frame(self):
        """Get the latest frame (non-blocking). Returns None if no frame."""
        try:
            # Drain old frames, keep only latest
            frame = None
            while True:
                try:
                    frame = self.frame_queue.get_nowait()
                except queue.Empty:
                    break
            if frame is not None:
                self._last_frame = frame.copy()  # Save for manual capture
            return frame
        except Exception:
            return None
    
    def get_last_frame(self):
        """Get last captured frame (for manual capture). Always returns a copy."""
        if self._last_frame is not None:
            return self._last_frame.copy()
        return None

    def get_last_capture_ms(self):
        """Return the latest measured capture time in milliseconds."""
        return self.last_capture_ms
            
    def _capture_loop(self):
        try:
            if not self._ensure_backend():
                self._startup_ok = False
                self.running = False
                return
            self._startup_ok = True
        finally:
            if self._startup_event and not self._startup_event.is_set():
                self._startup_event.set()

        while self.running:
            capture_start = time.time()
            img = self._grab_frame()
            self.last_capture_ms = (time.time() - capture_start) * 1000.0
            if img is None:
                time.sleep(0.1)
                continue

            # If queue is full, remove old frame
            if self.frame_queue.full():
                try:
                    self.frame_queue.get_nowait()
                except queue.Empty:
                    pass

            self.frame_queue.put(img)
                
            time.sleep(0.015)  # Limit to ~60 FPS to save CPU/GIL for inference thread


class FollowerBot:
    def __init__(self):
        # Configuration (Default Values)
        self.follow_distance = 150
        self.max_speed = 32767
        self.smooth_factor = 0.15
        self.random_noise = 3000
        self.threshold_val = 150
        self.ramp_distance = 500       # Distance over which speed ramps from 0 to max
        self.lead_frames = 3           # Frames ahead to predict P1 position
        
        # State
        self.running = False
        self.thread = None
        self.gamepad = None
        self.sct = None
        self.monitor = None
        self.capture_backend = "dxcam"
        self.active_capture_backend = "mss"
        self.capture_target = "auto"
        
        # Templates
        self.t1 = None
        self.t2 = None
        
        self.physical_reader = None # New: Reader instance
        self.overlay = None   # New: Overlay instance
        self.overlay_enabled = False
        self.capture_thread = None  # Multi-threaded capture
        self.gpu_matcher = None  # GPU-accelerated matching
        
        # Detection State (Inertia & Tracking)
        self.last_p1_pos = None
        self.last_p2_pos = None
        self.p1_lost_frames = 0
        self.p2_lost_frames = 0
        self.GHOST_FRAMES = 15  # Max frames to hold direction after loss

        # P1 velocity prediction history
        from collections import deque
        self._p1_history = deque(maxlen=5)  # Last 5 P1 positions for velocity estimation

        # Button state tracking (for change-only passthrough)
        self._prev_btn_state = {}
        self._last_output_x = 0
        self._last_output_y = 0
        
        # Manual Override Settings (Priority Protection)
        self.override_threshold = 3000      # Lower threshold = more sensitive (was 5000)
        self.override_cooldown_time = 1.5   # Seconds to maintain override after stick release
        self.override_blend_time = 0.5      # Seconds to blend from manual to auto
        self._override_cooldown = 0.0       # Internal cooldown timer
        self._last_manual_x = 0             # Last manual input for blending
        self._last_manual_y = 0
        
        # Auto-save on detection failure settings
        self.auto_save_failures = True      # Enable/disable auto-save
        self._last_save_time = 0            # Rate limiting: last save timestamp
        self._min_save_interval = 1.0       # Rate limiting: min seconds between saves
        self._p1_was_detected = True        # Track if P1 was detected last frame
        self._p2_was_detected = True        # Track if P2 was detected last frame
        self._failure_save_dir = "debug_failures"  # Directory for failure screenshots
        self.sample_recorder = SampleRecorder()
        
        # Create failure save directory
        import os
        if not os.path.exists(self._failure_save_dir):
            os.makedirs(self._failure_save_dir)
        
        # Detection mode: "color" or "yolo"
        self.detection_mode = "color"  # Default to color detection
        self.yolo_detector = None      # Lazy-loaded YOLO detector
        self._yolo_lock = threading.RLock()  # Protects yolo_detector access across threads
        self._yolo_request_id = 0
        self._yolo_loading_model_path = None
        self._requested_yolo_model_path = normalize_model_path()

        # Kalman trackers for hybrid YOLO + prediction
        self._p1_tracker = KalmanTracker()
        self._p2_tracker = KalmanTracker()
        self._yolo_detect_interval = 5  # Run YOLO every N frames, predict in between
        self._yolo_frame_counter = 0
        
        # GUI callbacks (set by GUI)
        self.gui_callback = None   # For visualization updates
        self.log_callback = None   # For log messages

        self.debug_mode = False    # Debug image saving off by default
        
        # Load resources immediately
        self._init_gamepad()
        self._load_templates()
        self._setup_monitor()
    
    def _log(self, message):
        """Log a message to GUI and/or console."""
        logger.info(message)
        if self.log_callback:
            try:
                self.log_callback(message)
            except Exception as e:
                logger.warning(f"Log callback error: {e}")

    # --- BotController interface methods ---

    def _yolo_is_ready(self):
        """Thread-safe check if YOLO detector is loaded and ready."""
        with self._yolo_lock:
            return self.yolo_detector is not None and self.yolo_detector.is_ready()

    def get_state(self) -> BotState:
        """Return a read-only snapshot of the bot's current state."""
        return BotState(
            running=self.running,
            detection_mode=self.detection_mode,
            active_capture_backend=self.active_capture_backend,
            gamepad_connected=self.is_gamepad_connected(),
            yolo_ready=self._yolo_is_ready(),
            has_capture=self.capture_thread is not None and self.capture_thread.running if self.capture_thread else False,
            override_active=self._override_cooldown > 0,
        )

    def get_last_frame(self):
        """Get the last captured frame (thread-safe)."""
        if self.capture_thread:
            return self.capture_thread.get_last_frame()
        return None

    def on_detection(self, callback):
        """Register a callback for detection updates."""
        self.gui_callback = callback

    def on_log(self, callback):
        """Register a callback for log messages."""
        self.log_callback = callback

    def on_gamepad_status(self, callback):
        """Register a callback for gamepad status changes."""
        self.add_gamepad_callback(callback)

    def _format_status_log(self, active_backend, capture_ms, detect_ms, p1_conf, p2_conf):
        """Format a concise status line for GUI logging."""
        return (
            f"截图:{active_backend.upper()} | "
            f"Capture:{capture_ms:.1f}ms | "
            f"Detect:{detect_ms:.1f}ms | "
            f"P1:{p1_conf:.2f} P2:{p2_conf:.2f}"
        )

    def set_debug_enabled(self, enabled):
        """Set debug mode on/off."""
        self.debug_mode = enabled
        self._log(f"Debug Mode: {self.debug_mode}")

    def set_auto_save_failures(self, enabled):
        """Set auto-save on detection failure."""
        self.auto_save_failures = enabled
        logger.info(f"Auto-save failures: {'ON' if enabled else 'OFF'}")

    def _get_sample_recorder(self):
        if not hasattr(self, "sample_recorder"):
            self.sample_recorder = SampleRecorder()
        return self.sample_recorder

    def _save_detection_failure(
        self,
        img,
        *,
        lost_who,
        p1_conf,
        p2_conf,
        p1_detected,
        p2_detected,
        p1_pos=None,
        p2_pos=None,
    ):
        """Save a detection failure frame with metadata for offline analysis."""
        lost_label = "_".join(lost_who) if lost_who else "unknown"
        context = {
            "source": {
                "lost_label": lost_label,
            },
            "capture": {
                "target": getattr(self, "capture_target", "auto"),
                "backend": getattr(self, "active_capture_backend", "unknown"),
            },
            "detection": {
                "mode": getattr(self, "detection_mode", "color"),
                "p1_confidence": float(p1_conf),
                "p2_confidence": float(p2_conf),
                "p1_detected": bool(p1_detected),
                "p2_detected": bool(p2_detected),
                "p1_position": p1_pos,
                "p2_position": p2_pos,
            },
            "failure": {
                "lost_players": list(lost_who),
            },
        }
        return self._get_sample_recorder().save_frame(
            img,
            self._failure_save_dir,
            kind="detection_failure",
            prefix=f"fail_{lost_label}",
            context=context,
        )

    def set_capture_backend(self, backend):
        """Set the preferred capture backend and sync the capture thread."""
        normalized = normalize_capture_backend(backend)
        self.capture_backend = normalized
        if self.capture_thread:
            self.capture_thread.set_backend(normalized)
            self.active_capture_backend = self.capture_thread._active_backend
        else:
            self.active_capture_backend = normalized
        self._log(f"截图后端设置为: {normalized.upper()}")

    def set_capture_target(self, target):
        """Set preferred capture target: auto, monitor:N, or window:title."""
        self.capture_target = normalize_capture_target(target)

    def set_overlay_enabled(self, enabled):
        """Set overlay on/off (alias for update_overlay_setting)."""
        self.update_overlay_setting(enabled)

    def update_overlay_setting(self, enabled):
        self.overlay_enabled = enabled
        logger.info(f"Overlay Enabled: {enabled}")
        
        if enabled:
            # If bot is running but overlay not started, start it
            if self.running and not self.overlay:
                if self.monitor:
                     geo = f"{self.monitor['width']}x{self.monitor['height']}+{self.monitor['left']}+{self.monitor['top']}"
                     logger.info(f"[Overlay] Dynamically starting with geometry: {geo}")
                     self.overlay = GameOverlay(geo)
                     self.overlay.start()
        else:
            # If disabled, stop it
            if self.overlay:
                self.overlay.stop()
                self.overlay = None

    def start(self, controller_index=None):
        if not self.running:
            self.running = True
            
            # Start Physical Reader
            # (Rest remains same)
            
            # Start Overlay if enabled
            if self.overlay_enabled:
                # Calc geometry from monitor
                if self.monitor:
                     # monitor = {'top': 500, 'left': 100, 'width': 1920, 'height': 1080}
                     geo = f"{self.monitor['width']}x{self.monitor['height']}+{self.monitor['left']}+{self.monitor['top']}"
                     logger.info(f"[Overlay] Starting with geometry: {geo}")
                     try:
                        self.overlay = GameOverlay(geo)
                        self.overlay.start()
                     except Exception as e:
                        logger.error(f"[Overlay] Failed to start: {e}")
                        self.overlay = None
                else:
                    logger.error("[Overlay] No monitor detected.")
            
            # mss thread
            # (Rest remains same)

    def stop(self):
        # (Rest remains same)
        
        if self.overlay:
            self.overlay.stop()
            self.overlay = None
            
        # (Rest remains same)

    def _loop(self):
        # ...
        with mss.mss() as sct:
            while self.running:
                # ... (Input Reading) ...
                
                # ... (Capture & Detect) ...
                
                # --- Send Data to Overlay ---
                if self.overlay:
                    status = ""
                    if override_active: status = "[MANUAL OVERRIDE]"
                    elif p1_pos and p2_pos and dist > self.follow_distance: status = "[AUTO FOLLOW]"
                    else: status = "[IDLE]"
                    
                    # Note: p1_pos/p2_pos are relative to the captured image (monitor inner region)
                    # The overlay is also positioned at monitor inner region.
                    # So coordinates should match 1:1.
                    
                    self.overlay.update_state(p1_pos, p2_pos, (final_x, final_y), status)
                
                # ... (Rest of loop)

    def _init_gamepad(self):
        """Initialize virtual gamepad with connection monitoring."""
        self._log("Initializing Controller...")
        self._gamepad_connected = False
        self._gamepad_callbacks = []
        self._gamepad_reconnect_count = 0
        
        try:
            self.gamepad = vg.VX360Gamepad()
            self._gamepad_connected = True
            self._notify_gamepad_status("connected", "Virtual gamepad created successfully")
            self._log("Virtual gamepad created successfully")
        except Exception as e:
            self.gamepad = None
            self._gamepad_connected = False
            self._notify_gamepad_status("error", f"Failed to create gamepad: {e}")
            self._log(f"Failed to create gamepad: {e}")
    
    def add_gamepad_callback(self, callback):
        """Add callback for gamepad status changes. Callback receives (status, message)."""
        self._gamepad_callbacks.append(callback)
    
    def remove_gamepad_callback(self, callback):
        """Remove a gamepad status callback."""
        if callback in self._gamepad_callbacks:
            self._gamepad_callbacks.remove(callback)
    
    def _notify_gamepad_status(self, status, message):
        """Notify all registered callbacks of gamepad status change."""
        logger.info(f"GAMEPAD | Status: {status} | {message}")
        for cb in getattr(self, '_gamepad_callbacks', []):
            try:
                cb(status, message)
            except Exception as e:
                logger.error(f"Gamepad callback error: {e}")
    
    def is_gamepad_connected(self):
        """Check if the virtual gamepad is connected."""
        return getattr(self, '_gamepad_connected', False) and self.gamepad is not None
    
    def _reconnect_gamepad(self):
        """Attempt to reconnect the virtual gamepad."""
        self._gamepad_reconnect_count += 1
        self._notify_gamepad_status("reconnecting", f"Attempt #{self._gamepad_reconnect_count}")
        logger.warning(f"Reconnecting gamepad (attempt #{self._gamepad_reconnect_count})...")
        
        try:
            self.gamepad = vg.VX360Gamepad()
            self._gamepad_connected = True
            self._notify_gamepad_status("connected", f"Reconnected after {self._gamepad_reconnect_count} attempts")
            logger.info("Gamepad reconnected!")
            return True
        except Exception as e:
            self._gamepad_connected = False
            self._notify_gamepad_status("error", f"Reconnect failed: {e}")
            logger.error(f"Reconnect failed: {e}")
            return False
    
    def _safe_gamepad_update(self):
        """Safely update gamepad, handling disconnection and auto-reconnect."""
        if not self.gamepad:
            return self._reconnect_gamepad()
        
        try:
            self.gamepad.update()
            if not self._gamepad_connected:
                self._gamepad_connected = True
                self._notify_gamepad_status("connected", "Connection restored")
            return True
        except Exception as e:
            self._gamepad_connected = False
            self._notify_gamepad_status("disconnected", f"Update failed: {e}")
            logger.error(f"Gamepad update error: {e}")
            # Try to reconnect
            return self._reconnect_gamepad()

    def _load_templates(self):
        self._log("Loading Templates...")
        t1_orig = cv2.imread("template_p1.png")
        t2_orig = cv2.imread("template_p2.png")
        
        if t1_orig is None or t2_orig is None:
            self._log("Error: Templates not found. Run pick_coords.py first.")
            return

        self.t1_orig = t1_orig
        self.t2_orig = t2_orig
        
        # Preprocess templates WITHOUT masking (we need the full template content)
        self.t1 = self.preprocess(t1_orig, mask_top_left=False)
        self.t2 = self.preprocess(t2_orig, mask_top_left=False)
        
        # Debug: Save what the machine sees
        cv2.imwrite("debug_template_p1_thresh.png", self.t1)
        cv2.imwrite("debug_template_p2_thresh.png", self.t2)
        self._log(f"Templates loaded: P1={self.t1.shape}, P2={self.t2.shape}")

    def _setup_monitor(self):
        try:
            target = normalize_capture_target(getattr(self, "capture_target", "auto"))
            if target.startswith("monitor:"):
                monitor_index = int(target.split(":", 1)[1])
                with mss.mss() as sct:
                    if monitor_index >= len(sct.monitors):
                        self.monitor = None
                        self._log(f"显示器 {monitor_index} 不存在，请刷新捕捉目标。")
                        return False
                    self.monitor = dict(sct.monitors[monitor_index])
                    return True

            if target.startswith("window:"):
                title = target.split(":", 1)[1]
                windows = gw.getWindowsWithTitle(title)
                missing_message = f"窗口未找到: {title}"
            else:
                windows = gw.getWindowsWithTitle('Path of Exile 2')
                missing_message = "游戏窗口未找到，请先打开 Path of Exile 2，或手动选择捕捉目标。"

            if not windows:
                self.monitor = None
                self._log(missing_message)
                return False

            monitor = _window_to_monitor(windows[0])
            if monitor["width"] <= 0 or monitor["height"] <= 0:
                self.monitor = None
                self._log("捕捉窗口尺寸无效，请确认窗口未最小化。")
                return False

            self.monitor = monitor
            logger.debug(f"Captured target window (inner): {self.monitor}")
            return True
        except Exception as e:
            self.monitor = None
            self._log(f"窗口搜索失败: {e}")
            return False

    def preprocess(self, img, mask_top_left=False):
        """Convert to Grayscale and apply Binary Threshold + Optional Masking."""
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img
            
        _, thresh = cv2.threshold(gray, self.threshold_val, 255, cv2.THRESH_BINARY)
        
        # Mask Top-Left (Icon interference) - ONLY for full screen capture
        if mask_top_left:
            cv2.rectangle(thresh, (0, 0), (100, 100), 0, -1)
            
        return thresh

    def update_config(self, distance=None, smooth=None, noise=None, threshold=None, config: BotConfig = None):
        """Update params on the fly. Accepts individual args or a BotConfig object."""
        if config is not None:
            distance = config.follow_distance
            smooth = config.smooth_factor
            noise = config.random_noise
            threshold = config.threshold
            # Also apply override settings from config
            self.update_override_config(
                threshold=config.override_threshold,
                cooldown=config.override_cooldown,
                blend=config.override_blend
            )

        if distance is not None:
            self.follow_distance = distance
        if smooth is not None:
            self.smooth_factor = smooth
        if noise is not None:
            self.random_noise = noise

        # If threshold changed, re-process templates
        if threshold is not None and threshold != self.threshold_val:
            self.threshold_val = threshold
            if hasattr(self, 't1_orig'):
                self.t1 = self.preprocess(self.t1_orig)
                self.t2 = self.preprocess(self.t2_orig)
                logger.info(f"Config Updated: Threshold -> {self.threshold_val}")

    def update_override_config(self, threshold=None, cooldown=None, blend=None):
        """Update manual override settings on the fly."""
        if threshold is not None:
            self.override_threshold = threshold
        if cooldown is not None:
            self.override_cooldown_time = cooldown
        if blend is not None:
            self.override_blend_time = blend
        logger.info(f"Override Config Updated: Threshold={self.override_threshold}, Cooldown={self.override_cooldown_time}s, Blend={self.override_blend_time}s")

    def get_detection_mode(self):
        """Get current detection mode."""
        return self.detection_mode

    def _build_yolo_detector(self, model_path=None):
        """Create a detector using the configured backend selection rules."""
        return create_detector(model_path)

    def _finish_yolo_load(self, detector, model_path, request_id):
        """Apply a completed YOLO load if it is still the latest request."""
        with self._yolo_lock:
            if request_id != self._yolo_request_id:
                logger.info(f"[YOLO] Discarding stale model load: {model_path}")
                return False

            self._yolo_loading_model_path = None
            self._requested_yolo_model_path = model_path

            if detector is not None and detector.is_ready():
                self.yolo_detector = detector
                self.detection_mode = "yolo"
                logger.info(f"[YOLO] Detection mode: YOLO ({model_path})")
                return True

            logger.error(f"[YOLO] Model load failed: {model_path}")
            return False

    def _load_yolo_async(self, model_path=None, request_id=None):
        """Load YOLO model in a background thread."""
        try:
            logger.info(f"[YOLO] Starting background model loading... Path: {model_path or 'Default'}")
            detector = self._build_yolo_detector(model_path)
            if self._finish_yolo_load(detector, model_path, request_id):
                logger.info("[YOLO] Model loaded successfully in background.")
        except Exception as e:
            logger.error(f"[YOLO] Background load error: {e}")

    def set_detection_mode(self, mode, model_path=None):
        """Set detection mode: 'color' or 'yolo'. Optional model_path for YOLO."""
        if mode == "yolo":
            if not YOLO_AVAILABLE:
                logger.error("[YOLO] YOLO detector not available, staying on color mode")
                return False

            requested_model_path = normalize_model_path(model_path)
            with self._yolo_lock:
                current_model_path = getattr(self.yolo_detector, "model_path", None)
                if self.yolo_detector and self.yolo_detector.is_ready() and current_model_path == requested_model_path:
                    self._requested_yolo_model_path = requested_model_path
                    self._yolo_loading_model_path = None
                    self.detection_mode = "yolo"
                    logger.info(f"[YOLO] Detection mode: YOLO ({requested_model_path})")
                    return True

                if self._yolo_loading_model_path == requested_model_path:
                    logger.info(f"[YOLO] Model already loading: {requested_model_path}")
                    return True

                self._yolo_request_id += 1
                request_id = self._yolo_request_id
                self._requested_yolo_model_path = requested_model_path
                self._yolo_loading_model_path = requested_model_path

            logger.info(f"[YOLO] Switching model to: {requested_model_path}")
            if threading.current_thread() is threading.main_thread():
                # If calling from GUI thread, do this async to avoid freeze
                logger.info("[YOLO] Triggering async model load...")
                threading.Thread(
                    target=self._load_yolo_async,
                    args=(requested_model_path, request_id),
                    daemon=True,
                ).start()
                return True

            # Blocking load if already in a worker thread
            logger.info("[YOLO] Loading YOLO model (blocking)...")
            detector = self._build_yolo_detector(requested_model_path)
            return self._finish_yolo_load(detector, requested_model_path, request_id)
        else:
            with self._yolo_lock:
                self._yolo_request_id += 1
                self._yolo_loading_model_path = None
            self.detection_mode = "color"
            logger.info("[COLOR] Detection mode: Color")
            return True

    def start(self, controller_index=None):
        if not self.running:
            if not self._setup_monitor():
                self._log("Bot 未启动：没有可用的游戏窗口截图区域。")
                return

            self.running = True
            
            # Start Physical Reader if valid index provided
            if controller_index is not None:
                try:
                    self.physical_reader = GamepadReader(controller_index)
                    if self.physical_reader.start():
                        logger.info(f"Physical Passthrough Active on Index {controller_index}")
                    else:
                        logger.error("Failed to start Physical Reader")
                        self.physical_reader = None
                except Exception as e:
                    logger.error(f"Physical Reader Error: {e}")
                    self.physical_reader = None
            
            # Start capture thread for parallel screenshot capture
            if self.monitor:
                self.capture_thread = CaptureThread(
                    self.monitor,
                    backend=self.capture_backend,
                    log_callback=self._log,
                )
                capture_started = self.capture_thread.start()
                if not capture_started:
                    self._log("截图初始化失败，Bot 未启动")
                    self.capture_thread = None
                    if self.physical_reader:
                        self.physical_reader.stop()
                        self.physical_reader = None
                    self.running = False
                    return
                self.active_capture_backend = self.capture_thread._active_backend
                logger.info("[Perf] Capture thread started.")
            
            # Start main processing loop
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()
            logger.info("Bot Started.")

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=1.0)
        
        if self.physical_reader:
            self.physical_reader.stop()
            self.physical_reader = None
            
        if self.capture_thread:
            self.capture_thread.stop()
            self.capture_thread = None
        
        # Reset joystick
        if self.gamepad:
            self.gamepad.left_joystick(x_value=0, y_value=0)
            self.gamepad.update()
        self._log("Bot Stopped.")

    def update_debug(self, enabled):
        self.debug_mode = enabled
        self._log(f"Debug Mode: {self.debug_mode}")

    def _loop(self):
        curr_x = 0.0
        curr_y = 0.0
        
        # FPS tracking
        fps_counter = 0
        fps_timer = time.time()
        current_fps = 0.0
        
        logger.info("Follower Loop Running...")
        
        while self.running:
            start_time = time.time()
            
            # --- 0. PHYSICAL INPUT READ ---
            phy_state = None
            override_active = False
            manual_x, manual_y = 0, 0
            
            if self.physical_reader:
                phy_state = self.physical_reader.get_state()

                # Get stick values
                phy_x = phy_state.get("ABS_X", 0)
                phy_y = phy_state.get("ABS_Y", 0)
                manual_x, manual_y = phy_x, phy_y

                # Calculate magnitude
                mag = np.sqrt(phy_x**2 + phy_y**2)

                # Periodic gamepad status log (once per second)
                if fps_counter % 30 == 0:
                    self._log(
                        f"GAMEPAD | LX:{phy_x:6d} LY:{phy_y:6d} "
                        f"Mag:{mag:8.1f} Threshold:{self.override_threshold} "
                        f"Override:{override_active} Cooldown:{self._override_cooldown:.1f}s"
                    )
                
                # Check if stick is being actively used (configurable threshold)
                if mag > self.override_threshold:
                    override_active = True
                    self._override_cooldown = self.override_cooldown_time  # Reset cooldown
                    self._last_manual_x = phy_x  # Store for blending
                    self._last_manual_y = phy_y
                    if mag > 5000:  # Only log significant inputs (disabled to avoid spam)
                        pass  # print(f"[OVERRIDE] Active! Mag: {mag:.0f}")
                elif self._override_cooldown > 0:
                    # Still in cooldown period - maintain override priority
                    override_active = True
                    # Use last manual input during cooldown (or current if stick still has value)
                    if mag > 1000:  # Small deadzone
                        self._last_manual_x = phy_x
                        self._last_manual_y = phy_y
                    else:
                        # Stick released - reset manual input to prevent "sticky" movement
                        self._last_manual_x = 0
                        self._last_manual_y = 0

            # --- 1. CAPTURE & DETECT ---
            # Get frame from capture thread (non-blocking)
            t0 = time.time()
            
            img = None
            capture_ms = 0.0
            if self.capture_thread:
                img = self.capture_thread.get_frame()
                self.active_capture_backend = self.capture_thread._active_backend
                capture_ms = self.capture_thread.get_last_capture_ms()
            
            t_capture = time.time() - t0
            if capture_ms <= 0:
                capture_ms = t_capture * 1000.0
            
            if img is None:
                time.sleep(0.01)
                continue
            
            # --- Detection based on current mode ---
            t3_start = time.time()

            if self.detection_mode == "yolo" and self._yolo_is_ready():
                # YOLO + Kalman hybrid: run YOLO every N frames, predict in between
                self._yolo_frame_counter += 1
                run_yolo = (self._yolo_frame_counter >= self._yolo_detect_interval
                            or not self._p1_tracker.is_tracking
                            or not self._p2_tracker.is_tracking)

                if run_yolo:
                    self._yolo_frame_counter = 0
                    with self._yolo_lock:
                        raw_p1, p1_conf, raw_p2, p2_conf = self.yolo_detector.detect(img, conf_threshold=0.4)
                    # Feed measurements into Kalman trackers
                    p1_pos = self._p1_tracker.update(raw_p1)
                    p2_pos = self._p2_tracker.update(raw_p2)
                else:
                    # Predict-only frame (no YOLO inference — very fast)
                    p1_pos = self._p1_tracker.update(None)
                    p2_pos = self._p2_tracker.update(None)
                    p1_conf = 0.5 if p1_pos else 0.0  # Predicted confidence
                    p2_conf = 0.5 if p2_pos else 0.0
            else:
                # Color-based hybrid detection with ROI around last known positions
                raw_p1, p1_conf, raw_p2, p2_conf = detect_hybrid_roi(
                    img, self.t1, self.t2,
                    p1_prev=self.last_p1_pos,
                    p2_prev=self.last_p2_pos,
                    roi_size=400,
                    threshold=0.45
                )

                # Kalman smoothing: same tracker used in YOLO mode, now also
                # applied to color detection for consistent velocity prediction
                # and smooth coasting when detection is briefly lost.
                p1_pos = self._p1_tracker.update(raw_p1)
                p2_pos = self._p2_tracker.update(raw_p2)
                # Track whether raw detection succeeded this frame (for auto-save)
                p1_detected_now = raw_p1 is not None
                p2_detected_now = raw_p2 is not None
                # Update ROI prev positions from tracker output (smoother than raw)
                if p1_pos:
                    self.last_p1_pos = p1_pos
                if p2_pos:
                    self.last_p2_pos = p2_pos
            
            # --- Auto-save on detection failure ---
            # Save screenshot when detection fails (once per failure, rate limited)
            if self.auto_save_failures:
                now = time.time()
                # Check if this is a NEW failure (was detected, now lost)
                p1_just_lost = self._p1_was_detected and not p1_detected_now
                p2_just_lost = self._p2_was_detected and not p2_detected_now
                
                if (p1_just_lost or p2_just_lost) and (now - self._last_save_time >= self._min_save_interval):
                    lost_who = []
                    if p1_just_lost: lost_who.append("P1")
                    if p2_just_lost: lost_who.append("P2")
                    result = self._save_detection_failure(
                        img,
                        lost_who=lost_who,
                        p1_conf=p1_conf,
                        p2_conf=p2_conf,
                        p1_detected=p1_detected_now,
                        p2_detected=p2_detected_now,
                        p1_pos=p1_pos,
                        p2_pos=p2_pos,
                    )
                    if result.saved:
                        self._last_save_time = now
                        logger.warning(f"DETECTION LOST | {'+'.join(lost_who)} | Saved: {result.image_path}")
                        logger.info(f"[SAVE] Detection failure captured: {result.image_path}")
                    else:
                        logger.warning(
                            f"DETECTION LOST | {'+'.join(lost_who)} | Save skipped: {result.skipped_reason}"
                        )
                
                # Update detection state for next frame
                self._p1_was_detected = p1_detected_now
                self._p2_was_detected = p2_detected_now
                
            t_detect = time.time() - t3_start
            
            # DEBUG LOGGING - Rate limited or only on state change to save IO
            if self.debug_mode and fps_counter % 10 == 0:
                logger.debug(f"DETECT | P1:{p1_pos} ({p1_conf:.2f}) P2:{p2_pos} ({p2_conf:.2f}) | P1_Lost:{self.p1_lost_frames} P2_Lost:{self.p2_lost_frames}")

            # --- 2. CONTROL ARBITRATION ---
            final_x = 0
            final_y = 0
            auto_x, auto_y = 0, 0  # Auto-follow target
            
            
            # Calculate elapsed time for cooldown
            elapsed = time.time() - start_time

            
            # Always calculate auto-follow target (needed for blending)
            target_x = 0
            target_y = 0
            if p1_pos and p2_pos:  # Kalman tracker handles coasting (returns None after max_coast_frames)
                # --- Velocity prediction: aim where P1 is going ---
                aim_p1 = p1_pos
                if p1_detected_now:
                    self._p1_history.append(p1_pos)
                if len(self._p1_history) >= 2:
                    # Estimate P1 velocity from recent history
                    vx = self._p1_history[-1][0] - self._p1_history[-2][0]
                    vy = self._p1_history[-1][1] - self._p1_history[-2][1]
                    aim_p1 = (p1_pos[0] + vx * self.lead_frames,
                              p1_pos[1] + vy * self.lead_frames)

                dx = aim_p1[0] - p2_pos[0]
                dy = aim_p1[1] - p2_pos[1]
                dist = np.sqrt(dx*dx + dy*dy)

                if dist > self.follow_distance:
                    norm_x = dx / dist
                    norm_y = dy / dist
                    # --- Distance-proportional speed ramp ---
                    speed = min(self.max_speed,
                                self.max_speed * (dist - self.follow_distance) / self.ramp_distance)
                    target_x = norm_x * speed
                    target_y = -norm_y * speed  # Gamepad Y is inverted
            
            # Smoothing for auto-follow
            curr_x += (target_x - curr_x) * self.smooth_factor
            curr_y += (target_y - curr_y) * self.smooth_factor
            auto_x, auto_y = int(curr_x), int(curr_y)
            
            # --- GUI Callback for Visualization ---
            if self.gui_callback:
                try:
                    # Only send frame every few frames to reduce overhead
                    frame_to_send = img if fps_counter % 3 == 0 else None
                    log_msg = None
                    if fps_counter % 30 == 0:
                        log_msg = self._format_status_log(
                            active_backend=self.active_capture_backend,
                            capture_ms=capture_ms,
                            detect_ms=t_detect * 1000.0,
                            p1_conf=p1_conf,
                            p2_conf=p2_conf,
                        )
                    self.gui_callback(frame_to_send, p1_pos, p1_conf, p2_pos, p2_conf, (auto_x, auto_y), log_msg)
                except Exception as e:
                    logger.warning(f"GUI callback error: {e}")

            if override_active and phy_state:
                # --- MANUAL OVERRIDE MODE ---
                # Decrement cooldown timer using actual elapsed time
                if self._override_cooldown > 0:
                    self._override_cooldown -= elapsed
                
                # Determine manual input (current stick or last stored)
                mag = np.sqrt(manual_x**2 + manual_y**2)
                if mag > 1000:
                    # Active stick input
                    final_x = manual_x
                    final_y = manual_y
                else:
                    # In cooldown with no current input - use last direction
                    final_x = self._last_manual_x
                    final_y = self._last_manual_y
                    
                    # Apply blend during final phase of cooldown
                    if self._override_cooldown < self.override_blend_time and self._override_cooldown > 0:
                        # Blend factor: 1.0 = full manual, 0.0 = full auto
                        blend = self._override_cooldown / self.override_blend_time
                        final_x = int(final_x * blend + auto_x * (1 - blend))
                        final_y = int(final_y * blend + auto_y * (1 - blend))
                        logger.debug(f"BLEND | factor:{blend:.2f} manual:({self._last_manual_x},{self._last_manual_y}) auto:({auto_x},{auto_y})")
                
            else:
                # --- AUTO FOLLOW MODE ---
                final_x = auto_x
                final_y = auto_y


            # Clamp
            final_x = max(min(final_x, 32767), -32768)
            final_y = max(min(final_y, 32767), -32768)

            # --- 3. OUTPUT TO VGAMEPAD ---
            if self.gamepad:
                # ANTI-DISCONNECT: Add micro-noise when idle to keep gamepad "alive"
                # This prevents PoE 2 from thinking the controller is disconnected
                # Values within ±500 are within typical deadzone (no actual movement)
                if abs(final_x) < 100 and abs(final_y) < 100:
                    final_x = random.randint(-300, 300)
                    final_y = random.randint(-300, 300)
                
                # RATE LIMITING: Only apply to AUTO mode, bypass for MANUAL override
                if not override_active:
                    # Only rate-limit in auto mode to prevent jerky auto-follow
                    MAX_DELTA = 5000  # Max change per frame
                    delta_x = final_x - self._last_output_x
                    delta_y = final_y - self._last_output_y
                    
                    if abs(delta_x) > MAX_DELTA:
                        final_x = self._last_output_x + (MAX_DELTA if delta_x > 0 else -MAX_DELTA)
                    if abs(delta_y) > MAX_DELTA:
                        final_y = self._last_output_y + (MAX_DELTA if delta_y > 0 else -MAX_DELTA)
                
                self._last_output_x = final_x
                self._last_output_y = final_y
                    
                self.gamepad.left_joystick(x_value=int(final_x), y_value=int(final_y))
                
                # DEBUG LOGGING - Gamepad output with override status
                logger.debug(f"OUTPUT | Joystick:({final_x}, {final_y}) | Override:{override_active} Cooldown:{self._override_cooldown:.2f}s")
                
                # Passthrough Buttons — only call press/release on state change
                if phy_state:
                    _BTN_MAP = [
                        ("BTN_SOUTH", vg.XUSB_BUTTON.XUSB_GAMEPAD_A),
                        ("BTN_EAST", vg.XUSB_BUTTON.XUSB_GAMEPAD_B),
                        ("BTN_WEST", vg.XUSB_BUTTON.XUSB_GAMEPAD_X),
                        ("BTN_NORTH", vg.XUSB_BUTTON.XUSB_GAMEPAD_Y),
                        ("BTN_START", vg.XUSB_BUTTON.XUSB_GAMEPAD_START),
                        ("BTN_SELECT", vg.XUSB_BUTTON.XUSB_GAMEPAD_BACK),
                        ("BTN_TL", vg.XUSB_BUTTON.XUSB_GAMEPAD_LEFT_SHOULDER),
                        ("BTN_TR", vg.XUSB_BUTTON.XUSB_GAMEPAD_RIGHT_SHOULDER),
                        ("BTN_THUMBL", vg.XUSB_BUTTON.XUSB_GAMEPAD_LEFT_THUMB),
                        ("BTN_THUMBR", vg.XUSB_BUTTON.XUSB_GAMEPAD_RIGHT_THUMB),
                    ]
                    for phy_key, vg_btn in _BTN_MAP:
                        pressed = bool(phy_state.get(phy_key))
                        prev = self._prev_btn_state.get(phy_key)
                        if pressed != prev:
                            if pressed:
                                self.gamepad.press_button(vg_btn)
                            else:
                                self.gamepad.release_button(vg_btn)
                            self._prev_btn_state[phy_key] = pressed

                    # D-Pad (state-change based)
                    dpad_x = phy_state.get("ABS_HAT0X", 0)
                    dpad_y = phy_state.get("ABS_HAT0Y", 0)
                    _DPAD_MAP = [
                        ("DPAD_L", dpad_x < 0, vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_LEFT),
                        ("DPAD_R", dpad_x > 0, vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_RIGHT),
                        ("DPAD_U", dpad_y < 0, vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_UP),
                        ("DPAD_D", dpad_y > 0, vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_DOWN),
                    ]
                    for key, pressed, vg_btn in _DPAD_MAP:
                        prev = self._prev_btn_state.get(key)
                        if pressed != prev:
                            if pressed:
                                self.gamepad.press_button(vg_btn)
                            else:
                                self.gamepad.release_button(vg_btn)
                            self._prev_btn_state[key] = pressed

                    # Triggers
                    self.gamepad.left_trigger(value=phy_state.get("ABS_Z", 0))    # 0-255
                    self.gamepad.right_trigger(value=phy_state.get("ABS_RZ", 0)) # 0-255
                    
                # LOG ALL VGAMEPAD OUTPUT before sending
                btn_state = ""
                if phy_state:
                    btns = []
                    if phy_state.get("BTN_SOUTH"): btns.append("A")
                    if phy_state.get("BTN_EAST"): btns.append("B")
                    if phy_state.get("BTN_WEST"): btns.append("X")
                    if phy_state.get("BTN_NORTH"): btns.append("Y")
                    if phy_state.get("BTN_START"): btns.append("START")
                    if phy_state.get("BTN_SELECT"): btns.append("SELECT")
                    if phy_state.get("BTN_TL"): btns.append("LB")
                    if phy_state.get("BTN_TR"): btns.append("RB")
                    if phy_state.get("BTN_THUMBL"): btns.append("L3")
                    if phy_state.get("BTN_THUMBR"): btns.append("R3")
                    dpad_x = phy_state.get("ABS_HAT0X", 0)
                    dpad_y = phy_state.get("ABS_HAT0Y", 0)
                    if dpad_x < 0: btns.append("DPAD_L")
                    if dpad_x > 0: btns.append("DPAD_R")
                    if dpad_y < 0: btns.append("DPAD_U")
                    if dpad_y > 0: btns.append("DPAD_D")
                    lt = phy_state.get("ABS_Z", 0)
                    rt = phy_state.get("ABS_RZ", 0)
                    btn_state = f"Btns:[{'+'.join(btns) if btns else 'NONE'}] LT:{lt} RT:{rt}"
                else:
                    btn_state = "Btns:[NO_PHY_STATE]"
                
                logger.debug(f"VGAMEPAD | Joy:({final_x},{final_y}) | {btn_state}")
                
                self._safe_gamepad_update()
            
            # Visual Debug
            if hasattr(self, 'debug_mode') and self.debug_mode:
                debug_img = img.copy() if len(img.shape) == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                
                # Draw boxes
                if p1_pos:
                    top_left = (p1_pos[0] - self.t1.shape[1]//2, p1_pos[1] - self.t1.shape[0]//2)
                    bottom_right = (p1_pos[0] + self.t1.shape[1]//2, p1_pos[1] + self.t1.shape[0]//2)
                    cv2.rectangle(debug_img, top_left, bottom_right, (0, 0, 255), 2)
                    cv2.putText(debug_img, f"P1", top_left, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1)
                
                if p2_pos:
                    top_left = (p2_pos[0] - self.t2.shape[1]//2, p2_pos[1] - self.t2.shape[0]//2)
                    bottom_right = (p2_pos[0] + self.t2.shape[1]//2, p2_pos[1] + self.t2.shape[0]//2)
                    cv2.rectangle(debug_img, top_left, bottom_right, (0, 255, 0), 2)
                    cv2.putText(debug_img, f"P2", top_left, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
                    
                cv2.imwrite("debug_status.png", debug_img)
                # Also save exclusion zone overlay
                exclusion_img = draw_exclusion_zones(img)
                cv2.imwrite("debug_exclusions.png", exclusion_img)
                # Also save raw to see what's happening
                # cv2.imwrite("debug_raw.png", img)

            # Logging (commented out for production, uncomment for debug)
            # if p1_pos and p2_pos:
            #     dx = p1_pos[0] - p2_pos[0]
            #     dy = p1_pos[1] - p2_pos[1]
            #     dist = np.sqrt(dx*dx + dy*dy)
            #     if override_active:
            #         print(f"[OVERRIDE] Dist:{dist:.0f} | P1:{p1_pos} P2:{p2_pos} | Out:({final_x}, {final_y})")
            #     elif dist > self.follow_distance:
            #          print(f"[MOVE] Dist:{dist:.0f} | P1:{p1_pos} P2:{p2_pos} | Out:({final_x}, {final_y})")
            #     else:
            #          print(f"[IDLE] Dist:{dist:.0f} | P1:{p1_pos} P2:{p2_pos} | Out:({final_x}, {final_y})")
            # else:
            #     p1_s = f"OK({max_val1:.2f})" if p1_pos else f"LOST({max_val1:.2f})"
            #     p2_s = f"OK({max_val2:.2f})" if p2_pos else f"LOST({max_val2:.2f})"
            #     if override_active:
            #         print(f"[OVERRIDE] P1:{p1_s} P2:{p2_s} | Out:({final_x}, {final_y})")
            #     else:
            #         print(f"[SEARCH] P1:{p1_s} P2:{p2_s} | Out:({final_x}, {final_y})")
            
            elapsed = time.time() - start_time
            
            # --- 4. FPS CALCULATION ---
            fps_counter += 1
            if time.time() - fps_timer >= 1.0:
                current_fps = fps_counter
                fps_counter = 0
                fps_timer = time.time()
                # FPS only printed once per second
                # print(f"[FPS] {current_fps:.1f}")
            
            # --- 5. UPDATE OVERLAY ---
            if self.overlay:
                status_text = ""
                if override_active:
                    status_text = "[MANUAL OVERRIDE]"
                elif p1_pos and p2_pos:
                    dx = p1_pos[0] - p2_pos[0]
                    dy = p1_pos[1] - p2_pos[1]
                    dist = np.sqrt(dx*dx + dy*dy)
                    if dist > self.follow_distance:
                        status_text = "[AUTO FOLLOW]"
                    else:
                        status_text = "[IDLE]"
                else:
                    status_text = "[SEARCHING]"
                
                # Add FPS to status
                status_text += f" | FPS: {current_fps:.0f}"
                
                # Show AUTO-FOLLOW direction in overlay (not manual input)
                self.overlay.update_state(p1_pos, p2_pos, (auto_x, auto_y), status_text)
            
            sleep_time = max(0, 0.016 - elapsed)
            time.sleep(sleep_time)

def main():
    # Legacy entry point
    bot = FollowerBot()
    try:
        bot.start()
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        bot.stop()

if __name__ == "__main__":
    main()
