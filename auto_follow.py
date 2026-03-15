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

# GPU Acceleration (optional)
try:
    from gpu_matcher import GPUTemplateMatcher, CUDA_AVAILABLE
    GPU_ENABLED = CUDA_AVAILABLE
except ImportError:
    GPU_ENABLED = False
    print("[GPU] gpu_matcher not found, using CPU")

# Color-based detection (fast)
from color_detector import detect_hybrid, detect_hybrid_roi

# YOLO-based detection (accurate)
try:
    from yolo_detector import YoloDetector
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("[YOLO] yolo_detector not available")


class CaptureThread:
    """Separate thread for screen capture to improve performance."""
    
    def __init__(self, monitor):
        self.monitor = monitor
        self.running = False
        self.thread = None
        self.frame_queue = queue.Queue(maxsize=2)  # Keep only latest 2 frames
        self._last_frame = None  # Store last frame for manual capture
        
    def start(self):
        if self.running:
            return
        self.running = True
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()
        
    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=0.5)
            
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
        except:
            return None
    
    def get_last_frame(self):
        """Get last captured frame (for manual capture). Always returns a copy."""
        if self._last_frame is not None:
            return self._last_frame.copy()
        return None
            
    def _capture_loop(self):
        sct = None
        while self.running:
            try:
                if sct is None:
                    sct = mss.mss()
                    
                screenshot = sct.grab(self.monitor)
                img = np.array(screenshot)
                
                # If queue is full, remove old frame
                if self.frame_queue.full():
                    try:
                        self.frame_queue.get_nowait()
                    except:
                        pass
                
                self.frame_queue.put(img)
            except Exception as e:
                # Suppress repetitive thread-local errors logs if they flood
                err_str = str(e)
                if "_thread._local" in err_str:
                     # This is a known MSS/threading issue, resetting MSS instance usually fixes it
                     pass 
                else:
                    print(f"Capture error: {e}")
                
                # Critical error, reset MSS
                try:
                    if sct: sct.close()
                except:
                    pass
                sct = None
                time.sleep(0.1)  # Brief pause before retry
                
            time.sleep(0.015)  # Limit to ~60 FPS to save CPU/GIL for inference thread


class FollowerBot:
    def __init__(self):
        # Configuration (Default Values)
        self.follow_distance = 150
        self.max_speed = 32767
        self.smooth_factor = 0.15
        self.random_noise = 3000
        self.threshold_val = 150
        
        # State
        self.running = False
        self.thread = None
        self.gamepad = None
        self.sct = None
        self.monitor = None
        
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
        
        # Create failure save directory
        import os
        if not os.path.exists(self._failure_save_dir):
            os.makedirs(self._failure_save_dir)
        
        # Detection mode: "color" or "yolo"
        self.detection_mode = "color"  # Default to color detection
        self.yolo_detector = None      # Lazy-loaded YOLO detector
        
        # GUI callbacks (set by GUI)
        self.gui_callback = None   # For visualization updates
        self.log_callback = None   # For log messages
        
        # Load resources immediately
        self._init_gamepad()
        self._load_templates()
        self._setup_monitor()
    
    def _log(self, message):
        """Log a message to GUI and/or console."""
        if self.log_callback:
            try:
                self.log_callback(message)
            except:
                pass
        # Also print to console for debugging when GUI not available
        # print(message)  # Disabled to reduce terminal spam

    def update_overlay_setting(self, enabled):
        self.overlay_enabled = enabled
        print(f"Overlay Enabled: {enabled}")
        
        if enabled:
            # If bot is running but overlay not started, start it
            if self.running and not self.overlay:
                if self.monitor:
                     geo = f"{self.monitor['width']}x{self.monitor['height']}+{self.monitor['left']}+{self.monitor['top']}"
                     print(f"[Overlay] Dynamically starting with geometry: {geo}")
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
                     print(f"[Overlay] Starting with geometry: {geo}")
                     try:
                        self.overlay = GameOverlay(geo)
                        self.overlay.start()
                     except Exception as e:
                        print(f"[Overlay] Failed to start: {e}")
                        self.overlay = None
                else:
                    print("[Overlay] FAILED: No monitor detected.")
            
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
            self._log("✅ Virtual gamepad created successfully")
        except Exception as e:
            self.gamepad = None
            self._gamepad_connected = False
            self._notify_gamepad_status("error", f"Failed to create gamepad: {e}")
            self._log(f"❌ Failed to create gamepad: {e}")
    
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
        print(f"🔄 Reconnecting gamepad (attempt #{self._gamepad_reconnect_count})...")
        
        try:
            self.gamepad = vg.VX360Gamepad()
            self._gamepad_connected = True
            self._notify_gamepad_status("connected", f"Reconnected after {self._gamepad_reconnect_count} attempts")
            print(f"✅ Gamepad reconnected!")
            return True
        except Exception as e:
            self._gamepad_connected = False
            self._notify_gamepad_status("error", f"Reconnect failed: {e}")
            print(f"❌ Reconnect failed: {e}")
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
            self._log("❌ Error: Templates not found. Run pick_coords.py first.")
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
        # We only use sct locally here to find the monitor. 
        # The main loop will create its own instance for thread safety.
        with mss.mss() as sct:
            # Find Game Window
            try:
                windows = gw.getWindowsWithTitle('Path of Exile 2')
                if not windows:
                    print("Game window not found! Using primary monitor.")
                    self.monitor = sct.monitors[1]
                else:
                    win = windows[0]
                    TITLE_BAR = 40
                    BORDER = 8
                    self.monitor = {
                        "top": int(win.top) + TITLE_BAR,
                        "left": int(win.left) + BORDER,
                        "width": int(win.width) - (BORDER * 2),
                        "height": int(win.height) - TITLE_BAR - BORDER
                    }
                    print(f"Captured Game Window (Inner): {self.monitor}")
            except Exception as e:
                print(f"Window search failed: {e}. Using primary monitor.")
                self.monitor = sct.monitors[1]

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

    def update_config(self, distance, smooth, noise, threshold):
        """Update params on the fly."""
        self.follow_distance = distance
        self.smooth_factor = smooth
        self.random_noise = noise
        
        # If threshold changed, re-process templates
        if threshold != self.threshold_val:
            self.threshold_val = threshold
            if hasattr(self, 't1_orig'):
                self.t1 = self.preprocess(self.t1_orig)
                self.t2 = self.preprocess(self.t2_orig)
                print(f"Config Updated: Threshold -> {self.threshold_val}")

    def update_override_config(self, threshold=None, cooldown=None, blend=None):
        """Update manual override settings on the fly."""
        if threshold is not None:
            self.override_threshold = threshold
        if cooldown is not None:
            self.override_cooldown_time = cooldown
        if blend is not None:
            self.override_blend_time = blend
        print(f"Override Config Updated: Threshold={self.override_threshold}, Cooldown={self.override_cooldown_time}s, Blend={self.override_blend_time}s")

    def set_detection_mode(self, mode):
        """Set detection mode: 'color' or 'yolo'."""
        if mode == "yolo":
            if not YOLO_AVAILABLE:
                print("[YOLO] YOLO detector not available, staying on color mode")
                return False
            
            # Lazy-load YOLO detector
            if self.yolo_detector is None:
                print("[YOLO] Loading YOLO model...")
                self.yolo_detector = YoloDetector()
                if not self.yolo_detector.is_ready():
                    print("[YOLO] Failed to load model, staying on color mode")
                    return False
            
            self.detection_mode = "yolo"
            print("[YOLO] Detection mode: YOLO")
            return True
        else:
            self.detection_mode = "color"
            print("[COLOR] Detection mode: Color")
            return True
    
    def get_detection_mode(self):
        """Get current detection mode."""
        return self.detection_mode

    def _load_yolo_async(self, model_path=None):
        """Load YOLO model in a background thread."""
        try:
            print(f"[YOLO] Starting background model loading... Path: {model_path or 'Default'}")
            # If we are reloading a new model, force re-creation
            self.yolo_detector = YoloDetector(model_path)
            if self.yolo_detector.is_ready():
                 print("[YOLO] Model loaded successfully in background.")
                 self.detection_mode = "yolo"
            else:
                 print("[YOLO] Background load failed.")
        except Exception as e:
            print(f"[YOLO] Background load error: {e}")

    def set_detection_mode(self, mode, model_path=None):
        """Set detection mode: 'color' or 'yolo'. Optional model_path for YOLO."""
        if mode == "yolo":
            if not YOLO_AVAILABLE:
                print("[YOLO] YOLO detector not available, staying on color mode")
                return False
            
            # Check if we need to load/reload
            # Reload if: Detector is None OR (Detector exists AND specific path requested AND path differs)
            should_load = False
            if self.yolo_detector is None:
                should_load = True
            elif model_path is not None and self.yolo_detector.model_path != model_path:
                 should_load = True
                 print(f"[YOLO] Switching model to: {model_path}")

            if should_load:
                # If calling from GUI thread, do this async to avoid freeze
                if threading.current_thread() is threading.main_thread():
                     print("[YOLO] Triggering async model load...")
                     threading.Thread(target=self._load_yolo_async, args=(model_path,), daemon=True).start()
                     # Return True immediately, but mode will update when loaded
                     return True
                else:
                    # Blocking load if already in a worker thread
                    print("[YOLO] Loading YOLO model (blocking)...")
                    self.yolo_detector = YoloDetector(model_path)
            
            if self.yolo_detector and self.yolo_detector.is_ready():
                self.detection_mode = "yolo"
                print("[YOLO] Detection mode: YOLO")
                return True
            else:
                 print("[YOLO] Keep waiting for async load...")
                 return True # Return true as async load is pending
        else:
            self.detection_mode = "color"
            print("[COLOR] Detection mode: Color")
            return True

    def start(self, controller_index=None):
        if not self.running:
            self.running = True
            
            # Start Physical Reader if valid index provided
            if controller_index is not None:
                try:
                    self.physical_reader = GamepadReader(controller_index)
                    if self.physical_reader.start():
                        print(f"Physical Passthrough Active on Index {controller_index}")
                    else:
                        print("Failed to start Physical Reader")
                        self.physical_reader = None
                except Exception as e:
                    print(f"Physical Reader Error: {e}")
                    self.physical_reader = None
            
            # Start capture thread for parallel screenshot capture
            if self.monitor:
                self.capture_thread = CaptureThread(self.monitor)
                self.capture_thread.start()
                print("[Perf] Capture thread started.")
            
            # Start main processing loop
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()
            print("Bot Started.")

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
        
        print("Follower Loop Running...")
        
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
            if self.capture_thread:
                img = self.capture_thread.get_frame()
            
            t_capture = time.time() - t0
            
            if img is None:
                time.sleep(0.01)
                continue
            
            # --- Detection based on current mode ---
            t3_start = time.time()
            
            if self.detection_mode == "yolo" and self.yolo_detector and self.yolo_detector.is_ready():
                # YOLO detection - Convert BGRA to BGR if needed
                img_for_yolo = img
                if img.shape[2] == 4:
                    img_for_yolo = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
                
                p1_pos, p1_conf, p2_pos, p2_conf = self.yolo_detector.detect(img_for_yolo, conf_threshold=0.4)
            else:
                # Color-based hybrid detection with ROI around last known positions
                p1_pos, p1_conf, p2_pos, p2_conf = detect_hybrid_roi(
                    img, self.t1, self.t2, 
                    p1_prev=self.last_p1_pos, 
                    p2_prev=self.last_p2_pos, 
                    roi_size=400, 
                    threshold=0.45
                )
            
            # --- Tracking & Inertia Logic ---
            # Update P1 state
            p1_detected_now = p1_pos is not None
            if p1_pos:
                self.last_p1_pos = p1_pos
                self.p1_lost_frames = 0
            else:
                self.p1_lost_frames += 1
                p1_pos = self.last_p1_pos  # Ghosting: use last known
                
            # Update P2 state
            p2_detected_now = p2_pos is not None
            if p2_pos:
                self.last_p2_pos = p2_pos
                self.p2_lost_frames = 0
            else:
                self.p2_lost_frames += 1
                p2_pos = self.last_p2_pos  # Ghosting: use last known
            
            # --- Auto-save on detection failure ---
            # Save screenshot when detection fails (once per failure, rate limited)
            if self.auto_save_failures:
                now = time.time()
                # Check if this is a NEW failure (was detected, now lost)
                p1_just_lost = self._p1_was_detected and not p1_detected_now
                p2_just_lost = self._p2_was_detected and not p2_detected_now
                
                if (p1_just_lost or p2_just_lost) and (now - self._last_save_time >= self._min_save_interval):
                    # Save the failure screenshot
                    timestamp = time.strftime("%Y%m%d_%H%M%S")
                    lost_who = []
                    if p1_just_lost: lost_who.append("P1")
                    if p2_just_lost: lost_who.append("P2")
                    filename = f"{self._failure_save_dir}/fail_{timestamp}_{'_'.join(lost_who)}.png"
                    cv2.imwrite(filename, img)
                    self._last_save_time = now
                    logger.warning(f"DETECTION LOST | {'+'.join(lost_who)} | Saved: {filename}")
                    print(f"[SAVE] Detection failure captured: {filename}")
                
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
            if p1_pos and p2_pos and self.p1_lost_frames < self.GHOST_FRAMES and self.p2_lost_frames < self.GHOST_FRAMES:
                dx = p1_pos[0] - p2_pos[0]
                dy = p1_pos[1] - p2_pos[1]
                dist = np.sqrt(dx*dx + dy*dy)

                if dist > self.follow_distance:
                    norm_x = dx / dist
                    norm_y = dy / dist
                    target_x = norm_x * self.max_speed
                    target_y = -norm_y * self.max_speed  # Gamepad Y is inverted
                    target_x += random.randint(-self.random_noise, self.random_noise)
                    target_y += random.randint(-self.random_noise, self.random_noise)
            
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
                        log_msg = f"Detect:{t_detect*1000:.1f}ms | P1:{p1_conf:.2f} P2:{p2_conf:.2f}"
                    self.gui_callback(frame_to_send, p1_pos, p1_conf, p2_pos, p2_conf, (auto_x, auto_y), log_msg)
                except Exception as e:
                    pass  # Ignore callback errors

            if override_active and phy_state:
                # --- MANUAL OVERRIDE MODE ---
                # Decrement cooldown timer
                if self._override_cooldown > 0:
                    self._override_cooldown -= 0.016  # ~60fps frame time
                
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
                # This ensures manual input is responsive without artificial delay
                if not hasattr(self, '_last_output_x'):
                    self._last_output_x = 0
                    self._last_output_y = 0
                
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
                
                # Passthrough Buttons (Simple 1:1)
                if phy_state:
                    # Face buttons
                    if phy_state.get("BTN_SOUTH"): self.gamepad.press_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_A)
                    else: self.gamepad.release_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_A)
                    
                    if phy_state.get("BTN_EAST"): self.gamepad.press_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_B)
                    else: self.gamepad.release_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_B)
                    
                    if phy_state.get("BTN_WEST"): self.gamepad.press_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_X)
                    else: self.gamepad.release_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_X)
                    
                    if phy_state.get("BTN_NORTH"): self.gamepad.press_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_Y)
                    else: self.gamepad.release_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_Y)
                    
                    # Start / Select (Back) - Now enabled for passthrough
                    if phy_state.get("BTN_START"): self.gamepad.press_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_START)
                    else: self.gamepad.release_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_START)
                    
                    if phy_state.get("BTN_SELECT"): self.gamepad.press_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_BACK)
                    else: self.gamepad.release_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_BACK)
                    
                    # Bumpers (LB/RB)
                    if phy_state.get("BTN_TL"): self.gamepad.press_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_LEFT_SHOULDER)
                    else: self.gamepad.release_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_LEFT_SHOULDER)
                    
                    if phy_state.get("BTN_TR"): self.gamepad.press_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_RIGHT_SHOULDER)
                    else: self.gamepad.release_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_RIGHT_SHOULDER)
                    
                    # Thumb buttons (L3/R3)
                    if phy_state.get("BTN_THUMBL"): self.gamepad.press_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_LEFT_THUMB)
                    else: self.gamepad.release_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_LEFT_THUMB)
                    
                    if phy_state.get("BTN_THUMBR"): self.gamepad.press_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_RIGHT_THUMB)
                    else: self.gamepad.release_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_RIGHT_THUMB)
                    
                    # D-Pad
                    dpad_x = phy_state.get("ABS_HAT0X", 0)
                    dpad_y = phy_state.get("ABS_HAT0Y", 0)
                    if dpad_x < 0: self.gamepad.press_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_LEFT)
                    else: self.gamepad.release_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_LEFT)
                    if dpad_x > 0: self.gamepad.press_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_RIGHT)
                    else: self.gamepad.release_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_RIGHT)
                    if dpad_y < 0: self.gamepad.press_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_UP)
                    else: self.gamepad.release_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_UP)
                    if dpad_y > 0: self.gamepad.press_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_DOWN)
                    else: self.gamepad.release_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_DOWN)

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
                debug_img = cv2.cvtColor(img_proc, cv2.COLOR_GRAY2BGR)
                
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
