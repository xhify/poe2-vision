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
from gamepad_reader import GamepadReader
from overlay import GameOverlay


class CaptureThread:
    """Separate thread for screen capture to improve performance."""
    
    def __init__(self, monitor):
        self.monitor = monitor
        self.running = False
        self.thread = None
        self.frame_queue = queue.Queue(maxsize=2)  # Keep only latest 2 frames
        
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
            return frame
        except:
            return None
            
    def _capture_loop(self):
        with mss.mss() as sct:
            while self.running:
                try:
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
                    print(f"Capture error: {e}")
                    
                time.sleep(0.005)  # ~200 FPS capture rate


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
        
        # Load resources immediately
        self._init_gamepad()
        self._load_templates()
        self._setup_monitor()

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
                     self.overlay = GameOverlay(geo)
                     self.overlay.start()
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
        print("Initializing Controller...")
        try:
            self.gamepad = vg.VX360Gamepad()
        except Exception as e:
            print(f"Failed to create gamepad: {e}")

    def _load_templates(self):
        print("Loading Templates...")
        t1_orig = cv2.imread("template_p1.png")
        t2_orig = cv2.imread("template_p2.png")
        
        if t1_orig is None or t2_orig is None:
            print("Error: Templates not found. Run pick_coords.py first.")
            return

        self.t1_orig = t1_orig
        self.t2_orig = t2_orig
        # Preprocess templates WITHOUT masking (we need the full template content)
        self.t1 = self.preprocess(t1_orig, mask_top_left=False)
        self.t2 = self.preprocess(t2_orig, mask_top_left=False)
        
        # Debug: Save what the machine sees
        cv2.imwrite("debug_template_p1_thresh.png", self.t1)
        cv2.imwrite("debug_template_p2_thresh.png", self.t2)
        print("Saved debug processed templates.")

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
        print("Bot Stopped.")

    def update_debug(self, enabled):
        self.debug_mode = enabled
        print(f"Debug Mode: {self.debug_mode}")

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
            
            if self.physical_reader:
                phy_state = self.physical_reader.get_state()
                
                # Check for stick activity (Deadzone ~4000)
                phy_x = phy_state.get("ABS_X", 0)
                phy_y = phy_state.get("ABS_Y", 0)
                
                # Debug Raw Input
                if abs(phy_x) > 4000 or abs(phy_y) > 4000:
                    print(f"RAW INPUT: {phy_x}, {phy_y}")

                # Convert inputs raw (-32768 to 32767) if needed usually direct map is fine
                # Check magnitude
                mag = np.sqrt(phy_x**2 + phy_y**2)
                if mag > 5000:
                    override_active = True
                    print(f"Manual Override Triggered! Mag: {mag}")

            # --- 1. CAPTURE & DETECT ---
            # Get frame from capture thread (non-blocking)
            img = None
            if self.capture_thread:
                img = self.capture_thread.get_frame()
            
            if img is None:
                time.sleep(0.01)
                continue
                
            img_proc = self.preprocess(img, mask_top_left=True)

            p1_pos = None
            p2_pos = None
            
            # ... (Detection Logic as before) ...
            res1 = cv2.matchTemplate(img_proc, self.t1, cv2.TM_CCOEFF_NORMED)
            res1[0:150, 0:150] = 0
            _, max_val1, _, max_loc1 = cv2.minMaxLoc(res1)
            if max_val1 > 0.8: 
                 p1_pos = (max_loc1[0] + self.t1.shape[1]//2, max_loc1[1] + self.t1.shape[0]//2)
                 
            res2 = cv2.matchTemplate(img_proc, self.t2, cv2.TM_CCOEFF_NORMED)
            res2[0:150, 0:150] = 0
            _, max_val2, _, max_loc2 = cv2.minMaxLoc(res2)
            if max_val2 > 0.8:
                p2_pos = (max_loc2[0] + self.t2.shape[1]//2, max_loc2[1] + self.t2.shape[0]//2)

            # --- 2. CONTROL ARBITRATION ---
            final_x = 0
            final_y = 0

            if override_active and phy_state:
                # Use Physical Input
                # inputs lib gives standard ints, vgamepad takes same
                final_x = phy_state.get("ABS_X", 0)
                # inputs Y is usually inverted relative to screen Cartesian? 
                # Xbox: Up is Negative Y in raw input usually? Or Positive?
                # vgamepad: Y up is positive.
                # inputs: Y up is usually negative (-32768).
                # Let's trust 1:1 passthrough first, if inverted we fix.
                final_y = phy_state.get("ABS_Y", 0)
                # Note: vgamepad expects Y up to be positive usually.
                # inputs library gives raw values.
                # User reported Y is inverted.
                # Previous code: final_y = -final_y (Assuming Up is negative)
                # New code: final_y = final_y (Assuming Up is positive/matching vgamepad)
                # NOTE: If it was ALREADY inverted by -final_y and user says "it is inverted",
                # removing the minus sign should fix it.
                final_y = phy_state.get("ABS_Y", 0) 
                
            else:
                # Auto Follow Logic
                target_x = 0
                target_y = 0
                
                if p1_pos and p2_pos:
                    dx = p1_pos[0] - p2_pos[0]
                    dy = p1_pos[1] - p2_pos[1]
                    dist = np.sqrt(dx*dx + dy*dy)

                    if dist > self.follow_distance:
                        norm_x = dx / dist
                        norm_y = dy / dist
                        target_x = norm_x * self.max_speed
                        target_y = -norm_y * self.max_speed
                        
                        target_x += random.randint(-self.random_noise, self.random_noise)
                        target_y += random.randint(-self.random_noise, self.random_noise)
                    
                    # Apply smoothing
                    curr_x += (target_x - curr_x) * self.smooth_factor
                    curr_y += (target_y - curr_y) * self.smooth_factor
                    
                    auto_x = int(curr_x)
                    auto_y = int(curr_y)
                    
                    if abs(auto_x) > 2000 or abs(auto_y) > 2000:
                         final_x = auto_x
                         final_y = auto_y

            # Clamp
            final_x = max(min(final_x, 32767), -32768)
            final_y = max(min(final_y, 32767), -32768)

            # --- 3. OUTPUT TO VGAMEPAD ---
            if self.gamepad:
                # Debug Output
                # if override_active:
                #    print(f"Sending to VGamepad: {final_x}, {final_y}")
                    
                self.gamepad.left_joystick(x_value=int(final_x), y_value=int(final_y))
                
                # Passthrough Buttons (Simple 1:1)
                if phy_state:
                    # Map inputs codes to vgamepad
                    # This is a bit verbose, simplified for now:
                    # Buttons:
                    if phy_state.get("BTN_SOUTH"): self.gamepad.press_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_A)
                    else: self.gamepad.release_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_A)
                    
                    if phy_state.get("BTN_EAST"): self.gamepad.press_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_B)
                    else: self.gamepad.release_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_B)
                    
                    if phy_state.get("BTN_WEST"): self.gamepad.press_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_X)
                    else: self.gamepad.release_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_X)
                    
                    if phy_state.get("BTN_NORTH"): self.gamepad.press_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_Y)
                    else: self.gamepad.release_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_Y)

                    # Triggers
                    self.gamepad.left_trigger(value=phy_state.get("ABS_Z", 0))    # 0-255
                    self.gamepad.right_trigger(value=phy_state.get("ABS_RZ", 0)) # 0-255
                    
                self.gamepad.update()
            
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

            # Logging
            if p1_pos and p2_pos:
                dx = p1_pos[0] - p2_pos[0]
                dy = p1_pos[1] - p2_pos[1]
                dist = np.sqrt(dx*dx + dy*dy)
                if override_active:
                    print(f"[OVERRIDE] Dist:{dist:.0f} | P1:{p1_pos} P2:{p2_pos} | Out:({final_x}, {final_y})")
                elif dist > self.follow_distance:
                     print(f"[MOVE] Dist:{dist:.0f} | P1:{p1_pos} P2:{p2_pos} | Out:({final_x}, {final_y})")
                else:
                     print(f"[IDLE] Dist:{dist:.0f} | P1:{p1_pos} P2:{p2_pos} | Out:({final_x}, {final_y})")
            else:
                p1_s = f"OK({max_val1:.2f})" if p1_pos else f"LOST({max_val1:.2f})"
                p2_s = f"OK({max_val2:.2f})" if p2_pos else f"LOST({max_val2:.2f})"
                if override_active:
                    print(f"[OVERRIDE] P1:{p1_s} P2:{p2_s} | Out:({final_x}, {final_y})")
                else:
                    print(f"[SEARCH] P1:{p1_s} P2:{p2_s} | Out:({final_x}, {final_y})")
            
            elapsed = time.time() - start_time
            
            # --- 4. FPS CALCULATION ---
            fps_counter += 1
            if time.time() - fps_timer >= 1.0:
                current_fps = fps_counter
                fps_counter = 0
                fps_timer = time.time()
                print(f"[FPS] {current_fps:.1f}")
            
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
                
                self.overlay.update_state(p1_pos, p2_pos, (final_x, final_y), status_text)
            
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
