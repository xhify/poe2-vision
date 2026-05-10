"""
YOLO Training Data Collector for PoE 2 Player Detection.

Captures screenshots from the game window and saves them in YOLO-compatible
directory structure for later annotation and training.

Usage:
    python training/yolo_data_collector.py

Controls:
    SPACE - Manual capture
    +/-   - Increase/decrease auto-capture interval
    P     - Pause/resume auto-capture
    Q     - Quit
"""
import cv2
import numpy as np
import mss
import pygetwindow as gw
import ctypes
import time
import random
import os
from datetime import datetime
import keyboard  # pip install keyboard

# DPI awareness for Windows
try:
    ctypes.windll.user32.SetProcessDPIAware()
except Exception:
    pass


class YoloDataCollector:
    def __init__(self, output_dir="yolo_dataset", interval=2.0, train_ratio=0.8):
        """
        Initialize the data collector.
        
        Args:
            output_dir: Root directory for YOLO dataset
            interval: Seconds between auto-captures
            train_ratio: Ratio of images going to train vs val (0.8 = 80% train)
        """
        self.output_dir = output_dir
        self.interval = interval
        self.train_ratio = train_ratio
        self.paused = False
        self.running = True
        self.capture_count = 0
        self.last_capture_time = 0
        
        # Create directory structure
        self._setup_directories()
        
        # Window capture settings (matching existing capture logic)
        self.TITLE_BAR = 40
        self.BORDER = 8
        self.monitor = None
        
    def _setup_directories(self):
        """Create YOLO-compatible directory structure."""
        dirs = [
            os.path.join(self.output_dir, "images", "train"),
            os.path.join(self.output_dir, "images", "val"),
            os.path.join(self.output_dir, "labels", "train"),
            os.path.join(self.output_dir, "labels", "val"),
        ]
        for d in dirs:
            os.makedirs(d, exist_ok=True)
        print(f"[Setup] Dataset directory: {os.path.abspath(self.output_dir)}")
        
    def _find_game_window(self):
        """Find and configure the game window for capture."""
        try:
            windows = gw.getWindowsWithTitle('Path of Exile 2')
            if not windows:
                return False
                
            win = windows[0]
            self.monitor = {
                "top": int(win.top) + self.TITLE_BAR,
                "left": int(win.left) + self.BORDER,
                "width": int(win.width) - (self.BORDER * 2),
                "height": int(win.height) - self.TITLE_BAR - self.BORDER
            }
            return True
        except Exception as e:
            print(f"[Error] Finding game window: {e}")
            return False
            
    def _capture_frame(self, sct):
        """Capture a single frame from the game window."""
        try:
            screenshot = sct.grab(self.monitor)
            img = np.array(screenshot)
            
            # Convert BGRA to BGR
            if img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            return img
        except Exception as e:
            print(f"[Error] Capture failed: {e}")
            return None
            
    def _save_frame(self, img):
        """Save frame to appropriate train/val directory."""
        # Generate filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"frame_{timestamp}_{self.capture_count:04d}.png"
        
        # Randomly assign to train or val
        subset = "train" if random.random() < self.train_ratio else "val"
        filepath = os.path.join(self.output_dir, "images", subset, filename)
        
        cv2.imwrite(filepath, img)
        self.capture_count += 1
        
        print(f"[Saved] {subset}/{filename} (Total: {self.capture_count})")
        return filepath
        
    def _handle_input(self):
        """Handle keyboard input."""
        # Manual capture
        if keyboard.is_pressed('space'):
            return 'capture'
        # Pause/resume
        if keyboard.is_pressed('p'):
            return 'pause'
        # Increase interval
        if keyboard.is_pressed('+') or keyboard.is_pressed('='):
            return 'increase'
        # Decrease interval
        if keyboard.is_pressed('-'):
            return 'decrease'
        # Quit
        if keyboard.is_pressed('q'):
            return 'quit'
        return None
        
    def run(self):
        """Main collection loop."""
        print("\n" + "="*50)
        print("  YOLO Training Data Collector")
        print("="*50)
        print(f"\n[Config]")
        print(f"  Output: {os.path.abspath(self.output_dir)}")
        print(f"  Interval: {self.interval}s")
        print(f"  Train ratio: {self.train_ratio*100:.0f}%")
        print(f"\n[Controls]")
        print(f"  SPACE  - Manual capture")
        print(f"  +/-    - Adjust interval")
        print(f"  P      - Pause/Resume")
        print(f"  Q      - Quit")
        print("\n" + "="*50)
        
        # Find game window
        print("\n[Info] Looking for 'Path of Exile 2' window...")
        while not self._find_game_window():
            print("[Waiting] Game window not found. Retrying in 2s...")
            time.sleep(2)
            if keyboard.is_pressed('q'):
                print("[Exit] User quit.")
                return
                
        print(f"[Ready] Game window found! Monitor: {self.monitor}")
        print("[Info] Starting capture loop...\n")
        
        last_key_time = 0
        key_cooldown = 0.3  # Prevent key repeat
        
        with mss.mss() as sct:
            while self.running:
                current_time = time.time()
                
                # Handle keyboard input with cooldown
                if current_time - last_key_time > key_cooldown:
                    action = self._handle_input()
                    
                    if action == 'capture':
                        img = self._capture_frame(sct)
                        if img is not None:
                            self._save_frame(img)
                        last_key_time = current_time
                        
                    elif action == 'pause':
                        self.paused = not self.paused
                        status = "PAUSED" if self.paused else "RESUMED"
                        print(f"[Status] Auto-capture {status}")
                        last_key_time = current_time
                        
                    elif action == 'increase':
                        self.interval = min(10.0, self.interval + 0.5)
                        print(f"[Config] Interval: {self.interval}s")
                        last_key_time = current_time
                        
                    elif action == 'decrease':
                        self.interval = max(0.5, self.interval - 0.5)
                        print(f"[Config] Interval: {self.interval}s")
                        last_key_time = current_time
                        
                    elif action == 'quit':
                        print("\n[Exit] Quitting...")
                        self.running = False
                        break
                
                # Auto-capture (if not paused)
                if not self.paused and (current_time - self.last_capture_time >= self.interval):
                    img = self._capture_frame(sct)
                    if img is not None:
                        self._save_frame(img)
                    self.last_capture_time = current_time
                
                # Small sleep to prevent CPU spinning
                time.sleep(0.05)
                
        print(f"\n[Done] Total frames captured: {self.capture_count}")
        print(f"[Done] Dataset saved to: {os.path.abspath(self.output_dir)}")


def main():
    collector = YoloDataCollector(
        output_dir="yolo_dataset",
        interval=2.0,      # Capture every 2 seconds
        train_ratio=0.8    # 80% train, 20% val
    )
    collector.run()


if __name__ == "__main__":
    main()
