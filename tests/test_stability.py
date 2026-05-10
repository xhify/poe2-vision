"""
Virtual Gamepad Long-Running Stability Test
Runs continuously to detect intermittent issues that cause game pauses.

Press Ctrl+C to stop the test.
"""
import vgamepad as vg
import time
import random
import sys
from datetime import datetime

class StabilityTest:
    def __init__(self):
        print("=" * 70)
        print("  Virtual Gamepad Stability Test (Long-Running)")
        print("  Press Ctrl+C to stop")
        print("=" * 70)
        
        self.gamepad = vg.VX360Gamepad()
        self.start_time = time.time()
        self.frame_count = 0
        self.error_count = 0
        self.button_events = 0
        self.joystick_updates = 0
        
        # All buttons for testing
        self.buttons = [
            ("A", vg.XUSB_BUTTON.XUSB_GAMEPAD_A),
            ("B", vg.XUSB_BUTTON.XUSB_GAMEPAD_B),
            ("X", vg.XUSB_BUTTON.XUSB_GAMEPAD_X),
            ("Y", vg.XUSB_BUTTON.XUSB_GAMEPAD_Y),
            ("LB", vg.XUSB_BUTTON.XUSB_GAMEPAD_LEFT_SHOULDER),
            ("RB", vg.XUSB_BUTTON.XUSB_GAMEPAD_RIGHT_SHOULDER),
            ("START", vg.XUSB_BUTTON.XUSB_GAMEPAD_START),
            ("BACK", vg.XUSB_BUTTON.XUSB_GAMEPAD_BACK),
        ]
        
        # Track button states (simulates physical controller state)
        self.button_states = {name: False for name, _ in self.buttons}
        
        # For anomaly detection
        self.last_update_time = time.time()
        self.anomalies = []
    
    def log(self, message, level="INFO"):
        timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        print(f"[{timestamp}] [{level}] {message}")
        
        if level == "ERROR" or level == "ANOMALY":
            self.anomalies.append((timestamp, message))
    
    def simulate_movement(self):
        """Simulate joystick movement similar to auto_follow"""
        # Random walk movement
        angle = (self.frame_count * 0.1) % 360
        import math
        
        magnitude = random.randint(5000, 25000)
        x = int(magnitude * math.cos(math.radians(angle)))
        y = int(magnitude * math.sin(math.radians(angle)))
        
        # Sometimes add noise like anti-disconnect
        if random.random() < 0.1:
            x = random.randint(-300, 300)
            y = random.randint(-300, 300)
        
        try:
            self.gamepad.left_joystick(x_value=x, y_value=y)
            self.joystick_updates += 1
        except Exception as e:
            self.log(f"Joystick error: {e}", "ERROR")
            self.error_count += 1
    
    def simulate_button_passthrough(self):
        """Simulate the button passthrough logic from auto_follow"""
        # This is the EXACT pattern used in auto_follow.py:
        # Every frame, we call press if True, release if False
        
        for name, button in self.buttons:
            try:
                # Simulate: randomly some buttons are "pressed" on physical controller
                # (In real usage, this comes from physical controller state)
                is_pressed = self.button_states[name]
                
                if is_pressed:
                    self.gamepad.press_button(button)
                else:
                    self.gamepad.release_button(button)
                
                self.button_events += 1
            except Exception as e:
                self.log(f"Button {name} error: {e}", "ERROR")
                self.error_count += 1
        
        # Randomly toggle button states (simulates user input)
        if random.random() < 0.02:  # 2% chance per frame
            name = random.choice([n for n, _ in self.buttons])
            self.button_states[name] = not self.button_states[name]
            if self.button_states[name]:
                self.log(f"Button {name} PRESSED", "BUTTON")
            else:
                self.log(f"Button {name} RELEASED", "BUTTON")
    
    def check_timing_anomaly(self):
        """Check for timing anomalies that might indicate issues"""
        now = time.time()
        delta = now - self.last_update_time
        
        # Normal frame time is ~16ms (60fps)
        # Flag if we see delays > 100ms
        if delta > 0.1:
            self.log(f"Frame delay anomaly: {delta*1000:.1f}ms", "ANOMALY")
        
        self.last_update_time = now
    
    def update(self):
        """Send update to virtual gamepad"""
        try:
            self.gamepad.update()
        except Exception as e:
            self.log(f"Update error: {e}", "ERROR")
            self.error_count += 1
    
    def print_status(self):
        """Print periodic status update"""
        elapsed = time.time() - self.start_time
        fps = self.frame_count / elapsed if elapsed > 0 else 0
        
        print(f"\r[STATUS] Time: {elapsed:.0f}s | Frames: {self.frame_count} | "
              f"FPS: {fps:.1f} | Errors: {self.error_count} | "
              f"Anomalies: {len(self.anomalies)}    ", end="")
    
    def run(self, target_fps=60):
        """Run the stability test"""
        frame_time = 1.0 / target_fps
        status_interval = 30  # Print status every 30 frames
        
        self.log(f"Starting stability test at {target_fps} FPS target")
        self.log("Simulating: joystick movement + button passthrough")
        print("-" * 70)
        
        try:
            while True:
                frame_start = time.time()
                
                # Check timing
                self.check_timing_anomaly()
                
                # Simulate operations
                self.simulate_movement()
                self.simulate_button_passthrough()
                self.update()
                
                self.frame_count += 1
                
                # Print status periodically
                if self.frame_count % status_interval == 0:
                    self.print_status()
                
                # Maintain frame rate
                elapsed = time.time() - frame_start
                sleep_time = frame_time - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)
                    
        except KeyboardInterrupt:
            print("\n")
            self.log("Test stopped by user")
            self.print_summary()
    
    def print_summary(self):
        """Print final summary"""
        elapsed = time.time() - self.start_time
        
        print("\n" + "=" * 70)
        print("  STABILITY TEST SUMMARY")
        print("=" * 70)
        print(f"  Duration: {elapsed:.1f} seconds ({elapsed/60:.1f} minutes)")
        print(f"  Total Frames: {self.frame_count}")
        print(f"  Average FPS: {self.frame_count/elapsed:.1f}")
        print(f"  Joystick Updates: {self.joystick_updates}")
        print(f"  Button Events: {self.button_events}")
        print(f"  Errors: {self.error_count}")
        print(f"  Timing Anomalies: {len(self.anomalies)}")
        
        if self.anomalies:
            print("\n  ANOMALIES DETECTED:")
            for ts, msg in self.anomalies[-10:]:  # Show last 10
                print(f"    [{ts}] {msg}")
            if len(self.anomalies) > 10:
                print(f"    ... and {len(self.anomalies) - 10} more")
        
        print("=" * 70)
        
        if self.error_count == 0 and len(self.anomalies) == 0:
            print("  ✓ No issues detected during test")
        else:
            print("  ⚠ Issues detected - review anomalies above")
        
        # Save log
        log_filename = f"stability_test_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        with open(log_filename, 'w') as f:
            f.write(f"Duration: {elapsed:.1f}s\n")
            f.write(f"Frames: {self.frame_count}\n")
            f.write(f"Errors: {self.error_count}\n")
            f.write(f"\nAnomalies:\n")
            for ts, msg in self.anomalies:
                f.write(f"  [{ts}] {msg}\n")
        print(f"\n  Log saved to: {log_filename}")


if __name__ == "__main__":
    print("\n⚠ WARNING: This will continuously send inputs to the virtual gamepad!")
    print("⚠ Keep the game OPEN to test for pause issues!")
    print("⚠ Press Ctrl+C to stop the test.\n")
    
    input("Press Enter to start long-running test...")
    
    test = StabilityTest()
    test.run(target_fps=60)
