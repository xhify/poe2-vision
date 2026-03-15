import inputs
import threading
import time

class GamepadReader:
    def __init__(self, device_index=0):
        self.device_index = device_index
        self.running = False
        self.thread = None
        
        # State Storage
        self.state = {
            "ABS_X": 0, "ABS_Y": 0,       # Left Stick
            "ABS_RX": 0, "ABS_RY": 0,     # Right Stick
            "ABS_Z": 0, "ABS_RZ": 0,      # Triggers (L2/R2)
            "BTN_SOUTH": 0, "BTN_EAST": 0, # A, B
            "BTN_WEST": 0, "BTN_NORTH": 0, # X, Y
            "BTN_TL": 0, "BTN_TR": 0,     # L1, R1
            "BTN_THUMBL": 0, "BTN_THUMBR": 0, # L3, R3
            "BTN_START": 0, "BTN_SELECT": 0, 
            "ABS_HAT0X": 0, "ABS_HAT0Y": 0 # D-Pad
        }
        
        # Mapping for easier access if needed
        self.last_activity = 0
        self.device = None

    @staticmethod
    def list_gamepads():
        """Static method to list available gamepads with fresh scan."""
        try:
            # Re-scan devices by re-initializing the DeviceManager
            inputs.devices = inputs.DeviceManager()
            return inputs.devices.gamepads
        except Exception:
            return []

    def start(self):
        gamepads = self.list_gamepads()
        if not gamepads:
            print("No physical gamepads found!")
            return False
            
        if self.device_index >= len(gamepads):
            print(f"Gamepad index {self.device_index} out of range (found {len(gamepads)})")
            return False

        self.device = gamepads[self.device_index]
        self.running = True
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()
        print(f"Started listening to {self.device.name} (Index {self.device_index})")
        return True

    def stop(self):
        self.running = False
        if self.thread:
            # inputs.get_gamepad() is blocking, so the thread might not exit immediately
            # unless an event is generated. This is a known limitation of 'inputs'.
            # We just detach for now.
             pass

    def _worker(self):
        print(f"GamepadReader Worker Started for device: {self.device}")
        while self.running:
            try:
                # This blocks until an event occurs
                # print("Waiting for event...") 
                events = self.device.read() 
                # print(f"Got {len(events)} events")
                self.last_activity = time.time()
                
                for event in events:
                    if event.code in self.state:
                        self.state[event.code] = event.state
                        # Debug print disabled - was flooding console
                        # print(f"Update: {event.code} Val: {event.state}")
                        
            except Exception as e:
                # Rate-limit error messages (only log once every 10 seconds)
                if not hasattr(self, '_last_error_time') or time.time() - self._last_error_time > 10:
                    print(f"Gamepad read error (will retry): {e}")
                    self._last_error_time = time.time()
                # Don't crash loop, just sleep brief
                time.sleep(1)

    def get_state(self):
        return self.state.copy()

    def is_active(self, threshold=0.5):
        """Check if user interacted recently (for auto-switch logic)."""
        return (time.time() - self.last_activity) < threshold
