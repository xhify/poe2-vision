"""XInput-based gamepad reader for Windows. Replaces the buggy `inputs` library."""
import ctypes
import ctypes.wintypes
import threading
import time
from collections import namedtuple

# XInput constants
XINPUT_DLL = "xinput1_4.dll"  # Windows 8+
XINPUT_DLL_FALLBACK = "xinput1_3.dll"  # Legacy fallback

XINPUT_GAMEPAD_DPAD_UP = 0x0001
XINPUT_GAMEPAD_DPAD_DOWN = 0x0002
XINPUT_GAMEPAD_DPAD_LEFT = 0x0004
XINPUT_GAMEPAD_DPAD_RIGHT = 0x0008
XINPUT_GAMEPAD_START = 0x0010
XINPUT_GAMEPAD_BACK = 0x0020
XINPUT_GAMEPAD_LEFT_THUMB = 0x0040
XINPUT_GAMEPAD_RIGHT_THUMB = 0x0080
XINPUT_GAMEPAD_LEFT_SHOULDER = 0x0100
XINPUT_GAMEPAD_RIGHT_SHOULDER = 0x0200
XINPUT_GAMEPAD_A = 0x1000
XINPUT_GAMEPAD_B = 0x2000
XINPUT_GAMEPAD_X = 0x4000
XINPUT_GAMEPAD_Y = 0x8000

ERROR_SUCCESS = 0
ERROR_DEVICE_NOT_CONNECTED = 1167

# XINPUT_GAMEPAD structure
class XINPUT_GAMEPAD(ctypes.Structure):
    _fields_ = [
        ("wButtons", ctypes.wintypes.WORD),
        ("bLeftTrigger", ctypes.c_ubyte),
        ("bRightTrigger", ctypes.c_ubyte),
        ("sThumbLX", ctypes.c_short),
        ("sThumbLY", ctypes.c_short),
        ("sThumbRX", ctypes.c_short),
        ("sThumbRY", ctypes.c_short),
    ]

class XINPUT_STATE(ctypes.Structure):
    _fields_ = [
        ("dwPacketNumber", ctypes.wintypes.DWORD),
        ("Gamepad", XINPUT_GAMEPAD),
    ]

# Load XInput DLL
_xinput = None
for dll_name in (XINPUT_DLL, XINPUT_DLL_FALLBACK):
    try:
        _xinput = ctypes.windll.LoadLibrary(dll_name)
        break
    except OSError:
        continue

if _xinput is None:
    raise RuntimeError("XInput DLL not found. Ensure DirectX is installed.")

_XInputGetState = _xinput.XInputGetState
_XInputGetState.argtypes = [ctypes.wintypes.DWORD, ctypes.POINTER(XINPUT_STATE)]
_XInputGetState.restype = ctypes.wintypes.DWORD


_GamepadInfo = namedtuple("GamepadInfo", ["name", "index"])


class GamepadReader:
    """Reads physical Xbox-compatible gamepad via XInput."""

    def __init__(self, device_index=0):
        self.device_index = device_index
        self.running = False
        self.thread = None

        self.state = {
            "ABS_X": 0, "ABS_Y": 0,
            "ABS_RX": 0, "ABS_RY": 0,
            "ABS_Z": 0, "ABS_RZ": 0,
            "BTN_SOUTH": 0, "BTN_EAST": 0,
            "BTN_WEST": 0, "BTN_NORTH": 0,
            "BTN_TL": 0, "BTN_TR": 0,
            "BTN_THUMBL": 0, "BTN_THUMBR": 0,
            "BTN_START": 0, "BTN_SELECT": 0,
            "ABS_HAT0X": 0, "ABS_HAT0Y": 0,
        }

        self.last_activity = 0

    @staticmethod
    def list_gamepads():
        """Return up to 4 XInput gamepad slots as GamepadInfo list."""
        gamepads = []
        for i in range(4):
            state = XINPUT_STATE()
            result = _XInputGetState(i, ctypes.byref(state))
            if result == ERROR_SUCCESS:
                gamepads.append(_GamepadInfo(name=f"XInput Controller {i + 1}", index=i))
        return gamepads

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()
        print(f"XInput GamepadReader started on index {self.device_index}")
        return True

    def stop(self):
        self.running = False

    def _worker(self):
        while self.running:
            state = XINPUT_STATE()
            result = _XInputGetState(self.device_index, ctypes.byref(state))
            if result == ERROR_DEVICE_NOT_CONNECTED:
                time.sleep(0.5)
                continue
            if result != ERROR_SUCCESS:
                time.sleep(0.1)
                continue

            gp = state.Gamepad
            self.last_activity = time.time()

            # Left stick — scale c_short (-32768..32767) to match inputs library (-32768..32767)
            self.state["ABS_X"] = gp.sThumbLX
            self.state["ABS_Y"] = gp.sThumbLY

            # Right stick
            self.state["ABS_RX"] = gp.sThumbRX
            self.state["ABS_RY"] = gp.sThumbRY

            # Triggers (0-255)
            self.state["ABS_Z"] = gp.bLeftTrigger
            self.state["ABS_RZ"] = gp.bRightTrigger

            # Buttons
            btn = gp.wButtons
            self.state["BTN_SOUTH"] = 1 if btn & XINPUT_GAMEPAD_A else 0
            self.state["BTN_EAST"] = 1 if btn & XINPUT_GAMEPAD_B else 0
            self.state["BTN_WEST"] = 1 if btn & XINPUT_GAMEPAD_X else 0
            self.state["BTN_NORTH"] = 1 if btn & XINPUT_GAMEPAD_Y else 0
            self.state["BTN_TL"] = 1 if btn & XINPUT_GAMEPAD_LEFT_SHOULDER else 0
            self.state["BTN_TR"] = 1 if btn & XINPUT_GAMEPAD_RIGHT_SHOULDER else 0
            self.state["BTN_THUMBL"] = 1 if btn & XINPUT_GAMEPAD_LEFT_THUMB else 0
            self.state["BTN_THUMBR"] = 1 if btn & XINPUT_GAMEPAD_RIGHT_THUMB else 0
            self.state["BTN_START"] = 1 if btn & XINPUT_GAMEPAD_START else 0
            self.state["BTN_SELECT"] = 1 if btn & XINPUT_GAMEPAD_BACK else 0

            # D-Pad
            dpad = 0
            if btn & XINPUT_GAMEPAD_DPAD_UP:
                dpad = (dpad & 0xFF00) | 0x01  # HAT0Y = -1
            if btn & XINPUT_GAMEPAD_DPAD_DOWN:
                dpad = (dpad & 0xFF00) | 0xFF  # HAT0Y = 1
            if btn & XINPUT_GAMEPAD_DPAD_LEFT:
                dpad = (dpad & 0x00FF) | (0xFF << 8)  # HAT0X = -1
            if btn & XINPUT_GAMEPAD_DPAD_RIGHT:
                dpad = (dpad & 0x00FF) | (0x01 << 8)  # HAT0X = 1
            self.state["ABS_HAT0X"] = ctypes.c_byte(dpad >> 8).value if dpad >> 8 else 0
            self.state["ABS_HAT0Y"] = ctypes.c_byte(dpad & 0xFF).value if dpad & 0xFF else 0

            time.sleep(0.004)  # ~250 Hz polling

    def get_state(self):
        return self.state.copy()

    def is_active(self, threshold=0.5):
        return (time.time() - self.last_activity) < threshold
