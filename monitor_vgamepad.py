"""
Virtual Gamepad Monitor - Listens to all XInput devices to monitor virtual gamepad output.
Run this alongside gui.py to see what the game actually receives.
"""
import ctypes
import time
from ctypes import Structure, POINTER, byref, c_uint, c_ushort, c_short, c_ubyte

# XInput DLL
try:
    xinput = ctypes.windll.xinput1_4
except:
    try:
        xinput = ctypes.windll.xinput1_3
    except:
        xinput = ctypes.windll.xinput9_1_0

# XInput structures
class XINPUT_GAMEPAD(Structure):
    _fields_ = [
        ("wButtons", c_ushort),
        ("bLeftTrigger", c_ubyte),
        ("bRightTrigger", c_ubyte),
        ("sThumbLX", c_short),
        ("sThumbLY", c_short),
        ("sThumbRX", c_short),
        ("sThumbRY", c_short),
    ]

class XINPUT_STATE(Structure):
    _fields_ = [
        ("dwPacketNumber", c_uint),
        ("Gamepad", XINPUT_GAMEPAD),
    ]

# Button masks
BUTTONS = {
    0x0001: "DPAD_UP",
    0x0002: "DPAD_DOWN",
    0x0004: "DPAD_LEFT",
    0x0008: "DPAD_RIGHT",
    0x0010: "START",
    0x0020: "BACK",
    0x0040: "LEFT_THUMB",
    0x0080: "RIGHT_THUMB",
    0x0100: "LB",
    0x0200: "RB",
    0x1000: "A",
    0x2000: "B",
    0x4000: "X",
    0x8000: "Y",
}

def get_state(index):
    """Get state of controller at given index (0-3)"""
    state = XINPUT_STATE()
    result = xinput.XInputGetState(index, byref(state))
    if result == 0:  # ERROR_SUCCESS
        return state
    return None

def decode_buttons(wButtons):
    """Decode button bitmask to list of pressed buttons"""
    pressed = []
    for mask, name in BUTTONS.items():
        if wButtons & mask:
            pressed.append(name)
    return pressed

def format_state(state):
    """Format controller state for display"""
    gp = state.Gamepad
    buttons = decode_buttons(gp.wButtons)
    
    return {
        "LX": gp.sThumbLX,
        "LY": gp.sThumbLY,
        "RX": gp.sThumbRX,
        "RY": gp.sThumbRY,
        "LT": gp.bLeftTrigger,
        "RT": gp.bRightTrigger,
        "Buttons": buttons,
    }

def monitor_controllers():
    """Monitor all connected controllers"""
    print("=" * 70)
    print("  XInput Controller Monitor")
    print("  Monitors virtual gamepad output that games receive")
    print("  Press Ctrl+C to stop")
    print("=" * 70)
    
    # Find connected controllers
    connected = []
    for i in range(4):
        state = get_state(i)
        if state:
            connected.append(i)
            print(f"[FOUND] Controller {i} is connected")
    
    if not connected:
        print("[ERROR] No controllers found!")
        print("Make sure gui.py is running with the virtual gamepad active.")
        return
    
    print("-" * 70)
    print("Monitoring... (showing changes only)")
    print("-" * 70)
    
    # Track previous states
    prev_states = {i: None for i in connected}
    last_packet = {i: 0 for i in connected}
    
    # Track button changes for pause detection
    button_history = []
    
    try:
        while True:
            for idx in connected:
                state = get_state(idx)
                if not state:
                    continue
                
                # Only process if packet changed
                if state.dwPacketNumber == last_packet[idx]:
                    continue
                last_packet[idx] = state.dwPacketNumber
                
                current = format_state(state)
                prev = prev_states[idx]
                
                # Check for button changes
                if prev:
                    # Detect button state changes
                    prev_buttons = set(prev["Buttons"])
                    curr_buttons = set(current["Buttons"])
                    
                    pressed = curr_buttons - prev_buttons
                    released = prev_buttons - curr_buttons
                    
                    for btn in pressed:
                        timestamp = time.strftime("%H:%M:%S")
                        msg = f"[{timestamp}] Controller {idx}: {btn} PRESSED"
                        print(msg)
                        button_history.append((time.time(), btn, "PRESSED"))
                        
                        # ALERT for dangerous buttons
                        if btn in ["START", "BACK"]:
                            print(f"  ⚠️ WARNING: {btn} was pressed! This may pause the game!")
                    
                    for btn in released:
                        timestamp = time.strftime("%H:%M:%S")
                        msg = f"[{timestamp}] Controller {idx}: {btn} released"
                        print(msg)
                        button_history.append((time.time(), btn, "RELEASED"))
                    
                    # Detect significant joystick movement
                    if abs(current["LX"] - prev["LX"]) > 5000 or abs(current["LY"] - prev["LY"]) > 5000:
                        timestamp = time.strftime("%H:%M:%S")
                        print(f"[{timestamp}] Controller {idx}: Joystick L({current['LX']}, {current['LY']})")
                
                prev_states[idx] = current
            
            time.sleep(0.016)  # ~60 Hz
            
    except KeyboardInterrupt:
        print("\n")
        print("=" * 70)
        print("  MONITORING SUMMARY")
        print("=" * 70)
        
        # Count button events
        start_press = sum(1 for _, btn, action in button_history if btn == "START" and action == "PRESSED")
        back_press = sum(1 for _, btn, action in button_history if btn == "BACK" and action == "PRESSED")
        
        print(f"  Total button events: {len(button_history)}")
        print(f"  START pressed: {start_press} times")
        print(f"  BACK pressed: {back_press} times")
        
        if start_press > 0 or back_press > 0:
            print("\n  ⚠️ START or BACK was pressed - this likely caused game pause!")
            print("  Check gamepad_reader.py or auto_follow.py for the source.")
        else:
            print("\n  ✓ No START/BACK presses detected")
        
        print("=" * 70)


if __name__ == "__main__":
    monitor_controllers()
