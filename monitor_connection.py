"""
Controller Connection Monitor
Detects when controllers connect/disconnect - this causes game pause!
"""
import ctypes
import time
from datetime import datetime

# XInput DLL
try:
    xinput = ctypes.windll.xinput1_4
except:
    try:
        xinput = ctypes.windll.xinput1_3
    except:
        xinput = ctypes.windll.xinput9_1_0

class XINPUT_STATE(ctypes.Structure):
    _fields_ = [
        ("dwPacketNumber", ctypes.c_uint),
        ("Gamepad", ctypes.c_byte * 12),
    ]

def is_connected(index):
    """Check if controller at index is connected"""
    state = XINPUT_STATE()
    result = xinput.XInputGetState(index, ctypes.byref(state))
    return result == 0  # ERROR_SUCCESS

def monitor_connections():
    """Monitor controller connection status"""
    print("=" * 70)
    print("  Controller CONNECTION Monitor")
    print("  Detects disconnects that cause game pauses!")
    print("  Press Ctrl+C to stop")
    print("=" * 70)
    
    # Track connection status
    connected = {}
    for i in range(4):
        connected[i] = is_connected(i)
        status = "CONNECTED" if connected[i] else "not connected"
        print(f"  Controller {i}: {status}")
    
    print("-" * 70)
    print("Monitoring connection changes...\n")
    
    disconnect_events = []
    connect_events = []
    check_count = 0
    
    try:
        while True:
            check_count += 1
            
            for i in range(4):
                current = is_connected(i)
                
                if current != connected[i]:
                    timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
                    
                    if current:
                        # Was disconnected, now connected
                        msg = f"[{timestamp}] Controller {i}: ✓ CONNECTED"
                        print(msg)
                        connect_events.append((timestamp, i))
                    else:
                        # Was connected, now disconnected
                        msg = f"[{timestamp}] Controller {i}: ✗ DISCONNECTED  ⚠️ GAME MAY PAUSE!"
                        print(msg)
                        disconnect_events.append((timestamp, i))
                    
                    connected[i] = current
            
            # Print heartbeat every 60 seconds
            if check_count % 6000 == 0:  # ~60 seconds at 100Hz
                timestamp = datetime.now().strftime("%H:%M:%S")
                online = sum(1 for v in connected.values() if v)
                print(f"[{timestamp}] Heartbeat - {online}/4 controllers connected, {len(disconnect_events)} disconnects detected")
            
            time.sleep(0.01)  # 100Hz check rate
            
    except KeyboardInterrupt:
        print("\n")
        print("=" * 70)
        print("  CONNECTION MONITOR SUMMARY")
        print("=" * 70)
        print(f"  Total disconnect events: {len(disconnect_events)}")
        print(f"  Total connect events: {len(connect_events)}")
        
        if disconnect_events:
            print("\n  ⚠️ DISCONNECTS DETECTED:")
            for ts, idx in disconnect_events:
                print(f"    [{ts}] Controller {idx} disconnected")
            print("\n  → These disconnects likely caused game pauses!")
        else:
            print("\n  ✓ No disconnects detected during monitoring")
        
        print("=" * 70)


if __name__ == "__main__":
    monitor_connections()
