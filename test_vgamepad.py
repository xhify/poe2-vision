"""
Simple vgamepad test - just sends constant joystick input to virtual gamepad.
This is to test if vgamepad itself causes the PoE 2 pause issue.

Run this BEFORE starting the game to ensure the virtual gamepad is created first.
"""
import vgamepad as vg
import time
import random

print("Creating virtual gamepad...")
gamepad = vg.VX360Gamepad()
print("Virtual gamepad created!")

print("\nSending idle joystick values (within deadzone)...")
print("Press Ctrl+C to stop.\n")

try:
    count = 0
    while True:
        # Send random values within deadzone (similar to anti-disconnect logic)
        x = random.randint(-300, 300)
        y = random.randint(-300, 300)
        
        gamepad.left_joystick(x_value=x, y_value=y)
        gamepad.update()
        
        count += 1
        if count % 60 == 0:
            print(f"[{count}] Sent joystick: ({x}, {y})")
        
        time.sleep(0.016)  # ~60 FPS
        
except KeyboardInterrupt:
    print("\nStopping...")
    gamepad.left_joystick(x_value=0, y_value=0)
    gamepad.update()
    print("Done!")
