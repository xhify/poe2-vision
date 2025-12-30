import vgamepad as vg
import time

def test_controller():
    print("Attempting to create virtual X360 controller...")
    try:
        gamepad = vg.VX360Gamepad()
        print("Success: Virtual gamepad created.")
    except Exception as e:
        print(f"Error creating gamepad: {e}")
        print("Make sure ViGEmBus driver is installed (https://github.com/ViGEm/ViGEmBus/releases)")
        return

    print("Waking up controller...")
    gamepad.press_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_A)
    gamepad.update()
    time.sleep(0.5)
    gamepad.release_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_A)
    gamepad.update()
    print("Pressed A button.")

    print("Testing Left Stick movement...")
    # Rotate joystick
    for i in range(10):
        x = int(30000 * (i/10))
        y = 0
        gamepad.left_joystick(x_value=x, y_value=y)
        gamepad.update()
        time.sleep(0.1)
    
    gamepad.left_joystick(x_value=0, y_value=0)
    gamepad.update()
    print("Joystick test complete.")

if __name__ == "__main__":
    test_controller()
