import inputs
import time
import threading

def list_and_test():
    gamepads = inputs.devices.gamepads
    if not gamepads:
        print("No gamepads found!")
        return

    print("\n=== Available Gamepads ===")
    for i, gp in enumerate(gamepads):
        print(f"Index {i}: {gp.name} (ID: {gp})")
        
    print("\n------------------------------------------------")
    print("Please enter the INDEX of the gamepad you want to test (0, 1, etc):")
    try:
        idx = int(input("> "))
    except:
        print("Invalid input.")
        return

    if idx < 0 or idx >= len(gamepads):
        print("Index out of range.")
        return

    target_pad = gamepads[idx]
    print(f"\nListening to: {target_pad.name}")
    print("Move the Left Stick or Press A/B buttons to see values...")
    print("Press Ctrl+C to stop.")

    while True:
        try:
            events = target_pad.read()
            for event in events:
                if event.ev_type != 'Sync':
                    print(f"Event: {event.code} = {event.state}")
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"Error: {e}")
            break

if __name__ == "__main__":
    list_and_test()
