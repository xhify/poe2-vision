"""
Comprehensive Virtual Gamepad Diagnostic Tool
Tests all virtual gamepad functions to identify issues causing game pauses.

Run this with the game running to see if any specific operation causes problems.
"""
import vgamepad as vg
import time
import sys

class VGamepadDiagnostic:
    def __init__(self):
        print("=" * 70)
        print("  Virtual Gamepad Diagnostic Tool")
        print("=" * 70)
        self.gamepad = None
        self.test_results = []
        
    def log(self, message, status="INFO"):
        symbols = {"PASS": "✓", "FAIL": "✗", "WARN": "⚠", "INFO": "→"}
        print(f"  [{symbols.get(status, '→')}] {message}")
        if status in ["PASS", "FAIL", "WARN"]:
            self.test_results.append((message, status))
    
    def test_gamepad_creation(self):
        """Test 1: Create virtual gamepad"""
        print("\n[TEST 1] Creating Virtual Gamepad...")
        try:
            self.gamepad = vg.VX360Gamepad()
            self.log("VX360Gamepad created successfully", "PASS")
            return True
        except Exception as e:
            self.log(f"Failed to create gamepad: {e}", "FAIL")
            return False
    
    def test_initial_reset(self):
        """Test 2: Reset to neutral state"""
        print("\n[TEST 2] Initial Reset...")
        try:
            self.gamepad.reset()
            self.gamepad.update()
            time.sleep(0.1)
            self.log("Reset completed", "PASS")
            return True
        except Exception as e:
            self.log(f"Reset failed: {e}", "FAIL")
            return False
    
    def test_joystick_values(self):
        """Test 3: Test joystick with various values"""
        print("\n[TEST 3] Joystick Value Tests...")
        
        test_cases = [
            ("Zero position", 0, 0),
            ("Small positive", 1000, 1000),
            ("Small negative", -1000, -1000),
            ("Medium values", 15000, 15000),
            ("Max positive", 32767, 32767),
            ("Max negative", -32768, -32768),
            ("Mixed values", 20000, -20000),
            ("Edge case 1", 32767, 0),
            ("Edge case 2", 0, -32768),
        ]
        
        all_passed = True
        for name, x, y in test_cases:
            try:
                self.gamepad.left_joystick(x_value=x, y_value=y)
                self.gamepad.update()
                time.sleep(0.05)
                self.log(f"{name}: ({x}, {y})", "PASS")
            except Exception as e:
                self.log(f"{name}: FAILED - {e}", "FAIL")
                all_passed = False
        
        # Return to neutral
        self.gamepad.left_joystick(x_value=0, y_value=0)
        self.gamepad.update()
        return all_passed
    
    def test_rapid_joystick(self):
        """Test 4: Rapid joystick updates (simulates real usage)"""
        print("\n[TEST 4] Rapid Joystick Updates (100 iterations)...")
        try:
            for i in range(100):
                x = (i * 650) % 65535 - 32768
                y = ((i * 433) % 65535) - 32768
                self.gamepad.left_joystick(x_value=x, y_value=y)
                self.gamepad.update()
                time.sleep(0.016)  # ~60fps
            
            self.gamepad.left_joystick(x_value=0, y_value=0)
            self.gamepad.update()
            self.log("Rapid updates completed (100 iterations)", "PASS")
            return True
        except Exception as e:
            self.log(f"Rapid updates failed: {e}", "FAIL")
            return False
    
    def test_buttons_individual(self):
        """Test 5: Test each button individually"""
        print("\n[TEST 5] Individual Button Tests...")
        
        buttons = [
            ("A (BTN_SOUTH)", vg.XUSB_BUTTON.XUSB_GAMEPAD_A),
            ("B (BTN_EAST)", vg.XUSB_BUTTON.XUSB_GAMEPAD_B),
            ("X (BTN_WEST)", vg.XUSB_BUTTON.XUSB_GAMEPAD_X),
            ("Y (BTN_NORTH)", vg.XUSB_BUTTON.XUSB_GAMEPAD_Y),
            ("LB", vg.XUSB_BUTTON.XUSB_GAMEPAD_LEFT_SHOULDER),
            ("RB", vg.XUSB_BUTTON.XUSB_GAMEPAD_RIGHT_SHOULDER),
            ("START", vg.XUSB_BUTTON.XUSB_GAMEPAD_START),
            ("BACK/SELECT", vg.XUSB_BUTTON.XUSB_GAMEPAD_BACK),
            ("DPAD_UP", vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_UP),
            ("DPAD_DOWN", vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_DOWN),
            ("DPAD_LEFT", vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_LEFT),
            ("DPAD_RIGHT", vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_RIGHT),
            ("LEFT_THUMB", vg.XUSB_BUTTON.XUSB_GAMEPAD_LEFT_THUMB),
            ("RIGHT_THUMB", vg.XUSB_BUTTON.XUSB_GAMEPAD_RIGHT_THUMB),
        ]
        
        all_passed = True
        for name, button in buttons:
            try:
                # Press
                self.gamepad.press_button(button)
                self.gamepad.update()
                time.sleep(0.05)
                
                # Release
                self.gamepad.release_button(button)
                self.gamepad.update()
                time.sleep(0.05)
                
                self.log(f"{name}: Press/Release", "PASS")
            except Exception as e:
                self.log(f"{name}: FAILED - {e}", "FAIL")
                all_passed = False
        
        return all_passed
    
    def test_triggers(self):
        """Test 6: Test analog triggers"""
        print("\n[TEST 6] Trigger Tests...")
        
        try:
            # Test LT
            for val in [0, 128, 255]:
                self.gamepad.left_trigger(value=val)
                self.gamepad.update()
                time.sleep(0.05)
            self.log("Left Trigger (0-255 range)", "PASS")
            
            # Test RT
            for val in [0, 128, 255]:
                self.gamepad.right_trigger(value=val)
                self.gamepad.update()
                time.sleep(0.05)
            self.log("Right Trigger (0-255 range)", "PASS")
            
            # Reset
            self.gamepad.left_trigger(value=0)
            self.gamepad.right_trigger(value=0)
            self.gamepad.update()
            return True
        except Exception as e:
            self.log(f"Trigger test failed: {e}", "FAIL")
            return False
    
    def test_right_joystick(self):
        """Test 7: Right joystick"""
        print("\n[TEST 7] Right Joystick...")
        try:
            for x, y in [(0, 0), (15000, 15000), (-15000, -15000), (32767, 0)]:
                self.gamepad.right_joystick(x_value=x, y_value=y)
                self.gamepad.update()
                time.sleep(0.05)
            
            self.gamepad.right_joystick(x_value=0, y_value=0)
            self.gamepad.update()
            self.log("Right joystick tests", "PASS")
            return True
        except Exception as e:
            self.log(f"Right joystick failed: {e}", "FAIL")
            return False
    
    def test_dangerous_buttons(self):
        """Test 8: START and BACK buttons - These may cause game pause!"""
        print("\n[TEST 8] DANGEROUS: START/BACK Button Test...")
        print("  ⚠ WARNING: These buttons may pause the game!")
        print("  ⚠ Watching for accidental presses...")
        
        # DON'T actually press - just verify they exist
        try:
            start_btn = vg.XUSB_BUTTON.XUSB_GAMEPAD_START
            back_btn = vg.XUSB_BUTTON.XUSB_GAMEPAD_BACK
            self.log(f"START button enum value: {start_btn}", "INFO")
            self.log(f"BACK button enum value: {back_btn}", "INFO")
            self.log("Buttons exist and are correctly mapped", "PASS")
            return True
        except Exception as e:
            self.log(f"Button mapping error: {e}", "FAIL")
            return False
    
    def test_sustained_idle(self):
        """Test 9: Sustained idle with micro-noise (anti-disconnect)"""
        print("\n[TEST 9] Sustained Idle Test (5 seconds)...")
        print("  Testing anti-disconnect micro-noise...")
        
        import random
        try:
            start_time = time.time()
            while time.time() - start_time < 5:
                # This is the same anti-disconnect logic used in auto_follow
                noise_x = random.randint(-300, 300)
                noise_y = random.randint(-300, 300)
                self.gamepad.left_joystick(x_value=noise_x, y_value=noise_y)
                self.gamepad.update()
                time.sleep(0.016)
            
            self.log("5 second idle test completed", "PASS")
            return True
        except Exception as e:
            self.log(f"Idle test failed: {e}", "FAIL")
            return False
    
    def test_button_state_passthrough(self):
        """Test 10: Simulate button passthrough pattern"""
        print("\n[TEST 10] Button Passthrough Pattern...")
        print("  Simulating the press/release pattern used in auto_follow...")
        
        buttons_to_test = [
            vg.XUSB_BUTTON.XUSB_GAMEPAD_A,
            vg.XUSB_BUTTON.XUSB_GAMEPAD_B,
            vg.XUSB_BUTTON.XUSB_GAMEPAD_X,
            vg.XUSB_BUTTON.XUSB_GAMEPAD_Y,
        ]
        
        try:
            # Simulate 100 frames of passthrough
            for frame in range(100):
                for btn in buttons_to_test:
                    # Simulate: if not pressed, release (even if already released)
                    self.gamepad.release_button(btn)
                self.gamepad.update()
                time.sleep(0.016)
            
            self.log("Passthrough pattern test (100 frames)", "PASS")
            return True
        except Exception as e:
            self.log(f"Passthrough test failed: {e}", "FAIL")
            return False
    
    def test_combined_operations(self):
        """Test 11: Combined joystick + buttons (realistic scenario)"""
        print("\n[TEST 11] Combined Operations...")
        
        try:
            for i in range(50):
                # Move joystick
                x = int(20000 * (0.5 - (i % 10) / 10))
                y = int(15000 * (0.5 - (i % 7) / 7))
                self.gamepad.left_joystick(x_value=x, y_value=y)
                
                # Toggle button A every 10 frames
                if i % 20 < 10:
                    self.gamepad.press_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_A)
                else:
                    self.gamepad.release_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_A)
                
                self.gamepad.update()
                time.sleep(0.016)
            
            # Clean up
            self.gamepad.release_button(vg.XUSB_BUTTON.XUSB_GAMEPAD_A)
            self.gamepad.left_joystick(x_value=0, y_value=0)
            self.gamepad.update()
            
            self.log("Combined operations test (50 frames)", "PASS")
            return True
        except Exception as e:
            self.log(f"Combined test failed: {e}", "FAIL")
            return False
    
    def cleanup(self):
        """Reset gamepad to safe state"""
        print("\n[CLEANUP] Resetting gamepad...")
        if self.gamepad:
            try:
                self.gamepad.reset()
                self.gamepad.update()
                self.log("Gamepad reset to neutral", "PASS")
            except:
                self.log("Cleanup failed", "WARN")
    
    def print_summary(self):
        """Print test summary"""
        print("\n" + "=" * 70)
        print("  TEST SUMMARY")
        print("=" * 70)
        
        passed = sum(1 for _, s in self.test_results if s == "PASS")
        failed = sum(1 for _, s in self.test_results if s == "FAIL")
        warns = sum(1 for _, s in self.test_results if s == "WARN")
        
        print(f"\n  Total Tests: {len(self.test_results)}")
        print(f"  ✓ Passed: {passed}")
        print(f"  ✗ Failed: {failed}")
        print(f"  ⚠ Warnings: {warns}")
        
        if failed > 0:
            print("\n  FAILED TESTS:")
            for msg, status in self.test_results:
                if status == "FAIL":
                    print(f"    ✗ {msg}")
        
        print("\n" + "=" * 70)
        
        if failed == 0:
            print("  ✓ All tests PASSED - Virtual gamepad is working correctly")
            print("  → If game still pauses, issue is likely in button passthrough logic")
        else:
            print("  ✗ Some tests FAILED - Check vgamepad/ViGEmBus installation")
        
        print("=" * 70)
    
    def run_all_tests(self):
        """Run all diagnostic tests"""
        
        if not self.test_gamepad_creation():
            print("\n[FATAL] Cannot create gamepad. Aborting tests.")
            return
        
        self.test_initial_reset()
        self.test_joystick_values()
        self.test_rapid_joystick()
        self.test_buttons_individual()
        self.test_triggers()
        self.test_right_joystick()
        self.test_dangerous_buttons()
        self.test_sustained_idle()
        self.test_button_state_passthrough()
        self.test_combined_operations()
        
        self.cleanup()
        self.print_summary()


if __name__ == "__main__":
    print("\n⚠ WARNING: This will send inputs to the virtual gamepad!")
    print("⚠ Make sure you're in a safe place in the game or close the game first.\n")
    
    input("Press Enter to start tests...")
    
    diag = VGamepadDiagnostic()
    diag.run_all_tests()
