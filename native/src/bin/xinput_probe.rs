//! Stand-alone XInput visibility probe used by the HidHide "game view" self-test.
//!
//! This executable is deliberately a *separate* image (`xinput_probe.exe`) so that it is NOT covered
//! by the HidHide application whitelist entry of `poe2-follower.exe`. Whatever slots it can see are
//! exactly what any other non-whitelisted process (i.e. PoE 2) can see.
//!
//! Output: a single line containing the visible slot bitmask (bit N = XInput slot N), e.g. `3`.

use std::time::{Duration, Instant};
use windows::Win32::Foundation::ERROR_SUCCESS;
use windows::Win32::UI::Input::XboxController::{XINPUT_STATE, XInputGetState};

fn main() {
    // xinput1_4 enumerates devices lazily: the very first calls in a fresh process usually report
    // every slot as ERROR_DEVICE_NOT_CONNECTED. Keep polling for a short window and OR the results.
    let deadline = Instant::now() + Duration::from_millis(900);
    let mut mask = 0u8;
    while Instant::now() < deadline {
        for slot in 0..4u32 {
            let mut state = XINPUT_STATE::default();
            if unsafe { XInputGetState(slot, &mut state) } == ERROR_SUCCESS.0 {
                mask |= 1 << slot;
            }
        }
        std::thread::sleep(Duration::from_millis(60));
    }
    println!("{mask}");
}
