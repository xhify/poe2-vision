use windows::Win32::Foundation::ERROR_SUCCESS;
use windows::Win32::UI::Input::XboxController::{XINPUT_STATE, XInputGetState};

#[derive(Debug, Clone, Copy, Default)]
pub struct PhysicalGamepadState {
    pub lx: i16,
    pub ly: i16,
    pub rx: i16,
    pub ry: i16,
    pub lt: u8,
    pub rt: u8,
    /// Raw XInput `wButtons` bitmask (identical bit layout to ViGEm Xbox 360 buttons).
    pub buttons: u16,
}

impl PhysicalGamepadState {
    pub fn left_stick_magnitude(&self) -> f32 {
        let x = self.lx as f32;
        let y = self.ly as f32;
        (x * x + y * y).sqrt()
    }
}

#[derive(Debug, Clone)]
pub struct GamepadSlotInfo {
    pub index: u32,
    pub name: String,
}

/// Enumerate connected XInput controllers across slots 0..4.
pub fn list_xinput_gamepads() -> Vec<GamepadSlotInfo> {
    let mut found = Vec::new();
    for i in 0..4u32 {
        let mut state = XINPUT_STATE::default();
        let res = unsafe { XInputGetState(i, &mut state) };
        if res == ERROR_SUCCESS.0 {
            found.push(GamepadSlotInfo {
                index: i,
                name: format!("XInput 控制器 {}", i + 1),
            });
        }
    }
    found
}

/// Fast non-blocking XInput poll (~5 us), intended to be called directly from the 250Hz control loop.
pub fn read_xinput_state(slot: u32) -> Option<PhysicalGamepadState> {
    if slot >= 4 {
        return None;
    }
    let mut state = XINPUT_STATE::default();
    let res = unsafe { XInputGetState(slot, &mut state) };
    if res != ERROR_SUCCESS.0 {
        return None;
    }
    let gp = state.Gamepad;
    Some(PhysicalGamepadState {
        lx: gp.sThumbLX,
        ly: gp.sThumbLY,
        rx: gp.sThumbRX,
        ry: gp.sThumbRY,
        lt: gp.bLeftTrigger,
        rt: gp.bRightTrigger,
        buttons: gp.wButtons.0,
    })
}
