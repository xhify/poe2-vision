use windows::Win32::Foundation::ERROR_SUCCESS;
use windows::Win32::UI::Input::XboxController::{
    XINPUT_STATE, XINPUT_VIBRATION, XInputGetState, XInputSetState,
};

/// Standard XInput button bit masks paired with concise UI labels.
pub const XINPUT_BUTTON_DEFS: &[(u16, &str)] = &[
    (0x1000, "A"),
    (0x2000, "B"),
    (0x4000, "X"),
    (0x8000, "Y"),
    (0x0100, "LB"),
    (0x0200, "RB"),
    (0x0020, "Back"),
    (0x0010, "Start"),
    (0x0040, "L3"),
    (0x0080, "R3"),
    (0x0001, "上"),
    (0x0002, "下"),
    (0x0004, "左"),
    (0x0008, "右"),
];

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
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

    pub fn right_stick_magnitude(&self) -> f32 {
        let x = self.rx as f32;
        let y = self.ry as f32;
        (x * x + y * y).sqrt()
    }

    #[inline]
    pub fn is_button_pressed(&self, mask: u16) -> bool {
        (self.buttons & mask) != 0
    }

    /// Return labels of all currently pressed buttons.
    pub fn pressed_button_labels(&self) -> Vec<&'static str> {
        XINPUT_BUTTON_DEFS
            .iter()
            .filter_map(|&(mask, label)| self.is_button_pressed(mask).then_some(label))
            .collect()
    }

    /// Detect intentional user input while ignoring typical analog stick resting drift.
    pub fn has_meaningful_input(&self) -> bool {
        self.buttons != 0
            || self.lt > 20
            || self.rt > 20
            || self.left_stick_magnitude() > 5500.0
            || self.right_stick_magnitude() > 5500.0
    }

    /// Short human-readable summary of active inputs for slot identification badges.
    pub fn active_input_summary(&self) -> Option<String> {
        let mut parts: Vec<&'static str> = self.pressed_button_labels();
        if self.lt > 20 {
            parts.push("LT");
        }
        if self.rt > 20 {
            parts.push("RT");
        }
        if self.left_stick_magnitude() > 5500.0 {
            parts.push("左摇杆");
        }
        if self.right_stick_magnitude() > 5500.0 {
            parts.push("右摇杆");
        }
        if parts.is_empty() {
            None
        } else {
            parts.truncate(4);
            Some(parts.join(" + "))
        }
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

/// Poll all 4 XInput slots in one pass (~20 us total) for live controller identification.
pub fn poll_all_xinput_slots() -> [Option<PhysicalGamepadState>; 4] {
    [
        read_xinput_state(0),
        read_xinput_state(1),
        read_xinput_state(2),
        read_xinput_state(3),
    ]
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

/// Drive hardware rumble motors on a specific XInput slot (`0..4`) to physically identify it.
pub fn set_xinput_vibration(slot: u32, left_motor: u16, right_motor: u16) -> bool {
    if slot >= 4 {
        return false;
    }
    let vib = XINPUT_VIBRATION {
        wLeftMotorSpeed: left_motor,
        wRightMotorSpeed: right_motor,
    };
    let res = unsafe { XInputSetState(slot, &vib) };
    res == ERROR_SUCCESS.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drift_is_ignored_as_idle() {
        let idle = PhysicalGamepadState {
            lx: 1200,
            ly: -900,
            rx: 500,
            ry: 800,
            lt: 5,
            rt: 0,
            buttons: 0,
        };
        assert!(!idle.has_meaningful_input());
        assert_eq!(idle.active_input_summary(), None);
    }

    #[test]
    fn decodes_buttons_triggers_and_sticks() {
        let active = PhysicalGamepadState {
            lx: 24000,
            ly: 0,
            rx: 0,
            ry: 0,
            lt: 180,
            rt: 0,
            buttons: 0x1000 | 0x0100, // A + LB
        };
        assert!(active.has_meaningful_input());
        assert_eq!(active.pressed_button_labels(), vec!["A", "LB"]);
        assert_eq!(
            active.active_input_summary().as_deref(),
            Some("A + LB + LT + 左摇杆")
        );
    }

    #[test]
    fn invalid_slot_returns_none_and_false() {
        assert!(read_xinput_state(4).is_none());
        assert!(!set_xinput_vibration(4, 30000, 30000));
    }
}
