use crate::config::{AppConfig, SyncModifierButton};
use crate::control::gamepad_input::{PhysicalGamepadState, XINPUT_BUTTON_DEFS};

pub const TRIGGER_MODIFIER_THRESHOLD: u8 = 45;
pub const TRIGGER_FORWARD_DEADZONE: u8 = 20;
pub const STICK_ACTIVITY_DEADZONE: f32 = 5500.0;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct P1SyncModifierOutput {
    pub active: bool,
    pub buttons: u16,
    pub lt: u8,
    pub rt: u8,
    pub left_stick_override: Option<(i16, i16)>,
    pub right_stick_override: Option<(i16, i16)>,
    pub has_forwarded_input: bool,
}

#[inline]
pub fn is_sync_modifier_held(pad: PhysicalGamepadState, btn: SyncModifierButton) -> bool {
    match btn {
        SyncModifierButton::Lt => pad.lt >= TRIGGER_MODIFIER_THRESHOLD,
        SyncModifierButton::Rt => pad.rt >= TRIGGER_MODIFIER_THRESHOLD,
        other => pad.is_button_pressed(other.button_mask()),
    }
}

/// Detect the first currently pressed button or analog trigger on P1's gamepad for quick UI binding.
pub fn detect_pressed_sync_modifier(pad: PhysicalGamepadState) -> Option<SyncModifierButton> {
    SyncModifierButton::ALL
        .into_iter()
        .find(|&btn| is_sync_modifier_held(pad, btn))
}

#[inline]
fn stick_magnitude(x: i16, y: i16) -> f32 {
    let xf = x as f32;
    let yf = y as f32;
    (xf * xf + yf * yf).sqrt()
}

/// Evaluate whether P1 is holding the configured sync modifier key and extract the stripped
/// buttons, triggers, and optional sticks to forward directly to P2's virtual gamepad.
pub fn evaluate_p1_sync_modifier(
    cfg: &AppConfig,
    p1_pad: Option<PhysicalGamepadState>,
) -> P1SyncModifierOutput {
    if !cfg.enable_p1_sync_modifier || cfg.p1_controller_index == cfg.controller_index {
        return P1SyncModifierOutput::default();
    }

    let Some(p1) = p1_pad else {
        return P1SyncModifierOutput::default();
    };

    if !is_sync_modifier_held(p1, cfg.p1_sync_modifier_button) {
        return P1SyncModifierOutput::default();
    }

    let buttons = p1.buttons & !cfg.p1_sync_modifier_button.button_mask();
    let lt = if cfg.p1_sync_modifier_button == SyncModifierButton::Lt
        || p1.lt <= TRIGGER_FORWARD_DEADZONE
    {
        0
    } else {
        p1.lt
    };
    let rt = if cfg.p1_sync_modifier_button == SyncModifierButton::Rt
        || p1.rt <= TRIGGER_FORWARD_DEADZONE
    {
        0
    } else {
        p1.rt
    };

    let (left_stick_override, right_stick_override, stick_active) = if cfg.p1_sync_mirror_sticks {
        let active = p1.left_stick_magnitude() > STICK_ACTIVITY_DEADZONE
            || p1.right_stick_magnitude() > STICK_ACTIVITY_DEADZONE;
        (Some((p1.lx, p1.ly)), Some((p1.rx, p1.ry)), active)
    } else {
        (None, None, false)
    };

    let has_forwarded_input = buttons != 0 || lt > 0 || rt > 0 || stick_active;

    P1SyncModifierOutput {
        active: true,
        buttons,
        lt,
        rt,
        left_stick_override,
        right_stick_override,
        has_forwarded_input,
    }
}

/// Format a concise live HUD/badge string describing what P1 is currently forwarding to P2.
pub fn format_sync_modifier_summary(
    modifier: SyncModifierButton,
    out: P1SyncModifierOutput,
) -> Option<String> {
    if !out.active {
        return None;
    }

    let mut parts: Vec<&'static str> = XINPUT_BUTTON_DEFS
        .iter()
        .filter_map(|&(mask, label)| ((out.buttons & mask) != 0).then_some(label))
        .collect();
    if out.lt > 0 {
        parts.push("LT");
    }
    if out.rt > 0 {
        parts.push("RT");
    }
    if let Some((lx, ly)) = out.left_stick_override {
        if stick_magnitude(lx, ly) > STICK_ACTIVITY_DEADZONE {
            parts.push("左摇杆");
        }
    }
    if let Some((rx, ry)) = out.right_stick_override {
        if stick_magnitude(rx, ry) > STICK_ACTIVITY_DEADZONE {
            parts.push("右摇杆");
        }
    }

    if parts.is_empty() {
        Some(format!("{} → 待命", modifier.short_name()))
    } else {
        parts.truncate(4);
        Some(format!("{} → {}", modifier.short_name(), parts.join(" + ")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_cfg() -> AppConfig {
        AppConfig {
            enable_p1_sync_modifier: true,
            p1_sync_modifier_button: SyncModifierButton::Lb,
            p1_sync_mirror_sticks: false,
            p1_controller_index: 0,
            controller_index: 1,
            ..Default::default()
        }
    }

    #[test]
    fn disabled_or_slot_collision_produces_no_output() {
        let pad = Some(PhysicalGamepadState {
            buttons: 0x0100 | 0x4000, // LB + X
            lt: 200,
            rt: 200,
            lx: 20000,
            ..Default::default()
        });

        let mut cfg = test_cfg();
        cfg.enable_p1_sync_modifier = false;
        assert_eq!(evaluate_p1_sync_modifier(&cfg, pad), P1SyncModifierOutput::default());

        cfg.enable_p1_sync_modifier = true;
        cfg.p1_controller_index = cfg.controller_index;
        assert_eq!(evaluate_p1_sync_modifier(&cfg, pad), P1SyncModifierOutput::default());

        cfg.p1_controller_index = 0;
        assert_eq!(evaluate_p1_sync_modifier(&cfg, None), P1SyncModifierOutput::default());
    }

    #[test]
    fn lb_modifier_strips_lb_and_forwards_face_dpad_and_triggers() {
        let cfg = test_cfg();
        const LB: u16 = 0x0100;
        const X: u16 = 0x4000;
        const Y: u16 = 0x8000;
        const DPAD_LEFT: u16 = 0x0004;
        const BACK: u16 = 0x0020;

        // LB + X
        let out_x = evaluate_p1_sync_modifier(
            &cfg,
            Some(PhysicalGamepadState {
                buttons: LB | X,
                ..Default::default()
            }),
        );
        assert!(out_x.active);
        assert_eq!(out_x.buttons, X);
        assert!(out_x.has_forwarded_input);

        // LB + Y
        let out_y = evaluate_p1_sync_modifier(
            &cfg,
            Some(PhysicalGamepadState {
                buttons: LB | Y,
                ..Default::default()
            }),
        );
        assert_eq!(out_y.buttons, Y);

        // LB + LT + X
        let out_ltx = evaluate_p1_sync_modifier(
            &cfg,
            Some(PhysicalGamepadState {
                buttons: LB | X,
                lt: 210,
                ..Default::default()
            }),
        );
        assert_eq!(out_ltx.buttons, X);
        assert_eq!(out_ltx.lt, 210);
        assert_eq!(out_ltx.rt, 0);

        // LB + RT
        let out_rt = evaluate_p1_sync_modifier(
            &cfg,
            Some(PhysicalGamepadState {
                buttons: LB,
                rt: 180,
                lt: 15, // below deadzone -> filtered out
                ..Default::default()
            }),
        );
        assert_eq!(out_rt.buttons, 0);
        assert_eq!(out_rt.lt, 0);
        assert_eq!(out_rt.rt, 180);
        assert!(out_rt.has_forwarded_input);

        // LB + DPadLeft + Back
        let out_nav = evaluate_p1_sync_modifier(
            &cfg,
            Some(PhysicalGamepadState {
                buttons: LB | DPAD_LEFT | BACK,
                ..Default::default()
            }),
        );
        assert_eq!(out_nav.buttons, DPAD_LEFT | BACK);
    }

    #[test]
    fn trigger_modifier_lt_strips_lt_and_respects_threshold() {
        let mut cfg = test_cfg();
        cfg.p1_sync_modifier_button = SyncModifierButton::Lt;
        const X: u16 = 0x4000;

        // Below threshold (< 45) -> inactive
        let below = evaluate_p1_sync_modifier(
            &cfg,
            Some(PhysicalGamepadState {
                buttons: X,
                lt: 44,
                rt: 220,
                ..Default::default()
            }),
        );
        assert!(!below.active);
        assert_eq!(below, P1SyncModifierOutput::default());

        // At threshold (>= 45) -> active, LT stripped, X & RT forwarded
        let active = evaluate_p1_sync_modifier(
            &cfg,
            Some(PhysicalGamepadState {
                buttons: X,
                lt: 45,
                rt: 220,
                ..Default::default()
            }),
        );
        assert!(active.active);
        assert_eq!(active.buttons, X);
        assert_eq!(active.lt, 0);
        assert_eq!(active.rt, 220);
        assert!(active.has_forwarded_input);
    }

    #[test]
    fn releasing_modifier_immediately_clears_all_forwarded_inputs() {
        let cfg = test_cfg();
        let held = evaluate_p1_sync_modifier(
            &cfg,
            Some(PhysicalGamepadState {
                buttons: 0x0100 | 0x4000,
                rt: 200,
                ..Default::default()
            }),
        );
        assert!(held.active);
        assert_eq!(held.buttons, 0x4000);

        let released = evaluate_p1_sync_modifier(
            &cfg,
            Some(PhysicalGamepadState {
                buttons: 0x4000, // LB released while X still down
                rt: 200,
                ..Default::default()
            }),
        );
        assert_eq!(released, P1SyncModifierOutput::default());
    }

    #[test]
    fn mirror_sticks_toggle_controls_stick_forwarding() {
        let mut cfg = test_cfg();
        let pad = Some(PhysicalGamepadState {
            buttons: 0x0100,
            lx: 24000,
            ly: -12000,
            rx: -18000,
            ry: 9000,
            ..Default::default()
        });

        let off = evaluate_p1_sync_modifier(&cfg, pad);
        assert!(off.active);
        assert!(off.left_stick_override.is_none());
        assert!(off.right_stick_override.is_none());
        assert!(!off.has_forwarded_input);

        cfg.p1_sync_mirror_sticks = true;
        let on = evaluate_p1_sync_modifier(&cfg, pad);
        assert!(on.active);
        assert_eq!(on.left_stick_override, Some((24000, -12000)));
        assert_eq!(on.right_stick_override, Some((-18000, 9000)));
        assert!(on.has_forwarded_input);
    }

    #[test]
    fn detect_pressed_sync_modifier_and_summary_formatting() {
        assert_eq!(detect_pressed_sync_modifier(PhysicalGamepadState::default()), None);
        assert_eq!(
            detect_pressed_sync_modifier(PhysicalGamepadState {
                buttons: 0x0040, // L3
                ..Default::default()
            }),
            Some(SyncModifierButton::L3)
        );
        assert_eq!(
            detect_pressed_sync_modifier(PhysicalGamepadState {
                rt: 180,
                ..Default::default()
            }),
            Some(SyncModifierButton::Rt)
        );

        let mut cfg = test_cfg();
        let standby = evaluate_p1_sync_modifier(
            &cfg,
            Some(PhysicalGamepadState {
                buttons: 0x0100,
                ..Default::default()
            }),
        );
        assert_eq!(
            format_sync_modifier_summary(cfg.p1_sync_modifier_button, standby).as_deref(),
            Some("LB → 待命")
        );

        cfg.p1_sync_mirror_sticks = true;
        let combo = evaluate_p1_sync_modifier(
            &cfg,
            Some(PhysicalGamepadState {
                buttons: 0x0100 | 0x4000 | 0x8000,
                lt: 200,
                lx: 20000,
                ..Default::default()
            }),
        );
        assert_eq!(
            format_sync_modifier_summary(cfg.p1_sync_modifier_button, combo).as_deref(),
            Some("LB → X + Y + LT + 左摇杆")
        );
    }
}
