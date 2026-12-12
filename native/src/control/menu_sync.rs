use crate::config::AppConfig;
use crate::control::gamepad_input::PhysicalGamepadState;
use crate::state::{Point2f, SideUiState, UiPanelsSnapshot};

pub const BTN_START: u16 = 0x0010;
pub const BTN_BACK: u16 = 0x0020;
pub const BTN_A: u16 = 0x1000;
pub const BTN_B: u16 = 0x2000;

/// Output of one 250Hz P1 -> P2 UI menu synchronization tick.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MenuSyncOutput {
    /// Additional virtual button bitmask to mirror to P2 (Back / Start / B-close / A-confirm / auto-fix).
    pub mirror_buttons: u16,
    /// Mirrored Left Stick override while holding View/Start radial wheel (and 95ms release tail).
    pub radial_left_stick_override: Option<(i16, i16)>,
    /// Mirrored Right Stick override while holding View/Start radial wheel (and 95ms release tail).
    pub radial_right_stick_override: Option<(i16, i16)>,
    /// True when synchronized UI panel (or visually open P2 panel) requires pausing auto-follow.
    pub pause_follow: bool,
    /// True while actively holding a radial menu key or finishing its 95ms release tail.
    pub radial_active: bool,
    /// Cumulative count of stray desynced P2 panels automatically closed by the visual guard.
    pub auto_closed_count: u32,
    /// Remaining manual UI protection grace timer (seconds) on P2's open panel.
    pub manual_grace_rem: f32,
    /// Optional concise event string emitted once on rising edge of an automatic visual correction.
    pub event_log: Option<&'static str>,
}

#[derive(Debug, Clone, Copy)]
struct AutoButtonPulse {
    button: u16,
    remaining_sec: f32,
}

/// Closed-loop P1 -> P2 PoE 2 UI menu synchronizer with dual-stick radial wheel mirroring
/// (LS + RS + 95ms release-edge stick latch) and visual side-panel desync self-healing.
///
/// Key capabilities:
/// - **Dual-Stick Radial Wheel + Release Tail**: when P1 holds View (`Back`) or Menu (`Start`),
///   mirrors BOTH Left Stick and Right Stick (plus `A` confirm) starting at 90ms, and holds the
///   chosen stick angle for `95ms` AFTER releasing View/Start so PoE 2 never sees a `(0, 0)` snap
///   on the release packet and cancels P2's radial selection.
/// - **Desync-Smart Short-Tap Self-Healing**: if vision sees P1 and P2 panels in opposite states
///   when P1 taps `Back`, suppresses the short tap on P2 so P1 immediately snaps back into sync
///   (while still allowing long-press `>= 0.20s` to open the radial wheel!).
/// - **Visual-Confirmed B-Close**: when `menu_sync_visual_guard` is active, pressing `B` while
///   P1's UI is open arms a pending B-close instead of immediately mirroring `BTN_B` to P2; only
///   once vision confirms P1's UI actually disappeared (`p1_globe_visible` for `>= 0.08s`) does it
///   tap `B` (`115ms`) to close P2's remaining panel (so sub-menu back navigation never closes P2).
/// - **Stray P2 Panel Auto-Closer**: if P1's globe is visible (P1 panel closed) while P2's right
///   panel stays open for `>= 0.85s` (and P2's physical controller wasn't manually used), automatically
///   taps `B` to close P2's stray panel cleanly (3 fast tries + periodic backoff).
/// - **Missed-Open Retry**: if P1 short-taps `Back` to open and `0.55s` later P1 is open while P2
///   missed the tap, sends a single retry `Back` tap to bring P2 open in sync.
#[derive(Debug, Clone, Default)]
pub struct MenuSyncController {
    menu_open: bool,
    was_back: bool,
    was_start: bool,
    back_hold_sec: f32,
    start_hold_sec: f32,
    suppress_back_short_tap: bool,
    back_press_p1_was_open: Option<bool>,
    back_radial_deflected: bool,
    start_radial_deflected: bool,
    last_radial_ls: (i16, i16),
    last_radial_rs: (i16, i16),
    radial_centered_sec: f32,
    radial_release_tail_rem: f32,
    tail_ls: (i16, i16),
    tail_rs: (i16, i16),
    mirroring_b_close: bool,
    b_close_pending_sec: f32,
    p1_anchor_pos: Option<Point2f>,
    p1_moving_sec: f32,
    // Visual closed-loop self-healing state
    p2_manual_grace_sec: f32,
    p2_recent_manual_sec: f32,
    p1_desync_walk_sec: f32,
    auto_pulse: Option<AutoButtonPulse>,
    auto_close_cooldown: f32,
    auto_close_attempts: u8,
    auto_closed_count: u32,
    pending_open_verify_sec: f32,
    pending_open_verify_active: bool,
    pending_close_verify_sec: f32,
    pending_close_verify_active: bool,
}

impl MenuSyncController {
    const RADIAL_HOLD_THRESHOLD_SEC: f32 = 0.09;
    const START_RADIAL_MIRROR_DELAY_SEC: f32 = 0.24;
    const SHORT_TAP_SUPPRESS_CUTOFF_SEC: f32 = 0.20;
    const RADIAL_DEFLECT_THRESHOLD: f32 = 8500.0;
    const RADIAL_CENTER_CANCEL_THRESHOLD: f32 = 4500.0;
    const RADIAL_CENTER_CANCEL_SEC: f32 = 0.22;
    const RADIAL_RELEASE_TAIL_SEC: f32 = 0.095;
    const AUTO_UNPAUSE_MOVE_PX: f32 = 125.0;
    const AUTO_UNPAUSE_HOLD_SEC: f32 = 0.45;
    const P2_MANUAL_UI_GRACE_SEC: f32 = 5.0;
    const P1_SYNC_MOD_UI_GRACE_SEC: f32 = 2.5;
    const P2_B_CLOSE_MANUAL_GRACE_SEC: f32 = 1.50;
    const P1_WALK_OVERRIDE_GRACE_STICK: f32 = 10_000.0;
    const P1_WALK_OVERRIDE_GRACE_SEC: f32 = 0.70;
    const B_CLOSE_WAIT_SEC: f32 = 1.20;
    const P1_DISAPPEARED_CONFIRM_SEC: f32 = 0.08;
    const DESYNC_CLOSE_DELAY_SEC: f32 = 0.85;
    const AUTO_CLOSE_RETRY_COOLDOWN_SEC: f32 = 0.85;
    const AUTO_CLOSE_BACKOFF_COOLDOWN_SEC: f32 = 3.50;
    const AUTO_PULSE_SEC: f32 = 0.115;
    const OPEN_VERIFY_DELAY_SEC: f32 = 0.55;
    const CLOSE_VERIFY_DELAY_SEC: f32 = 0.28;

    pub fn reset(&mut self) {
        let count = self.auto_closed_count;
        *self = Self::default();
        self.auto_closed_count = count;
    }

    pub fn clear_menu_pause(&mut self) {
        self.menu_open = false;
        self.mirroring_b_close = false;
        self.b_close_pending_sec = 0.0;
        self.p1_desync_walk_sec = 0.0;
        self.p1_anchor_pos = None;
        self.p1_moving_sec = 0.0;
        self.pending_open_verify_active = false;
        self.pending_open_verify_sec = 0.0;
        self.pending_close_verify_active = false;
        self.pending_close_verify_sec = 0.0;
    }

    pub fn is_menu_open(&self) -> bool {
        self.menu_open
    }

    #[allow(clippy::too_many_arguments)]
    pub fn tick(
        &mut self,
        dt: f32,
        cfg: &AppConfig,
        p1_pad: Option<PhysicalGamepadState>,
        vision_p1_pos: Option<Point2f>,
        ui_panels: UiPanelsSnapshot,
        is_loading: bool,
        p2_manual_activity: bool,
        p1_sync_mod_forwarded: bool,
    ) -> MenuSyncOutput {
        if !cfg.enable_menu_sync || cfg.p1_controller_index == cfg.controller_index {
            self.reset();
            return MenuSyncOutput::default();
        }

        // Single-player mode guard: never mirror menu inputs or auto-press B when playing solo.
        if cfg.menu_sync_visual_guard && ui_panels.is_single_player {
            self.reset();
            return MenuSyncOutput {
                auto_closed_count: self.auto_closed_count,
                ..Default::default()
            };
        }

        let dt = dt.clamp(0.001, 0.1);
        let hud_dimmed = ui_panels.p1_state == SideUiState::CoopHudDim
            || ui_panels.p2_state == SideUiState::CoopHudDim;
        self.auto_close_cooldown = (self.auto_close_cooldown - dt).max(0.0);
        self.p2_manual_grace_sec = (self.p2_manual_grace_sec - dt).max(0.0);
        self.p2_recent_manual_sec = (self.p2_recent_manual_sec - dt).max(0.0);
        if !hud_dimmed {
            self.b_close_pending_sec = (self.b_close_pending_sec - dt).max(0.0);
        }

        let p2_ui_potentially_open = ui_panels.p2_panel_open || !ui_panels.p2_globe_visible;
        if p2_manual_activity && p2_ui_potentially_open {
            self.p2_manual_grace_sec = Self::P2_MANUAL_UI_GRACE_SEC;
            self.p2_recent_manual_sec = Self::P2_B_CLOSE_MANUAL_GRACE_SEC;
        }
        if p1_sync_mod_forwarded && p2_ui_potentially_open {
            self.p2_manual_grace_sec = self
                .p2_manual_grace_sec
                .max(Self::P1_SYNC_MOD_UI_GRACE_SEC);
            self.p2_recent_manual_sec = Self::P2_B_CLOSE_MANUAL_GRACE_SEC;
        }
        if ui_panels.p2_globe_visible {
            self.auto_close_attempts = 0;
            self.p2_manual_grace_sec = 0.0;
            self.p1_desync_walk_sec = 0.0;
        }

        let mut mirror_buttons = 0u16;
        let mut radial_left_stick_override = None;
        let mut radial_right_stick_override = None;
        let mut radial_active = false;
        let mut event_log = None;

        // 0. Continue any in-flight automatic visual-fix button pulse (75ms tap)
        if let Some(mut pulse) = self.auto_pulse {
            if pulse.remaining_sec > dt {
                pulse.remaining_sec -= dt;
                self.auto_pulse = Some(pulse);
                mirror_buttons |= pulse.button;
            } else {
                self.auto_pulse = None;
            }
        }

        let Some(p1) = p1_pad else {
            self.was_back = false;
            self.was_start = false;
            self.back_hold_sec = 0.0;
            self.start_hold_sec = 0.0;
            self.suppress_back_short_tap = false;
            self.mirroring_b_close = false;
            self.b_close_pending_sec = 0.0;
            self.p1_desync_walk_sec = 0.0;
            self.radial_release_tail_rem = 0.0;
            return MenuSyncOutput {
                mirror_buttons,
                radial_left_stick_override: None,
                radial_right_stick_override: None,
                pause_follow: (self.menu_open
                    || (cfg.menu_sync_visual_guard && ui_panels.p2_panel_open))
                    && cfg.menu_sync_pause_follow,
                radial_active: false,
                auto_closed_count: self.auto_closed_count,
                manual_grace_rem: self.p2_manual_grace_sec,
                event_log,
            };
        };

        // If P1 is visibly closed and actively walking away for >=0.70s (while not actively
        // operating P2 via sync key), clear lingering manual UI grace so 4c closes P2's stray panel.
        if cfg.menu_sync_visual_guard
            && !is_loading
            && !hud_dimmed
            && ui_panels.p1_state == SideUiState::CoopHud
            && !ui_panels.p1_panel_open
            && ui_panels.p2_panel_open
            && p1.left_stick_magnitude() >= Self::P1_WALK_OVERRIDE_GRACE_STICK
            && self.p2_recent_manual_sec <= 0.0
        {
            self.p1_desync_walk_sec = (self.p1_desync_walk_sec + dt).min(10.0);
            if self.p1_desync_walk_sec >= Self::P1_WALK_OVERRIDE_GRACE_SEC {
                self.p2_manual_grace_sec = 0.0;
            }
        } else {
            self.p1_desync_walk_sec = 0.0;
        }

        let ls_mag = p1.left_stick_magnitude();
        let rs_mag = p1.right_stick_magnitude();
        let any_stick_deflected = ls_mag >= Self::RADIAL_DEFLECT_THRESHOLD
            || rs_mag >= Self::RADIAL_DEFLECT_THRESHOLD;
        let both_sticks_centered = ls_mag < Self::RADIAL_CENTER_CANCEL_THRESHOLD
            && rs_mag < Self::RADIAL_CENTER_CANCEL_THRESHOLD;

        let back_now = cfg.menu_sync_back && p1.is_button_pressed(BTN_BACK);
        let raw_start_held = p1.is_button_pressed(BTN_START);
        let start_now = cfg.menu_sync_start && raw_start_held;
        let b_now = p1.is_button_pressed(BTN_B);
        let a_now = p1.is_button_pressed(BTN_A);

        // Visually confirmed single-side desync (one side globe visible, other side panel open)
        let visual_desynced = cfg.menu_sync_visual_guard
            && !is_loading
            && !hud_dimmed
            && ((ui_panels.p1_panel_open && ui_panels.p2_state == SideUiState::CoopHud)
                || (ui_panels.p1_state == SideUiState::CoopHud && ui_panels.p2_panel_open));

        // 1. Back / View button (Short-tap Inventory toggle OR Hold + LS/RS Radial Wheel!)
        if back_now {
            if !self.was_back {
                self.back_hold_sec = 0.0;
                self.back_radial_deflected = false;
                self.last_radial_ls = (0, 0);
                self.last_radial_rs = (0, 0);
                self.radial_centered_sec = 0.0;
                self.radial_release_tail_rem = 0.0;
                // Capture pre-press visual state on rising edge (PoE 2 may already toggle on key-down!)
                self.back_press_p1_was_open = if cfg.menu_sync_visual_guard
                    && !is_loading
                    && (ui_panels.p1_globe_visible || ui_panels.p1_panel_open)
                {
                    Some(ui_panels.p1_panel_open)
                } else {
                    None
                };
                // If visually out of sync when P1 presses Back, suppress short tap on P2 so
                // P1 snaps cleanly back into sync with P2! (Long-press >=0.20s still mirrors wheel.)
                self.suppress_back_short_tap = visual_desynced;
            }
            self.back_hold_sec += dt;

            let allow_mirror_back = !self.suppress_back_short_tap
                || self.back_hold_sec >= Self::SHORT_TAP_SUPPRESS_CUTOFF_SEC;
            if allow_mirror_back {
                mirror_buttons |= BTN_BACK;
            }

            if self.back_hold_sec >= Self::RADIAL_HOLD_THRESHOLD_SEC {
                radial_active = true;
                if cfg.menu_sync_radial_stick {
                    radial_left_stick_override = Some((p1.lx, p1.ly));
                    radial_right_stick_override = Some((p1.rx, p1.ry));
                }
                if a_now {
                    mirror_buttons |= BTN_A;
                }
                if any_stick_deflected {
                    self.back_radial_deflected = true;
                    self.last_radial_ls = (p1.lx, p1.ly);
                    self.last_radial_rs = (p1.rx, p1.ry);
                    self.radial_centered_sec = 0.0;
                } else if both_sticks_centered && self.back_radial_deflected {
                    self.radial_centered_sec += dt;
                    if self.radial_centered_sec >= Self::RADIAL_CENTER_CANCEL_SEC {
                        self.back_radial_deflected = false;
                        self.last_radial_ls = (0, 0);
                        self.last_radial_rs = (0, 0);
                    }
                }
            }
        } else if self.was_back {
            let was_radial = self.back_hold_sec >= Self::RADIAL_HOLD_THRESHOLD_SEC;
            if was_radial && self.back_radial_deflected {
                // Release BTN_BACK now while latching stick angle for 95ms so PoE 2 opens the
                // exact radial slice on P2 instead of snapping back to (0, 0) on the release packet!
                if cfg.menu_sync_radial_stick {
                    self.radial_release_tail_rem = Self::RADIAL_RELEASE_TAIL_SEC;
                    self.tail_ls = self.last_radial_ls;
                    self.tail_rs = self.last_radial_rs;
                }
                self.enter_menu_open(vision_p1_pos);
            } else if !was_radial {
                if self.suppress_back_short_tap {
                    // Self-healed desync by letting P1 catch up to P2's panel state!
                    if ui_panels.p2_panel_open {
                        self.enter_menu_open(vision_p1_pos);
                    } else {
                        self.clear_menu_pause();
                    }
                    event_log = Some("检测到背包错位，已自动跳过 P2 重复按键使其恢复同步");
                } else {
                    let opening = match self.back_press_p1_was_open {
                        Some(was_open) => !was_open,
                        None => !self.menu_open,
                    };
                    if opening {
                        self.enter_menu_open(vision_p1_pos);
                        if cfg.menu_sync_visual_guard {
                            self.pending_open_verify_active = true;
                            self.pending_open_verify_sec = Self::OPEN_VERIFY_DELAY_SEC;
                        }
                    } else {
                        self.clear_menu_pause();
                        if cfg.menu_sync_visual_guard {
                            self.pending_close_verify_active = true;
                            self.pending_close_verify_sec = Self::CLOSE_VERIFY_DELAY_SEC;
                        }
                    }
                }
            }
            self.back_hold_sec = 0.0;
            self.back_radial_deflected = false;
            self.suppress_back_short_tap = false;
            self.back_press_p1_was_open = None;
        }
        self.was_back = back_now;

        // 2. Start / Menu button (Radial Wheel only after >=0.24s hold; short-tap Start is an
        // exclusive single-player Pause/Options modal in PoE 2 and must NEVER mirror to P2!)
        if start_now {
            if !self.was_start {
                self.start_hold_sec = 0.0;
                self.start_radial_deflected = false;
                self.last_radial_ls = (0, 0);
                self.last_radial_rs = (0, 0);
                self.radial_centered_sec = 0.0;
                self.radial_release_tail_rem = 0.0;
            }
            self.start_hold_sec += dt;
            if self.start_hold_sec >= Self::START_RADIAL_MIRROR_DELAY_SEC {
                mirror_buttons |= BTN_START;
                radial_active = true;
                if cfg.menu_sync_radial_stick {
                    radial_left_stick_override = Some((p1.lx, p1.ly));
                    radial_right_stick_override = Some((p1.rx, p1.ry));
                }
                if a_now {
                    mirror_buttons |= BTN_A;
                }
                if any_stick_deflected {
                    self.start_radial_deflected = true;
                    self.last_radial_ls = (p1.lx, p1.ly);
                    self.last_radial_rs = (p1.rx, p1.ry);
                    self.radial_centered_sec = 0.0;
                } else if both_sticks_centered && self.start_radial_deflected {
                    self.radial_centered_sec += dt;
                    if self.radial_centered_sec >= Self::RADIAL_CENTER_CANCEL_SEC {
                        self.start_radial_deflected = false;
                        self.last_radial_ls = (0, 0);
                        self.last_radial_rs = (0, 0);
                    }
                }
            }
        } else if self.was_start {
            let was_radial = self.start_hold_sec >= Self::START_RADIAL_MIRROR_DELAY_SEC;
            if was_radial && self.start_radial_deflected {
                if cfg.menu_sync_radial_stick {
                    self.radial_release_tail_rem = Self::RADIAL_RELEASE_TAIL_SEC;
                    self.tail_ls = self.last_radial_ls;
                    self.tail_rs = self.last_radial_rs;
                }
                self.enter_menu_open(vision_p1_pos);
            }
            self.start_hold_sec = 0.0;
            self.start_radial_deflected = false;
        }
        self.was_start = start_now;

        // 2b. Maintain radial release-edge stick latch for 95ms after releasing Back/Start
        if !radial_active && self.radial_release_tail_rem > 0.0 {
            self.radial_release_tail_rem = (self.radial_release_tail_rem - dt).max(0.0);
            radial_active = true;
            radial_left_stick_override = Some(self.tail_ls);
            radial_right_stick_override = Some(self.tail_rs);
        }

        // 3. Synchronized B-button close
        if cfg.menu_sync_visual_guard {
            self.mirroring_b_close = false;
            if !cfg.menu_sync_b_close
                || is_loading
                || radial_active
                || back_now
                || start_now
                || raw_start_held
            {
                self.b_close_pending_sec = 0.0;
            } else {
                // Arm on P1 B press ONLY while P1's UI is visibly open (globe occluded).
                // Pressing B in sub-menus / nested dialogs keeps P1's UI open, so we wait
                // instead of prematurely closing P2's entire UI!
                if b_now
                    && !ui_panels.p1_globe_visible
                    && (self.menu_open || ui_panels.p1_panel_open || ui_panels.p2_panel_open)
                {
                    self.b_close_pending_sec = Self::B_CLOSE_WAIT_SEC;
                }

                // Fire clean BTN_B pulse ONLY after vision confirms P1's UI disappeared (non-dimmed CoopHud).
                if self.b_close_pending_sec > 0.0
                    && !hud_dimmed
                    && ui_panels.p1_state == SideUiState::CoopHud
                    && !ui_panels.p1_panel_open
                    && ui_panels.p1_globe_visible_sec >= Self::P1_DISAPPEARED_CONFIRM_SEC
                {
                    let p2_still_open = ui_panels.p2_panel_open
                        || (self.menu_open
                            && !ui_panels.p2_globe_visible
                            && ui_panels.p2_globe_hidden_sec >= Self::P1_DISAPPEARED_CONFIRM_SEC);
                    let p2_manual_blocked = if self.menu_open {
                        self.p2_recent_manual_sec > 0.0
                    } else {
                        self.p2_manual_grace_sec > 0.0
                    };
                    if !p2_still_open || p2_manual_blocked {
                        self.b_close_pending_sec = 0.0;
                    } else if self.auto_pulse.is_none() && self.auto_close_cooldown <= 0.0 {
                        self.b_close_pending_sec = 0.0;
                        self.auto_pulse = Some(AutoButtonPulse {
                            button: BTN_B,
                            remaining_sec: Self::AUTO_PULSE_SEC,
                        });
                        mirror_buttons |= BTN_B;
                        self.auto_close_cooldown = Self::AUTO_CLOSE_RETRY_COOLDOWN_SEC;
                        self.auto_close_attempts = 1;
                        event_log = Some("视觉检测到 P1 界面已消失，已按 B 同步关闭 P2 面板");
                    }
                }
            }
        } else {
            self.b_close_pending_sec = 0.0;
            // Blind fallback when user explicitly disabled visual detection
            if cfg.menu_sync_b_close
                && self.menu_open
                && !radial_active
                && !back_now
                && !raw_start_held
            {
                if b_now {
                    self.mirroring_b_close = true;
                    mirror_buttons |= BTN_B;
                } else if self.mirroring_b_close {
                    self.clear_menu_pause();
                }
            } else if !b_now {
                self.mirroring_b_close = false;
            }
        }

        // 4. Visual Closed-Loop Safeguards (when visual guard is enabled and not on loading screen)
        if cfg.menu_sync_visual_guard && !is_loading {
            // 4a. Post-Back-tap missed-open verification: if P1 opened cleanly but P2 missed the tap, retry ONCE!
            if self.pending_open_verify_active {
                if !hud_dimmed {
                    self.pending_open_verify_sec = (self.pending_open_verify_sec - dt).max(0.0);
                }
                if ui_panels.p2_panel_open {
                    // P2 opened cleanly -> verification succeeded!
                    self.pending_open_verify_active = false;
                } else if !hud_dimmed && self.pending_open_verify_sec <= 0.0 {
                    self.pending_open_verify_active = false;
                    if ui_panels.p1_panel_open
                        && ui_panels.p2_state == SideUiState::CoopHud
                        && self.auto_pulse.is_none()
                        && !back_now
                        && !start_now
                    {
                        self.auto_pulse = Some(AutoButtonPulse {
                            button: BTN_BACK,
                            remaining_sec: Self::AUTO_PULSE_SEC,
                        });
                        mirror_buttons |= BTN_BACK;
                        event_log = Some("视觉检测到 P2 未同步打开背包，已自动补按 Back");
                    }
                }
            }

            // 4a-close. Post-Back-close verification: if P1 closed via short-tap Back but P2 stayed
            // open (e.g., P2 was in a sub-popup or non-inventory side panel), quickly fire a BTN_B
            // pulse after 0.28s instead of waiting 0.85s for the stray auto-closer.
            if self.pending_close_verify_active {
                if !hud_dimmed {
                    self.pending_close_verify_sec = (self.pending_close_verify_sec - dt).max(0.0);
                }
                if ui_panels.p2_globe_visible {
                    self.pending_close_verify_active = false;
                } else if !hud_dimmed && self.pending_close_verify_sec <= 0.0 {
                    self.pending_close_verify_active = false;
                    if ui_panels.p1_state == SideUiState::CoopHud
                        && ui_panels.p2_panel_open
                        && self.auto_pulse.is_none()
                        && self.auto_close_cooldown <= 0.0
                        && self.p2_recent_manual_sec <= 0.0
                        && !back_now
                        && !start_now
                        && !radial_active
                    {
                        self.auto_pulse = Some(AutoButtonPulse {
                            button: BTN_B,
                            remaining_sec: Self::AUTO_PULSE_SEC,
                        });
                        mirror_buttons |= BTN_B;
                        self.auto_close_cooldown = Self::AUTO_CLOSE_RETRY_COOLDOWN_SEC;
                        self.auto_close_attempts = 1;
                        event_log = Some("背包键关闭后检测到 P2 面板仍残留，已快速补按 B 同步关闭");
                    } else if ui_panels.p1_panel_open && ui_panels.p2_panel_open {
                        // Both switched to another panel (e.g. non-inventory -> inventory)
                        self.enter_menu_open(vision_p1_pos);
                    }
                }
            }

            // 4b. Visual ground-truth clear: when BOTH P1 & P2 globes are cleanly visible for >=0.25s,
            // both panels are guaranteed closed -> clear menu_open immediately!
            if self.menu_open
                && !hud_dimmed
                && ui_panels.both_closed_sec >= 0.25
                && !back_now
                && !start_now
                && !radial_active
                && !self.pending_open_verify_active
            {
                self.clear_menu_pause();
            }

            // 4c. Stray P2 Panel Auto-Closer: P1 is visibly closed (`CoopHud`, non-dimmed) while P2's
            // right panel stayed open (`p2_desync_open_sec >= 0.85s`), and user isn't manually using
            // P2's gamepad -> tap `B` automatically to close P2's stray panel (3 fast tries at 0.85s,
            // then periodic 3.5s backoff retry so transient Windows focus loss never deadlocks).
            if !back_now
                && !start_now
                && !radial_active
                && !hud_dimmed
                && self.auto_pulse.is_none()
                && self.p2_manual_grace_sec <= 0.0
                && ui_panels.p1_state == SideUiState::CoopHud
                && ui_panels.p2_panel_open
                && ui_panels.p2_desync_open_sec >= Self::DESYNC_CLOSE_DELAY_SEC
                && self.auto_close_cooldown <= 0.0
            {
                self.auto_pulse = Some(AutoButtonPulse {
                    button: BTN_B,
                    remaining_sec: Self::AUTO_PULSE_SEC,
                });
                mirror_buttons |= BTN_B;
                self.auto_close_attempts = self.auto_close_attempts.saturating_add(1);
                self.auto_close_cooldown = if self.auto_close_attempts < 3 {
                    Self::AUTO_CLOSE_RETRY_COOLDOWN_SEC
                } else {
                    Self::AUTO_CLOSE_BACKOFF_COOLDOWN_SEC
                };
                self.auto_closed_count = self.auto_closed_count.saturating_add(1);
                event_log = Some("视觉检测到 P2 面板错位未关，已自动按 B 同步关闭");
            }
        }

        // 5. Fallback walking desync safeguard (when visual guard is disabled or globes unavailable)
        if self.menu_open && !radial_active {
            if let (Some(anchor), Some(curr)) = (self.p1_anchor_pos, vision_p1_pos) {
                if curr.distance_to(anchor) >= Self::AUTO_UNPAUSE_MOVE_PX {
                    self.p1_moving_sec += dt;
                    if self.p1_moving_sec >= Self::AUTO_UNPAUSE_HOLD_SEC {
                        self.clear_menu_pause();
                    }
                } else {
                    self.p1_moving_sec = 0.0;
                }
            }
        }

        let pause_follow = radial_active
            || back_now
            || raw_start_held
            || ((self.menu_open || (cfg.menu_sync_visual_guard && ui_panels.p2_panel_open))
                && cfg.menu_sync_pause_follow);

        MenuSyncOutput {
            mirror_buttons,
            radial_left_stick_override,
            radial_right_stick_override,
            pause_follow,
            radial_active,
            auto_closed_count: self.auto_closed_count,
            manual_grace_rem: self.p2_manual_grace_sec,
            event_log,
        }
    }

    fn enter_menu_open(&mut self, vision_p1_pos: Option<Point2f>) {
        self.menu_open = true;
        self.p1_anchor_pos = vision_p1_pos;
        self.p1_moving_sec = 0.0;
        self.pending_close_verify_active = false;
        self.pending_close_verify_sec = 0.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_cfg() -> AppConfig {
        AppConfig {
            enable_menu_sync: true,
            p1_controller_index: 0,
            controller_index: 1,
            menu_sync_back: true,
            menu_sync_start: true,
            menu_sync_radial_stick: true,
            menu_sync_b_close: true,
            menu_sync_pause_follow: true,
            menu_sync_visual_guard: true,
            ..Default::default()
        }
    }

    fn panels(p1_open: bool, p2_open: bool, desync_sec: f32, both_closed_sec: f32) -> UiPanelsSnapshot {
        UiPanelsSnapshot {
            p1_globe_visible: !p1_open,
            p2_globe_visible: !p2_open,
            p1_panel_open: p1_open,
            p2_panel_open: p2_open,
            p1_state: if p1_open {
                SideUiState::SidePanel
            } else {
                SideUiState::CoopHud
            },
            p2_state: if p2_open {
                SideUiState::SidePanel
            } else {
                SideUiState::CoopHud
            },
            is_single_player: false,
            p2_desync_open_sec: desync_sec,
            both_closed_sec,
            p1_globe_visible_sec: if !p1_open {
                desync_sec.max(both_closed_sec).max(0.15)
            } else {
                0.0
            },
            p2_globe_hidden_sec: if p2_open { 0.20 } else { 0.0 },
            ..Default::default()
        }
    }

    #[test]
    fn back_tap_toggles_inventory_and_pauses_follow() {
        let mut sync = MenuSyncController::default();
        let cfg = test_cfg();
        let p1_pos = Some(Point2f::new(500.0, 500.0));
        let closed = panels(false, false, 0.0, 1.0);
        let both_open = panels(true, true, 0.0, 0.0);

        let down = PhysicalGamepadState {
            buttons: BTN_BACK,
            ..Default::default()
        };
        let out_down = sync.tick(0.05, &cfg, Some(down), p1_pos, closed, false, false, false);
        assert_eq!(out_down.mirror_buttons, BTN_BACK);
        assert!(out_down.pause_follow, "should pause follow immediately while Back is pressed");

        let out_up = sync.tick(0.05, &cfg, Some(PhysicalGamepadState::default()), p1_pos, both_open, false, false, false);
        assert_eq!(out_up.mirror_buttons, 0);
        assert!(out_up.pause_follow, "inventory open should pause auto-follow");

        // Second Back tap while both open -> mirrors Back to close both
        let out_down2 = sync.tick(0.05, &cfg, Some(down), p1_pos, both_open, false, false, false);
        assert_eq!(out_down2.mirror_buttons, BTN_BACK);
        let out_close = sync.tick(0.05, &cfg, Some(PhysicalGamepadState::default()), p1_pos, closed, false, false, false);
        assert!(!out_close.pause_follow, "inventory closed should resume follow");
    }

    #[test]
    fn back_long_press_mirrors_both_sticks_and_holds_direction_across_release_edge() {
        let mut sync = MenuSyncController::default();
        let cfg = test_cfg();
        let p1_pos = Some(Point2f::new(500.0, 500.0));
        let closed = panels(false, false, 0.0, 1.0);

        // Hold View (Back) + tilt RIGHT stick toward Passive Tree slice on radial wheel!
        let hold_view_rs = PhysicalGamepadState {
            buttons: BTN_BACK,
            rx: 26000,
            ry: -18000,
            ..Default::default()
        };
        let mut saw_rs = false;
        for _ in 0..12 {
            let out = sync.tick(0.02, &cfg, Some(hold_view_rs), p1_pos, closed, false, false, false);
            assert_eq!(out.mirror_buttons, BTN_BACK);
            if out.radial_right_stick_override == Some((26000, -18000)) {
                saw_rs = true;
            }
        }
        assert!(saw_rs, "holding View/Back must mirror Right Stick to P2");

        // Release View/Back -> BTN_BACK must release IMMEDIATELY while Right Stick stays latched
        // for 95ms so PoE 2 doesn't read (0, 0) center cancel on the release packet!
        let release = PhysicalGamepadState::default();
        let out_rel = sync.tick(0.02, &cfg, Some(release), p1_pos, closed, false, false, false);
        assert_eq!(out_rel.mirror_buttons, 0, "BTN_BACK must release cleanly");
        assert_eq!(
            out_rel.radial_right_stick_override,
            Some((26000, -18000)),
            "must hold latched stick angle across release edge!"
        );
        assert!(out_rel.radial_active);

        // After 100ms, release tail finishes cleanly and menu stays open (follow paused)
        let mut out_after = out_rel;
        for _ in 0..6 {
            out_after = sync.tick(0.02, &cfg, Some(release), p1_pos, panels(true, true, 0.0, 0.0), false, false, false);
        }
        assert!(out_after.radial_right_stick_override.is_none());
        assert!(out_after.pause_follow);
    }

    #[test]
    fn visual_guard_auto_closes_stray_p2_panel_and_heals_desynced_back_tap() {
        let mut sync = MenuSyncController::default();
        let cfg = test_cfg();
        let p1_pos = Some(Point2f::new(500.0, 500.0));
        let idle = Some(PhysicalGamepadState::default());

        // Case A: P1 closed, P2 stray open for >= 0.85s -> auto-taps B to close P2!
        let stray_p2 = panels(false, true, 0.90, 0.0);
        let out_fix = sync.tick(0.02, &cfg, idle, p1_pos, stray_p2, false, false, false);
        assert_eq!(out_fix.mirror_buttons, BTN_B, "should auto-tap B to close stray P2 panel");
        assert_eq!(out_fix.auto_closed_count, 1);
        assert!(out_fix.event_log.is_some());

        // Wait for pulse to end & simulate P2 closed cleanly
        for _ in 0..8 {
            let _ = sync.tick(0.02, &cfg, idle, p1_pos, panels(false, false, 0.0, 0.5), false, false, false);
        }

        // Case B: Suppose P1 & P2 are currently desynced (P1 closed, P2 open) and P1 taps Back
        // BEFORE auto-close fires -> must suppress short Back on P2 so P1 snaps into sync!
        let desync_early = panels(false, true, 0.20, 0.0);
        let back_down = Some(PhysicalGamepadState {
            buttons: BTN_BACK,
            ..Default::default()
        });
        let o1 = sync.tick(0.04, &cfg, back_down, p1_pos, desync_early, false, false, false);
        assert_eq!(
            o1.mirror_buttons, 0,
            "short Back tap while desynced must NOT toggle P2 out of sync again"
        );
        let o2 = sync.tick(0.04, &cfg, idle, p1_pos, desync_early, false, false, false);
        assert!(o2.pause_follow, "P1 opened to match P2 -> both now open");
        assert!(o2.event_log.is_some());
    }

    #[test]
    fn respects_p2_manual_gamepad_grace_and_does_not_fight_user() {
        let mut sync = MenuSyncController::default();
        let cfg = test_cfg();
        let idle = Some(PhysicalGamepadState::default());
        let stray_p2 = panels(false, true, 1.2, 0.0);

        // User manually touched P2's physical controller -> must NOT auto-close P2's bag!
        let out = sync.tick(0.02, &cfg, idle, None, stray_p2, false, true, false);
        assert_eq!(out.mirror_buttons, 0);
        assert_eq!(out.auto_closed_count, 0);
    }

    #[test]
    fn start_hold_mirrors_radial_wheel_stick_for_passive_tree_then_b_closes() {
        let mut sync = MenuSyncController::default();
        let cfg = test_cfg();
        let p1_pos = Some(Point2f::new(500.0, 500.0));
        let closed = panels(false, false, 0.0, 0.0);
        let both_open = panels(true, true, 0.0, 0.0);

        let combat_b = PhysicalGamepadState {
            buttons: BTN_B,
            ..Default::default()
        };
        let out_combat = sync.tick(0.02, &cfg, Some(combat_b), p1_pos, closed, false, false, false);
        assert_eq!(out_combat.mirror_buttons, 0);

        let hold_radial = PhysicalGamepadState {
            buttons: BTN_START,
            lx: 24000,
            ly: 22000,
            ..Default::default()
        };
        let mut saw_radial_stick = false;
        for step in 0..16 {
            let out = sync.tick(0.02, &cfg, Some(hold_radial), p1_pos, closed, false, false, false);
            if step < 10 {
                // Before 0.24s long-press threshold, Start MUST NOT mirror (protects P1 short-tap Pause/Options)
                assert_eq!(out.mirror_buttons, 0, "step {step} mirrored Start too early");
            } else if step >= 12 {
                assert_eq!(out.mirror_buttons, BTN_START);
                if out.radial_left_stick_override == Some((24000, 22000)) {
                    saw_radial_stick = true;
                }
            }
        }
        assert!(saw_radial_stick);

        // Release Start + let 95ms tail finish
        for _ in 0..8 {
            let _ = sync.tick(0.02, &cfg, Some(PhysicalGamepadState::default()), p1_pos, both_open, false, false, false);
        }

        // Press & release B while P1's panel stays open -> must NOT prematurely close P2!
        let out_b_down = sync.tick(0.02, &cfg, Some(combat_b), p1_pos, both_open, false, false, false);
        assert_eq!(out_b_down.mirror_buttons, 0);
        assert!(out_b_down.pause_follow);
        let out_b_up = sync.tick(0.02, &cfg, Some(PhysicalGamepadState::default()), p1_pos, both_open, false, false, false);
        assert_eq!(out_b_up.mirror_buttons, 0);
        assert!(out_b_up.pause_follow);

        // Once vision confirms P1's UI disappeared while P2 is still open -> fires BTN_B pulse!
        let p1_gone_p2_open = panels(false, true, 0.12, 0.0);
        let out_confirm = sync.tick(
            0.02,
            &cfg,
            Some(PhysicalGamepadState::default()),
            p1_pos,
            p1_gone_p2_open,
            false,
            false,
            false,
        );
        assert_eq!(out_confirm.mirror_buttons, BTN_B);

        // Let 115ms pulse finish, then both panels visually closed -> resumes follow cleanly
        for _ in 0..7 {
            let _ = sync.tick(0.02, &cfg, Some(PhysicalGamepadState::default()), p1_pos, p1_gone_p2_open, false, false, false);
        }
        let out_closed = sync.tick(
            0.02,
            &cfg,
            Some(PhysicalGamepadState::default()),
            p1_pos,
            panels(false, false, 0.0, 0.30),
            false,
            false,
            false,
        );
        assert!(!out_closed.pause_follow);
    }

    #[test]
    fn start_short_tap_never_mirrors_to_p2_preventing_options_hijack() {
        let p1_pos = Some(Point2f::new(500.0, 500.0));
        let closed = panels(false, false, 0.0, 1.0);
        let start_down = PhysicalGamepadState {
            buttons: BTN_START,
            ..Default::default()
        };
        let idle = PhysicalGamepadState::default();
        let press_b = PhysicalGamepadState {
            buttons: BTN_B,
            ..Default::default()
        };

        // 1. Default AppConfig (menu_sync_start = false): Start NEVER mirrors to P2
        let mut sync_default = MenuSyncController::default();
        let default_cfg = AppConfig {
            enable_menu_sync: true,
            p1_controller_index: 0,
            controller_index: 1,
            ..Default::default()
        };
        assert!(!default_cfg.menu_sync_start, "menu_sync_start must default to false");
        for _ in 0..10 {
            let out = sync_default.tick(0.02, &default_cfg, Some(start_down), p1_pos, closed, false, false, false);
            assert_eq!(out.mirror_buttons, 0);
        }
        let out_rel = sync_default.tick(0.02, &default_cfg, Some(idle), p1_pos, closed, false, false, false);
        assert_eq!(out_rel.mirror_buttons, 0);
        assert!(!sync_default.is_menu_open());

        // 2. Even with menu_sync_start = true, short-tap (<0.24s) Start NEVER mirrors BTN_START
        // and does NOT mark menu_open (so closing P1's Options with B won't dodge-roll P2!)
        let mut sync_opt = MenuSyncController::default();
        let opt_cfg = test_cfg();
        for _ in 0..6 {
            let out = sync_opt.tick(0.02, &opt_cfg, Some(start_down), p1_pos, closed, false, false, false);
            assert_eq!(out.mirror_buttons, 0, "short Start tap must never mirror BTN_START");
        }
        let out_up = sync_opt.tick(0.02, &opt_cfg, Some(idle), p1_pos, closed, false, false, false);
        assert_eq!(out_up.mirror_buttons, 0);
        assert!(!sync_opt.is_menu_open());
        let out_b = sync_opt.tick(0.02, &opt_cfg, Some(press_b), p1_pos, closed, false, false, false);
        assert_eq!(out_b.mirror_buttons, 0, "closing P1 Options with B must not mirror B to P2");
    }

    #[test]
    fn refuses_sync_when_p1_and_p2_slots_collide() {
        let mut sync = MenuSyncController::default();
        let mut cfg = test_cfg();
        cfg.p1_controller_index = cfg.controller_index;
        let out = sync.tick(
            0.05,
            &cfg,
            Some(PhysicalGamepadState {
                buttons: BTN_BACK,
                ..Default::default()
            }),
            None,
            UiPanelsSnapshot::default(),
            false,
            false,
            false,
        );
        assert_eq!(out.mirror_buttons, 0);
        assert!(!out.pause_follow);
    }

    #[test]
    fn b_press_in_submenu_while_p1_still_open_never_closes_p2() {
        let mut sync = MenuSyncController::default();
        let cfg = test_cfg();
        let p1_pos = Some(Point2f::new(500.0, 500.0));
        let closed = panels(false, false, 0.0, 1.0);
        let both_open = panels(true, true, 0.0, 0.0);
        let idle = PhysicalGamepadState::default();
        let press_b = PhysicalGamepadState {
            buttons: BTN_B,
            ..Default::default()
        };

        // Open both menus with Back tap
        let _ = sync.tick(
            0.04,
            &cfg,
            Some(PhysicalGamepadState {
                buttons: BTN_BACK,
                ..Default::default()
            }),
            p1_pos,
            closed,
            false,
            false,
            false,
        );
        let _ = sync.tick(0.04, &cfg, Some(idle), p1_pos, both_open, false, false, false);

        // Press and release B repeatedly in sub-menus while P1's panel remains open
        for _ in 0..3 {
            for _ in 0..3 {
                let out = sync.tick(0.02, &cfg, Some(press_b), p1_pos, both_open, false, false, false);
                assert_eq!(out.mirror_buttons, 0, "sub-menu B press must NOT close P2 while P1 UI is still open");
                assert!(out.pause_follow);
            }
            for _ in 0..10 {
                let out = sync.tick(0.02, &cfg, Some(idle), p1_pos, both_open, false, false, false);
                assert_eq!(out.mirror_buttons, 0);
                assert!(out.pause_follow);
            }
        }
    }

    #[test]
    fn b_close_waits_for_p1_disappearance_confirmation_and_ignores_single_frame_glitch() {
        let mut sync = MenuSyncController::default();
        let cfg = test_cfg();
        let p1_pos = Some(Point2f::new(500.0, 500.0));
        let closed = panels(false, false, 0.0, 1.0);
        let both_open = panels(true, true, 0.0, 0.0);
        let idle = PhysicalGamepadState::default();
        let press_b = PhysicalGamepadState {
            buttons: BTN_B,
            ..Default::default()
        };

        // Open both via Back tap
        let _ = sync.tick(
            0.04,
            &cfg,
            Some(PhysicalGamepadState {
                buttons: BTN_BACK,
                ..Default::default()
            }),
            p1_pos,
            closed,
            false,
            false,
            false,
        );
        let _ = sync.tick(0.04, &cfg, Some(idle), p1_pos, both_open, false, false, false);

        // Press & release B while P1 open -> armed, no BTN_B yet
        let o1 = sync.tick(0.02, &cfg, Some(press_b), p1_pos, both_open, false, false, false);
        assert_eq!(o1.mirror_buttons, 0);
        let o2 = sync.tick(0.02, &cfg, Some(idle), p1_pos, both_open, false, false, false);
        assert_eq!(o2.mirror_buttons, 0);

        // Single-frame glitch where p1_globe_visible_sec is only 0.03s (< 0.08s) -> must NOT fire BTN_B
        let glitch = UiPanelsSnapshot {
            p1_globe_visible: true,
            p2_globe_visible: false,
            p1_panel_open: false,
            p2_panel_open: true,
            p1_state: SideUiState::CoopHud,
            p2_state: SideUiState::SidePanel,
            p2_desync_open_sec: 0.03,
            both_closed_sec: 0.0,
            p1_globe_visible_sec: 0.03,
            p2_globe_hidden_sec: 0.20,
            ..Default::default()
        };
        let o_glitch = sync.tick(0.02, &cfg, Some(idle), p1_pos, glitch, false, false, false);
        assert_eq!(o_glitch.mirror_buttons, 0, "transient single-frame visibility must not fire B");

        // Confirmed disappearance (p1_globe_visible_sec >= 0.08s) -> fires one 115ms BTN_B pulse
        let confirmed = panels(false, true, 0.09, 0.0);
        let o_fire = sync.tick(0.02, &cfg, Some(idle), p1_pos, confirmed, false, false, false);
        assert_eq!(o_fire.mirror_buttons, BTN_B);
        assert_eq!(o_fire.auto_closed_count, 0);
        assert!(o_fire.event_log.is_some());

        // Pulse lasts ~115ms then returns to 0 and respects cooldown (no immediate second pulse)
        let mut saw_zero = false;
        for _ in 0..8 {
            let o = sync.tick(0.02, &cfg, Some(idle), p1_pos, confirmed, false, false, false);
            if o.mirror_buttons == 0 {
                saw_zero = true;
            }
        }
        assert!(saw_zero);
    }

    #[test]
    fn shared_fullscreen_ui_closing_both_globes_sends_no_b_to_p2() {
        let mut sync = MenuSyncController::default();
        let cfg = test_cfg();
        let p1_pos = Some(Point2f::new(500.0, 500.0));
        let idle = PhysicalGamepadState::default();
        let press_b = PhysicalGamepadState {
            buttons: BTN_B,
            ..Default::default()
        };

        // Open synced menu first
        let _ = sync.tick(
            0.04,
            &cfg,
            Some(PhysicalGamepadState {
                buttons: BTN_BACK,
                ..Default::default()
            }),
            p1_pos,
            panels(false, false, 0.0, 1.0),
            false,
            false,
            false,
        );
        // Fullscreen shared UI (e.g. World Map / Stash): both globes occluded, side panels false
        let fullscreen_shared = UiPanelsSnapshot {
            p1_globe_visible: false,
            p2_globe_visible: false,
            p1_panel_open: false,
            p2_panel_open: false,
            p1_state: SideUiState::FullscreenOrNonGame,
            p2_state: SideUiState::FullscreenOrNonGame,
            p2_desync_open_sec: 0.0,
            both_closed_sec: 0.0,
            p1_globe_visible_sec: 0.0,
            p2_globe_hidden_sec: 0.20,
            ..Default::default()
        };
        let _ = sync.tick(0.04, &cfg, Some(idle), p1_pos, fullscreen_shared, false, false, false);

        // Press B on P1 -> armed while fullscreen UI is open, no immediate B sent
        let ob = sync.tick(0.02, &cfg, Some(press_b), p1_pos, fullscreen_shared, false, false, false);
        assert_eq!(ob.mirror_buttons, 0);

        // Shared fullscreen UI closes -> BOTH globes return together! Must NOT send B to P2!
        let both_returned = panels(false, false, 0.0, 0.15);
        let o_ret = sync.tick(0.02, &cfg, Some(idle), p1_pos, both_returned, false, false, false);
        assert_eq!(o_ret.mirror_buttons, 0, "must NOT dodge-roll P2 after shared UI already closed");
    }

    #[test]
    fn combat_b_dodge_does_not_close_manually_opened_p2_panel() {
        let mut sync = MenuSyncController::default();
        let cfg = test_cfg();
        let p1_pos = Some(Point2f::new(500.0, 500.0));
        let p2_only_open = panels(false, true, 0.25, 0.0);
        let press_b = PhysicalGamepadState {
            buttons: BTN_B,
            ..Default::default()
        };

        // menu_open is false, P1 globe is visible (playing/dodging), P2 manually opened a panel
        let out = sync.tick(0.02, &cfg, Some(press_b), p1_pos, p2_only_open, false, true, false);
        assert_eq!(out.mirror_buttons, 0);
        let out2 = sync.tick(
            0.02,
            &cfg,
            Some(PhysicalGamepadState::default()),
            p1_pos,
            p2_only_open,
            false,
            false,
            false,
        );
        assert_eq!(out2.mirror_buttons, 0);
    }

    #[test]
    fn b_close_blind_fallback_works_when_visual_guard_disabled() {
        let mut sync = MenuSyncController::default();
        let mut cfg = test_cfg();
        cfg.menu_sync_visual_guard = false;
        let p1_pos = Some(Point2f::new(500.0, 500.0));
        let closed = panels(false, false, 0.0, 1.0);
        let idle = PhysicalGamepadState::default();
        let press_b = PhysicalGamepadState {
            buttons: BTN_B,
            ..Default::default()
        };

        // Open synced menu via Back tap
        let _ = sync.tick(
            0.04,
            &cfg,
            Some(PhysicalGamepadState {
                buttons: BTN_BACK,
                ..Default::default()
            }),
            p1_pos,
            closed,
            false,
            false,
            false,
        );
        let _ = sync.tick(0.04, &cfg, Some(idle), p1_pos, closed, false, false, false);
        assert!(sync.is_menu_open());

        // With visual guard disabled, B mirrors directly while menu_open and clears on release
        let o_down = sync.tick(0.02, &cfg, Some(press_b), p1_pos, closed, false, false, false);
        assert_eq!(o_down.mirror_buttons, BTN_B);
        let o_up = sync.tick(0.02, &cfg, Some(idle), p1_pos, closed, false, false, false);
        assert_eq!(o_up.mirror_buttons, 0);
        assert!(!sync.is_menu_open());
    }

    #[test]
    fn combat_p1_sync_modifier_when_p2_closed_does_not_poison_grace() {
        let mut sync = MenuSyncController::default();
        let cfg = test_cfg();
        let p1_pos = Some(Point2f::new(500.0, 500.0));
        let closed = panels(false, false, 0.0, 1.0);
        let idle = Some(PhysicalGamepadState::default());

        // Use LB+X sync modifier in combat while BOTH panels are closed (p2_globe_visible = true)
        let o_combat = sync.tick(0.02, &cfg, None, p1_pos, closed, false, true, true);
        assert_eq!(o_combat.manual_grace_rem, 0.0, "must NOT arm UI grace when P2 panel is closed");

        // Later P2 accidentally opens a stray panel -> Section 4c must close it immediately at 0.85s!
        let stray_p2 = panels(false, true, 0.90, 0.0);
        let o_fix = sync.tick(0.02, &cfg, idle, p1_pos, stray_p2, false, false, false);
        assert_eq!(o_fix.mirror_buttons, BTN_B);
        assert_eq!(o_fix.auto_closed_count, 1);
    }

    #[test]
    fn p1_walking_away_releases_manual_grace_and_closes_stray_p2_panel() {
        let mut sync = MenuSyncController::default();
        let cfg = test_cfg();
        let p1_pos = Some(Point2f::new(500.0, 500.0));
        let stray_p2 = panels(false, true, 0.95, 0.0);
        let idle = PhysicalGamepadState::default();

        // User operates P2's open panel via P1 sync modifier -> arms 2.5s grace + 1.5s recent guard
        let o_op = sync.tick(0.05, &cfg, Some(idle), p1_pos, stray_p2, false, false, true);
        assert!(o_op.manual_grace_rem >= 2.4);
        assert_eq!(o_op.mirror_buttons, 0);

        // Wait 1.5s until recent_manual_sec expires while grace still > 0.8s
        for _ in 0..32 {
            let o = sync.tick(0.05, &cfg, Some(idle), p1_pos, stray_p2, false, false, false);
            assert_eq!(o.mirror_buttons, 0);
        }

        // Now P1 walks away (LX = 26000) for >= 0.70s -> early-clears grace and auto-closes P2!
        let walk_p1 = PhysicalGamepadState {
            lx: 26000,
            ..Default::default()
        };
        let mut closed_now = false;
        for _ in 0..20 {
            let o = sync.tick(0.05, &cfg, Some(walk_p1), p1_pos, stray_p2, false, false, false);
            if o.mirror_buttons == BTN_B {
                closed_now = true;
                assert_eq!(o.manual_grace_rem, 0.0);
                break;
            }
        }
        assert!(closed_now, "P1 walking away must release lingering grace and auto-close P2");
    }

    #[test]
    fn stray_auto_closer_enters_backoff_instead_of_permanent_deadlock_after_3_attempts() {
        let mut sync = MenuSyncController::default();
        let cfg = test_cfg();
        let p1_pos = Some(Point2f::new(500.0, 500.0));
        let idle = Some(PhysicalGamepadState::default());
        let stray_p2 = panels(false, true, 1.0, 0.0);

        // Count rising edges of BTN_B pulses over 10 seconds while P2 remains stuck open
        let mut pulse_starts = 0u32;
        let mut prev_b = false;
        for _ in 0..200 {
            let o = sync.tick(0.05, &cfg, idle, p1_pos, stray_p2, false, false, false);
            let b_now = (o.mirror_buttons & BTN_B) != 0;
            if b_now && !prev_b {
                pulse_starts += 1;
            }
            prev_b = b_now;
        }
        assert!(
            pulse_starts >= 4,
            "expected >=4 retry pulses (3 fast + slow backoff) instead of deadlocking at 3, got {pulse_starts}"
        );
        assert!(
            pulse_starts <= 6,
            "backoff cooldown should throttle retries to ~3.5s after attempt 3, got {pulse_starts}"
        );
    }

    #[test]
    fn back_close_post_verify_quickly_closes_stuck_p2_panel() {
        let mut sync = MenuSyncController::default();
        let cfg = test_cfg();
        let p1_pos = Some(Point2f::new(500.0, 500.0));
        let both_open = panels(true, true, 0.0, 0.0);
        let p1_closed_p2_stuck = panels(false, true, 0.25, 0.0);
        let idle = PhysicalGamepadState::default();
        let back_down = PhysicalGamepadState {
            buttons: BTN_BACK,
            ..Default::default()
        };

        // Start with both panels open (e.g. P2 stuck in a sub-popup or non-inventory panel)
        sync.enter_menu_open(p1_pos);

        // Short-tap Back to close both -> mirrors Back immediately on press, arms 0.28s verify on release
        let o_down = sync.tick(0.04, &cfg, Some(back_down), p1_pos, both_open, false, false, false);
        assert_eq!(o_down.mirror_buttons, BTN_BACK);
        let o_up = sync.tick(0.04, &cfg, Some(idle), p1_pos, p1_closed_p2_stuck, false, false, false);
        assert_eq!(o_up.mirror_buttons, 0);

        // Within ~0.30s (well before the 0.85s stray auto-closer), post-close verify fires BTN_B!
        let mut fired_fast_b = false;
        for _ in 0..8 {
            let o = sync.tick(0.04, &cfg, Some(idle), p1_pos, p1_closed_p2_stuck, false, false, false);
            if o.mirror_buttons == BTN_B {
                fired_fast_b = true;
                assert!(o.event_log.is_some());
                break;
            }
        }
        assert!(
            fired_fast_b,
            "short-tap Back close should quickly fire BTN_B at ~0.28s if P2 panel stayed open"
        );
    }

    #[test]
    fn single_player_hud_suppresses_menu_sync_and_auto_close() {
        let mut sync = MenuSyncController::default();
        let cfg = test_cfg();
        let sp_snap = UiPanelsSnapshot {
            p1_state: SideUiState::SinglePlayer,
            p2_state: SideUiState::SinglePlayer,
            is_single_player: true,
            ..Default::default()
        };
        let back_down = PhysicalGamepadState {
            buttons: BTN_BACK,
            ..Default::default()
        };
        let o = sync.tick(0.04, &cfg, Some(back_down), None, sp_snap, false, false, false);
        assert_eq!(o.mirror_buttons, 0, "single-player mode must never mirror Back");
        assert!(!o.pause_follow, "single-player mode must never pause follow");
        assert!(!sync.is_menu_open());
    }

    #[test]
    fn dimmed_hud_freezes_b_close_and_stray_auto_closer() {
        let mut sync = MenuSyncController::default();
        let cfg = test_cfg();
        let p1_pos = Some(Point2f::new(500.0, 500.0));
        let both_open = panels(true, true, 0.0, 0.0);
        let idle = PhysicalGamepadState::default();
        let press_b = PhysicalGamepadState {
            buttons: BTN_B,
            ..Default::default()
        };

        // Open both menus, then press B while P1 is open (arms b_close_pending)
        sync.enter_menu_open(p1_pos);
        let _ = sync.tick(0.02, &cfg, Some(press_b), p1_pos, both_open, false, false, false);
        let _ = sync.tick(0.02, &cfg, Some(idle), p1_pos, both_open, false, false, false);

        // Screen dims (pause/modal overlay) -> P1 is CoopHudDim, P2 still SidePanel
        let dimmed_desync = UiPanelsSnapshot {
            p1_globe_visible: true,
            p2_globe_visible: false,
            p1_panel_open: false,
            p2_panel_open: true,
            p1_state: SideUiState::CoopHudDim,
            p2_state: SideUiState::SidePanel,
            p2_desync_open_sec: 1.5,
            p1_globe_visible_sec: 0.5,
            p2_globe_hidden_sec: 1.5,
            ..Default::default()
        };
        for _ in 0..10 {
            let o = sync.tick(0.05, &cfg, Some(idle), p1_pos, dimmed_desync, false, false, false);
            assert_eq!(
                o.mirror_buttons, 0,
                "must NOT fire BTN_B while HUD is dimmed by pause/modal overlay"
            );
        }

        // Once pause/modal closes and P1 returns to bright CoopHud -> fires BTN_B cleanly
        let bright_desync = panels(false, true, 0.20, 0.0);
        let o_fire = sync.tick(0.02, &cfg, Some(idle), p1_pos, bright_desync, false, false, false);
        assert_eq!(
            o_fire.mirror_buttons, BTN_B,
            "after undimming to CoopHud, pending B-close should resume and close P2"
        );
    }

    #[test]
    fn radial_open_submenu_b_then_visual_exit_closes_p2_cleanly() {
        let mut sync = MenuSyncController::default();
        let cfg = test_cfg();
        let p1_pos = Some(Point2f::new(500.0, 500.0));
        let closed = panels(false, false, 0.0, 1.0);
        let both_open = panels(true, true, 0.0, 0.0);
        let idle = PhysicalGamepadState::default();
        let press_b = PhysicalGamepadState {
            buttons: BTN_B,
            ..Default::default()
        };

        // 1. Hold Back + stick to enter Skills/Passive side panel via radial wheel
        let hold_back_radial = PhysicalGamepadState {
            buttons: BTN_BACK,
            lx: -26000,
            ly: 12000,
            ..Default::default()
        };
        for _ in 0..8 {
            let o = sync.tick(0.02, &cfg, Some(hold_back_radial), p1_pos, closed, false, false, false);
            assert_eq!(o.mirror_buttons, BTN_BACK);
        }
        // Release Back + finish 95ms stick tail
        for _ in 0..7 {
            let _ = sync.tick(0.02, &cfg, Some(idle), p1_pos, both_open, false, false, false);
        }
        assert!(sync.is_menu_open());

        // 2. Press B inside a sub-detail popup -> P1 panel stays open -> must NOT send B to P2!
        let o_sub_down = sync.tick(0.02, &cfg, Some(press_b), p1_pos, both_open, false, false, false);
        assert_eq!(o_sub_down.mirror_buttons, 0);
        for _ in 0..5 {
            let o_sub_idle = sync.tick(0.02, &cfg, Some(idle), p1_pos, both_open, false, false, false);
            assert_eq!(o_sub_idle.mirror_buttons, 0);
        }

        // 3. Press B again to truly exit P1's panel -> once P1 visually returns to CoopHud, fire BTN_B to P2!
        let _ = sync.tick(0.02, &cfg, Some(press_b), p1_pos, both_open, false, false, false);
        let p1_closed_p2_open = panels(false, true, 0.12, 0.0);
        let o_exit = sync.tick(0.02, &cfg, Some(idle), p1_pos, p1_closed_p2_open, false, false, false);
        assert_eq!(o_exit.mirror_buttons, BTN_B);
    }
}
