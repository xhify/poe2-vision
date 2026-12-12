use crate::config::{AppConfig, SkillButton, SkillCombatScope, SupportTriggerMode};
use crate::control::gamepad_input::PhysicalGamepadState;
use crate::state::{CombatState, ControlMode, Point2f, SupportTelemetrySnapshot};

/// Dedicated P1 combat skill buttons (`X | Y | LB | RB`), intentionally excluding bare `A`
/// (which PoE 2 also uses for picking up loot, opening chests, portals, and NPC dialogue).
const P1_DEDICATED_SKILL_MASK: u16 = 0x4000 | 0x8000 | 0x0100 | 0x0200; // X | Y | LB | RB
const P1_A_BUTTON_MASK: u16 = 0x1000; // A
const P1_BAR2_COMBO_MASK: u16 = 0x1000 | 0x2000 | 0x4000 | 0x8000 | 0x0100 | 0x0200; // LT + A/B/X/Y/LB/RB

/// Output of one 250Hz cooperative support skill tick.
#[derive(Debug, Clone, Copy, Default)]
pub struct SupportSkillOutput {
    /// Virtual skill button currently being held down (if in the press phase).
    pub hold_button: Option<SkillButton>,
    /// True while holding LT modifier to select PoE 2's alternate gamepad skill bar.
    pub hold_lt: bool,
    /// Optional brief pre-cast directional stick nudge toward P1's fight vector.
    pub aim_stick_override: Option<(i16, i16)>,
    /// True when the active skill is a protected channeling/hold cast (`hold_ms >= 350`).
    pub channeling_protected: bool,
    /// Short label for live UI/Overlay feedback (e.g., `"X"`, `"LT+X"`).
    pub active_label: Option<&'static str>,
    /// True when combat/trigger gates are currently satisfied (armed and ready).
    pub armed: bool,
    /// Full 4-slot cooldown, cast counter, and live gate diagnostic telemetry.
    pub telemetry: SupportTelemetrySnapshot,
}

#[derive(Debug, Clone, Copy)]
struct ActiveCast {
    slot_idx: usize,
    button: SkillButton,
    hold_lt: bool,
    protected_channel: bool,
    aim_remaining: f32,
    lt_lead_remaining: f32,
    press_remaining: f32,
    lt_tail_remaining: f32,
    aim_stick: Option<(i16, i16)>,
}

/// 4-slot cooperative P2 support skill caster with configurable trigger gating
/// (`HudOrP1Skill` / `HudOnly` / `StrictHudAndP1`), PoE 2 `LT + 按键` Bar-2 modifier sequencing,
/// configurable press duration, configurable frequency jitter, and live per-slot telemetry.
#[derive(Debug, Clone)]
pub struct SupportSkillEngine {
    slot_cooldowns: [f32; 4],
    slot_casts: [u32; 4],
    global_cast_gap: f32,
    combat_reaction_delay: f32,
    was_trigger_active: bool,
    p1_attack_window: f32,
    active_cast: Option<ActiveCast>,
    rng_state: u32,
}

impl Default for SupportSkillEngine {
    fn default() -> Self {
        let seed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| (d.subsec_nanos() ^ 0x9E37_79B9).max(1))
            .unwrap_or(0xA5A5_1235);
        Self::with_seed(seed)
    }
}

impl SupportSkillEngine {
    /// Minimum `hold_ms` threshold above which a slot is treated as a protected channeling/charge skill.
    pub const CHANNEL_PROTECT_MIN_HOLD_MS: u32 = 350;
    /// Maximum configurable hold duration in milliseconds (supports long channels like PoE 2 Bonestorm).
    pub const MAX_HOLD_MS: u32 = 6000;
    /// Hold window after P1 presses a dedicated skill button (`X/Y/LB/RB/RT` or `LT+键`).
    const P1_SKILL_HOLD_WINDOW: f32 = 2.20;
    /// Hold window when P1 presses bare `A` while a top enemy HP bar is visible.
    const P1_A_IN_COMBAT_WINDOW: f32 = 1.80;
    /// Hold LT 36ms ahead of the face button so PoE 2 reliably switches to Skill Bar 2 first.
    const LT_LEAD_SEC: f32 = 0.036;
    /// Release LT 20ms after the face button so Bar 2 doesn't snap back mid-cast.
    const LT_TAIL_SEC: f32 = 0.020;

    /// Returns true if a protected channeling cast is currently active.
    pub fn is_channeling_protected(&self) -> bool {
        self.active_cast.is_some_and(|c| c.protected_channel)
    }

    pub fn with_seed(seed: u32) -> Self {
        Self {
            slot_cooldowns: [0.0; 4],
            slot_casts: [0; 4],
            global_cast_gap: 0.0,
            combat_reaction_delay: 0.0,
            was_trigger_active: false,
            p1_attack_window: 0.0,
            active_cast: None,
            rng_state: if seed == 0 { 0xCAFE_BABE } else { seed },
        }
    }

    pub fn reset(&mut self) {
        self.slot_cooldowns = [0.0; 4];
        self.global_cast_gap = 0.0;
        self.combat_reaction_delay = 0.0;
        self.was_trigger_active = false;
        self.p1_attack_window = 0.0;
        self.active_cast = None;
    }

    /// Detect whether P1 is pressing a dedicated combat skill (`X/Y/LB/RB/RT` or `LT + skill`),
    /// excluding bare `A` (loot/interact) and bare `B` (dodge roll).
    #[inline]
    pub fn is_p1_pressing_dedicated_skill(p1: PhysicalGamepadState) -> bool {
        (p1.buttons & P1_DEDICATED_SKILL_MASK) != 0
            || p1.rt > 45
            || (p1.lt > 45 && (p1.buttons & P1_BAR2_COMBO_MASK) != 0)
    }

    /// Detect any P1 attack input including bare `A` (used when top enemy HP bar is already present).
    #[inline]
    pub fn is_p1_pressing_attack(p1: PhysicalGamepadState) -> bool {
        Self::is_p1_pressing_dedicated_skill(p1) || (p1.buttons & P1_A_BUTTON_MASK) != 0
    }

    #[allow(clippy::too_many_arguments)]
    pub fn tick(
        &mut self,
        dt: f32,
        cfg: &AppConfig,
        combat_state: CombatState,
        p1_pad: Option<PhysicalGamepadState>,
        p1_pos: Option<Point2f>,
        p2_pos: Option<Point2f>,
        p1_p2_dist: Option<f32>,
        control_mode: ControlMode,
        sprint_active: bool,
        safe_or_menu_paused: bool,
    ) -> SupportSkillOutput {
        let dt = dt.clamp(0.001, 0.1);

        // Always decay cooldown timers cleanly
        for cd in &mut self.slot_cooldowns {
            *cd = (*cd - dt).max(0.0);
        }
        self.global_cast_gap = (self.global_cast_gap - dt).max(0.0);

        let in_combat = combat_state != CombatState::OutOfCombat;
        let mode = cfg.support_trigger_mode;
        let slot_collision = mode.uses_p1_pad() && cfg.p1_controller_index == cfg.controller_index;

        // Track P1's active skill window continuously inside combat maps (do NOT clear on B dodge
        // roll or brief top-bar target switches!). Bare `A` only refreshes when top HP bar is
        // visible so looting/opening chests never causes out-of-combat casts.
        if safe_or_menu_paused || slot_collision || !mode.uses_p1_pad() {
            self.p1_attack_window = 0.0;
        } else if let Some(p1) = p1_pad {
            if Self::is_p1_pressing_dedicated_skill(p1) {
                self.p1_attack_window = Self::P1_SKILL_HOLD_WINDOW;
            } else if in_combat && (p1.buttons & P1_A_BUTTON_MASK) != 0 {
                self.p1_attack_window = self.p1_attack_window.max(Self::P1_A_IN_COMBAT_WINDOW);
            } else {
                self.p1_attack_window = (self.p1_attack_window - dt).max(0.0);
            }
        } else {
            self.p1_attack_window = (self.p1_attack_window - dt).max(0.0);
        }

        let p1_active = !slot_collision && self.p1_attack_window > 0.0;
        let raw_combat_triggered = match mode {
            SupportTriggerMode::HudOrP1Skill => in_combat || p1_active,
            SupportTriggerMode::HudOnly => in_combat,
            SupportTriggerMode::StrictHudAndP1 => in_combat && p1_active,
        };

        // Brief humanized reaction delay (60–140ms) only on fresh idle -> combat onset
        if raw_combat_triggered && !self.was_trigger_active {
            self.combat_reaction_delay = self.rand_range(0.06, 0.14);
        } else if !raw_combat_triggered {
            self.combat_reaction_delay = 0.0;
        } else {
            self.combat_reaction_delay = (self.combat_reaction_delay - dt).max(0.0);
        }
        self.was_trigger_active = raw_combat_triggered;

        // Evaluate live diagnostic gates (Searching no longer cancels casts during brief 1-frame hiccups)
        let active_is_protected =
            cfg.support_channel_protect && self.active_cast.is_some_and(|c| c.protected_channel);
        let hard_blocked_mode =
            matches!(control_mode, ControlMode::ManualOverride | ControlMode::Blending);
        let soft_blocked_mode =
            matches!(control_mode, ControlMode::StuckRecovery | ControlMode::BlindMirror);
        let max_dist = cfg.support_max_cast_distance.max(150.0);
        let gate_distance_ok = p1_p2_dist.map(|d| d <= max_dist).unwrap_or(true);
        let gate_safe_ok =
            !safe_or_menu_paused && !sprint_active && !hard_blocked_mode && !soft_blocked_mode;
        let gate_p1_attack_ok = match mode {
            SupportTriggerMode::HudOnly => true,
            SupportTriggerMode::HudOrP1Skill | SupportTriggerMode::StrictHudAndP1 => p1_active,
        };
        let combat_armed = raw_combat_triggered && self.combat_reaction_delay <= 0.0;

        let make_telemetry = |cds: [f32; 4],
                              casts: [u32; 4],
                              armed: bool,
                              active_slot: Option<usize>,
                              channeling_protected: bool,
                              active_hold_rem: f32| {
            SupportTelemetrySnapshot {
                armed,
                gate_combat_ok: in_combat,
                gate_p1_attack_ok,
                gate_distance_ok,
                gate_safe_ok,
                active_slot,
                channeling_protected,
                active_hold_rem,
                slot_cooldowns: cds,
                slot_casts: casts,
            }
        };

        // Hard global interlocks always cancel immediately; soft disturbances (sprint, stuck recovery,
        // blind mirror, distance drift) cannot interrupt an active protected channel.
        let hard_abort = !cfg.enable_support_skills || safe_or_menu_paused || hard_blocked_mode;
        let soft_abort = !gate_safe_ok || !gate_distance_ok;
        if hard_abort || (!active_is_protected && soft_abort) {
            self.active_cast = None;
            return SupportSkillOutput {
                telemetry: make_telemetry(
                    self.slot_cooldowns,
                    self.slot_casts,
                    false,
                    None,
                    false,
                    0.0,
                ),
                ..Default::default()
            };
        }

        let slots = cfg.support_slots();
        let has_always_in_map = slots
            .iter()
            .any(|s| s.enabled && s.scope == SkillCombatScope::AlwaysInMap);
        let overall_armed = (combat_armed || has_always_in_map) && !soft_abort;

        // 1. Continue an in-flight cast (Aim -> LT lead-in -> Press -> LT tail -> Cooldown).
        //    Protected channeling casts hold smoothly to completion unless a hard safety interlock fires.
        if let Some(mut cast) = self.active_cast {
            let label = Some(cast.button.combo_short_name(cast.hold_lt));
            let cast_protected = cfg.support_channel_protect && cast.protected_channel;

            if cast.aim_remaining > 0.0 {
                cast.aim_remaining = (cast.aim_remaining - dt).max(0.0);
                self.active_cast = Some(cast);
                return SupportSkillOutput {
                    hold_button: None,
                    hold_lt: false,
                    aim_stick_override: cast.aim_stick,
                    channeling_protected: cast_protected,
                    active_label: label,
                    armed: true,
                    telemetry: make_telemetry(
                        self.slot_cooldowns,
                        self.slot_casts,
                        true,
                        Some(cast.slot_idx),
                        cast_protected,
                        cast.press_remaining,
                    ),
                };
            }

            if cast.lt_lead_remaining > 0.0 {
                cast.lt_lead_remaining = (cast.lt_lead_remaining - dt).max(0.0);
                self.active_cast = Some(cast);
                return SupportSkillOutput {
                    hold_button: None,
                    hold_lt: cast.hold_lt,
                    aim_stick_override: None,
                    channeling_protected: cast_protected,
                    active_label: label,
                    armed: true,
                    telemetry: make_telemetry(
                        self.slot_cooldowns,
                        self.slot_casts,
                        true,
                        Some(cast.slot_idx),
                        cast_protected,
                        cast.press_remaining,
                    ),
                };
            }

            if cast.press_remaining > 0.0 {
                cast.press_remaining = (cast.press_remaining - dt).max(0.0);
                self.active_cast = Some(cast);
                return SupportSkillOutput {
                    hold_button: Some(cast.button),
                    hold_lt: cast.hold_lt,
                    aim_stick_override: None,
                    channeling_protected: cast_protected,
                    active_label: label,
                    armed: true,
                    telemetry: make_telemetry(
                        self.slot_cooldowns,
                        self.slot_casts,
                        true,
                        Some(cast.slot_idx),
                        cast_protected,
                        cast.press_remaining,
                    ),
                };
            }

            if cast.lt_tail_remaining > 0.0 {
                cast.lt_tail_remaining = (cast.lt_tail_remaining - dt).max(0.0);
                self.active_cast = Some(cast);
                return SupportSkillOutput {
                    hold_button: None,
                    hold_lt: cast.hold_lt,
                    aim_stick_override: None,
                    channeling_protected: cast_protected,
                    active_label: label,
                    armed: true,
                    telemetry: make_telemetry(
                        self.slot_cooldowns,
                        self.slot_casts,
                        true,
                        Some(cast.slot_idx),
                        cast_protected,
                        0.0,
                    ),
                };
            }

            // Cast finished -> release button & schedule next cooldown with configured jitter
            let base_cd = slots[cast.slot_idx].cooldown_sec.clamp(0.4, 60.0);
            let jitter_frac = cfg.support_cooldown_jitter.clamp(0.0, 0.35);
            let mult = if jitter_frac > 0.005 {
                self.rand_range(1.0 - jitter_frac, 1.0 + jitter_frac)
            } else {
                1.0
            };
            self.slot_cooldowns[cast.slot_idx] = (base_cd * mult).max(0.35);
            self.slot_casts[cast.slot_idx] = self.slot_casts[cast.slot_idx].saturating_add(1);

            let base_gap = cfg.support_global_gap_sec.clamp(0.12, 3.0);
            self.global_cast_gap = if jitter_frac > 0.005 {
                self.rand_range(base_gap * 0.85, base_gap * 1.18)
            } else {
                base_gap
            };
            self.active_cast = None;
            return SupportSkillOutput {
                hold_button: None,
                hold_lt: false,
                aim_stick_override: None,
                channeling_protected: false,
                active_label: None,
                armed: overall_armed,
                telemetry: make_telemetry(
                    self.slot_cooldowns,
                    self.slot_casts,
                    overall_armed,
                    None,
                    false,
                    0.0,
                ),
            };
        }

        // 2. Ready to initiate a new cast if global gap elapsed
        if self.global_cast_gap > 0.0 {
            return SupportSkillOutput {
                armed: overall_armed,
                telemetry: make_telemetry(
                    self.slot_cooldowns,
                    self.slot_casts,
                    overall_armed,
                    None,
                    false,
                    0.0,
                ),
                ..Default::default()
            };
        }

        for (idx, slot) in slots.iter().enumerate() {
            if !slot.enabled || self.slot_cooldowns[idx] > 0.0 {
                continue;
            }
            let (scope_ok, requires_combat) = match slot.scope {
                SkillCombatScope::AnyCombat => (combat_armed, true),
                SkillCombatScope::MobsOnly => {
                    (combat_armed && combat_state != CombatState::BossFight, true)
                }
                SkillCombatScope::BossOnly => {
                    (combat_armed && combat_state == CombatState::BossFight, true)
                }
                SkillCombatScope::AlwaysInMap => (true, false),
            };
            if !scope_ok {
                continue;
            }

            // Optional brief pre-cast orientation nudge toward P1's battlefield
            let aim_stick = if cfg.support_aim_toward_p1 && requires_combat {
                compute_aim_stick(p2_pos, p1_pos, p1_pad)
            } else {
                None
            };
            let aim_dur = if aim_stick.is_some() {
                self.rand_range(0.065, 0.100)
            } else {
                0.0
            };

            let base_hold = (slot.hold_ms.clamp(55, Self::MAX_HOLD_MS) as f32) / 1000.0;
            let press_dur = if cfg.support_cooldown_jitter > 0.005 {
                if base_hold >= 0.40 {
                    // Long/protected channels never get jitter-truncated below configured charge time
                    self.rand_range(base_hold, base_hold + 0.08)
                } else {
                    self.rand_range(base_hold * 0.88, base_hold * 1.14).max(0.055)
                }
            } else {
                base_hold
            };
            let protected_channel = slot.hold_ms >= Self::CHANNEL_PROTECT_MIN_HOLD_MS;
            let cast_protected = cfg.support_channel_protect && protected_channel;
            let use_lt = slot.hold_lt && slot.button != SkillButton::Lt;
            let lt_lead = if use_lt { Self::LT_LEAD_SEC } else { 0.0 };
            let lt_tail = if use_lt { Self::LT_TAIL_SEC } else { 0.0 };

            let cast = ActiveCast {
                slot_idx: idx,
                button: slot.button,
                hold_lt: use_lt,
                protected_channel,
                aim_remaining: aim_dur,
                lt_lead_remaining: lt_lead,
                press_remaining: press_dur,
                lt_tail_remaining: lt_tail,
                aim_stick,
            };
            self.active_cast = Some(cast);

            let label = Some(slot.button.combo_short_name(use_lt));
            let immediate_hold_btn = (aim_dur <= 0.0 && lt_lead <= 0.0).then_some(slot.button);
            let immediate_hold_lt = aim_dur <= 0.0 && use_lt;
            return SupportSkillOutput {
                hold_button: immediate_hold_btn,
                hold_lt: immediate_hold_lt,
                aim_stick_override: if aim_dur > 0.0 { aim_stick } else { None },
                channeling_protected: cast_protected,
                active_label: label,
                armed: true,
                telemetry: make_telemetry(
                    self.slot_cooldowns,
                    self.slot_casts,
                    true,
                    Some(idx),
                    cast_protected,
                    press_dur,
                ),
            };
        }

        SupportSkillOutput {
            armed: overall_armed,
            telemetry: make_telemetry(
                self.slot_cooldowns,
                self.slot_casts,
                overall_armed,
                None,
                false,
                0.0,
            ),
            ..Default::default()
        }
    }

    /// Fast xorshift32 uniform random in `[min, max]`.
    fn rand_range(&mut self, min: f32, max: f32) -> f32 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng_state = x;
        let u = (x as f32) / (u32::MAX as f32);
        min + (max - min) * u
    }
}

/// Compute a 65%-magnitude left-stick nudge pointing from P2 toward P1 (or P1's aiming direction
/// when already standing very close to P1).
fn compute_aim_stick(
    p2: Option<Point2f>,
    p1: Option<Point2f>,
    p1_pad: Option<PhysicalGamepadState>,
) -> Option<(i16, i16)> {
    const AIM_MAG: f32 = 21_500.0;
    if let (Some(a), Some(b)) = (p2, p1) {
        let dx = b.x - a.x;
        let dy = b.y - a.y;
        let dist = (dx * dx + dy * dy).sqrt();
        if dist >= 35.0 {
            let nx = dx / dist;
            let ny = dy / dist;
            return Some(((nx * AIM_MAG) as i16, (-ny * AIM_MAG) as i16));
        }
    }
    if let Some(pad) = p1_pad {
        let mag = pad.left_stick_magnitude();
        if mag >= 8000.0 {
            let nx = pad.lx as f32 / mag;
            let ny = pad.ly as f32 / mag;
            return Some(((nx * AIM_MAG) as i16, (ny * AIM_MAG) as i16));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::SupportSkillSlotConfig;

    fn support_cfg(mode: SupportTriggerMode) -> AppConfig {
        AppConfig {
            enable_support_skills: true,
            support_trigger_mode: mode,
            support_aim_toward_p1: true,
            support_max_cast_distance: 520.0,
            support_global_gap_sec: 0.45,
            support_cooldown_jitter: 0.20,
            p1_controller_index: 0,
            controller_index: 1,
            support_skill_1: SupportSkillSlotConfig {
                enabled: true,
                button: SkillButton::X,
                hold_lt: false,
                cooldown_sec: 4.0,
                hold_ms: 95,
                scope: SkillCombatScope::AnyCombat,
            },
            support_skill_2: SupportSkillSlotConfig {
                enabled: true,
                button: SkillButton::Y,
                hold_lt: false,
                cooldown_sec: 3.0,
                hold_ms: 95,
                scope: SkillCombatScope::BossOnly,
            },
            support_skill_3: SupportSkillSlotConfig::default(),
            support_skill_4: SupportSkillSlotConfig::default(),
            ..Default::default()
        }
    }

    #[test]
    fn hud_or_p1_skill_arms_on_p1_skill_without_top_bar_but_ignores_bare_a_loot() {
        let mut eng = SupportSkillEngine::with_seed(42);
        let cfg = support_cfg(SupportTriggerMode::HudOrP1Skill);

        // Bare A (picking up loot / opening chest out of combat) must NOT trigger P2 cast!
        let p1_loot_a = Some(PhysicalGamepadState {
            buttons: 0x1000, // A
            ..Default::default()
        });
        for _ in 0..40 {
            let out = eng.tick(
                0.02,
                &cfg,
                CombatState::OutOfCombat,
                p1_loot_a,
                Some(Point2f::new(600.0, 500.0)),
                Some(Point2f::new(450.0, 500.0)),
                Some(150.0),
                ControlMode::Idle,
                false,
                false,
            );
            assert!(out.hold_button.is_none(), "bare A out of combat must not trigger skills");
        }

        // Pressing dedicated combat skill X (even before top HP bar locks!) arms P2 promptly
        let p1_skill_x = Some(PhysicalGamepadState {
            buttons: 0x4000, // X
            ..Default::default()
        });
        let p1_dodge_b = Some(PhysicalGamepadState {
            buttons: 0x2000, // B dodge roll right after attacking!
            ..Default::default()
        });
        let mut fired_x = false;
        let mut fired_boss_y = false;
        for step in 0..40 {
            let pad = if step < 4 { p1_skill_x } else { p1_dodge_b };
            let out = eng.tick(
                0.02,
                &cfg,
                CombatState::OutOfCombat,
                pad,
                Some(Point2f::new(600.0, 500.0)),
                Some(Point2f::new(450.0, 500.0)),
                Some(150.0),
                ControlMode::AutoFollowDirect,
                false,
                false,
            );
            if out.hold_button == Some(SkillButton::X) {
                fired_x = true;
            }
            if out.hold_button == Some(SkillButton::Y) {
                fired_boss_y = true;
            }
        }
        assert!(
            fired_x,
            "HudOrP1Skill should fire AnyCombat skill on P1 X press even if P1 dodges with B next"
        );
        assert!(
            !fired_boss_y,
            "BossOnly skill must still wait for BossFight even when P1 presses X"
        );
    }

    #[test]
    fn strict_mode_stays_silent_out_of_combat_or_when_p1_is_not_attacking() {
        let mut eng = SupportSkillEngine::with_seed(42);
        let cfg = support_cfg(SupportTriggerMode::StrictHudAndP1);
        let p1_idle = Some(PhysicalGamepadState::default());
        let p1_atk = Some(PhysicalGamepadState {
            buttons: 0x1000, // A
            ..Default::default()
        });

        for _ in 0..40 {
            let out = eng.tick(
                0.02,
                &cfg,
                CombatState::OutOfCombat,
                p1_atk,
                Some(Point2f::new(600.0, 500.0)),
                Some(Point2f::new(450.0, 500.0)),
                Some(150.0),
                ControlMode::Idle,
                false,
                false,
            );
            assert!(out.hold_button.is_none());
        }

        for _ in 0..40 {
            let out = eng.tick(
                0.02,
                &cfg,
                CombatState::NormalCombat,
                p1_idle,
                Some(Point2f::new(600.0, 500.0)),
                Some(Point2f::new(450.0, 500.0)),
                Some(150.0),
                ControlMode::Idle,
                false,
                false,
            );
            assert!(out.hold_button.is_none());
            assert!(!out.telemetry.gate_p1_attack_ok);
        }
    }

    #[test]
    fn fires_skill1_in_normal_combat_and_boss_only_skill2_in_boss_fight() {
        let mut eng = SupportSkillEngine::with_seed(12345);
        let cfg = support_cfg(SupportTriggerMode::HudOrP1Skill);
        let p1_idle = Some(PhysicalGamepadState::default());

        let mut fired_x = false;
        let mut fired_y_in_normal = false;
        let mut saw_aim = false;

        // Even while P1 is kiting (not pressing attack), visible NormalCombat top bar arms P2!
        for _ in 0..100 {
            let out = eng.tick(
                0.02,
                &cfg,
                CombatState::NormalCombat,
                p1_idle,
                Some(Point2f::new(650.0, 500.0)),
                Some(Point2f::new(450.0, 500.0)),
                Some(200.0),
                ControlMode::AutoFollowDirect,
                false,
                false,
            );
            if out.aim_stick_override.is_some() {
                saw_aim = true;
            }
            if out.hold_button == Some(SkillButton::X) {
                fired_x = true;
            }
            if out.hold_button == Some(SkillButton::Y) {
                fired_y_in_normal = true;
            }
        }
        assert!(saw_aim, "expected brief pre-cast orientation aim");
        assert!(fired_x, "skill 1 (AnyCombat) should fire in NormalCombat");
        assert!(!fired_y_in_normal, "skill 2 (BossOnly) must NOT fire on normal mobs");

        let mut fired_y_in_boss = false;
        for _ in 0..80 {
            let out = eng.tick(
                0.02,
                &cfg,
                CombatState::BossFight,
                p1_idle,
                Some(Point2f::new(650.0, 500.0)),
                Some(Point2f::new(450.0, 500.0)),
                Some(200.0),
                ControlMode::AutoFollowDirect,
                false,
                false,
            );
            if out.hold_button == Some(SkillButton::Y) {
                fired_y_in_boss = true;
                break;
            }
        }
        assert!(fired_y_in_boss, "skill 2 (BossOnly) should fire during BossFight");
    }

    #[test]
    fn mobs_only_scope_fires_on_mobs_and_pauses_during_boss_fight() {
        let mut eng = SupportSkillEngine::with_seed(88);
        let mut cfg = support_cfg(SupportTriggerMode::HudOrP1Skill);
        cfg.support_skill_1.scope = SkillCombatScope::MobsOnly;
        cfg.support_skill_2.enabled = false;
        let p1_idle = Some(PhysicalGamepadState::default());

        // During BossFight: MobsOnly must stay silent so Boss-focused slots aren't interrupted
        for _ in 0..40 {
            let out = eng.tick(
                0.02,
                &cfg,
                CombatState::BossFight,
                p1_idle,
                Some(Point2f::new(650.0, 500.0)),
                Some(Point2f::new(450.0, 500.0)),
                Some(200.0),
                ControlMode::AutoFollowDirect,
                false,
                false,
            );
            assert!(out.hold_button.is_none(), "MobsOnly must NOT fire during BossFight");
        }

        // During NormalCombat: MobsOnly fires cleanly
        let mut fired = false;
        for _ in 0..40 {
            let out = eng.tick(
                0.02,
                &cfg,
                CombatState::NormalCombat,
                p1_idle,
                Some(Point2f::new(650.0, 500.0)),
                Some(Point2f::new(450.0, 500.0)),
                Some(200.0),
                ControlMode::AutoFollowDirect,
                false,
                false,
            );
            if out.hold_button == Some(SkillButton::X) {
                fired = true;
                break;
            }
        }
        assert!(fired, "MobsOnly should fire during NormalCombat");
    }

    #[test]
    fn sequences_lt_combo_bar_with_lead_in_and_supports_always_in_map_scope() {
        let mut eng = SupportSkillEngine::with_seed(77);
        let cfg = AppConfig {
            enable_support_skills: true,
            support_trigger_mode: SupportTriggerMode::HudOnly,
            support_aim_toward_p1: false,
            support_cooldown_jitter: 0.0,
            support_skill_1: SupportSkillSlotConfig {
                enabled: true,
                button: SkillButton::X,
                hold_lt: true,
                cooldown_sec: 3.0,
                hold_ms: 80,
                scope: SkillCombatScope::AlwaysInMap,
            },
            support_skill_2: SupportSkillSlotConfig::default(),
            support_skill_3: SupportSkillSlotConfig::default(),
            support_skill_4: SupportSkillSlotConfig::default(),
            ..Default::default()
        };

        let mut saw_lt_lead_only = false;
        let mut saw_lt_plus_x = false;
        let mut saw_lt_tail_only = false;
        let mut completed_casts = 0u32;

        for _ in 0..30 {
            let out = eng.tick(
                0.01,
                &cfg,
                CombatState::OutOfCombat,
                None,
                Some(Point2f::new(500.0, 500.0)),
                Some(Point2f::new(450.0, 500.0)),
                Some(50.0),
                ControlMode::Idle,
                false,
                false,
            );
            if out.hold_lt && out.hold_button.is_none() && !saw_lt_plus_x {
                saw_lt_lead_only = true;
            }
            if out.hold_lt && out.hold_button == Some(SkillButton::X) {
                saw_lt_plus_x = true;
                assert_eq!(out.active_label, Some("LT+X"));
            }
            if out.hold_lt && out.hold_button.is_none() && saw_lt_plus_x {
                saw_lt_tail_only = true;
            }
            completed_casts = out.telemetry.slot_casts[0];
        }

        assert!(saw_lt_lead_only, "LT must engage ahead of X to switch PoE 2 Skill Bar 2");
        assert!(saw_lt_plus_x, "X must fire while LT is held");
        assert!(saw_lt_tail_only, "LT must stay held briefly after X releases");
        assert_eq!(completed_casts, 1);

        let out_safe = eng.tick(
            0.01,
            &cfg,
            CombatState::OutOfCombat,
            None,
            None,
            None,
            None,
            ControlMode::Idle,
            false,
            true,
        );
        assert!(out_safe.hold_button.is_none());
        assert!(!out_safe.hold_lt);
        assert!(!out_safe.telemetry.gate_safe_ok);
    }

    #[test]
    fn immediately_cancels_on_sprint_override_or_menu_pause() {
        let mut eng = SupportSkillEngine::with_seed(99);
        let cfg = support_cfg(SupportTriggerMode::HudOrP1Skill);
        let p1_atk = Some(PhysicalGamepadState {
            rt: 200,
            ..Default::default()
        });

        for _ in 0..60 {
            let out = eng.tick(
                0.02,
                &cfg,
                CombatState::NormalCombat,
                p1_atk,
                Some(Point2f::new(600.0, 500.0)),
                Some(Point2f::new(450.0, 500.0)),
                Some(150.0),
                ControlMode::Idle,
                false,
                false,
            );
            if out.hold_button.is_some() {
                break;
            }
        }

        let out_sprint = eng.tick(
            0.02,
            &cfg,
            CombatState::NormalCombat,
            p1_atk,
            Some(Point2f::new(600.0, 500.0)),
            Some(Point2f::new(450.0, 500.0)),
            Some(150.0),
            ControlMode::AutoFollowDirect,
            true,
            false,
        );
        assert!(out_sprint.hold_button.is_none());
        assert!(!out_sprint.hold_lt);

        let out_menu = eng.tick(
            0.02,
            &cfg,
            CombatState::BossFight,
            p1_atk,
            Some(Point2f::new(600.0, 500.0)),
            Some(Point2f::new(450.0, 500.0)),
            Some(150.0),
            ControlMode::Idle,
            false,
            true,
        );
        assert!(out_menu.hold_button.is_none());
        assert!(!out_menu.hold_lt);
    }

    #[test]
    fn channel_skill_supports_4s_bonestorm_hold_without_early_jitter_truncation() {
        let mut eng = SupportSkillEngine::with_seed(2026);
        let mut cfg = support_cfg(SupportTriggerMode::HudOrP1Skill);
        cfg.support_cooldown_jitter = 0.25;
        cfg.support_channel_protect = true;
        cfg.support_skill_1.hold_ms = 4000;
        cfg.support_skill_1.hold_lt = true;
        cfg.support_skill_2.enabled = false;

        let p1_atk = Some(PhysicalGamepadState {
            rt: 200,
            ..Default::default()
        });
        let dt = 0.05;
        let mut held_sec = 0.0f32;
        let mut max_rem_seen = 0.0f32;
        let mut saw_protected = false;
        let mut completed_casts = 0u32;

        for _ in 0..150 {
            let out = eng.tick(
                dt,
                &cfg,
                CombatState::NormalCombat,
                p1_atk,
                Some(Point2f::new(600.0, 500.0)),
                Some(Point2f::new(450.0, 500.0)),
                Some(150.0),
                ControlMode::AutoFollowDirect,
                false,
                false,
            );
            if out.telemetry.channeling_protected {
                saw_protected = true;
            }
            max_rem_seen = max_rem_seen.max(out.telemetry.active_hold_rem);
            if out.hold_button == Some(SkillButton::X) {
                assert!(out.hold_lt, "LT must remain held throughout LT+X channel");
                assert!(out.channeling_protected);
                held_sec += dt;
            }
            if out.telemetry.slot_casts[0] > 0 {
                completed_casts = out.telemetry.slot_casts[0];
                assert!(!out.channeling_protected);
                assert_eq!(out.telemetry.active_hold_rem, 0.0);
                break;
            }
        }

        assert!(saw_protected);
        assert!(max_rem_seen >= 3.9, "expected ~4.0s hold telemetry, got {max_rem_seen}");
        assert!(
            held_sec >= 3.99 && held_sec <= 4.16,
            "4000ms channel must hold >=4.0s without downward jitter truncation, held {held_sec}s"
        );
        assert_eq!(completed_casts, 1);
    }

    #[test]
    fn protected_channel_resists_sprint_stuck_blind_mirror_and_distance_drift() {
        let mut eng = SupportSkillEngine::with_seed(77);
        let mut cfg = support_cfg(SupportTriggerMode::HudOrP1Skill);
        cfg.support_cooldown_jitter = 0.0;
        cfg.support_channel_protect = true;
        cfg.support_max_cast_distance = 520.0;
        cfg.support_skill_1.hold_ms = 4000;
        cfg.support_skill_2.enabled = false;

        let p1_atk = Some(PhysicalGamepadState {
            rt: 200,
            ..Default::default()
        });

        let mut started = false;
        for _ in 0..40 {
            let out = eng.tick(
                0.02,
                &cfg,
                CombatState::NormalCombat,
                p1_atk,
                Some(Point2f::new(600.0, 500.0)),
                Some(Point2f::new(450.0, 500.0)),
                Some(150.0),
                ControlMode::AutoFollowDirect,
                false,
                false,
            );
            if out.hold_button == Some(SkillButton::X) {
                started = true;
                break;
            }
        }
        assert!(started, "protected channel must enter hold phase");
        assert!(eng.is_channeling_protected());

        // Sprint active, StuckRecovery, BlindMirror, and distance > max must NOT interrupt
        let out_disturbed = eng.tick(
            0.05,
            &cfg,
            CombatState::NormalCombat,
            p1_atk,
            None,
            Some(Point2f::new(450.0, 500.0)),
            Some(920.0),
            ControlMode::StuckRecovery,
            true,
            false,
        );
        assert_eq!(out_disturbed.hold_button, Some(SkillButton::X));
        assert!(out_disturbed.channeling_protected);

        let out_blind = eng.tick(
            0.05,
            &cfg,
            CombatState::NormalCombat,
            p1_atk,
            None,
            None,
            Some(980.0),
            ControlMode::BlindMirror,
            true,
            false,
        );
        assert_eq!(out_blind.hold_button, Some(SkillButton::X));
        assert!(out_blind.channeling_protected);

        // Hard safety interlock: ManualOverride must cancel immediately
        let out_manual = eng.tick(
            0.02,
            &cfg,
            CombatState::NormalCombat,
            p1_atk,
            Some(Point2f::new(600.0, 500.0)),
            Some(Point2f::new(450.0, 500.0)),
            Some(150.0),
            ControlMode::ManualOverride,
            false,
            false,
        );
        assert!(out_manual.hold_button.is_none());
        assert!(!out_manual.channeling_protected);
        assert!(!eng.is_channeling_protected());

        // Verify safe_or_menu_paused and enable_support_skills = false also cancel immediately
        let mut eng2 = SupportSkillEngine::with_seed(88);
        for _ in 0..40 {
            let out = eng2.tick(
                0.02,
                &cfg,
                CombatState::BossFight,
                p1_atk,
                Some(Point2f::new(600.0, 500.0)),
                Some(Point2f::new(450.0, 500.0)),
                Some(150.0),
                ControlMode::Idle,
                false,
                false,
            );
            if out.hold_button == Some(SkillButton::X) {
                break;
            }
        }
        assert!(eng2.is_channeling_protected());
        let out_menu = eng2.tick(
            0.02,
            &cfg,
            CombatState::BossFight,
            p1_atk,
            Some(Point2f::new(600.0, 500.0)),
            Some(Point2f::new(450.0, 500.0)),
            Some(150.0),
            ControlMode::Idle,
            false,
            true,
        );
        assert!(out_menu.hold_button.is_none());
        assert!(!eng2.is_channeling_protected());
    }
}
