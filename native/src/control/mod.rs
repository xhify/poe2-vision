pub mod auto_flask;
pub mod breadcrumb;
pub mod gamepad_input;
pub mod hidhide;
pub mod menu_sync;
pub mod p1_sync_modifier;
pub mod support_skills;
pub mod vigem_output;

use crate::config::{AppConfig, SprintButton};
use crate::control::auto_flask::{AutoFlaskEngine, FlaskKind};
use crate::control::breadcrumb::{BreadcrumbTrail, ISO_Y_SCALE, StuckRecovery, iso_distance};
use crate::control::gamepad_input::{PhysicalGamepadState, read_xinput_state};
use crate::control::menu_sync::MenuSyncController;
use crate::control::p1_sync_modifier::{evaluate_p1_sync_modifier, format_sync_modifier_summary};
use crate::control::support_skills::SupportSkillEngine;
use crate::control::vigem_output::VirtualGamepad;
use crate::state::{CombatState, ControlMode, ControlSnapshot, Point2f, SharedState, VisionSnapshot};
use parking_lot::RwLock;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const MAX_STICK: f32 = 32767.0;

#[inline]
fn is_sprint_button_held(pad: PhysicalGamepadState, btn: SprintButton) -> bool {
    match btn {
        SprintButton::Lt => pad.lt > 45,
        SprintButton::Rt => pad.rt > 45,
        other => (pad.buttons & other.button_mask()) != 0,
    }
}

/// Stateful 250Hz control arbiter (completely decoupled from vision inference latency).
pub struct ControlEngine {
    curr_x: f32,
    curr_y: f32,
    last_out_x: i16,
    last_out_y: i16,
    override_cooldown: f32,
    last_manual_x: f32,
    last_manual_y: f32,
    trail: BreadcrumbTrail,
    stuck: StuckRecovery,
    last_vision_seq: u64,
    jitter_seed: u32,
    is_moving: bool,
    sprint_active: bool,
    sprint_via_p1_sync: bool,
    sprint_arm_timer: f32,
    sprint_cooldown: f32,
    p1_sprint_hold_sec: f32,
    occluded_sec: f32,
    last_hp_ratio: Option<f32>,
    last_es_ratio: Option<f32>,
    recent_damage_timer: f32,
}

impl Default for ControlEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl ControlEngine {
    pub fn new() -> Self {
        Self {
            curr_x: 0.0,
            curr_y: 0.0,
            last_out_x: 0,
            last_out_y: 0,
            override_cooldown: 0.0,
            last_manual_x: 0.0,
            last_manual_y: 0.0,
            trail: BreadcrumbTrail::default(),
            stuck: StuckRecovery::default(),
            last_vision_seq: 0,
            jitter_seed: 0x1234_5678,
            is_moving: false,
            sprint_active: false,
            sprint_via_p1_sync: false,
            sprint_arm_timer: 0.0,
            sprint_cooldown: 0.0,
            p1_sprint_hold_sec: 0.0,
            occluded_sec: 0.0,
            last_hp_ratio: None,
            last_es_ratio: None,
            recent_damage_timer: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.curr_x = 0.0;
        self.curr_y = 0.0;
        self.last_out_x = 0;
        self.last_out_y = 0;
        self.override_cooldown = 0.0;
        self.last_manual_x = 0.0;
        self.last_manual_y = 0.0;
        self.trail.clear();
        self.stuck.reset();
        self.last_vision_seq = 0;
        self.is_moving = false;
        self.sprint_active = false;
        self.sprint_via_p1_sync = false;
        self.sprint_arm_timer = 0.0;
        self.sprint_cooldown = 0.0;
        self.p1_sprint_hold_sec = 0.0;
        self.occluded_sec = 0.0;
        self.last_hp_ratio = None;
        self.last_es_ratio = None;
        self.recent_damage_timer = 0.0;
    }

    /// Clear movement sprint and stuck-recovery state while a protected channeling skill is active.
    pub fn suppress_sprint_and_stuck(&mut self, clear_velocity: bool) {
        self.stuck.reset();
        self.sprint_active = false;
        self.sprint_via_p1_sync = false;
        self.sprint_arm_timer = 0.0;
        if clear_velocity {
            self.is_moving = false;
            self.curr_x = 0.0;
            self.curr_y = 0.0;
            self.last_out_x = 0;
            self.last_out_y = 0;
        }
    }

    /// Execute one control tick at `dt` seconds (~0.004s for 250Hz).
    #[allow(clippy::too_many_arguments)]
    pub fn tick(
        &mut self,
        dt: f32,
        now: Instant,
        cfg: &AppConfig,
        vision: &VisionSnapshot,
        physical: Option<PhysicalGamepadState>,
        p1_pad: Option<PhysicalGamepadState>,
        in_safe_zone: bool,
    ) -> ControlSnapshot {
        let dt = dt.clamp(0.001, 0.1);

        // Track recent HP/ES damage so auto-sprint stays disabled after getting hit (prevents PoE 2 Heavy Stun)
        self.recent_damage_timer = (self.recent_damage_timer - dt).max(0.0);
        if vision.p2_vitals.hud_visible {
            if let Some(hp) = vision.p2_vitals.hp_ratio {
                if let Some(prev) = self.last_hp_ratio {
                    if prev - hp >= 0.03 {
                        self.recent_damage_timer = 3.0;
                    }
                }
                self.last_hp_ratio = Some(hp);
            }
            if let Some(es) = vision.p2_vitals.es_ratio {
                if let Some(prev) = self.last_es_ratio {
                    if prev - es >= 0.04 {
                        self.recent_damage_timer = 3.0;
                    }
                }
                self.last_es_ratio = Some(es);
            }
        }

        // Track P1 physical hold-dodge sprint intent (requires holding sprint_button >= 0.30s while
        // tilting left stick so brief <0.25s combat dodge rolls NEVER trigger P2 sprint!)
        if let Some(pad) = p1_pad {
            if is_sprint_button_held(pad, cfg.sprint_button) && pad.left_stick_magnitude() >= 9500.0
            {
                self.p1_sprint_hold_sec = (self.p1_sprint_hold_sec + dt).min(10.0);
            } else {
                self.p1_sprint_hold_sec = 0.0;
            }
        } else {
            self.p1_sprint_hold_sec = 0.0;
        }
        let p1_is_sprinting = cfg.sprint_sync_with_p1 && self.p1_sprint_hold_sec >= 0.30;

        // 1. Sync new vision observation into BreadcrumbTrail & world-displacement StuckRecovery
        if vision.sequence != self.last_vision_seq && vision.sequence > 0 {
            self.last_vision_seq = vision.sequence;
            self.trail.compensate_camera(vision.camera_delta);
            self.stuck.on_vision_frame(vision.p2.pos, vision.camera_delta);
            if let Some(p1) = vision.p1.pos {
                self.trail.record_p1(p1, cfg.breadcrumb_spacing, now);
            }
        }

        // 2. Manual Override evaluation (real dt cooldown — fixes Python sleep-time bug)
        let (phy_lx, phy_ly) = physical.map(|p| (p.lx, p.ly)).unwrap_or((0, 0));
        let phy_mag = physical
            .map(|p| p.left_stick_magnitude())
            .unwrap_or(0.0);

        let mut override_active = false;
        let mut blending = false;

        if phy_mag > cfg.override_threshold {
            override_active = true;
            self.override_cooldown = cfg.override_cooldown_sec;
            self.last_manual_x = phy_lx as f32;
            self.last_manual_y = phy_ly as f32;
            self.stuck.reset();
        } else if self.override_cooldown > 0.0 {
            self.override_cooldown = (self.override_cooldown - dt).max(0.0);
            override_active = true;
            if phy_mag > 1000.0 {
                self.last_manual_x = phy_lx as f32;
                self.last_manual_y = phy_ly as f32;
            } else {
                self.last_manual_x = 0.0;
                self.last_manual_y = 0.0;
            }
        }

        // 3. Auto-follow target calculation (extrapolates latest vision state by age at 250Hz)
        let vision_age = now.saturating_duration_since(vision.timestamp).as_secs_f32();
        let vision_fresh = vision.sequence > 0 && vision_age < 0.45;

        let mut target_x = 0.0f32;
        let mut target_y = 0.0f32;
        let mut auto_mode = ControlMode::Searching;
        let mut lookahead_pt = None;
        let mut p1_p2_dist = None;
        let mut used_trail_fallback_idle = false;

        if vision_fresh {
            if let Some(p2_raw) = vision.p2.pos {
                let extrap = vision_age.min(0.12);
                let p2 = Point2f::new(
                    p2_raw.x + vision.p2.vel.x * extrap,
                    p2_raw.y + vision.p2.vel.y * extrap,
                );

                // Resolve live P1, or seamlessly finish out P1's recent breadcrumb trail
                // if P1's overhead label is briefly clipped at the extreme top screen bezel.
                let resolved_target: Option<(Point2f, Point2f)> = if let Some(p1_raw) = vision.p1.pos
                {
                    let p1 = Point2f::new(
                        p1_raw.x + vision.p1.vel.x * extrap,
                        p1_raw.y + vision.p1.vel.y * extrap,
                    );
                    // Only apply screen-velocity lead when P1 is well ahead and moving (prevents
                    // camera-pan velocity noise from shifting aim_p1 laterally and causing circling).
                    let raw_dist = p2.distance_to(p1);
                    let p1_idle_now = p1_pad
                        .map(|pad| (pad.left_stick_magnitude() / MAX_STICK) < 0.14)
                        .unwrap_or(false);
                    let lead_scale = if p1_idle_now {
                        0.0
                    } else {
                        ((raw_dist - (cfg.follow_distance + 100.0)) / 140.0).clamp(0.0, 1.0)
                    };
                    let lead_dt = cfg.lead_seconds.clamp(0.0, 0.25) * lead_scale;
                    let aim_p1 = Point2f::new(
                        p1.x + vision.p1.vel.x * lead_dt,
                        p1.y + vision.p1.vel.y * lead_dt,
                    );
                    Some((p1, aim_p1))
                } else if cfg.use_pure_pursuit {
                    self.trail.latest_node().and_then(|(tail, ts)| {
                        if now.saturating_duration_since(ts) <= Duration::from_secs_f32(2.2) {
                            Some((tail, tail))
                        } else {
                            None
                        }
                    })
                } else {
                    None
                };

                if let Some((p1, aim_p1)) = resolved_target {
                    let screen_dist = p2.distance_to(p1);
                    let dist_to_p1 = iso_distance(p2, p1);
                    p1_p2_dist = Some(screen_dist);

                    self.trail
                        .prune_reached(p2, p1, (cfg.breadcrumb_spacing * 2.0).max(72.0));

                    // Tier 2: Dual Exploration / Combat standoff distance so P2 stays safely back
                    // from Boss cleaves during fights while hugging tighter during map travel.
                    let in_combat = vision.combat.state != CombatState::OutOfCombat;
                    let effective_follow_dist = if in_combat {
                        cfg.follow_distance + cfg.combat_follow_distance_bonus.clamp(0.0, 260.0)
                    } else {
                        cfg.follow_distance
                    };

                    // Extract P1 physical left-stick intent (converted to screen-Y down convention)
                    let p1_stick_dir = p1_pad.and_then(|pad| {
                        let mag = pad.left_stick_magnitude();
                        let ratio = (mag / MAX_STICK).clamp(0.0, 1.0);
                        if ratio >= 0.35 && mag > 1.0 {
                            // Gamepad +Y is screen-up (-Y in screen coordinates)
                            Some((pad.lx as f32 / mag, -(pad.ly as f32) / mag, ratio))
                        } else {
                            None
                        }
                    });
                    let p1_stick_idle = p1_pad
                        .map(|pad| (pad.left_stick_magnitude() / MAX_STICK) < 0.14)
                        .unwrap_or(false);

                    // Tier 1: Schmitt-trigger hysteresis (prevents boundary micro-chattering)
                    // + zero-lag P1 stick feed-forward start when P1 moves away during travel.
                    let start_hyst = if in_combat { 40.0 } else { 28.0 };
                    let stop_hyst = 12.0;
                    let move_start_dist = effective_follow_dist + start_hyst;
                    let move_stop_dist = (effective_follow_dist - stop_hyst).max(35.0);

                    let p1_pulling_away = if cfg.enable_p1_stick_feedforward && !in_combat {
                        if let Some((psx, psy, pratio)) = p1_stick_dir {
                            if pratio >= 0.45 && dist_to_p1 >= effective_follow_dist * 0.72 {
                                let ddx = p1.x - p2.x;
                                let ddy = (p1.y - p2.y) * ISO_Y_SCALE;
                                let dd = (ddx * ddx + ddy * ddy).sqrt().max(1e-3);
                                let align = (ddx / dd) * psx + (ddy / dd) * psy;
                                align > 0.15
                            } else {
                                false
                            }
                        } else {
                            false
                        }
                    } else {
                        false
                    };

                    let p1_sync_wake =
                        p1_is_sprinting && dist_to_p1 >= effective_follow_dist * 0.65;

                    if self.is_moving {
                        if dist_to_p1 <= move_stop_dist && !p1_pulling_away && !p1_sync_wake {
                            self.is_moving = false;
                        }
                    } else if dist_to_p1 > move_start_dist || p1_pulling_away || p1_sync_wake {
                        self.is_moving = true;
                    }

                    if self.is_moving {
                        let (steer_target, used_trail) = if cfg.use_pure_pursuit {
                            self.trail
                                .pure_pursuit_target(aim_p1, p2, cfg.lookahead_distance)
                        } else {
                            (aim_p1, false)
                        };
                        lookahead_pt = Some(steer_target);

                        // Tier 1: 2.5D isometric Y-axis foreshortening correction
                        let dx = steer_target.x - p2.x;
                        let dy = (steer_target.y - p2.y) * ISO_Y_SCALE;
                        let steer_dist = (dx * dx + dy * dy).sqrt().max(1e-3);
                        let mut nx = dx / steer_dist;
                        let mut ny = dy / steer_dist;

                        // Crisp full-speed ARPG curve: skip slow-walk band and reach 100% run speed fast
                        let ramp = cfg.ramp_distance.clamp(50.0, 180.0);
                        let excess = (dist_to_p1 - move_stop_dist).max(0.0);
                        let mut speed_ratio = if p1_pulling_away && excess < 30.0 {
                            0.78
                        } else {
                            (0.72 + 0.28 * (excess / ramp).clamp(0.0, 1.0)).clamp(0.72, 1.0)
                        };

                        // Smooth stop convergence when P1 releases stick right ahead of P2
                        if cfg.enable_p1_stick_feedforward
                            && p1_stick_idle
                            && dist_to_p1 < effective_follow_dist + 45.0
                        {
                            speed_ratio = (speed_ratio * 0.85).max(0.65);
                        }

                        // Closed-loop world-displacement stuck recovery & 4s bump-obstacle avoidance
                        let trail_hint = self.trail.preferred_sidestep_sign(p2, nx, ny);
                        let (adj_nx, adj_ny, recovering) = self.stuck.apply(
                            p2,
                            nx,
                            ny,
                            speed_ratio,
                            dist_to_p1,
                            effective_follow_dist,
                            trail_hint,
                            dt,
                            cfg.enable_stuck_recovery && !override_active,
                        );
                        nx = adj_nx;
                        ny = adj_ny;

                        // Tier 1: Zero-lag P1 stick direction feed-forward blend during open follow
                        if cfg.enable_p1_stick_feedforward
                            && !recovering
                            && !used_trail
                            && !in_combat
                            && dist_to_p1 < effective_follow_dist + 260.0
                        {
                            if let Some((psx, psy, pratio)) = p1_stick_dir {
                                let align = nx * psx + ny * psy;
                                if align > 0.0 {
                                    let w = if p1_pulling_away {
                                        0.30 * pratio
                                    } else {
                                        0.20 * pratio
                                    };
                                    let bx = nx * (1.0 - w) + psx * w;
                                    let by = ny * (1.0 - w) + psy * w;
                                    let bn = (bx * bx + by * by).sqrt().max(1e-4);
                                    nx = bx / bn;
                                    ny = by / bn;
                                }
                            }
                        }

                        auto_mode = if recovering {
                            ControlMode::StuckRecovery
                        } else if used_trail || vision.p1.pos.is_none() {
                            ControlMode::AutoFollowTrail
                        } else {
                            ControlMode::AutoFollowDirect
                        };

                        // Keep full forward stick deflection while actively sprinting so PoE 2
                        // transitions cleanly from Dodge Roll into Sprint without losing speed.
                        if self.sprint_active
                            && matches!(
                                auto_mode,
                                ControlMode::AutoFollowDirect | ControlMode::AutoFollowTrail
                            )
                        {
                            speed_ratio = 1.0;
                        }

                        let speed = MAX_STICK * speed_ratio;
                        target_x = nx * speed;
                        target_y = -ny * speed; // Gamepad Y axis is inverted relative to screen Y
                    } else {
                        self.stuck.reset();
                        auto_mode = ControlMode::Idle;
                        if vision.p1.pos.is_none() {
                            used_trail_fallback_idle = true;
                        }
                    }
                } else {
                    self.is_moving = false;
                }
            } else {
                self.is_moving = false;
            }
        } else {
            self.is_moving = false;
        }

        // Occlusion fallback: when town portals or dense nameplates block P1 or P2 labels for >=0.22s
        // (and live gameplay globes confirm no map/inventory/pause menu is open), mirror P1's left stick
        // directly until both characters become visible again.
        if vision_fresh && (vision.p1.pos.is_none() || vision.p2.pos.is_none()) {
            self.occluded_sec = (self.occluded_sec + dt).min(60.0);
        } else {
            self.occluded_sec = 0.0;
        }

        const OCCLUDED_MIRROR_DEBOUNCE_SEC: f32 = 0.22;
        const OCCLUDED_MIRROR_DEADZONE: f32 = 6500.0;

        let hud_live = vision.ui_panels.p1_globe_visible
            && vision.ui_panels.p2_globe_visible
            && !vision.ui_panels.p1_panel_open
            && !vision.ui_panels.p2_panel_open;
        let zone_allows_mirror = !cfg.occluded_mirror_safe_zone_only || in_safe_zone;

        if vision_fresh
            && cfg.enable_occluded_p1_mirror
            && zone_allows_mirror
            && hud_live
            && !override_active
            && (auto_mode == ControlMode::Searching || used_trail_fallback_idle)
            && self.occluded_sec >= OCCLUDED_MIRROR_DEBOUNCE_SEC
        {
            if let Some(pad) = p1_pad {
                if pad.left_stick_magnitude() >= OCCLUDED_MIRROR_DEADZONE {
                    self.stuck.reset();
                    self.is_moving = false;
                    // PhysicalGamepadState lx/ly are already in XInput stick axes (+Y up); never negate ly.
                    target_x = (pad.lx as f32).clamp(-MAX_STICK, MAX_STICK);
                    target_y = (pad.ly as f32).clamp(-MAX_STICK, MAX_STICK);
                    auto_mode = ControlMode::BlindMirror;
                }
            }
        }

        // 3b. PoE 2 Auto Hold-Dodge Sprint state machine (hysteresis + arm debounce + combat Heavy-Stun guard)
        const SPRINT_ARM_SEC: f32 = 0.25;
        const SPRINT_RELEASE_COOLDOWN_SEC: f32 = 1.2;
        const SPRINT_STUCK_COOLDOWN_SEC: f32 = 1.5;

        self.sprint_cooldown = (self.sprint_cooldown - dt).max(0.0);
        let start_dist = cfg
            .sprint_start_distance
            .max(cfg.follow_distance + 60.0);
        let stop_dist = cfg
            .sprint_stop_distance
            .clamp(cfg.follow_distance + 15.0, (start_dist - 30.0).max(cfg.follow_distance + 15.0));

        let sprint_blocked_by_combat = cfg.sprint_disable_in_combat
            && (vision.combat.state != CombatState::OutOfCombat || self.recent_damage_timer > 0.0);
        // P1 explicit hold-sprint is allowed while rushing past normal mobs, blocking only in
        // Boss fights or immediately after taking damage (prevents Heavy Stun).
        let p1_sync_blocked_by_danger = cfg.sprint_disable_in_combat
            && (vision.combat.state == CombatState::BossFight || self.recent_damage_timer > 0.0);

        let follow_mode_ok = matches!(
            auto_mode,
            ControlMode::AutoFollowDirect | ControlMode::AutoFollowTrail
        );
        let can_auto_sprint = cfg.enable_auto_sprint
            && !sprint_blocked_by_combat
            && !override_active
            && !blending
            && follow_mode_ok;
        let can_p1_sync_sprint = cfg.enable_auto_sprint
            && p1_is_sprinting
            && !p1_sync_blocked_by_danger
            && !override_active
            && !blending
            && follow_mode_ok;

        if can_p1_sync_sprint {
            if !self.sprint_active {
                self.sprint_active = true;
                self.sprint_arm_timer = 0.0;
            }
            self.sprint_via_p1_sync = true;
            // Full forward deflection while sprinting in sync with P1
            let mag = (target_x * target_x + target_y * target_y).sqrt();
            if mag > 1.0 {
                target_x = (target_x / mag) * MAX_STICK;
                target_y = (target_y / mag) * MAX_STICK;
            }
        } else if self.sprint_active {
            if self.sprint_via_p1_sync {
                // P1 just released sprint: keep sprinting ONLY if P2 is still far behind > stop_dist
                if can_auto_sprint && p1_p2_dist.is_some_and(|d| d > stop_dist) {
                    self.sprint_via_p1_sync = false;
                } else {
                    self.sprint_active = false;
                    self.sprint_via_p1_sync = false;
                    self.sprint_arm_timer = 0.0;
                    self.sprint_cooldown = 0.45;
                }
            } else {
                let keep_holding = can_auto_sprint && p1_p2_dist.is_some_and(|d| d > stop_dist);
                if !keep_holding {
                    self.sprint_active = false;
                    self.sprint_arm_timer = 0.0;
                    self.sprint_cooldown = if auto_mode == ControlMode::StuckRecovery {
                        SPRINT_STUCK_COOLDOWN_SEC
                    } else {
                        SPRINT_RELEASE_COOLDOWN_SEC
                    };
                }
            }
        } else if can_auto_sprint && self.sprint_cooldown <= 0.0 {
            if p1_p2_dist.is_some_and(|d| d >= start_dist) {
                self.sprint_arm_timer += dt;
                if self.sprint_arm_timer >= SPRINT_ARM_SEC {
                    self.sprint_active = true;
                    self.sprint_via_p1_sync = false;
                    self.sprint_arm_timer = 0.0;
                    // Immediately boost target stick to full deflection on sprint engage
                    let mag = (target_x * target_x + target_y * target_y).sqrt();
                    if mag > 1.0 {
                        target_x = (target_x / mag) * MAX_STICK;
                        target_y = (target_y / mag) * MAX_STICK;
                    }
                }
            } else {
                self.sprint_arm_timer = 0.0;
            }
        } else {
            self.sprint_arm_timer = 0.0;
            if auto_mode == ControlMode::StuckRecovery {
                self.sprint_cooldown = self.sprint_cooldown.max(SPRINT_STUCK_COOLDOWN_SEC);
            }
        }

        // Zero-inertia stop + magnitude-preserving snappy turn smoothing:
        // - Stopping decays in ~35-45ms (eliminates overshoot & center-point pendulum oscillation).
        // - Turning preserves stick magnitude so 90-deg turns never sag P2's movement speed.
        let target_mag = (target_x * target_x + target_y * target_y).sqrt();
        if target_mag < 100.0 {
            let stop_alpha = 1.0 - (1.0 - 0.90_f32).powf(dt * 30.0);
            self.curr_x += (0.0 - self.curr_x) * stop_alpha;
            self.curr_y += (0.0 - self.curr_y) * stop_alpha;
            if self.curr_x * self.curr_x + self.curr_y * self.curr_y < 1500.0 * 1500.0 {
                self.curr_x = 0.0;
                self.curr_y = 0.0;
            }
        } else {
            let eff_smooth = cfg.smooth_factor.clamp(0.15, 0.95);
            let alpha = 1.0 - (1.0 - eff_smooth).powf(dt * 30.0);
            self.curr_x += (target_x - self.curr_x) * alpha;
            self.curr_y += (target_y - self.curr_y) * alpha;
            let curr_mag = (self.curr_x * self.curr_x + self.curr_y * self.curr_y).sqrt();
            if curr_mag > 1500.0 && curr_mag < target_mag {
                let boosted = curr_mag + (target_mag - curr_mag) * 0.75;
                let scale = boosted / curr_mag;
                self.curr_x *= scale;
                self.curr_y *= scale;
            }
        }
        let auto_x = self.curr_x.round().clamp(-32768.0, 32767.0) as i16;
        let auto_y = self.curr_y.round().clamp(-32768.0, 32767.0) as i16;

        // 4. Arbitrate final stick output
        let (mut final_x, mut final_y, mode) = if override_active {
            if phy_mag > 1000.0 {
                (phy_lx, phy_ly, ControlMode::ManualOverride)
            } else if cfg.override_blend_sec > 0.01
                && self.override_cooldown > 0.0
                && self.override_cooldown < cfg.override_blend_sec
            {
                blending = true;
                let blend = (self.override_cooldown / cfg.override_blend_sec).clamp(0.0, 1.0);
                let fx = (self.last_manual_x * blend + auto_x as f32 * (1.0 - blend))
                    .round()
                    .clamp(-32768.0, 32767.0) as i16;
                let fy = (self.last_manual_y * blend + auto_y as f32 * (1.0 - blend))
                    .round()
                    .clamp(-32768.0, 32767.0) as i16;
                (fx, fy, ControlMode::Blending)
            } else {
                (
                    self.last_manual_x.round().clamp(-32768.0, 32767.0) as i16,
                    self.last_manual_y.round().clamp(-32768.0, 32767.0) as i16,
                    ControlMode::ManualOverride,
                )
            }
        } else {
            (auto_x, auto_y, auto_mode)
        };

        // 5. Auto-mode slew-rate limiting (crisp 480k/s prevents raw jumps without adding turn lag)
        if !override_active || blending {
            let max_delta = (480_000.0 * dt).max(1500.0) as i32;
            let dx = final_x as i32 - self.last_out_x as i32;
            let dy = final_y as i32 - self.last_out_y as i32;
            if dx.abs() > max_delta {
                final_x = (self.last_out_x as i32 + dx.signum() * max_delta)
                    .clamp(-32768, 32767) as i16;
            }
            if dy.abs() > max_delta {
                final_y = (self.last_out_y as i32 + dy.signum() * max_delta)
                    .clamp(-32768, 32767) as i16;
            }
        }

        // 6. Idle anti-disconnect deadzone micro-jitter (±280 inside typical deadzone)
        if final_x.abs() < 100 && final_y.abs() < 100 {
            final_x = self.next_jitter();
            final_y = self.next_jitter();
        }

        self.last_out_x = final_x;
        self.last_out_y = final_y;

        ControlSnapshot {
            mode,
            stick_x: final_x,
            stick_y: final_y,
            auto_x,
            auto_y,
            physical_lx: phy_lx,
            physical_ly: phy_ly,
            override_cooldown_rem: self.override_cooldown,
            control_hz: 0.0,
            vigem_connected: false,
            vigem_status: String::new(),
            breadcrumbs: self.trail.points(),
            lookahead: lookahead_pt,
            p1_p2_dist,
            sprint_active: self.sprint_active,
            menu_sync_paused: false,
            menu_sync_radial: false,
            menu_sync_auto_closed_count: 0,
            menu_sync_manual_grace_rem: 0.0,
            p1_sync_mod_active: false,
            p1_sync_mod_summary: None,
            safe_zone_paused: false,
            loading_paused: false,
            active_skill_button: None,
            support_armed: false,
            support: Default::default(),
            active_flask_label: None,
            life_flask_cooldown_rem: 0.0,
            mana_flask_cooldown_rem: 0.0,
            life_flask_holding_recovery: false,
            mana_flask_holding_recovery: false,
            life_flask_uses: 0,
            mana_flask_uses: 0,
        }
    }

    fn next_jitter(&mut self) -> i16 {
        // Fast xorshift32 PRNG (no external rand crate needed)
        let mut x = self.jitter_seed;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.jitter_seed = x;
        ((x % 561) as i32 - 280) as i16
    }
}

/// Spawn the dedicated 250Hz control thread (4ms tick), completely isolated from vision inference.
pub fn spawn_control_thread(
    running: Arc<AtomicBool>,
    config: Arc<RwLock<AppConfig>>,
    shared: Arc<SharedState>,
    clear_menu_pause_flag: Arc<AtomicBool>,
    cleared_loading_seq: Arc<AtomicU64>,
) -> JoinHandle<()> {
    thread::Builder::new()
        .name("poe2-control-250hz".to_string())
        .spawn(move || {
            let mut vigem = VirtualGamepad::new(shared.logs.clone());
            let mut engine = ControlEngine::new();
            let mut menu_sync = MenuSyncController::default();
            let mut support_skills = SupportSkillEngine::default();
            let mut auto_flask = AutoFlaskEngine::default();
            let mut last_zone_gen = shared.client_log.read().zone_generation;
            let mut last_loading_seq = shared.client_log.read().loading_seq;
            let mut loading_elapsed = 0.0f32;
            let mut saw_hud_hidden_during_load = false;
            let mut loading_visually_cleared = false;
            let mut prev_tick = Instant::now();
            let mut hz_timer = Instant::now();
            let mut hz_ticks = 0u32;
            let mut measured_hz = 250.0f32;
            let mut snapshot_counter = 0u32;

            // Publish initial ViGEm state immediately
            {
                let mut ctrl = shared.control.write();
                ctrl.vigem_connected = vigem.is_connected();
                ctrl.vigem_status = vigem.status().to_string();
            }

            let target_period = Duration::from_millis(4); // 250 Hz

            while running.load(Ordering::Relaxed) {
                let tick_start = Instant::now();
                let dt = tick_start.saturating_duration_since(prev_tick).as_secs_f32();
                prev_tick = tick_start;

                if clear_menu_pause_flag.swap(false, Ordering::AcqRel) {
                    menu_sync.clear_menu_pause();
                }

                let cfg = config.read().clone();
                let vision = shared.vision.read().clone();
                let client_log = shared.client_log.read().clone();
                let physical = read_xinput_state(cfg.controller_index);

                // Reset stale breadcrumbs & transient combat state on zone transition
                if client_log.zone_generation != last_zone_gen {
                    last_zone_gen = client_log.zone_generation;
                    engine.reset();
                    support_skills.reset();
                    auto_flask.reset();
                }

                // Track each loading transition and visually clear `is_loading` as soon as PoE 2
                // finishes rendering the live map (eliminates multi-second post-load stalls when a
                // localized Client.txt enter message is delayed or omitted).
                if client_log.loading_seq != last_loading_seq {
                    last_loading_seq = client_log.loading_seq;
                    loading_elapsed = 0.0;
                    saw_hud_hidden_during_load = !vision.p2_vitals.hud_visible;
                    loading_visually_cleared = false;
                }

                let raw_loading = client_log.loading_active();
                if raw_loading && !loading_visually_cleared {
                    loading_elapsed += dt;
                    if !vision.p2_vitals.hud_visible {
                        saw_hud_hidden_during_load = true;
                    }
                    let hud_returned = saw_hud_hidden_during_load
                        && vision.p2_vitals.hud_visible
                        && vision.p2_vitals.visible_streak_sec >= 0.20;
                    let players_returned = saw_hud_hidden_during_load
                        && loading_elapsed >= 0.60
                        && vision.p1.pos.is_some()
                        && vision.p2.pos.is_some();
                    let seamless_already_live = !saw_hud_hidden_during_load
                        && loading_elapsed >= 1.20
                        && vision.p2_vitals.hud_visible
                        && vision.p2_vitals.visible_streak_sec >= 0.80;

                    if hud_returned || players_returned || seamless_already_live {
                        loading_visually_cleared = true;
                        cleared_loading_seq.store(client_log.loading_seq, Ordering::Release);
                        engine.reset();
                        support_skills.reset();
                        auto_flask.reset();
                        shared.logs.info(format!(
                            "过图加载完成，已自动恢复跟随 (耗时 {:.1}s)",
                            loading_elapsed
                        ));
                    }
                } else if !raw_loading {
                    loading_elapsed = 0.0;
                    saw_hud_hidden_during_load = false;
                    loading_visually_cleared = false;
                }

                let in_safe_zone = client_log.in_safe_zone();
                let is_loading = raw_loading && !loading_visually_cleared;

                // Poll P1 physical gamepad when Menu Sync, P1 Hold-to-Sync Modifier, P1-aware Support Skills, P1 Stick Feed-Forward, Occluded P1 Mirror, or P1 Sprint Sync are enabled
                let need_p1_pad = (cfg.enable_menu_sync
                    || cfg.enable_p1_sync_modifier
                    || cfg.enable_p1_stick_feedforward
                    || cfg.enable_occluded_p1_mirror
                    || (cfg.enable_auto_sprint && cfg.sprint_sync_with_p1)
                    || (cfg.enable_support_skills && cfg.support_trigger_mode.uses_p1_pad()))
                    && cfg.p1_controller_index != cfg.controller_index;
                let p1_pad = if need_p1_pad {
                    read_xinput_state(cfg.p1_controller_index)
                } else {
                    None
                };
                let sync_mod = evaluate_p1_sync_modifier(&cfg, p1_pad);
                let p1_pad_for_auto = if sync_mod.active { None } else { p1_pad };
                let p2_manual_ui_activity = physical
                    .map(|p| {
                        p.buttons != 0
                            || p.lt > 45
                            || p.rt > 45
                            || p.left_stick_magnitude() > 8500.0
                            || p.right_stick_magnitude() > 8500.0
                    })
                    .unwrap_or(false);
                let sync_out = menu_sync.tick(
                    dt,
                    &cfg,
                    p1_pad_for_auto,
                    vision.p1.pos,
                    vision.ui_panels,
                    is_loading,
                    p2_manual_ui_activity,
                    sync_mod.has_forwarded_input,
                );
                if let Some(msg) = sync_out.event_log {
                    shared.logs.info(msg);
                }

                let mut snap =
                    engine.tick(dt, tick_start, &cfg, &vision, physical, p1_pad_for_auto, in_safe_zone);

                // In Town/Hideout or during loading screens, always cancel auto-sprint,
                // and optionally suspend auto-follow so P2 stands peacefully in town.
                if is_loading || in_safe_zone {
                    snap.sprint_active = false;
                }
                let zone_pause_follow = is_loading || (in_safe_zone && cfg.pause_follow_in_safe_zone);
                if zone_pause_follow && !matches!(snap.mode, ControlMode::ManualOverride) {
                    snap.loading_paused = is_loading;
                    snap.safe_zone_paused = in_safe_zone && !is_loading;
                    if let Some(phy) = physical {
                        snap.stick_x = phy.lx;
                        snap.stick_y = phy.ly;
                    } else {
                        snap.stick_x = 0;
                        snap.stick_y = 0;
                    }
                    snap.mode = ControlMode::Idle;
                }

                // When synchronized UI panel is open or P1 is choosing from the radial wheel,
                // suspend auto-follow & auto-sprint so P2's menu cursor is never disturbed.
                snap.menu_sync_auto_closed_count = sync_out.auto_closed_count;
                snap.menu_sync_manual_grace_rem = sync_out.manual_grace_rem;
                if sync_out.pause_follow {
                    snap.sprint_active = false;
                    snap.menu_sync_paused = true;
                    snap.menu_sync_radial = sync_out.radial_active;
                    if let Some((lx, ly)) = sync_out.radial_left_stick_override {
                        snap.stick_x = lx;
                        snap.stick_y = ly;
                    } else if let Some(phy) = physical {
                        snap.stick_x = phy.lx;
                        snap.stick_y = phy.ly;
                    } else {
                        snap.stick_x = 0;
                        snap.stick_y = 0;
                    }
                    snap.mode = ControlMode::Idle;
                }

                // Apply P1 Hold-to-Sync Modifier overrides (works in towns/menus too; P2 physical stick override stays highest priority)
                snap.p1_sync_mod_active = sync_mod.active;
                if sync_mod.active {
                    snap.sprint_active = false;
                    if let Some((lx, ly)) = sync_mod.left_stick_override {
                        if !matches!(snap.mode, ControlMode::ManualOverride) {
                            snap.stick_x = lx;
                            snap.stick_y = ly;
                            snap.mode = ControlMode::Idle;
                        }
                    }
                }

                // Cooperative 4-slot humanized support skill engine (dual-gated + LT bar support)
                let skill_out = support_skills.tick(
                    dt,
                    &cfg,
                    vision.combat.state,
                    p1_pad_for_auto,
                    vision.p1.pos,
                    vision.p2.pos,
                    snap.p1_p2_dist,
                    snap.mode,
                    snap.sprint_active,
                    snap.menu_sync_paused || in_safe_zone || is_loading || sync_mod.active,
                );
                if skill_out.channeling_protected {
                    snap.sprint_active = false;
                    engine.suppress_sprint_and_stuck(cfg.support_channel_pause_follow);
                    if cfg.support_channel_pause_follow
                        && !matches!(snap.mode, ControlMode::ManualOverride | ControlMode::Blending)
                        && skill_out.aim_stick_override.is_none()
                    {
                        snap.stick_x = 0;
                        snap.stick_y = 0;
                        snap.mode = ControlMode::Idle;
                    }
                }
                if let Some((ax, ay)) = skill_out.aim_stick_override {
                    snap.stick_x = ax;
                    snap.stick_y = ay;
                }
                snap.active_skill_button = skill_out.active_label;
                snap.support_armed = skill_out.armed;
                snap.support = skill_out.telemetry;

                // Automatic P2 Life & Mana Flask engine (HUD-stability + safe-zone + menu + override gated)
                let flask_out = auto_flask.tick(
                    dt,
                    &cfg,
                    &vision.p2_vitals,
                    vision.combat.state,
                    snap.mode,
                    in_safe_zone,
                    is_loading,
                    snap.menu_sync_paused,
                );
                if let Some((kind, val)) = flask_out.triggered_event {
                    match kind {
                        FlaskKind::Life => shared.logs.info(format!(
                            "P2 自动喝血瓶 [{}] (采样值 {:.0}%，药效保护 {:.1}s)",
                            cfg.life_flask_button.short_name(),
                            val * 100.0,
                            flask_out.life_cooldown_rem
                        )),
                        FlaskKind::Mana => shared.logs.info(format!(
                            "P2 自动喝蓝瓶 [{}] (蓝量 {:.0}%，药效保护 {:.1}s)",
                            cfg.mana_flask_button.short_name(),
                            val * 100.0,
                            flask_out.mana_cooldown_rem
                        )),
                    }
                }
                snap.active_flask_label = flask_out.active_label;
                snap.life_flask_cooldown_rem = flask_out.life_cooldown_rem;
                snap.mana_flask_cooldown_rem = flask_out.mana_cooldown_rem;
                snap.life_flask_holding_recovery = flask_out.life_holding_recovery;
                snap.mana_flask_holding_recovery = flask_out.mana_holding_recovery;
                snap.life_flask_uses = flask_out.life_uses;
                snap.mana_flask_uses = flask_out.mana_uses;

                // Push immediately to ViGEmBus (<4ms latency on every physical press/override/sync/skill/flask)
                let sprint_hold = snap.sprint_active.then_some(cfg.sprint_button);
                let flask_hold = if sync_mod.active
                    || (skill_out.channeling_protected && skill_out.hold_lt)
                {
                    None
                } else {
                    flask_out.hold_button
                };
                let right_stick_override = sync_mod
                    .right_stick_override
                    .or(sync_out.radial_right_stick_override);
                let extra_buttons = sync_out.mirror_buttons | sync_mod.buttons;
                let connected = vigem.update(
                    snap.stick_x,
                    snap.stick_y,
                    right_stick_override,
                    physical,
                    sprint_hold,
                    skill_out.hold_button,
                    skill_out.hold_lt,
                    flask_hold,
                    extra_buttons,
                    sync_mod.lt,
                    sync_mod.rt,
                );

                hz_ticks += 1;
                let hz_elapsed = hz_timer.elapsed().as_secs_f32();
                if hz_elapsed >= 0.5 {
                    measured_hz = hz_ticks as f32 / hz_elapsed;
                    hz_ticks = 0;
                    hz_timer = Instant::now();
                }

                // Publish UI snapshot at ~62Hz (every 4th tick) to minimize lock traffic
                snapshot_counter = snapshot_counter.wrapping_add(1);
                if snapshot_counter % 4 == 0 {
                    snap.control_hz = measured_hz;
                    snap.vigem_connected = connected;
                    snap.vigem_status = vigem.status().to_string();
                    snap.p1_sync_mod_summary =
                        format_sync_modifier_summary(cfg.p1_sync_modifier_button, sync_mod);
                    *shared.control.write() = snap;
                }

                let spent = tick_start.elapsed();
                if spent < target_period {
                    thread::sleep(target_period - spent);
                }
            }

            vigem.reset_neutral();
            let mut ctrl = shared.control.write();
            ctrl.mode = ControlMode::Idle;
            ctrl.stick_x = 0;
            ctrl.stick_y = 0;
            ctrl.auto_x = 0;
            ctrl.auto_y = 0;
            ctrl.control_hz = 0.0;
            ctrl.sprint_active = false;
            ctrl.menu_sync_paused = false;
            ctrl.menu_sync_radial = false;
            ctrl.menu_sync_manual_grace_rem = 0.0;
            ctrl.p1_sync_mod_active = false;
            ctrl.p1_sync_mod_summary = None;
            ctrl.safe_zone_paused = false;
            ctrl.loading_paused = false;
            ctrl.active_skill_button = None;
            ctrl.support_armed = false;
            ctrl.support = Default::default();
            ctrl.active_flask_label = None;
            ctrl.life_flask_cooldown_rem = 0.0;
            ctrl.mana_flask_cooldown_rem = 0.0;
            ctrl.life_flask_holding_recovery = false;
            ctrl.mana_flask_holding_recovery = false;
        })
        .expect("spawn control thread")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{DetectionSource, PlayerEstimate};

    #[test]
    fn manual_override_takes_priority_and_decays_in_real_time() {
        let mut engine = ControlEngine::new();
        let cfg = AppConfig {
            override_threshold: 3000.0,
            override_cooldown_sec: 1.0,
            override_blend_sec: 0.4,
            ..Default::default()
        };
        let now = Instant::now();
        let mut vision = VisionSnapshot::default();
        vision.sequence = 1;
        vision.timestamp = now;
        vision.p1 = PlayerEstimate {
            pos: Some(Point2f::new(900.0, 500.0)),
            vel: Point2f::ZERO,
            conf: 0.9,
            source: DetectionSource::Onnx,
        };
        vision.p2 = PlayerEstimate {
            pos: Some(Point2f::new(400.0, 500.0)),
            vel: Point2f::ZERO,
            conf: 0.9,
            source: DetectionSource::Onnx,
        };

        // Player pushes physical stick left (-25000) while P1 is to the right
        let phy = PhysicalGamepadState {
            lx: -25000,
            ly: 0,
            ..Default::default()
        };
        let s1 = engine.tick(0.004, now, &cfg, &vision, Some(phy), None, false);
        assert_eq!(s1.mode, ControlMode::ManualOverride);
        assert_eq!(s1.stick_x, -25000);

        // Release stick and advance 0.8s -> inside blend window (remaining 0.2s < 0.4s)
        let neutral = PhysicalGamepadState::default();
        let mut s_blend = s1;
        for step in 1..=80 {
            let t = now + Duration::from_millis(step * 10);
            vision.timestamp = t;
            s_blend = engine.tick(0.01, t, &cfg, &vision, Some(neutral), None, false);
        }
        assert_eq!(s_blend.mode, ControlMode::Blending);

        // Advance another 0.3s -> back to full auto follow toward P1 (positive X)
        let mut s_auto = s_blend;
        for step in 81..=115 {
            let t = now + Duration::from_millis(step * 10);
            vision.timestamp = t;
            s_auto = engine.tick(0.01, t, &cfg, &vision, Some(neutral), None, false);
        }
        assert!(matches!(
            s_auto.mode,
            ControlMode::AutoFollowDirect | ControlMode::AutoFollowTrail
        ));
        assert!(s_auto.stick_x > 5000, "stick_x={}", s_auto.stick_x);
    }

    #[test]
    fn auto_sprint_engages_with_hysteresis_and_releases_on_approach_or_override() {
        let mut engine = ControlEngine::new();
        let cfg = AppConfig {
            follow_distance: 140.0,
            enable_auto_sprint: true,
            sprint_disable_in_combat: true,
            sprint_start_distance: 360.0,
            sprint_stop_distance: 220.0,
            override_threshold: 3000.0,
            ..Default::default()
        };
        let mut t = Instant::now();
        let mut vision = VisionSnapshot::default();
        vision.sequence = 1;
        vision.p1.pos = Some(Point2f::new(900.0, 500.0));
        vision.p2.pos = Some(Point2f::new(400.0, 500.0)); // dist = 500px >= 360px

        // Before 0.25s debounce, sprint must NOT engage yet
        for step in 1..=10 {
            t += Duration::from_millis(16);
            vision.timestamp = t;
            let s = engine.tick(0.016, t, &cfg, &vision, None, None, false);
            assert!(!s.sprint_active, "step {step} engaged too early");
        }

        // After >= 0.25s continuous far distance, sprint engages and holds!
        let mut engaged = false;
        for _ in 0..15 {
            t += Duration::from_millis(16);
            vision.timestamp = t;
            let s = engine.tick(0.016, t, &cfg, &vision, None, None, false);
            if s.sprint_active {
                engaged = true;
                break;
            }
        }
        assert!(engaged, "expected auto sprint to engage");

        // Closing into hysteresis band (dist = 260px, between 220 and 360): must KEEP holding!
        vision.p2.pos = Some(Point2f::new(640.0, 500.0));
        t += Duration::from_millis(16);
        vision.timestamp = t;
        let s_hold = engine.tick(0.016, t, &cfg, &vision, None, None, false);
        assert!(s_hold.sprint_active, "should keep sprinting above stop_distance");

        // Closing to <= 220px (dist = 200px): must RELEASE immediately for smooth deceleration!
        vision.p2.pos = Some(Point2f::new(700.0, 500.0));
        t += Duration::from_millis(16);
        vision.timestamp = t;
        let s_rel = engine.tick(0.016, t, &cfg, &vision, None, None, false);
        assert!(!s_rel.sprint_active, "should release sprint at <= stop_distance");

        // During cooldown, even jumping back to 500px must NOT immediately re-roll
        vision.p2.pos = Some(Point2f::new(400.0, 500.0));
        for _ in 0..20 {
            t += Duration::from_millis(16);
            vision.timestamp = t;
            let s_cd = engine.tick(0.016, t, &cfg, &vision, None, None, false);
            assert!(!s_cd.sprint_active, "must respect sprint release cooldown");
        }
    }

    #[test]
    fn continues_along_breadcrumbs_when_p1_briefly_clips_top_edge() {
        let mut engine = ControlEngine::new();
        let cfg = AppConfig {
            follow_distance: 140.0,
            use_pure_pursuit: true,
            ..Default::default()
        };
        let mut t = Instant::now();
        let mut vision = VisionSnapshot::default();
        vision.p2.pos = Some(Point2f::new(500.0, 600.0));

        // Record P1 moving north to top of screen
        for i in 0..5 {
            t += Duration::from_millis(33);
            vision.sequence += 1;
            vision.timestamp = t;
            vision.p1.pos = Some(Point2f::new(500.0, 420.0 - i as f32 * 80.0));
            let _ = engine.tick(0.033, t, &cfg, &vision, None, None, false);
        }

        // Now P1's label briefly disappears off the top edge (`None`) while P2 is still visible
        vision.p1.pos = None;
        let mut last = ControlSnapshot::default();
        for _ in 0..12 {
            t += Duration::from_millis(20);
            vision.timestamp = t;
            last = engine.tick(0.02, t, &cfg, &vision, None, None, false);
        }

        // P2 must keep steering NORTH (positive stick_y because gamepad Y is inverted from screen Y)
        assert_eq!(last.mode, ControlMode::AutoFollowTrail);
        assert!(last.stick_y > 8000, "expected north steering, stick_y={}", last.stick_y);
    }

    #[test]
    fn hysteresis_prevents_chattering_and_applies_combat_safe_standoff() {
        let mut engine = ControlEngine::new();
        let cfg = AppConfig {
            follow_distance: 140.0,
            combat_follow_distance_bonus: 90.0,
            use_pure_pursuit: false,
            enable_p1_stick_feedforward: false,
            ..Default::default()
        };
        let mut t = Instant::now();
        let mut vision = VisionSnapshot::default();
        vision.sequence = 1;
        vision.p2.pos = Some(Point2f::new(400.0, 500.0));
        // 152px is inside +28px start hysteresis -> stays cleanly Idle without jittering
        vision.p1.pos = Some(Point2f::new(552.0, 500.0));
        vision.timestamp = t;
        let s_idle = engine.tick(0.02, t, &cfg, &vision, None, None, false);
        assert_eq!(s_idle.mode, ControlMode::Idle);

        // Crosses 140 + 28 -> starts moving crisply (>= 0.52 floor)
        vision.p1.pos = Some(Point2f::new(580.0, 500.0));
        let mut s_move = s_idle;
        for _ in 0..15 {
            t += Duration::from_millis(20);
            vision.timestamp = t;
            s_move = engine.tick(0.02, t, &cfg, &vision, None, None, false);
        }
        assert_eq!(s_move.mode, ControlMode::AutoFollowDirect);
        assert!(s_move.stick_x > 14_000, "expected punchy >=52% walk floor, got {}", s_move.stick_x);

        // Once inside combat, effective follow distance rises to 230px -> 200px stops safely back
        vision.combat.state = CombatState::BossFight;
        vision.p1.pos = Some(Point2f::new(600.0, 500.0)); // 200px <= 230 - 12
        t += Duration::from_millis(20);
        vision.timestamp = t;
        let s_combat = engine.tick(0.02, t, &cfg, &vision, None, None, false);
        assert_eq!(s_combat.mode, ControlMode::Idle, "combat standoff should hold P2 safely back");
    }

    #[test]
    fn isometric_y_correction_steers_true_ground_heading() {
        let mut engine = ControlEngine::new();
        let cfg = AppConfig {
            follow_distance: 100.0,
            use_pure_pursuit: false,
            enable_p1_stick_feedforward: false,
            smooth_factor: 0.90,
            ..Default::default()
        };
        let mut t = Instant::now();
        let mut vision = VisionSnapshot::default();
        vision.sequence = 1;
        vision.p2.pos = Some(Point2f::new(500.0, 500.0));
        // Equal screen delta (+150, -150), which is steeper north in 2.5D ground space
        vision.p1.pos = Some(Point2f::new(650.0, 350.0));
        let mut last = ControlSnapshot::default();
        for _ in 0..20 {
            t += Duration::from_millis(20);
            vision.timestamp = t;
            last = engine.tick(0.02, t, &cfg, &vision, None, None, false);
        }
        assert!(
            (last.stick_y as f32) > (last.stick_x as f32) * 1.25,
            "expected Y-axis isometric boost, got x={}, y={}",
            last.stick_x,
            last.stick_y
        );
    }

    #[test]
    fn p1_stick_feedforward_starts_moving_in_sync_without_lag() {
        let mut engine = ControlEngine::new();
        let cfg = AppConfig {
            follow_distance: 140.0,
            use_pure_pursuit: false,
            enable_p1_stick_feedforward: true,
            ..Default::default()
        };
        let mut t = Instant::now();
        let mut vision = VisionSnapshot::default();
        vision.sequence = 1;
        // 115px apart (< 140px follow deadzone!) -> reactive-only would sit Idle
        vision.p2.pos = Some(Point2f::new(400.0, 500.0));
        vision.p1.pos = Some(Point2f::new(515.0, 500.0));
        // P1 pushes stick strongly right (away from P2)
        let p1_run_right = Some(PhysicalGamepadState {
            lx: 30_000,
            ly: 0,
            ..Default::default()
        });
        let mut last = ControlSnapshot::default();
        for _ in 0..10 {
            t += Duration::from_millis(20);
            vision.timestamp = t;
            last = engine.tick(0.02, t, &cfg, &vision, None, p1_run_right, false);
        }
        assert_eq!(last.mode, ControlMode::AutoFollowDirect);
        assert!(last.stick_x > 8_000, "P1 feed-forward should move P2 immediately, got {}", last.stick_x);
    }

    #[test]
    fn auto_sprint_blocks_during_combat_and_after_taking_damage() {
        let mut engine = ControlEngine::new();
        let cfg = AppConfig {
            follow_distance: 140.0,
            enable_auto_sprint: true,
            sprint_disable_in_combat: true,
            sprint_start_distance: 360.0,
            sprint_stop_distance: 220.0,
            ..Default::default()
        };
        let mut t = Instant::now();
        let mut vision = VisionSnapshot::default();
        vision.sequence = 1;
        vision.p1.pos = Some(Point2f::new(950.0, 500.0));
        vision.p2.pos = Some(Point2f::new(400.0, 500.0));
        vision.combat.state = CombatState::NormalCombat;

        // During combat: must NOT sprint even at 550px distance
        for _ in 0..25 {
            t += Duration::from_millis(20);
            vision.timestamp = t;
            let s = engine.tick(0.02, t, &cfg, &vision, None, None, false);
            assert!(!s.sprint_active, "must not sprint during combat (Heavy Stun risk)");
        }

        // Out of combat, right after HP drops 95% -> 85%: must hold off sprint during damage window
        vision.combat.state = CombatState::OutOfCombat;
        vision.p2_vitals.hud_visible = true;
        vision.p2_vitals.hp_ratio = Some(0.95);
        t += Duration::from_millis(20);
        vision.timestamp = t;
        let _ = engine.tick(0.02, t, &cfg, &vision, None, None, false);

        vision.p2_vitals.hp_ratio = Some(0.85);
        for _ in 0..25 {
            t += Duration::from_millis(20);
            vision.timestamp = t;
            let s = engine.tick(0.02, t, &cfg, &vision, None, None, false);
            assert!(!s.sprint_active, "must not sprint immediately after taking damage");
        }
    }

    #[test]
    fn stops_crisp_without_inertia_overshoot_and_turns_at_full_speed() {
        let mut engine = ControlEngine::new();
        let cfg = AppConfig {
            follow_distance: 140.0,
            smooth_factor: 0.55,
            use_pure_pursuit: false,
            enable_p1_stick_feedforward: false,
            ..Default::default()
        };
        let mut t = Instant::now();
        let mut vision = VisionSnapshot::default();
        vision.sequence = 1;
        vision.p2.pos = Some(Point2f::new(400.0, 500.0));
        vision.p1.pos = Some(Point2f::new(800.0, 500.0)); // 400px East

        // Ramp to full speed East
        let mut last = ControlSnapshot::default();
        for _ in 0..8 {
            t += Duration::from_millis(16);
            vision.timestamp = t;
            last = engine.tick(0.016, t, &cfg, &vision, None, None, false);
        }
        assert!(last.stick_x > 28_000, "should hit near-full speed quickly, got {}", last.stick_x);

        // Sudden 90-deg turn North -> magnitude must stay high (no Cartesian speed sag!)
        vision.p1.pos = Some(Point2f::new(400.0, 150.0));
        t += Duration::from_millis(16);
        vision.timestamp = t;
        let turn1 = engine.tick(0.016, t, &cfg, &vision, None, None, false);
        let turn_mag = ((turn1.stick_x as f32).powi(2) + (turn1.stick_y as f32).powi(2)).sqrt();
        assert!(turn_mag > 24_000.0, "90-deg turn must preserve run speed, got mag={turn_mag:.0}");

        // Arrive at P1 -> stick must release crisply within ~65ms (zero sluggish coasting!)
        vision.p1.pos = Some(Point2f::new(420.0, 500.0));
        let mut stopped = ControlSnapshot::default();
        for _ in 0..4 {
            t += Duration::from_millis(16);
            vision.timestamp = t;
            stopped = engine.tick(0.016, t, &cfg, &vision, None, None, false);
        }
        assert_eq!(stopped.mode, ControlMode::Idle);
        assert!(
            stopped.stick_x.abs() < 1500 && stopped.stick_y.abs() < 1500,
            "stop must be crisp without inertia coasting, got ({}, {})",
            stopped.stick_x,
            stopped.stick_y
        );
    }

    #[test]
    fn p1_hold_sprint_syncs_p2_sprint_immediately_without_waiting_for_far_distance() {
        let mut engine = ControlEngine::new();
        let cfg = AppConfig {
            follow_distance: 140.0,
            enable_auto_sprint: true,
            sprint_sync_with_p1: true,
            sprint_disable_in_combat: true,
            sprint_button: SprintButton::B,
            sprint_start_distance: 520.0, // very far distance threshold
            sprint_stop_distance: 220.0,
            ..Default::default()
        };
        let mut t = Instant::now();
        let mut vision = VisionSnapshot::default();
        vision.sequence = 1;
        // Only 180px apart (nowhere near 520px distance trigger!)
        vision.p2.pos = Some(Point2f::new(400.0, 500.0));
        vision.p1.pos = Some(Point2f::new(580.0, 500.0));

        // 1. Short 0.16s B dodge roll by P1 must NOT trigger P2 sprint!
        let p1_hold_b = Some(PhysicalGamepadState {
            lx: 30_000,
            ly: 0,
            buttons: SprintButton::B.button_mask(),
            ..Default::default()
        });
        for _ in 0..8 {
            t += Duration::from_millis(20);
            vision.timestamp = t;
            let s = engine.tick(0.02, t, &cfg, &vision, None, p1_hold_b, false);
            assert!(!s.sprint_active, "short dodge roll must NOT trigger synced sprint");
        }

        // 2. Continuing to hold B past 0.30s -> P2 immediately enters synced sprint!
        let mut synced = false;
        for _ in 0..12 {
            t += Duration::from_millis(20);
            vision.timestamp = t;
            let s = engine.tick(0.02, t, &cfg, &vision, None, p1_hold_b, false);
            if s.sprint_active {
                synced = true;
                break;
            }
        }
        assert!(synced, "P1 holding B >= 0.30s must immediately sync P2 into sprint");

        // 3. P1 releases B while P2 is close (180px <= 220px stop_dist) -> P2 immediately stops sprinting!
        let p1_release = Some(PhysicalGamepadState {
            lx: 20_000,
            ly: 0,
            buttons: 0,
            ..Default::default()
        });
        t += Duration::from_millis(20);
        vision.timestamp = t;
        let s_rel = engine.tick(0.02, t, &cfg, &vision, None, p1_release, false);
        assert!(!s_rel.sprint_active, "P2 should release sprint cleanly when P1 stops sprinting nearby");
    }

    #[test]
    fn occluded_p1_mirror_moves_p2_out_of_portal_and_hands_back_on_reacquire() {
        let mut engine = ControlEngine::new();
        let cfg = AppConfig {
            follow_distance: 140.0,
            use_pure_pursuit: false,
            enable_occluded_p1_mirror: true,
            occluded_mirror_safe_zone_only: false,
            smooth_factor: 0.75,
            ..Default::default()
        };
        let mut t = Instant::now();
        let mut vision = VisionSnapshot::default();
        vision.sequence = 1;
        vision.ui_panels.p1_globe_visible = true;
        vision.ui_panels.p2_globe_visible = true;
        // Characters hidden behind town portal / player nameplates
        vision.p1.pos = None;
        vision.p2.pos = None;

        let p1_move_ne = Some(PhysicalGamepadState {
            lx: 22_000,
            ly: 26_000,
            ..Default::default()
        });

        // 1. Within < 0.22s debounce window, remains Searching without immediate movement
        for step in 1..=8 {
            t += Duration::from_millis(20);
            vision.timestamp = t;
            let s = engine.tick(0.02, t, &cfg, &vision, None, p1_move_ne, true);
            assert_eq!(s.mode, ControlMode::Searching, "step {step} entered BlindMirror too early");
        }

        // 2. Past >= 0.22s, mirrors P1 left stick direction (+X, +Y up without Y inversion!)
        let mut s_mirror = ControlSnapshot::default();
        for _ in 0..10 {
            t += Duration::from_millis(20);
            vision.timestamp = t;
            s_mirror = engine.tick(0.02, t, &cfg, &vision, None, p1_move_ne, true);
        }
        assert_eq!(s_mirror.mode, ControlMode::BlindMirror);
        assert!(s_mirror.stick_x > 10_000, "expected +X mirror, got {}", s_mirror.stick_x);
        assert!(
            s_mirror.stick_y > 10_000,
            "expected +Y (north/up) mirror without Y-flip, got {}",
            s_mirror.stick_y
        );

        // 3. Releasing P1 stick crisply stops P2
        let p1_idle = Some(PhysicalGamepadState::default());
        let mut s_stop = ControlSnapshot::default();
        for _ in 0..5 {
            t += Duration::from_millis(20);
            vision.timestamp = t;
            s_stop = engine.tick(0.02, t, &cfg, &vision, None, p1_idle, true);
        }
        assert_eq!(s_stop.mode, ControlMode::Searching);
        assert!(s_stop.stick_x.abs() < 1500 && s_stop.stick_y.abs() < 1500);

        // 4. Once both characters are visible again, hands straight back to normal AutoFollowDirect
        vision.sequence += 1;
        vision.p2.pos = Some(Point2f::new(400.0, 500.0));
        vision.p1.pos = Some(Point2f::new(720.0, 500.0));
        t += Duration::from_millis(20);
        vision.timestamp = t;
        let s_back = engine.tick(0.02, t, &cfg, &vision, None, p1_move_ne, true);
        assert_eq!(s_back.mode, ControlMode::AutoFollowDirect);
    }

    #[test]
    fn occluded_p1_mirror_blocked_on_menus_world_map_and_respects_safe_zone_filter() {
        let mut engine = ControlEngine::new();
        let mut cfg = AppConfig {
            enable_occluded_p1_mirror: true,
            occluded_mirror_safe_zone_only: false,
            ..Default::default()
        };
        let mut t = Instant::now();
        let mut vision = VisionSnapshot::default();
        vision.sequence = 1;
        vision.p1.pos = None;
        vision.p2.pos = None;

        let p1_push = Some(PhysicalGamepadState {
            lx: 28_000,
            ly: 12_000,
            ..Default::default()
        });

        // Case A: World Map / Pause Modal / Loading screen (globes hidden) -> MUST NOT move P2!
        vision.ui_panels.p1_globe_visible = false;
        vision.ui_panels.p2_globe_visible = false;
        for _ in 0..20 {
            t += Duration::from_millis(20);
            vision.timestamp = t;
            let s = engine.tick(0.02, t, &cfg, &vision, None, p1_push, false);
            assert_eq!(s.mode, ControlMode::Searching);
            assert!(s.stick_x.abs() < 500 && s.stick_y.abs() < 500);
        }

        // Case B: P1 Inventory / NPC Vendor panel open -> MUST NOT move P2!
        vision.ui_panels.p1_globe_visible = true;
        vision.ui_panels.p2_globe_visible = true;
        vision.ui_panels.p1_panel_open = true;
        for _ in 0..10 {
            t += Duration::from_millis(20);
            vision.timestamp = t;
            let s = engine.tick(0.02, t, &cfg, &vision, None, p1_push, true);
            assert_eq!(s.mode, ControlMode::Searching);
            assert!(s.stick_x.abs() < 500 && s.stick_y.abs() < 500);
        }

        // Case C: `occluded_mirror_safe_zone_only = true` blocks combat maps, enables Town/Hideout
        vision.ui_panels.p1_panel_open = false;
        cfg.occluded_mirror_safe_zone_only = true;
        t += Duration::from_millis(20);
        vision.timestamp = t;
        let s_combat = engine.tick(0.02, t, &cfg, &vision, None, p1_push, false);
        assert_eq!(s_combat.mode, ControlMode::Searching);

        t += Duration::from_millis(20);
        vision.timestamp = t;
        let s_town = engine.tick(0.02, t, &cfg, &vision, None, p1_push, true);
        assert_eq!(s_town.mode, ControlMode::BlindMirror);
    }
}
