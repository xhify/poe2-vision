pub mod breadcrumb;
pub mod gamepad_input;
pub mod hidhide;
pub mod vigem_output;

use crate::config::AppConfig;
use crate::control::breadcrumb::{BreadcrumbTrail, StuckRecovery};
use crate::control::gamepad_input::{PhysicalGamepadState, read_xinput_state};
use crate::control::vigem_output::VirtualGamepad;
use crate::state::{ControlMode, ControlSnapshot, Point2f, SharedState, VisionSnapshot};
use parking_lot::RwLock;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const MAX_STICK: f32 = 32767.0;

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
    }

    /// Execute one control tick at `dt` seconds (~0.004s for 250Hz).
    pub fn tick(
        &mut self,
        dt: f32,
        now: Instant,
        cfg: &AppConfig,
        vision: &VisionSnapshot,
        physical: Option<PhysicalGamepadState>,
    ) -> ControlSnapshot {
        let dt = dt.clamp(0.001, 0.1);

        // 1. Sync new vision observation into BreadcrumbTrail (only once per new vision frame)
        if vision.sequence != self.last_vision_seq && vision.sequence > 0 {
            self.last_vision_seq = vision.sequence;
            self.trail.compensate_camera(vision.camera_delta);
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

        if vision_fresh {
            if let (Some(p1_raw), Some(p2_raw)) = (vision.p1.pos, vision.p2.pos) {
                // Extrapolate smoothly between vision updates using Kalman velocity
                let extrap = vision_age.min(0.12);
                let p1 = Point2f::new(
                    p1_raw.x + vision.p1.vel.x * extrap,
                    p1_raw.y + vision.p1.vel.y * extrap,
                );
                let p2 = Point2f::new(
                    p2_raw.x + vision.p2.vel.x * extrap,
                    p2_raw.y + vision.p2.vel.y * extrap,
                );

                // Velocity lead target for P1
                let lead_dt = cfg.lead_seconds.clamp(0.0, 0.25);
                let aim_p1 = Point2f::new(
                    p1.x + vision.p1.vel.x * lead_dt,
                    p1.y + vision.p1.vel.y * lead_dt,
                );

                let dist_to_p1 = p2.distance_to(p1);
                p1_p2_dist = Some(dist_to_p1);

                self.trail
                    .prune_reached(p2, (cfg.breadcrumb_spacing * 1.35).max(40.0));

                if dist_to_p1 > cfg.follow_distance {
                    let (steer_target, used_trail) = if cfg.use_pure_pursuit {
                        self.trail
                            .pure_pursuit_target(aim_p1, p2, cfg.lookahead_distance)
                    } else {
                        (aim_p1, false)
                    };
                    lookahead_pt = Some(steer_target);

                    let dx = steer_target.x - p2.x;
                    let dy = steer_target.y - p2.y;
                    let steer_dist = (dx * dx + dy * dy).sqrt().max(1e-3);
                    let mut nx = dx / steer_dist;
                    let mut ny = dy / steer_dist;

                    let ramp = cfg.ramp_distance.max(40.0);
                    let speed_ratio = ((dist_to_p1 - cfg.follow_distance) / ramp).clamp(0.18, 1.0);

                    let (adj_nx, adj_ny, recovering) = self.stuck.apply(
                        nx,
                        ny,
                        speed_ratio,
                        dist_to_p1,
                        cfg.follow_distance,
                        dt,
                        cfg.enable_stuck_recovery && !override_active,
                    );
                    nx = adj_nx;
                    ny = adj_ny;

                    let speed = MAX_STICK * speed_ratio;
                    target_x = nx * speed;
                    target_y = -ny * speed; // Gamepad Y axis is inverted relative to screen Y

                    auto_mode = if recovering {
                        ControlMode::StuckRecovery
                    } else if used_trail {
                        ControlMode::AutoFollowTrail
                    } else {
                        ControlMode::AutoFollowDirect
                    };
                } else {
                    self.stuck.reset();
                    auto_mode = ControlMode::Idle;
                }
            }
        }

        // Frame-rate independent exponential smoothing (calibrated so smooth_factor=0.18 matches 30Hz feel)
        let alpha = 1.0 - (1.0 - cfg.smooth_factor.clamp(0.02, 0.95)).powf(dt * 30.0);
        self.curr_x += (target_x - self.curr_x) * alpha;
        self.curr_y += (target_y - self.curr_y) * alpha;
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

        // 5. Auto-mode slew-rate limiting (bypassed on active manual override for zero lag)
        if !override_active || blending {
            let max_delta = (160_000.0 * dt).max(600.0) as i32;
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
) -> JoinHandle<()> {
    thread::Builder::new()
        .name("poe2-control-250hz".to_string())
        .spawn(move || {
            let mut vigem = VirtualGamepad::new(shared.logs.clone());
            let mut engine = ControlEngine::new();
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

                let cfg = config.read().clone();
                let vision = shared.vision.read().clone();
                let physical = read_xinput_state(cfg.controller_index);

                let mut snap = engine.tick(dt, tick_start, &cfg, &vision, physical);

                // Push immediately to ViGEmBus (<4ms latency on every physical press/override)
                let connected = vigem.update(snap.stick_x, snap.stick_y, physical);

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
        let s1 = engine.tick(0.004, now, &cfg, &vision, Some(phy));
        assert_eq!(s1.mode, ControlMode::ManualOverride);
        assert_eq!(s1.stick_x, -25000);

        // Release stick and advance 0.8s -> inside blend window (remaining 0.2s < 0.4s)
        let neutral = PhysicalGamepadState::default();
        let mut s_blend = s1;
        for step in 1..=80 {
            let t = now + Duration::from_millis(step * 10);
            vision.timestamp = t;
            s_blend = engine.tick(0.01, t, &cfg, &vision, Some(neutral));
        }
        assert_eq!(s_blend.mode, ControlMode::Blending);

        // Advance another 0.3s -> back to full auto follow toward P1 (positive X)
        let mut s_auto = s_blend;
        for step in 81..=115 {
            let t = now + Duration::from_millis(step * 10);
            vision.timestamp = t;
            s_auto = engine.tick(0.01, t, &cfg, &vision, Some(neutral));
        }
        assert!(matches!(
            s_auto.mode,
            ControlMode::AutoFollowDirect | ControlMode::AutoFollowTrail
        ));
        assert!(s_auto.stick_x > 5000, "stick_x={}", s_auto.stick_x);
    }
}
