use crate::config::{AppConfig, FlaskButton};
use crate::state::{CombatState, ControlMode, P2VitalsSnapshot};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlaskKind {
    Life,
    Mana,
}

impl FlaskKind {
    pub fn short_label(self) -> &'static str {
        match self {
            Self::Life => "血瓶",
            Self::Mana => "蓝瓶",
        }
    }
}

/// Output of one 250Hz auto-flask tick.
#[derive(Debug, Clone, Copy, Default)]
pub struct AutoFlaskOutput {
    /// Virtual controller button currently held down for flask activation.
    pub hold_button: Option<FlaskButton>,
    /// Short HUD label when actively pressing a flask (`"血瓶"` / `"蓝瓶"`).
    pub active_label: Option<&'static str>,
    /// Emitted once on the rising edge of a drink press for optional concise logging.
    pub triggered_event: Option<(FlaskKind, f32)>,
    pub life_cooldown_rem: f32,
    pub mana_cooldown_rem: f32,
    /// True when the configured Life Flask duration elapsed, yet HP/ES is still visibly climbing.
    pub life_holding_recovery: bool,
    /// True when the configured Mana Flask duration elapsed, yet MP is still visibly climbing.
    pub mana_holding_recovery: bool,
    pub life_uses: u32,
    pub mana_uses: u32,
}

#[derive(Debug, Clone, Copy)]
struct ActiveFlaskPress {
    kind: FlaskKind,
    button: FlaskButton,
    remaining_sec: f32,
}

/// Zero-allocation 20Hz rolling window (~0.75s) for smooth recovery-slope & sudden-drop sensing.
///
/// Immune to 250Hz control vs 30-60Hz vision frame quantization while instantly detecting fresh hits.
#[derive(Debug, Clone)]
struct VitalTrendTracker {
    samples: [(f64, f32); 16],
    len: usize,
    head: usize,
    sample_accum: f32,
}

impl Default for VitalTrendTracker {
    fn default() -> Self {
        Self {
            samples: [(0.0, 1.0); 16],
            len: 0,
            head: 0,
            sample_accum: 0.0,
        }
    }
}

impl VitalTrendTracker {
    const SAMPLE_PERIOD_SEC: f32 = 0.05; // 20 Hz -> 16 slots span ~0.75s
    const MIN_SPAN_SEC: f64 = 0.30;
    const TARGET_SPAN_SEC: f64 = 0.50;
    const MAX_SPAN_SEC: f64 = 0.72;
    const PEAK_LOOKBACK_SEC: f64 = 0.30;
    const MIN_NET_GAIN: f32 = 0.020; // >= +2.0% over ~0.5s
    const MIN_RATE_PER_SEC: f32 = 0.040; // >= +4.0%/sec (above slow passive regen, catches 4-6s flasks)
    const MAX_DROP_FROM_PEAK: f32 = 0.015; // fresh hit >1.5% immediately cancels recovery hold

    fn clear(&mut self) {
        self.len = 0;
        self.head = 0;
        self.sample_accum = 0.0;
    }

    fn push(&mut self, clock_sec: f64, dt: f32, value: f32) {
        if self.len == 0 {
            self.samples[0] = (clock_sec, value);
            self.len = 1;
            self.head = 1;
            self.sample_accum = 0.0;
            return;
        }
        self.sample_accum += dt;
        if self.sample_accum >= Self::SAMPLE_PERIOD_SEC {
            self.sample_accum = (self.sample_accum - Self::SAMPLE_PERIOD_SEC)
                .min(Self::SAMPLE_PERIOD_SEC);
            self.samples[self.head] = (clock_sec, value);
            self.head = (self.head + 1) % self.samples.len();
            if self.len < self.samples.len() {
                self.len += 1;
            }
        }
    }

    /// Returns `true` when the vital has risen cleanly over the last ~0.5s AND has not just dipped
    /// from a recent peak (meaning a gradual flask recovery is actively filling the globe).
    fn is_actively_recovering(&self, clock_sec: f64, current: f32) -> bool {
        if self.len < 4 {
            return false;
        }
        let mut best_ref: Option<(f64, f32)> = None;
        let mut best_dist = f64::INFINITY;
        let mut recent_peak = current;

        for i in 0..self.len {
            let (t, v) = self.samples[i];
            let age = clock_sec - t;
            if age < 0.0 {
                continue;
            }
            if age <= Self::PEAK_LOOKBACK_SEC && v > recent_peak {
                recent_peak = v;
            }
            if (Self::MIN_SPAN_SEC..=Self::MAX_SPAN_SEC).contains(&age) {
                let dist = (age - Self::TARGET_SPAN_SEC).abs();
                if dist < best_dist {
                    best_dist = dist;
                    best_ref = Some((age, v));
                }
            }
        }

        let Some((age, ref_val)) = best_ref else {
            return false;
        };
        let net_gain = current - ref_val;
        let rate_per_sec = net_gain / (age as f32).max(0.25);
        let drop_from_peak = recent_peak - current;

        net_gain >= Self::MIN_NET_GAIN
            && rate_per_sec >= Self::MIN_RATE_PER_SEC
            && drop_from_peak <= Self::MAX_DROP_FROM_PEAK
    }
}

/// Humanized, duration-aware, safety-interlocked P2 Life & Mana auto-flask controller.
///
/// Faithfully models Path of Exile 2 flask recovery behavior:
/// - **Full Flask Duration Lock**: PoE 2 gradual flasks do not stack recovery rate; once a flask
///   is drunk, the engine strictly waits for the full configured flask duration (+ small positive
///   humanization jitter, never shorter than duration) before allowing a re-drink.
/// - **Smart Recovery-Tail Hold**: if `flask_wait_while_recovering` is enabled and the globe is
///   still visibly climbing (`>= +4%/s` without fresh damage) when the timer expires (e.g., a
///   longer-duration slow flask), defers re-drinking until recovery plateaus or hits a 3.5s grace cap.
/// - **Full-Globe Early-End Sync**: in PoE 2, standard flasks terminate when Life/Mana hits 100%;
///   holding `>= 96%` for `0.20s` clears the remaining duration lock so a sudden subsequent slam
///   gets an immediate response.
/// - **Opt-In Instant-Flask Emergency Bypass**: disabled by default so gradual flasks NEVER spam
///   at low HP. Only when explicitly enabled (`life_flask_emergency_bypass`), allows at most one
///   follow-up drink after `>= 1.2s` if HP is critically low AND not actively rising.
/// - **Safety Interlocks**: HUD stability gate (`>= 0.12s`), Town/Hideout & loading silence,
///   manual-override & menu-sync silence, Life-over-Mana priority.
#[derive(Debug, Clone)]
pub struct AutoFlaskEngine {
    clock_sec: f64,
    life_cd: f32,
    life_since_last: f32,
    life_full_streak: f32,
    life_ended_by_full: bool,
    life_trigger_value: f32,
    life_emergency_used: bool,
    life_holding_recovery: bool,
    mana_cd: f32,
    mana_since_last: f32,
    mana_full_streak: f32,
    mana_ended_by_full: bool,
    mana_holding_recovery: bool,
    inter_flask_gap: f32,
    life_low_streak: f32,
    mana_low_streak: f32,
    hp_trend: VitalTrendTracker,
    es_trend: VitalTrendTracker,
    mana_trend: VitalTrendTracker,
    active_press: Option<ActiveFlaskPress>,
    life_uses: u32,
    mana_uses: u32,
    rng_state: u32,
}

impl Default for AutoFlaskEngine {
    fn default() -> Self {
        let seed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| (d.subsec_nanos() ^ 0x517C_C1B7).max(1))
            .unwrap_or(0xCAFE_1337);
        Self::with_seed(seed)
    }
}

impl AutoFlaskEngine {
    const MIN_HUD_STABLE_SEC: f32 = 0.12;
    const NORMAL_DEBOUNCE_SEC: f32 = 0.08;
    const EMERGENCY_DEBOUNCE_SEC: f32 = 0.05;
    const EMERGENCY_MIN_INTERVAL_SEC: f32 = 1.20;
    const MAX_RECOVERY_TAIL_SEC: f32 = 3.50;
    const FULL_GLOBE_RATIO: f32 = 0.96;
    const FULL_GLOBE_CONFIRM_SEC: f32 = 0.20;
    const POST_FULL_MIN_LOCK_SEC: f32 = 0.35;

    pub fn with_seed(seed: u32) -> Self {
        Self {
            clock_sec: 0.0,
            life_cd: 0.0,
            life_since_last: 60.0,
            life_full_streak: 0.0,
            life_ended_by_full: true,
            life_trigger_value: 1.0,
            life_emergency_used: false,
            life_holding_recovery: false,
            mana_cd: 0.0,
            mana_since_last: 60.0,
            mana_full_streak: 0.0,
            mana_ended_by_full: true,
            mana_holding_recovery: false,
            inter_flask_gap: 0.0,
            life_low_streak: 0.0,
            mana_low_streak: 0.0,
            hp_trend: VitalTrendTracker::default(),
            es_trend: VitalTrendTracker::default(),
            mana_trend: VitalTrendTracker::default(),
            active_press: None,
            life_uses: 0,
            mana_uses: 0,
            rng_state: if seed == 0 { 0x1357_9BDF } else { seed },
        }
    }

    pub fn reset(&mut self) {
        self.life_cd = 0.0;
        self.life_since_last = 60.0;
        self.life_full_streak = 0.0;
        self.life_ended_by_full = true;
        self.life_trigger_value = 1.0;
        self.life_emergency_used = false;
        self.life_holding_recovery = false;
        self.mana_cd = 0.0;
        self.mana_since_last = 60.0;
        self.mana_full_streak = 0.0;
        self.mana_ended_by_full = true;
        self.mana_holding_recovery = false;
        self.inter_flask_gap = 0.0;
        self.life_low_streak = 0.0;
        self.mana_low_streak = 0.0;
        self.hp_trend.clear();
        self.es_trend.clear();
        self.mana_trend.clear();
        self.active_press = None;
    }

    #[allow(clippy::too_many_arguments)]
    pub fn tick(
        &mut self,
        dt: f32,
        cfg: &AppConfig,
        vitals: &P2VitalsSnapshot,
        combat_state: CombatState,
        control_mode: ControlMode,
        in_safe_zone: bool,
        is_loading: bool,
        menu_sync_paused: bool,
    ) -> AutoFlaskOutput {
        let dt = dt.clamp(0.001, 0.1);
        self.clock_sec += dt as f64;

        let life_base_dur = cfg.life_flask_cooldown_sec.clamp(1.0, 12.0);
        let mana_base_dur = cfg.mana_flask_cooldown_sec.clamp(1.0, 15.0);

        self.life_cd = (self.life_cd - dt).max(0.0).min(life_base_dur + 0.35);
        self.mana_cd = (self.mana_cd - dt).max(0.0).min(mana_base_dur + 0.35);
        self.inter_flask_gap = (self.inter_flask_gap - dt).max(0.0);
        self.life_since_last = (self.life_since_last + dt).min(60.0);
        self.mana_since_last = (self.mana_since_last + dt).min(60.0);
        self.life_holding_recovery = false;
        self.mana_holding_recovery = false;

        let hard_blocked = !cfg.enable_auto_flask
            || in_safe_zone
            || is_loading
            || menu_sync_paused
            || matches!(control_mode, ControlMode::ManualOverride)
            || (cfg.flask_only_in_combat && combat_state == CombatState::OutOfCombat);

        if hard_blocked {
            self.active_press = None;
            self.life_low_streak = 0.0;
            self.mana_low_streak = 0.0;
            self.life_full_streak = 0.0;
            self.mana_full_streak = 0.0;
            self.hp_trend.clear();
            self.es_trend.clear();
            self.mana_trend.clear();
            return self.build_output(None, None, None);
        }

        // Feed vital trends whenever P2's HUD is cleanly visible (even while holding a press)
        let hud_ready = vitals.hud_visible && vitals.visible_streak_sec >= Self::MIN_HUD_STABLE_SEC;
        let hp = vitals.hp_ratio.unwrap_or(1.0);
        let es = vitals.es_ratio.unwrap_or(1.0);
        let mana = vitals.mana_ratio.unwrap_or(1.0);

        if hud_ready {
            self.hp_trend.push(self.clock_sec, dt, hp);
            self.es_trend.push(self.clock_sec, dt, es);
            self.mana_trend.push(self.clock_sec, dt, mana);

            // PoE 2 native mechanic: standard flasks end immediately when Life/Mana hits 100%.
            // If globe stays >= 96% for 0.20s after drinking, clear the remaining duration lock
            // so a sudden follow-up boss slam receives immediate healing.
            if self.life_cd > Self::POST_FULL_MIN_LOCK_SEC && self.life_since_last >= 0.45 {
                let life_full = hp >= Self::FULL_GLOBE_RATIO
                    && (!cfg.life_flask_include_es
                        || !vitals.es_present
                        || es >= Self::FULL_GLOBE_RATIO);
                if life_full {
                    self.life_full_streak += dt;
                    if self.life_full_streak >= Self::FULL_GLOBE_CONFIRM_SEC {
                        self.life_cd = self.life_cd.min(Self::POST_FULL_MIN_LOCK_SEC);
                        self.life_ended_by_full = true;
                        self.life_emergency_used = false;
                    }
                } else {
                    self.life_full_streak = 0.0;
                }
            } else {
                self.life_full_streak = 0.0;
            }

            if self.mana_cd > Self::POST_FULL_MIN_LOCK_SEC && self.mana_since_last >= 0.45 {
                if mana >= Self::FULL_GLOBE_RATIO {
                    self.mana_full_streak += dt;
                    if self.mana_full_streak >= Self::FULL_GLOBE_CONFIRM_SEC {
                        self.mana_cd = self.mana_cd.min(Self::POST_FULL_MIN_LOCK_SEC);
                        self.mana_ended_by_full = true;
                    }
                } else {
                    self.mana_full_streak = 0.0;
                }
            } else {
                self.mana_full_streak = 0.0;
            }
        } else {
            self.life_full_streak = 0.0;
            self.mana_full_streak = 0.0;
            self.hp_trend.clear();
            self.es_trend.clear();
            self.mana_trend.clear();
        }

        // 1. Continue an active humanized flask button press (55–95 ms)
        if let Some(mut press) = self.active_press {
            if press.remaining_sec > dt {
                press.remaining_sec -= dt;
                self.active_press = Some(press);
                return self.build_output(
                    Some(press.button),
                    Some(press.kind.short_label()),
                    None,
                );
            }
            self.active_press = None;
            return self.build_output(None, None, None);
        }

        // 2. Require stable visible P2 HUD before evaluating thresholds
        if !hud_ready {
            self.life_low_streak = 0.0;
            self.mana_low_streak = 0.0;
            return self.build_output(None, None, None);
        }

        // 3. Evaluate Life Flask (always higher priority than Mana Flask)
        let life_thresh = cfg.life_flask_threshold.clamp(0.15, 0.95);
        let es_thresh = cfg.es_flask_threshold.clamp(0.10, 0.85);
        let critical_hp_thresh = (life_thresh * 0.50).max(0.22);

        let hp_low = hp <= life_thresh;
        let es_low = cfg.life_flask_include_es && vitals.es_present && es <= es_thresh;
        let life_need = cfg.enable_life_flask && (hp_low || es_low);

        let hp_rising = self.hp_trend.is_actively_recovering(self.clock_sec, hp);
        let es_rising = self.es_trend.is_actively_recovering(self.clock_sec, es);
        let life_rising = (hp_low && hp_rising) || (es_low && !hp_low && es_rising);

        // Smart recovery-tail hold: only applies right after we actually drank a flask (within
        // `life_base_dur + MAX_RECOVERY_TAIL_SEC`) so slow natural passive regen never blocks the
        // first drink or stalls indefinitely.
        let in_life_tail_window = !self.life_ended_by_full
            && self.life_since_last <= life_base_dur + Self::MAX_RECOVERY_TAIL_SEC;
        let life_hold_for_recovery = cfg.flask_wait_while_recovering
            && self.life_cd <= 0.0
            && life_need
            && in_life_tail_window
            && life_rising;
        self.life_holding_recovery = life_hold_for_recovery;

        // Opt-in Instant-Flask Emergency Bypass (OFF by default for PoE 2 gradual flasks).
        // Even when enabled, refuses to fire while HP is climbing or more than once per cycle.
        let life_emergency_ok = cfg.life_flask_emergency_bypass
            && cfg.enable_life_flask
            && hp <= critical_hp_thresh
            && !self.life_emergency_used
            && !hp_rising
            && self.life_since_last >= Self::EMERGENCY_MIN_INTERVAL_SEC
            && (hp <= self.life_trigger_value - 0.05 || self.life_since_last >= 1.80);

        if life_need && !life_hold_for_recovery {
            self.life_low_streak = (self.life_low_streak + dt).min(5.0);
        } else {
            self.life_low_streak = 0.0;
        }

        let life_debounce_ok = if life_emergency_ok {
            self.life_low_streak >= Self::EMERGENCY_DEBOUNCE_SEC
        } else {
            self.life_low_streak >= Self::NORMAL_DEBOUNCE_SEC
        };
        let life_ready = (self.life_cd <= 0.0 && !life_hold_for_recovery) || life_emergency_ok;

        if life_need && life_debounce_ok && life_ready && self.inter_flask_gap <= 0.0 {
            let was_emergency = self.life_cd > 0.0 && life_emergency_ok;
            let press_sec = self.rand_range(0.055, 0.095);
            // Strictly positive humanization jitter (+0.08..+0.30s): never undercut flask duration!
            let extra_jitter = self.rand_range(0.08, 0.30);
            self.life_cd = life_base_dur + extra_jitter;
            self.life_since_last = 0.0;
            self.life_full_streak = 0.0;
            self.life_ended_by_full = false;
            self.life_holding_recovery = false;
            self.life_emergency_used = was_emergency;
            let trigger_val = if hp_low { hp } else { es };
            self.life_trigger_value = trigger_val;
            self.inter_flask_gap = self.rand_range(0.22, 0.35);
            self.life_low_streak = 0.0;
            self.life_uses = self.life_uses.saturating_add(1);
            self.active_press = Some(ActiveFlaskPress {
                kind: FlaskKind::Life,
                button: cfg.life_flask_button,
                remaining_sec: press_sec,
            });
            return self.build_output(
                Some(cfg.life_flask_button),
                Some(FlaskKind::Life.short_label()),
                Some((FlaskKind::Life, trigger_val)),
            );
        }

        // 4. Evaluate Mana Flask
        let mana_thresh = cfg.mana_flask_threshold.clamp(0.08, 0.85);
        let mana_need = cfg.enable_mana_flask && mana <= mana_thresh;
        let mana_rising = self.mana_trend.is_actively_recovering(self.clock_sec, mana);
        let in_mana_tail_window = !self.mana_ended_by_full
            && self.mana_since_last <= mana_base_dur + Self::MAX_RECOVERY_TAIL_SEC;
        let mana_hold_for_recovery = cfg.flask_wait_while_recovering
            && self.mana_cd <= 0.0
            && mana_need
            && in_mana_tail_window
            && mana_rising;
        self.mana_holding_recovery = mana_hold_for_recovery;

        if mana_need && !mana_hold_for_recovery {
            self.mana_low_streak = (self.mana_low_streak + dt).min(5.0);
        } else {
            self.mana_low_streak = 0.0;
        }

        if mana_need
            && !mana_hold_for_recovery
            && self.mana_low_streak >= Self::NORMAL_DEBOUNCE_SEC
            && self.mana_cd <= 0.0
            && self.inter_flask_gap <= 0.0
        {
            let press_sec = self.rand_range(0.055, 0.095);
            let extra_jitter = self.rand_range(0.08, 0.30);
            self.mana_cd = mana_base_dur + extra_jitter;
            self.mana_since_last = 0.0;
            self.mana_full_streak = 0.0;
            self.mana_ended_by_full = false;
            self.mana_holding_recovery = false;
            self.inter_flask_gap = self.rand_range(0.22, 0.35);
            self.mana_low_streak = 0.0;
            self.mana_uses = self.mana_uses.saturating_add(1);
            self.active_press = Some(ActiveFlaskPress {
                kind: FlaskKind::Mana,
                button: cfg.mana_flask_button,
                remaining_sec: press_sec,
            });
            return self.build_output(
                Some(cfg.mana_flask_button),
                Some(FlaskKind::Mana.short_label()),
                Some((FlaskKind::Mana, mana)),
            );
        }

        self.build_output(None, None, None)
    }

    fn build_output(
        &self,
        hold_button: Option<FlaskButton>,
        active_label: Option<&'static str>,
        triggered_event: Option<(FlaskKind, f32)>,
    ) -> AutoFlaskOutput {
        AutoFlaskOutput {
            hold_button,
            active_label,
            triggered_event,
            life_cooldown_rem: self.life_cd,
            mana_cooldown_rem: self.mana_cd,
            life_holding_recovery: self.life_holding_recovery,
            mana_holding_recovery: self.mana_holding_recovery,
            life_uses: self.life_uses,
            mana_uses: self.mana_uses,
        }
    }

    fn next_unit_f32(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng_state = x;
        (x & 0x00FF_FFFF) as f32 / 16_777_215.0
    }

    fn rand_range(&mut self, min: f32, max: f32) -> f32 {
        min + (max - min) * self.next_unit_f32()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stable_vitals(hp: f32, es: f32, mana: f32) -> P2VitalsSnapshot {
        P2VitalsSnapshot {
            hud_visible: true,
            visible_streak_sec: 1.0,
            hp_ratio: Some(hp),
            es_ratio: Some(es),
            mana_ratio: Some(mana),
            es_present: true,
            globe_cx: 1000.0,
            globe_cy: 600.0,
            globe_radius: 60.0,
        }
    }

    #[test]
    fn respects_full_flask_duration_even_at_very_low_hp_by_default() {
        let mut eng = AutoFlaskEngine::with_seed(42);
        let cfg = AppConfig {
            enable_auto_flask: true,
            enable_life_flask: true,
            life_flask_button: FlaskButton::DPadLeft,
            life_flask_threshold: 0.65,
            life_flask_cooldown_sec: 3.8,
            life_flask_emergency_bypass: false,
            flask_wait_while_recovering: true,
            ..Default::default()
        };

        // P2 drops sharply to 20% HP -> must debounce briefly then drink exactly ONCE
        let crit = stable_vitals(0.20, 0.0, 0.90);
        let o1 = eng.tick(
            0.02,
            &cfg,
            &crit,
            CombatState::NormalCombat,
            ControlMode::AutoFollowDirect,
            false,
            false,
            false,
        );
        assert!(o1.hold_button.is_none());

        let mut drank_first = false;
        for _ in 0..8 {
            let o = eng.tick(
                0.02,
                &cfg,
                &crit,
                CombatState::NormalCombat,
                ControlMode::AutoFollowDirect,
                false,
                false,
                false,
            );
            if o.triggered_event.is_some() {
                drank_first = true;
                assert_eq!(o.life_uses, 1);
                assert!(
                    o.life_cooldown_rem >= 3.8,
                    "jitter must never undercut configured flask duration"
                );
                break;
            }
        }
        assert!(drank_first);

        // Over the next 3.6 seconds, HP recovers slowly from 20% -> 42% (still well below 65%
        // and initially below 35%). Must NEVER spam a second charge!
        for step in 0..180 {
            let hp = 0.20 + (step as f32 / 180.0) * 0.22;
            let v = stable_vitals(hp, 0.0, 0.90);
            let o = eng.tick(
                0.02,
                &cfg,
                &v,
                CombatState::NormalCombat,
                ControlMode::AutoFollowDirect,
                false,
                false,
                false,
            );
            assert!(
                o.triggered_event.is_none(),
                "must NOT re-drink during active 3.8s flask recovery (step={step}, hp={hp:.2})"
            );
        }
        assert_eq!(eng.life_uses, 1);
    }

    #[test]
    fn holds_off_redrinking_while_slow_flask_is_still_actively_recovering_then_drinks_on_plateau() {
        let mut eng = AutoFlaskEngine::with_seed(11);
        let cfg = AppConfig {
            enable_auto_flask: true,
            enable_life_flask: true,
            life_flask_button: FlaskButton::DPadLeft,
            life_flask_threshold: 0.65,
            life_flask_cooldown_sec: 3.0,
            flask_wait_while_recovering: true,
            life_flask_emergency_bypass: false,
            ..Default::default()
        };

        // Trigger Flask #1 at 25% HP
        let low = stable_vitals(0.25, 0.0, 0.90);
        for _ in 0..10 {
            let o = eng.tick(
                0.02,
                &cfg,
                &low,
                CombatState::NormalCombat,
                ControlMode::AutoFollowDirect,
                false,
                false,
                false,
            );
            if o.triggered_event.is_some() {
                break;
            }
        }
        assert_eq!(eng.life_uses, 1);

        // Simulate a 4.5s slow flask (+8%/sec: 25% -> 57% over 4.0s).
        // Even past the 3.0s timer (~3.3s..4.0s), HP is still climbing so engine MUST hold off!
        let mut saw_recovery_hold = false;
        for step in 0..200 {
            let hp = 0.25 + (step as f32 * 0.02) * 0.08;
            let v = stable_vitals(hp, 0.0, 0.90);
            let o = eng.tick(
                0.02,
                &cfg,
                &v,
                CombatState::NormalCombat,
                ControlMode::AutoFollowDirect,
                false,
                false,
                false,
            );
            assert!(
                o.triggered_event.is_none(),
                "should defer while HP is still visibly rising (step={step}, hp={hp:.2})"
            );
            if o.life_holding_recovery {
                saw_recovery_hold = true;
            }
        }
        assert!(
            saw_recovery_hold,
            "expected smart recovery-tail hold to engage past timer while HP still rising"
        );
        assert_eq!(eng.life_uses, 1);

        // Now the flask finishes and HP plateaus at 57% (still below 65%) -> must drink Flask #2!
        let plateau = stable_vitals(0.57, 0.0, 0.90);
        let mut drank_second = false;
        for _ in 0..45 {
            let o = eng.tick(
                0.02,
                &cfg,
                &plateau,
                CombatState::NormalCombat,
                ControlMode::AutoFollowDirect,
                false,
                false,
                false,
            );
            if o.triggered_event.is_some() {
                drank_second = true;
                assert_eq!(o.life_uses, 2);
                break;
            }
        }
        assert!(
            drank_second,
            "should cleanly drink Flask #2 once slow recovery plateaus below threshold"
        );
    }

    #[test]
    fn cancels_recovery_hold_immediately_on_fresh_damage() {
        let mut eng = AutoFlaskEngine::with_seed(23);
        let cfg = AppConfig {
            enable_auto_flask: true,
            enable_life_flask: true,
            life_flask_threshold: 0.65,
            life_flask_cooldown_sec: 2.0,
            flask_wait_while_recovering: true,
            ..Default::default()
        };

        // Drink Flask #1 at 30%
        let low = stable_vitals(0.30, 0.0, 0.90);
        for _ in 0..10 {
            let o = eng.tick(
                0.02,
                &cfg,
                &low,
                CombatState::NormalCombat,
                ControlMode::AutoFollowDirect,
                false,
                false,
                false,
            );
            if o.triggered_event.is_some() {
                break;
            }
        }
        assert_eq!(eng.life_uses, 1);

        // Climb steadily past the 2.0s timer (2.6s total, 30% -> 51%) -> holding recovery
        for step in 0..130 {
            let hp = 0.30 + (step as f32 * 0.02) * 0.08;
            let v = stable_vitals(hp, 0.0, 0.90);
            let _ = eng.tick(
                0.02,
                &cfg,
                &v,
                CombatState::NormalCombat,
                ControlMode::AutoFollowDirect,
                false,
                false,
                false,
            );
        }
        assert_eq!(eng.life_uses, 1);

        // Fresh mob hit drops HP from 51% -> 45% -> must break recovery hold and drink!
        let hit = stable_vitals(0.45, 0.0, 0.90);
        let mut redrank = false;
        for _ in 0..12 {
            let o = eng.tick(
                0.02,
                &cfg,
                &hit,
                CombatState::NormalCombat,
                ControlMode::AutoFollowDirect,
                false,
                false,
                false,
            );
            if o.triggered_event.is_some() {
                redrank = true;
                break;
            }
        }
        assert!(redrank, "fresh damage dip should cancel recovery hold immediately");
    }

    #[test]
    fn full_globe_ends_flask_lock_early_like_poe2_mechanics() {
        let mut eng = AutoFlaskEngine::with_seed(31);
        let cfg = AppConfig {
            enable_auto_flask: true,
            enable_life_flask: true,
            life_flask_threshold: 0.65,
            life_flask_cooldown_sec: 5.0,
            flask_wait_while_recovering: true,
            ..Default::default()
        };

        // Mild scratch to 58% -> drink Flask #1 (5.0s lock)
        let scratched = stable_vitals(0.58, 0.0, 0.90);
        for _ in 0..10 {
            let o = eng.tick(
                0.02,
                &cfg,
                &scratched,
                CombatState::NormalCombat,
                ControlMode::AutoFollowDirect,
                false,
                false,
                false,
            );
            if o.triggered_event.is_some() {
                break;
            }
        }
        assert_eq!(eng.life_uses, 1);

        // Reach 100% full HP at t = 0.6s and stay full until t = 1.4s -> PoE 2 ends the flask!
        for step in 0..70 {
            let hp = (0.58 + step as f32 * 0.02).min(1.0);
            let v = stable_vitals(hp, 0.0, 0.90);
            let _ = eng.tick(
                0.02,
                &cfg,
                &v,
                CombatState::NormalCombat,
                ControlMode::AutoFollowDirect,
                false,
                false,
                false,
            );
        }

        // Now boss slams P2 down to 35% at t = 1.4s (long before 5.0s) -> must drink cleanly!
        let slam = stable_vitals(0.35, 0.0, 0.90);
        let mut responded = false;
        for _ in 0..30 {
            let o = eng.tick(
                0.02,
                &cfg,
                &slam,
                CombatState::BossFight,
                ControlMode::AutoFollowDirect,
                false,
                false,
                false,
            );
            if o.triggered_event.is_some() {
                responded = true;
                assert_eq!(o.life_uses, 2);
                break;
            }
        }
        assert!(
            responded,
            "reaching full HP should clear stale flask lock so a later hit heals promptly"
        );
    }

    #[test]
    fn opt_in_emergency_bypass_waits_if_rising_but_triggers_if_collapsing() {
        let mut eng = AutoFlaskEngine::with_seed(55);
        let cfg = AppConfig {
            enable_auto_flask: true,
            enable_life_flask: true,
            life_flask_threshold: 0.65,
            life_flask_cooldown_sec: 4.5,
            life_flask_emergency_bypass: true,
            ..Default::default()
        };

        // Drink Flask #1 at 26% HP
        let init = stable_vitals(0.26, 0.0, 0.90);
        for _ in 0..10 {
            let o = eng.tick(
                0.02,
                &cfg,
                &init,
                CombatState::BossFight,
                ControlMode::AutoFollowDirect,
                false,
                false,
                false,
            );
            if o.triggered_event.is_some() {
                break;
            }
        }
        assert_eq!(eng.life_uses, 1);

        // Even with emergency bypass ON, while HP is steadily rising (26% -> 34% over 1.3s),
        // it must NOT waste a second charge!
        for step in 0..65 {
            let hp = 0.26 + (step as f32 * 0.02) * 0.06;
            let v = stable_vitals(hp, 0.0, 0.90);
            let o = eng.tick(
                0.02,
                &cfg,
                &v,
                CombatState::BossFight,
                ControlMode::AutoFollowDirect,
                false,
                false,
                false,
            );
            assert!(
                o.triggered_event.is_none(),
                "opt-in emergency bypass must still stay quiet while HP is rising"
            );
        }

        // Now P2 takes a brutal follow-up hit down to 15% (< 26% - 5% and <= critical) -> triggers once!
        let collapse = stable_vitals(0.15, 0.0, 0.90);
        let mut fired = false;
        for _ in 0..10 {
            let o = eng.tick(
                0.02,
                &cfg,
                &collapse,
                CombatState::BossFight,
                ControlMode::AutoFollowDirect,
                false,
                false,
                false,
            );
            if o.triggered_event.is_some() {
                fired = true;
                assert_eq!(o.life_uses, 2);
                break;
            }
        }
        assert!(fired, "collapsing HP with opt-in instant-flask bypass should fire once");

        // Must NOT fire a 3rd charge again inside the same cycle even at 12% HP
        let worse = stable_vitals(0.12, 0.0, 0.90);
        for _ in 0..100 {
            let o = eng.tick(
                0.02,
                &cfg,
                &worse,
                CombatState::BossFight,
                ControlMode::AutoFollowDirect,
                false,
                false,
                false,
            );
            assert!(
                o.triggered_event.is_none(),
                "must cap emergency bypass to 1 per cycle to prevent charge drain"
            );
        }
    }

    #[test]
    fn prioritizes_life_over_mana_and_drinks_mana_after_inter_flask_gap() {
        let mut eng = AutoFlaskEngine::with_seed(99);
        let cfg = AppConfig {
            enable_auto_flask: true,
            enable_life_flask: true,
            enable_mana_flask: true,
            life_flask_button: FlaskButton::DPadLeft,
            mana_flask_button: FlaskButton::DPadRight,
            life_flask_threshold: 0.65,
            mana_flask_threshold: 0.40,
            ..Default::default()
        };

        let both_low = stable_vitals(0.50, 0.0, 0.25);
        let mut first_btn = None;
        for _ in 0..10 {
            let o = eng.tick(
                0.02,
                &cfg,
                &both_low,
                CombatState::NormalCombat,
                ControlMode::AutoFollowDirect,
                false,
                false,
                false,
            );
            if o.hold_button.is_some() {
                first_btn = o.hold_button;
                break;
            }
        }
        assert_eq!(
            first_btn,
            Some(FlaskButton::DPadLeft),
            "Life must take priority over Mana"
        );

        let mut mana_fired = false;
        for _ in 0..40 {
            let o = eng.tick(
                0.02,
                &cfg,
                &both_low,
                CombatState::NormalCombat,
                ControlMode::AutoFollowDirect,
                false,
                false,
                false,
            );
            if o.hold_button == Some(FlaskButton::DPadRight) {
                mana_fired = true;
                assert_eq!(o.active_label, Some("蓝瓶"));
                break;
            }
        }
        assert!(mana_fired, "Mana Flask should fire after Life Flask + gap");
    }

    #[test]
    fn stays_silent_in_safe_zone_loading_menu_override_or_occluded_hud() {
        let mut eng = AutoFlaskEngine::with_seed(7);
        let cfg = AppConfig {
            enable_auto_flask: true,
            enable_life_flask: true,
            enable_mana_flask: true,
            ..Default::default()
        };

        let low = stable_vitals(0.20, 0.0, 0.10);
        let occluded = P2VitalsSnapshot {
            hud_visible: false,
            visible_streak_sec: 0.0,
            hp_ratio: None,
            es_ratio: None,
            mana_ratio: None,
            ..Default::default()
        };

        let cases = [
            (&low, ControlMode::AutoFollowDirect, true, false, false),
            (&low, ControlMode::AutoFollowDirect, false, true, false),
            (&low, ControlMode::AutoFollowDirect, false, false, true),
            (&low, ControlMode::ManualOverride, false, false, false),
            (&occluded, ControlMode::AutoFollowDirect, false, false, false),
        ];
        for (vitals, mode, safe, load, menu) in cases {
            for _ in 0..15 {
                let o = eng.tick(0.02, &cfg, vitals, CombatState::BossFight, mode, safe, load, menu);
                assert!(o.hold_button.is_none());
            }
        }
    }

    #[test]
    fn supports_optional_eternal_youth_es_trigger_for_life_flask() {
        let mut eng = AutoFlaskEngine::with_seed(17);
        let mut cfg = AppConfig {
            enable_auto_flask: true,
            enable_life_flask: true,
            life_flask_threshold: 0.65,
            life_flask_include_es: false,
            es_flask_threshold: 0.40,
            ..Default::default()
        };

        let low_es = stable_vitals(1.0, 0.20, 1.0);
        for _ in 0..12 {
            let o = eng.tick(
                0.02,
                &cfg,
                &low_es,
                CombatState::NormalCombat,
                ControlMode::AutoFollowDirect,
                false,
                false,
                false,
            );
            assert!(
                o.hold_button.is_none(),
                "normal builds must not waste Life Flask at 100% HP"
            );
        }

        cfg.life_flask_include_es = true;
        let mut fired = false;
        for _ in 0..12 {
            let o = eng.tick(
                0.02,
                &cfg,
                &low_es,
                CombatState::NormalCombat,
                ControlMode::AutoFollowDirect,
                false,
                false,
                false,
            );
            if o.hold_button == Some(FlaskButton::DPadLeft) {
                fired = true;
                break;
            }
        }
        assert!(
            fired,
            "Eternal Youth ES trigger should fire Life Flask when ES is low"
        );
    }
}
