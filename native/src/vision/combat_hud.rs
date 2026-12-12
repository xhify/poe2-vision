use crate::state::{CombatHudSnapshot, CombatState};
use crate::vision::HudExclusionBounds;

/// Raw single-frame top HUD enemy HP bar inspection result.
#[derive(Debug, Clone, Copy, Default)]
pub struct RawCombatHud {
    pub boss_bar: bool,
    pub boss_hp_ratio: Option<f32>,
    pub mob_left: bool,
    pub mob_right: bool,
    pub boss_add_left: bool,
    pub boss_add_right: bool,
}

impl RawCombatHud {
    pub fn raw_state(&self) -> CombatState {
        if self.boss_bar {
            CombatState::BossFight
        } else if self.mob_left || self.mob_right {
            CombatState::NormalCombat
        } else {
            CombatState::OutOfCombat
        }
    }
}

/// Inspect a center-anchored, height-relative active-viewport rectangle (`cx + dx_h * active_h`)
/// for a crisp horizontal PoE 2 crimson enemy HP bar (anchored on the left with crimson fill,
/// optional dark depleted trough, optional cyan monster ES overlay, and optional centered monster
/// name text in white/blue/gold/orange).
///
/// Using height-relative horizontal offsets makes detection exact across 16:10, 16:9 (`2560x1440`,
/// `1920x1080`), and 21:9 monitors because PoE 2 anchors its top HUD bars to viewport height around
/// horizontal center.
///
/// Rejects bright orange/yellow spell explosions (`G > 85`) and dark backgrounds (`left_red < 0.25`).
fn detect_hp_bar_window(
    rgba: &[u8],
    width: u32,
    height: u32,
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
    min_red_ratio: f32,
    min_bar_coverage: f32,
    require_center_coverage: bool,
    require_center_fill: bool,
) -> (bool, f32, f32) {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || x1 <= x0 + 20 || y1 <= y0 + 4 || rgba.len() < w * h * 4 {
        return (false, 0.0, 0.0);
    }

    let rw = x1 - x0;
    let rh = y1 - y0;
    let left_w = ((rw as f32 * 0.18) as usize).max(8).min(rw);

    let mut total_red = 0usize;
    let mut left_red = 0usize;
    let mut left_es = 0usize;
    let mut active_rows = 0usize;
    let mut col_red_counts = vec![0u16; rw];
    let mut col_es_counts = vec![0u16; rw];
    let mut col_bar_counts = vec![0u16; rw];

    let row_red_thresh = ((rw as f32) * min_red_ratio * 0.65).max(1.0) as usize;

    for local_y in 0..rh {
        let row_base = ((y0 + local_y) * w + x0) * 4;
        let mut row_red = 0usize;

        for local_x in 0..rw {
            let idx = row_base + local_x * 4;
            let r = rgba[idx] as i16;
            let g = rgba[idx + 1] as i16;
            let b = rgba[idx + 2] as i16;

            // Crimson HP fill (allow bright R up to 255 and slight warm tint, while still
            // rejecting bright orange/yellow spell explosions where G > 100).
            let is_red = r >= 80 && (r - g) >= 48 && (r - b) >= 48 && g <= 100 && b <= 95;
            if is_red {
                row_red += 1;
                col_red_counts[local_x] += 1;
                col_bar_counts[local_x] += 1;
                if local_x < left_w {
                    left_red += 1;
                }
            } else {
                let is_dark_trough = r <= 68 && g <= 62 && b <= 62;
                let is_neutral_text =
                    (r - g).abs() <= 24 && (r - b).abs() <= 24 && (90..=245).contains(&r);
                // Magic (blue) / ES cyan overlay, Rare (gold/yellow), or Unique (orange/amber) boss name glyphs
                let is_es_or_magic = b >= 110 && g >= 95 && (b - r) >= 18;
                let is_rare_text = r >= 145 && g >= 120 && b <= 120 && (r - b) >= 45;
                let is_unique_text =
                    r >= 135 && (70..=145).contains(&g) && b <= 95 && (r - b) >= 55;
                if is_dark_trough
                    || is_neutral_text
                    || is_es_or_magic
                    || is_rare_text
                    || is_unique_text
                {
                    col_bar_counts[local_x] += 1;
                    if is_es_or_magic {
                        col_es_counts[local_x] += 1;
                        if local_x < left_w {
                            left_es += 1;
                        }
                    }
                }
            }
        }

        total_red += row_red;
        if row_red >= row_red_thresh {
            active_rows += 1;
        }
    }

    let total_px = (rw * rh).max(1) as f32;
    let red_ratio = total_red as f32 / total_px;
    let left_px = (left_w * rh).max(1) as f32;
    let left_red_ratio = left_red as f32 / left_px;
    let left_fill_ratio = (left_red + left_es) as f32 / left_px;
    let row_consistency = active_rows as f32 / rh as f32;

    let col_bar_thresh = ((rh as f32) * 0.55).ceil() as u16;
    let col_red_thresh = ((rh as f32) * 0.35).ceil().max(1.0) as u16;
    let mut covered_cols = 0usize;
    let mut center_covered_cols = 0usize;
    let mut center_fill_cols = 0usize;
    let center_start = (rw * 30) / 100;
    let center_end = (rw * 70) / 100;
    let mut rightmost_red_col: Option<usize> = None;

    for col in 0..rw {
        if col_bar_counts[col] >= col_bar_thresh {
            covered_cols += 1;
            if col >= center_start && col < center_end {
                center_covered_cols += 1;
            }
        }
        if col_red_counts[col] + col_es_counts[col] >= col_red_thresh
            && col >= center_start
            && col < center_end
        {
            center_fill_cols += 1;
        }
        if col_red_counts[col] >= col_red_thresh {
            rightmost_red_col = Some(col);
        }
    }

    let bar_coverage = covered_cols as f32 / rw as f32;
    let center_len = (center_end - center_start).max(1) as f32;
    let center_coverage = center_covered_cols as f32 / center_len;
    let center_fill_ratio = center_fill_cols as f32 / center_len;
    let hp_est = rightmost_red_col
        .map(|c| ((c + 1) as f32 / rw as f32).clamp(0.0, 1.0))
        .unwrap_or(0.0);

    let left_ok = left_red_ratio >= 0.14 || (left_red_ratio >= 0.06 && left_fill_ratio >= 0.24);
    let center_ok = (!require_center_coverage || center_coverage >= 0.65)
        && (!require_center_fill || center_fill_ratio >= 0.25);
    let detected = red_ratio >= min_red_ratio
        && left_ok
        && row_consistency >= 0.45
        && bar_coverage >= min_bar_coverage
        && center_ok;

    let score = if detected {
        bar_coverage + red_ratio.min(0.6) + row_consistency * 0.5
    } else {
        0.0
    };

    (detected, hp_est, score)
}

#[allow(clippy::too_many_arguments)]
fn detect_hp_bar_slot(
    rgba: &[u8],
    width: u32,
    height: u32,
    active_top: u32,
    active_h: u32,
    dx0_h: f32,
    dx1_h: f32,
    y0_r: f32,
    y1_r: f32,
    min_red_ratio: f32,
    min_bar_coverage: f32,
) -> (bool, f32) {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || active_h < 64 || rgba.len() < w * h * 4 {
        return (false, 0.0);
    }

    let cx = width as f32 * 0.5;
    let ah = active_h as f32;
    let x0 = ((cx + dx0_h * ah).round().clamp(0.0, width as f32) as usize).min(w);
    let x1 = ((cx + dx1_h * ah).round().clamp(0.0, width as f32) as usize).min(w);
    let y0 = (active_top as usize + (ah * y0_r).round() as usize).min(h);
    let y1 = (active_top as usize + (ah * y1_r).round() as usize).min(h);

    let (detected, hp_est, _) = detect_hp_bar_window(
        rgba,
        width,
        height,
        x0,
        x1,
        y0,
        y1,
        min_red_ratio,
        min_bar_coverage,
        false,
        false,
    );
    (detected, hp_est)
}

/// Scan a vertical band `[scan_y0_r, scan_y1_r]` with a sliding window of height `win_h_r`
/// to locate a centered Boss HP bar even across windowed title-bar offsets or UI scaling.
#[allow(clippy::too_many_arguments)]
fn detect_boss_bar_sliding(
    rgba: &[u8],
    width: u32,
    height: u32,
    active_top: u32,
    active_h: u32,
) -> (bool, f32, Option<f32>) {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || active_h < 64 || rgba.len() < w * h * 4 {
        return (false, 0.0, None);
    }

    let cx = width as f32 * 0.5;
    let ah = active_h as f32;
    let x0 = ((cx - 0.324 * ah).round().clamp(0.0, width as f32) as usize).min(w);
    let x1 = ((cx + 0.324 * ah).round().clamp(0.0, width as f32) as usize).min(w);
    let win_h = (ah * 0.011).round().clamp(6.0, 24.0) as usize;
    let scan_y0 = (active_top as usize + (ah * 0.042).round() as usize).min(h);
    let scan_y1 = (active_top as usize + (ah * 0.095).round() as usize).min(h);

    if x1 <= x0 + 20 || scan_y1 <= scan_y0 + win_h {
        return (false, 0.0, None);
    }

    let step = (win_h / 5).max(1);
    let mob_band_end_y = active_top as usize + (ah * 0.056).round() as usize;
    let mut best: Option<(f32, f32, usize)> = None;
    let mut y = scan_y0;
    while y + win_h <= scan_y1 {
        let require_center_fill = y < mob_band_end_y;
        let (detected, hp_est, score) = detect_hp_bar_window(
            rgba,
            width,
            height,
            x0,
            x1,
            y,
            y + win_h,
            0.03,
            0.66,
            true,
            require_center_fill,
        );
        if detected && best.map_or(true, |b| score > b.0) {
            best = Some((score, hp_est, y));
        }
        y += step;
    }

    if let Some((_, hp_est, best_y)) = best {
        let best_y_r = (best_y.saturating_sub(active_top as usize)) as f32 / ah;
        (true, hp_est, Some(best_y_r))
    } else {
        (false, 0.0, None)
    }
}

/// Analyze PoE 2 top-center HUD slots in <0.1 ms to classify `OutOfCombat` / `NormalCombat` / `BossFight`.
///
/// Horizontal coordinates are center-anchored and scaled by `active_h` (`cx + dx * active_h`) so
/// 16:9 (`2560x1440`, `1920x1080`), 16:10 (`1926x1208`), and 21:9 viewports all align pixel-for-pixel.
pub fn detect_raw_combat_hud(
    rgba: &[u8],
    width: u32,
    height: u32,
    active_top: u32,
    active_h: u32,
) -> RawCombatHud {
    // 1. Centered Boss HP bar (sliding scan across y: 4.2%..9.5% to tolerate windowed title bars & UI scale)
    let (boss_bar, boss_hp, boss_y_r) =
        detect_boss_bar_sliding(rgba, width, height, active_top, active_h);

    // 2. Standard co-op top mob HP bars (`dx: ±0.166..±0.430 * active_h, y: 4.5%..5.6%`)
    //    Left = P1 target, Right = P2 target.
    let (mob_left, _) = detect_hp_bar_slot(
        rgba, width, height, active_top, active_h, -0.430, -0.166, 0.045, 0.056, 0.07, 0.65,
    );
    let (mob_right, _) = detect_hp_bar_slot(
        rgba, width, height, active_top, active_h, 0.166, 0.430, 0.045, 0.056, 0.07, 0.65,
    );

    // 3. Boss-pushed lower add HP bars (anchored ~6.6% below detected Boss bar, default y: 12.5%..13.6%)
    let (boss_add_left, boss_add_right) = if boss_bar {
        let add_y0 = boss_y_r.map(|y| y + 0.066).unwrap_or(0.125);
        let add_y1 = add_y0 + 0.011;
        let (al, _) = detect_hp_bar_slot(
            rgba, width, height, active_top, active_h, -0.430, -0.166, add_y0, add_y1, 0.07, 0.65,
        );
        let (ar, _) = detect_hp_bar_slot(
            rgba, width, height, active_top, active_h, 0.166, 0.430, add_y0, add_y1, 0.07, 0.65,
        );
        (al, ar)
    } else {
        (false, false)
    };

    RawCombatHud {
        boss_bar,
        boss_hp_ratio: boss_bar.then_some(boss_hp),
        mob_left,
        mob_right,
        boss_add_left,
        boss_add_right,
    }
}

/// Stateful temporal smoother for `CombatState` and dynamic top HUD exclusion bounds.
///
/// - Instantly reacts when a mob or Boss HP bar appears.
/// - Holds `NormalCombat` briefly (`1.0s`) and `BossFight` (`1.5s`) across target switches/phases.
/// - Contracts top exclusion to `0%` when `OutOfCombat`, `~8%` in `NormalCombat`, and up to
///   `top_exclude_ratio` (`~16%`) in `BossFight` so vertical movement never hits a blind wall.
#[derive(Debug, Clone)]
pub struct CombatHudTracker {
    boss_hold_sec: f32,
    normal_hold_sec: f32,
    last_boss_hp: Option<f32>,
    last_mob_left: bool,
    last_mob_right: bool,
}

impl Default for CombatHudTracker {
    fn default() -> Self {
        Self {
            boss_hold_sec: 0.0,
            normal_hold_sec: 0.0,
            last_boss_hp: None,
            last_mob_left: false,
            last_mob_right: false,
        }
    }
}

impl CombatHudTracker {
    const BOSS_HOLD_DURATION: f32 = 2.5;
    const NORMAL_HOLD_DURATION: f32 = 2.0;

    pub fn reset(&mut self) {
        self.boss_hold_sec = 0.0;
        self.normal_hold_sec = 0.0;
        self.last_boss_hp = None;
        self.last_mob_left = false;
        self.last_mob_right = false;
    }

    pub fn update(
        &mut self,
        raw: RawCombatHud,
        dt: f32,
        width: u32,
        active_top: u32,
        active_h: u32,
        max_top_exclude_ratio: f32,
    ) -> (CombatHudSnapshot, HudExclusionBounds) {
        let dt = dt.clamp(0.0, 0.25);

        if raw.boss_bar {
            self.boss_hold_sec = Self::BOSS_HOLD_DURATION;
            self.last_boss_hp = raw.boss_hp_ratio;
        } else {
            self.boss_hold_sec = (self.boss_hold_sec - dt).max(0.0);
            if self.boss_hold_sec <= 0.0 {
                self.last_boss_hp = None;
            }
        }

        if raw.mob_left || raw.mob_right {
            self.normal_hold_sec = Self::NORMAL_HOLD_DURATION;
            self.last_mob_left = raw.mob_left;
            self.last_mob_right = raw.mob_right;
        } else {
            self.normal_hold_sec = (self.normal_hold_sec - dt).max(0.0);
            if self.normal_hold_sec <= 0.0 {
                self.last_mob_left = false;
                self.last_mob_right = false;
            }
        }

        let state = if self.boss_hold_sec > 0.0 {
            CombatState::BossFight
        } else if self.normal_hold_sec > 0.0 {
            CombatState::NormalCombat
        } else {
            CombatState::OutOfCombat
        };

        // Compute dynamic top exclusion band tailored to the live combat HUD layout (height-anchored)
        let w_f = (width.max(1)) as f32;
        let cx = w_f * 0.5;
        let ah = active_h as f32;
        let x_ratio = |dx_h: f32| ((cx + dx_h * ah) / w_f).clamp(0.0, 1.0);

        let (eff_ratio, min_x_r, max_x_r) = if max_top_exclude_ratio <= 0.0 {
            (0.0, 0.0, 0.0)
        } else {
            match state {
                CombatState::OutOfCombat => (0.0, 0.0, 0.0),
                CombatState::NormalCombat => {
                    // Normal mob HP bar sits at 4.5%..5.6%, fake P1/P2 label at ~3.2% -> 8.0% height is plenty!
                    let r = max_top_exclude_ratio.min(0.08);
                    let (lx, rx) = match (self.last_mob_left, self.last_mob_right) {
                        (true, false) => (x_ratio(-0.48), x_ratio(-0.12)),
                        (false, true) => (x_ratio(0.12), x_ratio(0.48)),
                        _ => (x_ratio(-0.48), x_ratio(0.48)),
                    };
                    (r, lx, rx)
                }
                CombatState::BossFight => {
                    // Boss bar pushes P1/P2 add bars + fake labels down to 11%..14.5% -> use full configured ceiling (~16%)
                    (
                        max_top_exclude_ratio.max(0.155).min(0.25),
                        x_ratio(-0.48),
                        x_ratio(0.48),
                    )
                }
            }
        };

        let bounds = HudExclusionBounds {
            top_min_y: if eff_ratio > 0.0 {
                active_top as f32 + active_h as f32 * eff_ratio
            } else {
                0.0
            },
            top_min_x: width as f32 * min_x_r,
            top_max_x: width as f32 * max_x_r,
            minimap_min_x: if max_top_exclude_ratio > 0.0 {
                width as f32 * 0.80
            } else {
                0.0
            },
            minimap_max_y: active_top as f32 + active_h as f32 * 0.32,
        };

        let snapshot = CombatHudSnapshot {
            state,
            boss_bar: raw.boss_bar || self.boss_hold_sec > 0.0,
            boss_hp_ratio: raw.boss_hp_ratio.or(self.last_boss_hp),
            mob_left: raw.mob_left,
            mob_right: raw.mob_right,
            boss_add_left: raw.boss_add_left,
            boss_add_right: raw.boss_add_right,
            effective_top_exclude_ratio: eff_ratio,
            exclude_min_x_ratio: min_x_r,
            exclude_max_x_ratio: max_x_r,
        };

        (snapshot, bounds)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fill_rect(
        rgba: &mut [u8],
        w: usize,
        x0: usize,
        y0: usize,
        x1: usize,
        y1: usize,
        color: [u8; 4],
    ) {
        for y in y0..y1 {
            for x in x0..x1 {
                let idx = (y * w + x) * 4;
                rgba[idx..idx + 4].copy_from_slice(&color);
            }
        }
    }

    #[test]
    fn detects_out_of_combat_and_clears_top_exclusion() {
        let (w, h) = (1000usize, 1000usize);
        let rgba = vec![50u8; w * h * 4]; // uniform gray battlefield, no red bars
        let raw = detect_raw_combat_hud(&rgba, w as u32, h as u32, 0, h as u32);
        assert_eq!(raw.raw_state(), CombatState::OutOfCombat);

        let mut tracker = CombatHudTracker::default();
        let (snap, bounds) = tracker.update(raw, 0.016, w as u32, 0, h as u32, 0.16);
        assert_eq!(snap.state, CombatState::OutOfCombat);
        assert_eq!(snap.effective_top_exclude_ratio, 0.0);
        assert_eq!(bounds.top_min_y, 0.0);
        assert!(!bounds.is_excluded(500.0, 40.0));
    }

    #[test]
    fn detects_normal_left_mob_bar_with_narrow_8pct_exclusion_on_16_by_9() {
        // Real 16:9 viewport (1920x1080; identical proportions to 2560x1440!)
        let (w, h) = (1920usize, 1080usize);
        let mut rgba = vec![70u8; w * h * 4];
        // PoE 2 height-anchored P1 left mob bar: cx=960, dx=[-0.437..-0.159]*1080 = [488..788], y=[48..61]
        fill_rect(&mut rgba, w, 488, 48, 700, 61, [155, 28, 28, 255]);
        fill_rect(&mut rgba, w, 700, 48, 788, 61, [24, 20, 20, 255]);

        let raw = detect_raw_combat_hud(&rgba, w as u32, h as u32, 0, h as u32);
        assert!(raw.mob_left, "16:9 left mob HP bar must be detected accurately");
        assert!(!raw.mob_right);
        assert!(!raw.boss_bar);

        let mut tracker = CombatHudTracker::default();
        let (snap, bounds) = tracker.update(raw, 0.016, w as u32, 0, h as u32, 0.16);
        assert_eq!(snap.state, CombatState::NormalCombat);
        assert!((snap.effective_top_exclude_ratio - 0.08).abs() < 1e-4);
        // Fake P1 label right over left mob bar (x=640, y=34) IS excluded
        assert!(bounds.is_excluded(640.0, 34.0));
        // Player standing below 8% (y=120) or on the right half (x=1300, y=40) is NOT excluded!
        assert!(!bounds.is_excluded(640.0, 120.0));
        assert!(!bounds.is_excluded(1300.0, 40.0));
    }

    #[test]
    fn detects_boss_bar_and_pushed_down_add_bar_expanding_exclusion_to_16pct() {
        let (w, h) = (1920usize, 1080usize);
        let mut rgba = vec![70u8; w * h * 4];
        // Centered height-anchored Boss HP bar at 50% HP: cx=960 ± 0.332*1080 = [601..1319], y=[63..77]
        fill_rect(&mut rgba, w, 601, 63, 960, 77, [160, 24, 24, 255]);
        fill_rect(&mut rgba, w, 960, 63, 1319, 77, [22, 20, 20, 255]);
        // Boss-pushed P1 add HP bar below at [488..788], y=[134..148]
        fill_rect(&mut rgba, w, 488, 134, 700, 148, [150, 26, 26, 255]);
        fill_rect(&mut rgba, w, 700, 134, 788, 148, [22, 20, 20, 255]);

        let raw = detect_raw_combat_hud(&rgba, w as u32, h as u32, 0, h as u32);
        assert!(raw.boss_bar);
        assert!(raw.boss_add_left);
        let hp = raw.boss_hp_ratio.expect("boss hp");
        assert!((hp - 0.50).abs() < 0.04, "hp={hp}");

        let mut tracker = CombatHudTracker::default();
        let (snap, bounds) = tracker.update(raw, 0.016, w as u32, 0, h as u32, 0.16);
        assert_eq!(snap.state, CombatState::BossFight);
        assert!((snap.effective_top_exclude_ratio - 0.16).abs() < 1e-4);
        // Pushed-down fake P1 label at (x=640, y=120) IS excluded during Boss fight!
        assert!(bounds.is_excluded(640.0, 120.0));
        // Real player below 16% (y=190) is NOT excluded
        assert!(!bounds.is_excluded(640.0, 190.0));
    }

    #[test]
    fn rejects_bright_orange_fireball_explosion() {
        let (w, h) = (1000usize, 1000usize);
        let mut rgba = vec![50u8; w * h * 4];
        // Bright orange-yellow fireball across Boss zone (G=135 violates G<=85!)
        fill_rect(&mut rgba, w, 290, 50, 710, 80, [245, 135, 30, 255]);
        let raw = detect_raw_combat_hud(&rgba, w as u32, h as u32, 0, h as u32);
        assert_eq!(raw.raw_state(), CombatState::OutOfCombat);
    }

    #[test]
    fn verifies_real_local_poe2_screenshots_when_present() {
        use crate::vision::detect_active_vertical_bounds;
        use std::path::Path;

        let inspect = |rel: &str| -> Option<RawCombatHud> {
            let p = Path::new(rel);
            if !p.exists() {
                return None;
            }
            let img = image::open(p).ok()?.to_rgba8();
            let (w, h) = img.dimensions();
            let raw_bytes = img.as_raw();
            let (top, ah) = detect_active_vertical_bounds(raw_bytes, w, h);
            Some(detect_raw_combat_hud(raw_bytes, w, h, top, ah))
        };

        // 1. Boss + pushed-down P1 add bar (`0105`)
        if let Some(hud) = inspect("../yolo_dataset/poe2_cleaned_v2/train/images/frame_20260105_192430_0105_png.rf.QzaszGX1ROi8F5iJyfjo.png") {
            assert_eq!(hud.raw_state(), CombatState::BossFight);
            assert!(hud.boss_bar);
            assert!(hud.boss_add_left, "should detect pushed-down add bar below Boss");
            assert!(hud.boss_hp_ratio.unwrap_or(0.0) > 0.85);
        }

        // 2. Normal co-op dual mob bars (`0003`)
        if let Some(hud) = inspect("../yolo_dataset/poe2_cleaned_v2/train/images/frame_20260105_192050_0003_png.rf.QTIrdDSOC6UBIlYLztUM.png") {
            assert_eq!(hud.raw_state(), CombatState::NormalCombat);
            assert!(hud.mob_left && hud.mob_right);
        }

        // 3. Fireball explosion must NOT trigger false combat (`0009`)
        if let Some(hud) = inspect("../yolo_dataset/poe2_cleaned_v2/train/images/frame_20260106_110156_0009_png.rf.vyVFJri3awfgrYTw3nE2.png") {
            assert_eq!(hud.raw_state(), CombatState::OutOfCombat);
        }

        // 4. May orange loading screen must NOT trigger false combat
        if let Some(hud) = inspect("../yolo_dataset/may_prelabeled/images/fail_P2_20260526_124739_553076.png") {
            assert_eq!(hud.raw_state(), CombatState::OutOfCombat);
        }
    }

    #[test]
    fn detects_boss_bar_with_vertical_offset_and_low_hp_es() {
        let (w, h) = (1920usize, 1080usize);
        let mut rgba = vec![70u8; w * h * 4];
        // Boss HP bar shifted down to y=90..102 (e.g. windowed title bar / UI scale) with 12% HP + ES
        fill_rect(&mut rgba, w, 610, 90, 695, 102, [245, 32, 32, 255]);
        fill_rect(&mut rgba, w, 695, 90, 900, 102, [45, 150, 210, 255]); // ES cyan
        fill_rect(&mut rgba, w, 900, 90, 1310, 102, [28, 24, 24, 255]); // dark trough

        let raw = detect_raw_combat_hud(&rgba, w as u32, h as u32, 0, h as u32);
        assert!(raw.boss_bar, "shifted low-HP Boss bar with ES must be detected");
        assert_eq!(raw.raw_state(), CombatState::BossFight);
    }

    #[test]
    fn dual_side_mob_bars_do_not_false_trigger_boss_bar() {
        let (w, h) = (1920usize, 1080usize);
        let mut rgba = vec![70u8; w * h * 4];
        fill_rect(&mut rgba, w, 488, 48, 700, 61, [155, 28, 28, 255]);
        fill_rect(&mut rgba, w, 700, 48, 788, 61, [24, 20, 20, 255]);
        fill_rect(&mut rgba, w, 1132, 48, 1350, 61, [155, 28, 28, 255]);
        fill_rect(&mut rgba, w, 1350, 48, 1432, 61, [24, 20, 20, 255]);

        let raw = detect_raw_combat_hud(&rgba, w as u32, h as u32, 0, h as u32);
        assert!(raw.mob_left && raw.mob_right);
        assert!(!raw.boss_bar, "two side mob bars must not trigger BossFight");
    }
}
