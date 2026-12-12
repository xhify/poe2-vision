pub mod combat_hud;
pub mod heatmap;
pub mod kalman;
pub mod optical_flow;
pub mod p2_vitals;
pub mod template_tracker;
pub mod yolo_onnx;

use crate::config::{AppConfig, ExecutionProviderChoice, ModelKind};
use crate::state::{
    CombatHudSnapshot, DetectionSource, P2VitalsSnapshot, PlayerEstimate, Point2f, RawFrame,
    UiPanelsSnapshot,
};
use anyhow::Result;
use combat_hud::{CombatHudTracker, detect_raw_combat_hud};
use kalman::KalmanTracker;
use optical_flow::OpticalFlowOdometry;
use p2_vitals::{P2VitalsTracker, UiPanelTracker};
use std::path::Path;
use std::time::Instant;
use template_tracker::TemplatePatchTracker;

/// Raw single-frame detection output from any `Detector` implementation.
#[derive(Debug, Clone, Copy, Default)]
pub struct RawDetection {
    pub p1: Option<(Point2f, f32)>,
    pub p2: Option<(Point2f, f32)>,
}

/// Camera-compensated predicted positions + dynamic HUD exclusion bounds from the live
/// combat-HUD detector. Lets continuously tracked players pass smoothly through top HUD zones
/// while dynamically contracting top exclusion to 0% out of combat, 8% on normal mobs, and
/// ~16% during Boss fights (when add HP bars are pushed down to 10%–15%).
#[derive(Debug, Clone, Copy, Default)]
pub struct TrackHints {
    pub p1: Option<Point2f>,
    pub p2: Option<Point2f>,
    pub exclusion_override: Option<HudExclusionBounds>,
}

/// Pluggable detector abstraction.
///
/// Currently implemented by:
/// - `YoloOnnxDetector` (consumes existing `best.onnx` YOLO11 / YOLO11-P2 / YOLO26 models)
/// - `HeatmapOnnxDetector` (ready for 2-channel `[1, 2, H, W]` keypoint heatmap `.onnx` models)
pub trait Detector: Send {
    fn name(&self) -> &str;
    fn backend(&self) -> &str;
    fn detect(
        &mut self,
        rgba: &[u8],
        width: u32,
        height: u32,
        conf_threshold: f32,
        top_exclude_ratio: f32,
    ) -> Result<RawDetection>;

    /// Track-aware detection allowing continuously tracked players to enter HUD zones.
    fn detect_with_hints(
        &mut self,
        rgba: &[u8],
        width: u32,
        height: u32,
        conf_threshold: f32,
        top_exclude_ratio: f32,
        _hints: TrackHints,
    ) -> Result<RawDetection> {
        self.detect(rgba, width, height, conf_threshold, top_exclude_ratio)
    }
}

/// Load either a YOLO or 2-channel Heatmap ONNX model automatically based on output tensor rank/shape.
pub fn load_detector(
    model_path: &Path,
    kind: ModelKind,
    ep: ExecutionProviderChoice,
    iou_threshold: f32,
) -> Result<Box<dyn Detector>> {
    match kind {
        ModelKind::YoloOnnx => {
            Ok(Box::new(yolo_onnx::YoloOnnxDetector::load(model_path, ep, iou_threshold)?))
        }
        ModelKind::HeatmapOnnx => {
            Ok(Box::new(heatmap::HeatmapOnnxDetector::load(model_path, ep)?))
        }
        ModelKind::Auto => {
            // Inspect output shape via a shared session loader:
            // [1, 2, H, W] (rank 4, channels == 2) => Heatmap keypoint model
            // [1, 6, N]    (rank 3)                => YOLO detection model
            let (session, backend, input_h, input_w, out_dims) =
                yolo_onnx::build_ort_session(model_path, ep)?;
            let is_heatmap = out_dims.len() == 4 && out_dims[1] == 2;
            if is_heatmap {
                Ok(Box::new(heatmap::HeatmapOnnxDetector::from_session(
                    session,
                    model_path,
                    backend,
                    input_h,
                    input_w,
                    out_dims[2],
                    out_dims[3],
                )))
            } else {
                Ok(Box::new(yolo_onnx::YoloOnnxDetector::from_session(
                    session,
                    model_path,
                    backend,
                    input_h,
                    input_w,
                    iou_threshold,
                )))
            }
        }
    }
}

/// Detect vertical active-viewport bounds `(active_top_y, active_height)` by trimming solid black
/// top/bottom letterbox bars (e.g. ~12.5% bars on 1926x1448 captures). Falls back to `(0, height)`
/// on full-bleed frames or all-black loading screens.
pub fn detect_active_vertical_bounds(rgba: &[u8], width: u32, height: u32) -> (u32, u32) {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h < 64 || rgba.len() < w * h * 4 {
        return (0, height);
    }

    const DARK_ROW_RGB_THRESHOLD: f32 = 3.0;
    let stride = w * 4;
    let x_margin = if w >= 96 { 16 } else { 0 };
    let x_end = w.saturating_sub(x_margin).max(x_margin + 1);
    let sample_step = ((x_end - x_margin) / 32).max(1);

    let is_dark_row = |y: usize| -> bool {
        let base = y * stride;
        let mut sum = 0u64;
        let mut count = 0u64;
        let mut x = x_margin;
        while x < x_end {
            let idx = base + x * 4;
            sum += rgba[idx] as u64 + rgba[idx + 1] as u64 + rgba[idx + 2] as u64;
            count += 3;
            x += sample_step;
        }
        (sum as f32 / count.max(1) as f32) < DARK_ROW_RGB_THRESHOLD
    };

    let max_top = h / 3;
    let min_bottom = (h * 2) / 3;

    // Skip thin Windows 11 outer window borders (<=10px) when probing for black letterbox bars
    let border_probe = if h >= 180 { 10 } else { 0 };
    let mut top = if border_probe > 0 && is_dark_row(border_probe) {
        border_probe
    } else {
        0usize
    };
    while top < max_top && is_dark_row(top) {
        top += 1;
    }

    let mut bottom = if border_probe > 0 && is_dark_row(h - 1 - border_probe) {
        h - border_probe
    } else {
        h
    };
    while bottom > min_bottom && is_dark_row(bottom - 1) {
        bottom -= 1;
    }

    // If either scan hit its cap without finding any non-dark row, or the middle strip is too thin,
    // treat as an all-black / loading frame and fall back to full height.
    if (top >= max_top && is_dark_row(top))
        || (bottom <= min_bottom && is_dark_row(bottom - 1))
        || bottom <= top + 64
    {
        return (0, height);
    }

    // Reject tiny noise / dark-map borders (<max(8, h/60)px)
    let min_bar = (h / 60).max(8);
    if top < min_bar {
        top = 0;
    }
    if h - bottom < min_bar {
        bottom = h;
    }

    (top as u32, (bottom - top) as u32)
}

/// Detect active right edge (skipping outer <=10px pure-black window borders or genuine
/// symmetric left+right pillarbox bars). Never trims asymmetric dark game scenes/menus!
pub fn detect_active_right_edge(
    rgba: &[u8],
    width: u32,
    height: u32,
    active_top: u32,
    active_h: u32,
) -> u32 {
    let w = width as usize;
    let h = height as usize;
    if w < 160 || h < 64 || active_h < 64 || rgba.len() < w * h * 4 {
        return width;
    }
    let y0 = (active_top as usize + (active_h as usize / 6)).min(h.saturating_sub(1));
    let y1 = ((active_top + active_h) as usize)
        .saturating_sub(active_h as usize / 6)
        .min(h);
    if y1 <= y0 + 16 {
        return width;
    }
    let step_y = ((y1 - y0) / 24).max(1);
    let is_pure_black_col = |x: usize| -> bool {
        let mut sum = 0u64;
        let mut count = 0u64;
        let mut max_ch = 0u8;
        let mut y = y0;
        while y < y1 {
            let idx = (y * w + x) * 4;
            let r = rgba[idx];
            let g = rgba[idx + 1];
            let b = rgba[idx + 2];
            sum += r as u64 + g as u64 + b as u64;
            count += 3;
            max_ch = max_ch.max(r).max(g).max(b);
            y += step_y;
        }
        (sum as f32 / count.max(1) as f32) < 2.0 && max_ch < 10
    };

    let max_trim = w / 6;
    let mut right = w;
    while (w - right) < max_trim && right > 64 && is_pure_black_col(right - 1) {
        right -= 1;
    }
    let r_trim = w - right;
    if r_trim == 0 {
        return width;
    }

    // Small <=10px pure-black window border is safe; wider pillarbox bars must be roughly
    // symmetric with a pure-black left pillarbox so dark right-side game scenes are never trimmed.
    if r_trim > 10 {
        let mut left = 0usize;
        while left < max_trim && left < right.saturating_sub(160) && is_pure_black_col(left) {
            left += 1;
        }
        let max_side = left.max(r_trim);
        let tol = (max_side / 4).max(12);
        if left.abs_diff(r_trim) > tol {
            return width;
        }
    }

    let min_bar = (w / 120).max(8);
    if r_trim < min_bar || right <= w / 2 {
        width
    } else {
        right as u32
    }
}

/// Active-viewport HUD exclusion bounds in full-frame pixel coordinates.
///
/// Constrains top monster HP filtering to the top-center HUD span (`[top_min_x, top_max_x]`)
/// rather than blocking the entire top screen width, and supports continuous-track pass-through
/// so players moving vertically north do not lose lock.
#[derive(Debug, Clone, Copy, Default)]
pub struct HudExclusionBounds {
    pub top_min_y: f32,
    /// Horizontal span of the top-center monster HP bar. When `top_max_x <= top_min_x`,
    /// applies across the full width (legacy behavior).
    pub top_min_x: f32,
    pub top_max_x: f32,
    pub minimap_min_x: f32,
    pub minimap_max_y: f32,
}

impl HudExclusionBounds {
    pub const TOP_HP_TRACK_EXEMPT_PX: f32 = 185.0;
    pub const MINIMAP_TRACK_EXEMPT_PX: f32 = 140.0;

    #[inline]
    pub fn is_in_top_hp_zone(&self, x: f32, y: f32) -> bool {
        if self.top_min_y <= 0.0 || y >= self.top_min_y {
            return false;
        }
        if self.top_max_x > self.top_min_x {
            x >= self.top_min_x && x <= self.top_max_x
        } else {
            true
        }
    }

    #[inline]
    pub fn is_in_minimap_zone(&self, x: f32, y: f32) -> bool {
        self.minimap_min_x > 0.0 && x >= self.minimap_min_x && y <= self.minimap_max_y
    }

    #[inline]
    pub fn is_excluded(&self, x: f32, y: f32) -> bool {
        self.is_in_top_hp_zone(x, y) || self.is_in_minimap_zone(x, y)
    }

    /// Exclude cold HUD false positives while allowing an already-tracked player moving
    /// continuously into the top-center or top-right region to retain lock.
    #[inline]
    pub fn is_excluded_with_hint(&self, x: f32, y: f32, track_hint: Option<Point2f>) -> bool {
        let pt = Point2f::new(x, y);
        if self.is_in_top_hp_zone(x, y) {
            if let Some(hint) = track_hint {
                if pt.distance_to(hint) <= Self::TOP_HP_TRACK_EXEMPT_PX {
                    return false;
                }
            }
            return true;
        }
        if self.is_in_minimap_zone(x, y) {
            if let Some(hint) = track_hint {
                if pt.distance_to(hint) <= Self::MINIMAP_TRACK_EXEMPT_PX {
                    return false;
                }
            }
            return true;
        }
        false
    }
}

/// Compute active-viewport HUD exclusion bounds (top-center monster HP bar + top-right minimap)
/// anchored to the real gameplay viewport when black letterbox bars are present.
pub fn active_hud_exclusion(
    rgba: &[u8],
    width: u32,
    height: u32,
    top_exclude_ratio: f32,
) -> HudExclusionBounds {
    if top_exclude_ratio <= 0.0 || height == 0 {
        return HudExclusionBounds::default();
    }
    let (active_top, active_h) = detect_active_vertical_bounds(rgba, width, height);
    HudExclusionBounds {
        top_min_y: active_top as f32 + active_h as f32 * top_exclude_ratio,
        top_min_x: width as f32 * 0.28,
        top_max_x: width as f32 * 0.72,
        minimap_min_x: width as f32 * 0.80,
        minimap_max_y: active_top as f32 + active_h as f32 * 0.32,
    }
}

/// Compute the effective top exclusion Y threshold in full-frame pixel coordinates, anchored to the
/// active gameplay viewport when solid black letterbox bars are present.
pub fn active_top_exclude_y(
    rgba: &[u8],
    width: u32,
    height: u32,
    top_exclude_ratio: f32,
) -> f32 {
    active_hud_exclusion(rgba, width, height, top_exclude_ratio).top_min_y
}

/// Output of one full vision tick (ONNX or NCC track + optical flow + variable-dt Kalman).
#[derive(Debug, Clone)]
pub struct VisionStepOutput {
    pub p1: PlayerEstimate,
    pub p2: PlayerEstimate,
    pub camera_delta: Point2f,
    pub active_top_y: u32,
    pub active_height: u32,
    pub combat: CombatHudSnapshot,
    pub p2_vitals: P2VitalsSnapshot,
    pub ui_panels: UiPanelsSnapshot,
    pub detect_ms: f32,
    pub track_ms: f32,
    pub flow_ms: f32,
    pub ran_onnx: bool,
}

/// Full vision pipeline combining ONNX inference, inter-frame dynamic NCC tracking,
/// optical-flow camera odometry, top-HUD combat state detection, and variable-dt Kalman smoothing.
pub struct VisionPipeline {
    detector: Option<Box<dyn Detector>>,
    p1_kalman: KalmanTracker,
    p2_kalman: KalmanTracker,
    p1_ncc: TemplatePatchTracker,
    p2_ncc: TemplatePatchTracker,
    odometry: OpticalFlowOdometry,
    combat_tracker: CombatHudTracker,
    p2_vitals_tracker: P2VitalsTracker,
    ui_panel_tracker: UiPanelTracker,
    frames_since_onnx: u32,
    last_frame_time: Option<Instant>,
}

impl Default for VisionPipeline {
    fn default() -> Self {
        Self::new(None)
    }
}

impl VisionPipeline {
    pub fn new(detector: Option<Box<dyn Detector>>) -> Self {
        Self {
            detector,
            p1_kalman: KalmanTracker::default(),
            p2_kalman: KalmanTracker::default(),
            p1_ncc: TemplatePatchTracker::default(),
            p2_ncc: TemplatePatchTracker::default(),
            odometry: OpticalFlowOdometry::new(),
            combat_tracker: CombatHudTracker::default(),
            p2_vitals_tracker: P2VitalsTracker::default(),
            ui_panel_tracker: UiPanelTracker::default(),
            frames_since_onnx: u32::MAX / 2,
            last_frame_time: None,
        }
    }

    pub fn set_detector(&mut self, detector: Option<Box<dyn Detector>>) {
        self.detector = detector;
        self.reset_trackers();
    }

    pub fn take_detector(&mut self) -> Option<Box<dyn Detector>> {
        self.detector.take()
    }

    pub fn detector_info(&self) -> (String, String) {
        if let Some(det) = &self.detector {
            (det.name().to_string(), det.backend().to_string())
        } else {
            ("未加载模型".to_string(), "NONE".to_string())
        }
    }

    pub fn has_detector(&self) -> bool {
        self.detector.is_some()
    }

    pub fn reset_trackers(&mut self) {
        self.p1_kalman.reset();
        self.p2_kalman.reset();
        self.p1_ncc.clear();
        self.p2_ncc.clear();
        self.odometry.reset();
        self.combat_tracker.reset();
        self.p2_vitals_tracker.reset();
        self.ui_panel_tracker.reset();
        self.frames_since_onnx = u32::MAX / 2;
        self.last_frame_time = None;
    }

    pub fn process_frame(&mut self, frame: &RawFrame, cfg: &AppConfig) -> Result<VisionStepOutput> {
        let now = frame.timestamp;
        let dt = self
            .last_frame_time
            .map(|prev| now.saturating_duration_since(prev).as_secs_f32())
            .unwrap_or(0.016)
            .clamp(0.002, 0.25);
        self.last_frame_time = Some(now);

        // 0. Detect letterboxed active viewport, top-HUD combat state, and P2 Life/ES/Mana vitals (<0.3ms)
        let (active_top_y, active_height) =
            detect_active_vertical_bounds(&frame.rgba, frame.width, frame.height);
        let active_right =
            detect_active_right_edge(&frame.rgba, frame.width, frame.height, active_top_y, active_height);
        let raw_combat = detect_raw_combat_hud(
            &frame.rgba,
            frame.width,
            frame.height,
            active_top_y,
            active_height,
        );
        let (combat_snap, dynamic_exclusion) = self.combat_tracker.update(
            raw_combat,
            dt,
            frame.width,
            active_top_y,
            active_height,
            cfg.top_exclude_ratio,
        );
        let p2_vitals = self.p2_vitals_tracker.update(
            &frame.rgba,
            frame.width,
            frame.height,
            active_top_y,
            active_height,
            active_right,
            dt,
        );
        let (p2_cx, globe_cy, globe_radius) = self.p2_vitals_tracker.anchor_geometry(
            frame.width,
            frame.height,
            active_top_y,
            active_height,
            active_right,
        );
        let ui_panels = self.ui_panel_tracker.update(
            &frame.rgba,
            frame.width,
            frame.height,
            active_top_y,
            active_height,
            active_right,
            p2_cx,
            globe_cy,
            globe_radius,
            dt,
        );

        // 1. Optical flow visual odometry (estimates camera pan dx, dy in screen px)
        let flow_start = Instant::now();
        let mut excludes = Vec::with_capacity(2);
        if let Some(p1) = self.p1_kalman.position() {
            excludes.push(p1);
        }
        if let Some(p2) = self.p2_kalman.position() {
            excludes.push(p2);
        }
        let camera_delta = self
            .odometry
            .estimate(&frame.rgba, frame.width, frame.height, &excludes);
        let flow_ms = flow_start.elapsed().as_secs_f32() * 1000.0;

        // Compensate Kalman positions for camera shift before prediction/ROI lookup
        if camera_delta.norm() > 0.25 {
            self.p1_kalman.compensate_camera(camera_delta);
            self.p2_kalman.compensate_camera(camera_delta);
        }

        let interval = cfg.detect_interval.max(1);
        let can_track_interframe = cfg.use_interframe_tracker
            && interval > 1
            && self.frames_since_onnx + 1 < interval
            && self.p1_kalman.is_tracking()
            && self.p2_kalman.is_tracking()
            && self.p1_ncc.is_valid()
            && self.p2_ncc.is_valid();

        let mut detect_ms = 0.0f32;
        let mut track_ms = 0.0f32;
        let mut ran_onnx = false;

        let mut p1_meas: Option<(Point2f, f32, DetectionSource)> = None;
        let mut p2_meas: Option<(Point2f, f32, DetectionSource)> = None;

        // 2. Fast inter-frame dynamic NCC tracking
        if can_track_interframe {
            let t_start = Instant::now();
            let pred_p1 = self.p1_kalman.predict_at(dt).unwrap();
            let pred_p2 = self.p2_kalman.predict_at(dt).unwrap();

            let tr1 = self.p1_ncc.track(
                &frame.rgba,
                frame.width,
                frame.height,
                pred_p1,
                cfg.ncc_min_score,
            );
            let tr2 = self.p2_ncc.track(
                &frame.rgba,
                frame.width,
                frame.height,
                pred_p2,
                cfg.ncc_min_score,
            );
            track_ms = t_start.elapsed().as_secs_f32() * 1000.0;

            if let (Some((pos1, s1)), Some((pos2, s2))) = (tr1, tr2) {
                // Reject tracker collapse (P1 & P2 snapping onto the same object)
                if pos1.distance_to(pos2) >= 12.0 {
                    p1_meas = Some((pos1, s1, DetectionSource::TemplateTrack));
                    p2_meas = Some((pos2, s2, DetectionSource::TemplateTrack));
                    self.frames_since_onnx += 1;
                }
            }
        }

        // 3. Full ONNX detection (scheduled interval OR immediate fallback if NCC missed)
        if p1_meas.is_none() || p2_meas.is_none() {
            if let Some(det) = self.detector.as_mut() {
                let hints = TrackHints {
                    p1: self.p1_kalman.predict_at(dt),
                    p2: self.p2_kalman.predict_at(dt),
                    exclusion_override: Some(dynamic_exclusion),
                };
                let d_start = Instant::now();
                let raw = det.detect_with_hints(
                    &frame.rgba,
                    frame.width,
                    frame.height,
                    cfg.conf_threshold,
                    cfg.top_exclude_ratio,
                    hints,
                )?;
                detect_ms = d_start.elapsed().as_secs_f32() * 1000.0;
                ran_onnx = true;
                self.frames_since_onnx = 0;

                if let Some((pos1, c1)) = raw.p1 {
                    p1_meas = Some((pos1, c1, DetectionSource::Onnx));
                    if c1 >= (cfg.conf_threshold + 0.12).min(0.65) {
                        self.p1_ncc
                            .update_template(&frame.rgba, frame.width, frame.height, pos1);
                    }
                }
                if let Some((pos2, c2)) = raw.p2 {
                    p2_meas = Some((pos2, c2, DetectionSource::Onnx));
                    if c2 >= (cfg.conf_threshold + 0.12).min(0.65) {
                        self.p2_ncc
                            .update_template(&frame.rgba, frame.width, frame.height, pos2);
                    }
                }
            }
        }

        // 4. Variable-dt Kalman fusion
        let (p1_pos, p1_conf, p1_src) = match p1_meas {
            Some((pos, conf, src)) => {
                let var_scale = if src == DetectionSource::Onnx { 1.0 } else { 2.2 };
                let est = self.p1_kalman.update(Some(pos), dt, var_scale);
                (est, conf, src)
            }
            None => {
                let est = self.p1_kalman.update(None, dt, 1.0);
                let src = if est.is_some() {
                    DetectionSource::KalmanCoast
                } else {
                    DetectionSource::None
                };
                (est, 0.0, src)
            }
        };

        let (p2_pos, p2_conf, p2_src) = match p2_meas {
            Some((pos, conf, src)) => {
                let var_scale = if src == DetectionSource::Onnx { 1.0 } else { 2.2 };
                let est = self.p2_kalman.update(Some(pos), dt, var_scale);
                (est, conf, src)
            }
            None => {
                let est = self.p2_kalman.update(None, dt, 1.0);
                let src = if est.is_some() {
                    DetectionSource::KalmanCoast
                } else {
                    DetectionSource::None
                };
                (est, 0.0, src)
            }
        };

        Ok(VisionStepOutput {
            p1: PlayerEstimate {
                pos: p1_pos,
                vel: self.p1_kalman.velocity(),
                conf: p1_conf,
                source: p1_src,
            },
            p2: PlayerEstimate {
                pos: p2_pos,
                vel: self.p2_kalman.velocity(),
                conf: p2_conf,
                source: p2_src,
            },
            camera_delta,
            active_top_y,
            active_height,
            combat: combat_snap,
            p2_vitals,
            ui_panels,
            detect_ms,
            track_ms,
            flow_ms,
            ran_onnx,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_rgba(w: u32, h: u32, fill: [u8; 4]) -> Vec<u8> {
        let mut buf = Vec::with_capacity((w * h * 4) as usize);
        for _ in 0..(w * h) {
            buf.extend_from_slice(&fill);
        }
        buf
    }

    #[test]
    fn active_bounds_full_bleed_frame_unchanged() {
        let rgba = make_rgba(320, 200, [60, 70, 80, 255]);
        assert_eq!(detect_active_vertical_bounds(&rgba, 320, 200), (0, 200));
        let min_y = active_top_exclude_y(&rgba, 320, 200, 0.15);
        assert!((min_y - 30.0).abs() < 1e-3);
    }

    #[test]
    fn active_bounds_letterboxed_frame_trims_black_bars() {
        let (w, h) = (320u32, 240u32);
        let mut rgba = make_rgba(w, h, [0, 0, 0, 255]);
        // Active gameplay rows 30..210 (height 180)
        for y in 30..210 {
            for x in 0..w {
                let idx = ((y * w + x) * 4) as usize;
                rgba[idx] = 85;
                rgba[idx + 1] = 80;
                rgba[idx + 2] = 75;
            }
        }
        assert_eq!(detect_active_vertical_bounds(&rgba, w, h), (30, 180));
        let min_y = active_top_exclude_y(&rgba, w, h, 0.15);
        assert!((min_y - (30.0 + 180.0 * 0.15)).abs() < 1e-3);
    }

    #[test]
    fn active_bounds_all_black_frame_falls_back_safely() {
        let rgba = make_rgba(320, 240, [0, 0, 0, 255]);
        assert_eq!(detect_active_vertical_bounds(&rgba, 320, 240), (0, 240));
        let min_y = active_top_exclude_y(&rgba, 320, 240, 0.15);
        assert!((min_y - 36.0).abs() < 1e-3);
    }

    #[test]
    fn top_exclusion_is_center_scoped_and_allows_continuous_player_track() {
        let rgba = make_rgba(1000, 1000, [80, 80, 80, 255]);
        let excl = active_hud_exclusion(&rgba, 1000, 1000, 0.11);

        // Top-left (x=15%) and top-right corridor (x=76%) are open even at y=40
        assert!(!excl.is_excluded(150.0, 40.0));
        assert!(!excl.is_excluded(760.0, 40.0));

        // Cold monster HP bar in top-center (x=50%, y=60) without a nearby track IS blocked
        assert!(excl.is_excluded_with_hint(500.0, 60.0, None));
        assert!(excl.is_excluded_with_hint(500.0, 60.0, Some(Point2f::new(500.0, 450.0))));

        // Continuously tracked player moving north into top-center IS allowed through
        assert!(!excl.is_excluded_with_hint(500.0, 60.0, Some(Point2f::new(505.0, 130.0))));
    }

    #[test]
    fn dark_forest_edges_are_not_falsely_trimmed_while_black_letterbox_still_trims() {
        let (w, h) = (960u32, 540u32);
        let mut forest = make_rgba(w, h, [80, 80, 80, 255]);
        // Dark 4K-style forest edges (RGB [7, 7, 7], 16px thick on top, bottom, and right)
        for y in 0..h {
            for x in 0..w {
                if y < 16 || y >= h - 16 || x >= w - 16 {
                    let idx = ((y * w + x) * 4) as usize;
                    forest[idx] = 7;
                    forest[idx + 1] = 7;
                    forest[idx + 2] = 7;
                }
            }
        }
        assert_eq!(detect_active_vertical_bounds(&forest, w, h), (0, h));
        assert_eq!(detect_active_right_edge(&forest, w, h, 0, h), w);

        // Asymmetric near-black right-side cave/dungeon shadow (120px wide on right only) must NOT trim!
        let mut asym_dark = make_rgba(w, h, [80, 80, 80, 255]);
        for y in 0..h {
            for x in (w - 120)..w {
                let idx = ((y * w + x) * 4) as usize;
                asym_dark[idx] = 1;
                asym_dark[idx + 1] = 1;
                asym_dark[idx + 2] = 1;
            }
        }
        assert_eq!(detect_active_right_edge(&asym_dark, w, h, 0, h), w);

        // Symmetric pure-black pillarbox bars (64px on BOTH left and right) DO trim cleanly
        let mut pillarbox = make_rgba(w, h, [80, 80, 80, 255]);
        for y in 0..h {
            for x in 0..64 {
                let idx = ((y * w + x) * 4) as usize;
                pillarbox[idx] = 0;
                pillarbox[idx + 1] = 0;
                pillarbox[idx + 2] = 0;
            }
            for x in (w - 64)..w {
                let idx = ((y * w + x) * 4) as usize;
                pillarbox[idx] = 0;
                pillarbox[idx + 1] = 0;
                pillarbox[idx + 2] = 0;
            }
        }
        assert_eq!(detect_active_right_edge(&pillarbox, w, h, 0, h), w - 64);

        // True pure-black letterbox bars (48px top & bottom) still trim cleanly
        let mut letterboxed = make_rgba(w, h, [80, 80, 80, 255]);
        for y in 0..h {
            if y < 48 || y >= h - 48 {
                for x in 0..w {
                    let idx = ((y * w + x) * 4) as usize;
                    letterboxed[idx] = 0;
                    letterboxed[idx + 1] = 0;
                    letterboxed[idx + 2] = 0;
                }
            }
        }
        assert_eq!(detect_active_vertical_bounds(&letterboxed, w, h), (48, h - 96));
    }
}
