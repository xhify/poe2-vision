pub mod heatmap;
pub mod kalman;
pub mod optical_flow;
pub mod template_tracker;
pub mod yolo_onnx;

use crate::config::{AppConfig, ExecutionProviderChoice, ModelKind};
use crate::state::{DetectionSource, PlayerEstimate, Point2f, RawFrame};
use anyhow::Result;
use kalman::KalmanTracker;
use optical_flow::OpticalFlowOdometry;
use std::path::Path;
use std::time::Instant;
use template_tracker::TemplatePatchTracker;

/// Raw single-frame detection output from any `Detector` implementation.
#[derive(Debug, Clone, Copy, Default)]
pub struct RawDetection {
    pub p1: Option<(Point2f, f32)>,
    pub p2: Option<(Point2f, f32)>,
}

/// Pluggable detector abstraction.
///
/// Currently implemented by:
/// - `YoloOnnxDetector` (consumes existing `best.onnx` YOLO11 / YOLO11-P2 models)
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

/// Output of one full vision tick (ONNX or NCC track + optical flow + variable-dt Kalman).
#[derive(Debug, Clone)]
pub struct VisionStepOutput {
    pub p1: PlayerEstimate,
    pub p2: PlayerEstimate,
    pub camera_delta: Point2f,
    pub detect_ms: f32,
    pub track_ms: f32,
    pub flow_ms: f32,
    pub ran_onnx: bool,
}

/// Full vision pipeline combining ONNX inference, inter-frame dynamic NCC tracking,
/// optical-flow camera odometry, and variable-dt Kalman smoothing.
pub struct VisionPipeline {
    detector: Option<Box<dyn Detector>>,
    p1_kalman: KalmanTracker,
    p2_kalman: KalmanTracker,
    p1_ncc: TemplatePatchTracker,
    p2_ncc: TemplatePatchTracker,
    odometry: OpticalFlowOdometry,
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
                let d_start = Instant::now();
                let raw = det.detect(
                    &frame.rgba,
                    frame.width,
                    frame.height,
                    cfg.conf_threshold,
                    cfg.top_exclude_ratio,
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
            detect_ms,
            track_ms,
            flow_ms,
            ran_onnx,
        })
    }
}
