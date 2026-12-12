use crate::capture::FrameMailbox;
use crate::capture::recorder::{CaptureTrigger, DiagnosticRecorder, is_dark_loading_frame};
use crate::capture::wgc::WgcSession;
use crate::config::AppConfig;
use crate::control::spawn_control_thread;
use crate::game_log::ClientLogWatcher;
use crate::state::{DetectionSource, SharedState, VisionSnapshot};
use crate::vision::{Detector, VisionPipeline, load_detector};
use anyhow::Result;
use crossbeam_channel::{Receiver, Sender, unbounded};
use parking_lot::RwLock;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

enum VisionCommand {
    ReplaceDetector(Box<dyn Detector>),
    ResetTrackers,
}

/// Top-level runtime coordinator owning the decoupled WGC Capture, Vision, and 250Hz Control threads.
pub struct FollowerEngine {
    pub config: Arc<RwLock<AppConfig>>,
    pub shared: Arc<SharedState>,

    running: Arc<AtomicBool>,
    model_loading: Arc<AtomicBool>,
    model_request_id: Arc<AtomicU64>,
    loaded_detector_slot: Arc<parking_lot::Mutex<Option<Box<dyn Detector>>>>,
    detector_label: Arc<RwLock<(String, String)>>,

    mailbox: Arc<FrameMailbox>,
    recorder: Arc<DiagnosticRecorder>,
    client_log_watcher: ClientLogWatcher,
    clear_menu_pause_flag: Arc<AtomicBool>,
    wgc_session: Option<WgcSession>,
    vision_tx: Option<Sender<VisionCommand>>,
    vision_thread: Option<JoinHandle<()>>,
    control_thread: Option<JoinHandle<()>>,
}

impl FollowerEngine {
    pub fn new(initial_config: AppConfig) -> Self {
        let shared = Arc::new(SharedState::default());
        let recorder = Arc::new(DiagnosticRecorder::new(
            PathBuf::from("debug_captures"),
            shared.logs.clone(),
        ));
        let client_log_watcher = ClientLogWatcher::spawn(
            initial_config.enable_client_log_watch,
            initial_config.client_log_path.clone(),
            shared.client_log.clone(),
            shared.logs.clone(),
        );
        let engine = Self {
            config: Arc::new(RwLock::new(initial_config)),
            shared,
            running: Arc::new(AtomicBool::new(false)),
            model_loading: Arc::new(AtomicBool::new(false)),
            model_request_id: Arc::new(AtomicU64::new(0)),
            loaded_detector_slot: Arc::new(parking_lot::Mutex::new(None)),
            detector_label: Arc::new(RwLock::new(("未加载".to_string(), "NONE".to_string()))),
            mailbox: Arc::new(FrameMailbox::new()),
            recorder,
            client_log_watcher,
            clear_menu_pause_flag: Arc::new(AtomicBool::new(false)),
            wgc_session: None,
            vision_tx: None,
            vision_thread: None,
            control_thread: None,
        };
        engine.reload_model_async();
        engine
    }

    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::Relaxed)
    }

    pub fn is_model_loading(&self) -> bool {
        self.model_loading.load(Ordering::Relaxed)
    }

    pub fn detector_status(&self) -> (String, String) {
        self.detector_label.read().clone()
    }

    /// Asynchronously load or reload the configured ONNX detector without stalling the GUI thread.
    pub fn reload_model_async(&self) {
        let cfg = self.config.read().clone();
        let model_path = PathBuf::from(&cfg.model_path);
        let req_id = self.model_request_id.fetch_add(1, Ordering::SeqCst) + 1;

        self.model_loading.store(true, Ordering::Relaxed);
        self.shared.logs.info(format!(
            "正在后台加载模型: {} (EP={:?})",
            model_path.display(),
            cfg.execution_provider
        ));

        let req_id_ref = self.model_request_id.clone();
        let loading_ref = self.model_loading.clone();
        let logs = self.shared.logs.clone();
        let shared = self.shared.clone();
        let slot = self.loaded_detector_slot.clone();
        let label_ref = self.detector_label.clone();
        let tx = self.vision_tx.clone();

        thread::Builder::new()
            .name("poe2-model-loader".to_string())
            .spawn(move || {
                let t0 = Instant::now();
                let res = load_detector(
                    &model_path,
                    cfg.model_kind,
                    cfg.execution_provider,
                    cfg.iou_threshold,
                );

                // Ignore stale loads if user switched model again
                if req_id != req_id_ref.load(Ordering::SeqCst) {
                    return;
                }

                match res {
                    Ok(detector) => {
                        let name = detector.name().to_string();
                        let backend = detector.backend().to_string();
                        let ms = t0.elapsed().as_secs_f32() * 1000.0;
                        *label_ref.write() = (name.clone(), backend.clone());
                        {
                            let mut vis = shared.vision.write();
                            vis.detector_name = name.clone();
                            vis.backend_label = format!("WGC + {backend}");
                        }
                        logs.info(format!(
                            "模型就绪: {name} | 推理后端: {backend} ({ms:.0} ms)"
                        ));

                        if let Some(sender) = tx {
                            if let Err(err) = sender.send(VisionCommand::ReplaceDetector(detector))
                            {
                                // Vision thread not active yet; stash for next start()
                                if let VisionCommand::ReplaceDetector(det) = err.0 {
                                    *slot.lock() = Some(det);
                                }
                            }
                        } else {
                            *slot.lock() = Some(detector);
                        }
                    }
                    Err(e) => {
                        *label_ref.write() = ("加载失败".to_string(), "ERR".to_string());
                        logs.error(format!("模型加载失败: {e}"));
                    }
                }
                loading_ref.store(false, Ordering::Relaxed);
            })
            .ok();
    }

    pub fn reset_trackers(&self) {
        if let Some(tx) = &self.vision_tx {
            let _ = tx.send(VisionCommand::ResetTrackers);
        }
        self.clear_menu_pause_flag.store(true, Ordering::Release);
    }

    pub fn clear_menu_sync_pause(&self) {
        self.clear_menu_pause_flag.store(true, Ordering::Release);
    }

    pub fn sync_client_log_config(&self) {
        let cfg = self.config.read();
        self.client_log_watcher
            .sync_config(cfg.enable_client_log_watch, &cfg.client_log_path);
    }

    pub fn redetect_client_log(&self) {
        self.sync_client_log_config();
        self.client_log_watcher.trigger_redetect();
    }

    pub fn capture_dir(&self) -> &Path {
        self.recorder.base_dir()
    }

    pub fn capture_saved_count(&self) -> u32 {
        self.recorder.saved_count()
    }

    /// Manually snapshot the latest captured frame + diagnostic overlay + metadata JSON.
    pub fn capture_manual_snapshot(&self) -> bool {
        let Some(frame) = self.shared.preview_frame.lock().clone() else {
            self.shared
                .logs
                .warn("尚无可用画面帧，请先启动跟随捕获画面后再截图");
            return false;
        };
        let cfg = self.config.read().clone();
        let vision = self.shared.vision.read().clone();
        let control = self.shared.control.read().clone();
        let queued = self.recorder.enqueue(
            frame,
            vision,
            control,
            CaptureTrigger::Manual,
            cfg.save_diag_overlay_jpg,
            cfg.auto_capture_max_files,
        );
        if !queued {
            self.shared.logs.warn("截图保存队列繁忙，请稍后再试");
        }
        queued
    }

    /// Start WGC capture, Vision thread, and decoupled 250Hz Control thread.
    pub fn start(&mut self) -> Result<()> {
        if self.is_running() {
            return Ok(());
        }

        let cfg = self.config.read().clone();
        self.mailbox.reset();

        // 1. Start WGC hardware capture first so we fail fast if target window doesn't exist
        let wgc_rect = Arc::new(RwLock::new(crate::state::ScreenRect::default()));
        let wgc = WgcSession::start(
            &cfg.capture_target,
            self.mailbox.clone(),
            wgc_rect.clone(),
            self.shared.logs.clone(),
        )?;
        self.shared
            .logs
            .info(format!("启动成功: {}", wgc.description));

        self.running.store(true, Ordering::SeqCst);

        // 2. Spawn Vision thread (consumes latest WGC frame -> ONNX/NCC/OpticalFlow/Kalman)
        let (tx, rx) = unbounded::<VisionCommand>();
        let initial_detector = self.loaded_detector_slot.lock().take();
        let vision_handle = spawn_vision_thread(
            self.running.clone(),
            self.config.clone(),
            self.shared.clone(),
            self.mailbox.clone(),
            self.recorder.clone(),
            wgc_rect,
            initial_detector,
            rx,
            self.loaded_detector_slot.clone(),
            self.detector_label.clone(),
        );

        // 3. Spawn decoupled 250Hz Control thread (XInput + Pure Pursuit + Menu Sync + ViGEm)
        let control_handle = spawn_control_thread(
            self.running.clone(),
            self.config.clone(),
            self.shared.clone(),
            self.clear_menu_pause_flag.clone(),
            self.client_log_watcher.cleared_loading_handle(),
        );

        self.wgc_session = Some(wgc);
        self.vision_tx = Some(tx);
        self.vision_thread = Some(vision_handle);
        self.control_thread = Some(control_handle);

        Ok(())
    }

    pub fn stop(&mut self) {
        if !self.is_running() {
            return;
        }
        self.running.store(false, Ordering::SeqCst);
        self.mailbox.close();

        if let Some(mut wgc) = self.wgc_session.take() {
            wgc.stop();
        }
        self.vision_tx = None;

        if let Some(h) = self.vision_thread.take() {
            let _ = h.join();
        }
        if let Some(h) = self.control_thread.take() {
            let _ = h.join();
        }

        self.shared.logs.info("引擎已安全停止，虚拟摇杆已归中");
    }
}

impl Drop for FollowerEngine {
    fn drop(&mut self) {
        self.stop();
    }
}

#[allow(clippy::too_many_arguments)]
fn spawn_vision_thread(
    running: Arc<AtomicBool>,
    config: Arc<RwLock<AppConfig>>,
    shared: Arc<SharedState>,
    mailbox: Arc<FrameMailbox>,
    recorder: Arc<DiagnosticRecorder>,
    wgc_rect: Arc<RwLock<crate::state::ScreenRect>>,
    initial_detector: Option<Box<dyn Detector>>,
    cmd_rx: Receiver<VisionCommand>,
    detector_return_slot: Arc<parking_lot::Mutex<Option<Box<dyn Detector>>>>,
    detector_label: Arc<RwLock<(String, String)>>,
) -> JoinHandle<()> {
    thread::Builder::new()
        .name("poe2-vision".to_string())
        .spawn(move || {
            let mut pipeline = VisionPipeline::new(initial_detector);
            let mut fps_timer = Instant::now();
            let mut fps_frames = 0u32;
            let mut vision_fps = 0.0f32;
            let mut cap_fps = 0.0f32;
            let mut cap_seq_anchor = 0u64;
            let mut preview_counter = 0u32;
            let mut last_auto_capture = Instant::now() - Duration::from_secs(60);
            let mut last_zone_gen = shared.client_log.read().zone_generation;

            while running.load(Ordering::Relaxed) {
                // Auto-reset vision trackers cleanly upon Client.txt zone switch
                let cur_zone_gen = shared.client_log.read().zone_generation;
                if cur_zone_gen != last_zone_gen {
                    last_zone_gen = cur_zone_gen;
                    pipeline.reset_trackers();
                }

                // Handle any pending model hot-swap or tracker reset commands
                while let Ok(cmd) = cmd_rx.try_recv() {
                    match cmd {
                        VisionCommand::ReplaceDetector(det) => {
                            let info = (det.name().to_string(), det.backend().to_string());
                            *detector_label.write() = info;
                            pipeline.set_detector(Some(det));
                        }
                        VisionCommand::ResetTrackers => {
                            pipeline.reset_trackers();
                        }
                    }
                }

                // Wait for latest WGC frame (zero backlog)
                let Some(frame) = mailbox.take_blocking(Duration::from_millis(50)) else {
                    continue;
                };

                // Sync window client rect to SharedState for Overlay positioning
                {
                    let r = *wgc_rect.read();
                    if r.is_valid() {
                        *shared.target_rect.write() = r;
                    }
                }

                let cfg = config.read().clone();
                let step = match pipeline.process_frame(&frame, &cfg) {
                    Ok(s) => s,
                    Err(e) => {
                        shared.logs.error(format!("视觉处理异常: {e}"));
                        continue;
                    }
                };

                fps_frames += 1;
                let last_seq = frame.sequence;
                let elapsed = fps_timer.elapsed().as_secs_f32();
                if elapsed >= 0.5 {
                    vision_fps = fps_frames as f32 / elapsed;
                    let delta_cap = last_seq.saturating_sub(cap_seq_anchor);
                    cap_fps = delta_cap as f32 / elapsed;
                    cap_seq_anchor = last_seq;
                    fps_frames = 0;
                    fps_timer = Instant::now();
                }

                let (det_name, det_backend) = pipeline.detector_info();

                let vision_snap = VisionSnapshot {
                    frame_w: frame.width,
                    frame_h: frame.height,
                    active_top_y: step.active_top_y,
                    active_height: step.active_height,
                    combat: step.combat,
                    p2_vitals: step.p2_vitals,
                    ui_panels: step.ui_panels,
                    p1: step.p1,
                    p2: step.p2,
                    camera_delta: step.camera_delta,
                    timestamp: frame.timestamp,
                    capture_ms: frame.capture_ms,
                    detect_ms: step.detect_ms,
                    track_ms: step.track_ms,
                    flow_ms: step.flow_ms,
                    vision_fps,
                    capture_fps: cap_fps,
                    backend_label: format!("WGC + {det_backend}"),
                    detector_name: det_name,
                    sequence: frame.sequence,
                };

                *shared.vision.write() = vision_snap.clone();

                // Optional background auto-capture on missing / low-confidence ONNX frames
                if cfg.enable_auto_capture
                    && step.ran_onnx
                    && last_auto_capture.elapsed().as_secs_f32()
                        >= cfg.auto_capture_interval_sec.max(0.5)
                    && !is_dark_loading_frame(&frame.rgba, frame.width, frame.height)
                {
                    let p1_missing = step.p1.pos.is_none();
                    let p2_missing = step.p2.pos.is_none();
                    let low_conf_thresh = (cfg.conf_threshold + 0.12).min(0.75);
                    let low_conf = (step.p1.source == DetectionSource::Onnx
                        && step.p1.conf < low_conf_thresh)
                        || (step.p2.source == DetectionSource::Onnx
                            && step.p2.conf < low_conf_thresh);

                    let trigger = if cfg.auto_capture_on_missing && p1_missing && p2_missing {
                        Some(CaptureTrigger::MissingBoth)
                    } else if cfg.auto_capture_on_missing && p1_missing {
                        Some(CaptureTrigger::MissingP1)
                    } else if cfg.auto_capture_on_missing && p2_missing {
                        Some(CaptureTrigger::MissingP2)
                    } else if cfg.auto_capture_on_low_conf && low_conf {
                        Some(CaptureTrigger::LowConfidence)
                    } else {
                        None
                    };

                    if let Some(trig) = trigger {
                        let ctrl_snap = shared.control.read().clone();
                        if recorder.enqueue(
                            frame.clone(),
                            vision_snap,
                            ctrl_snap,
                            trig,
                            cfg.save_diag_overlay_jpg,
                            cfg.auto_capture_max_files,
                        ) {
                            last_auto_capture = Instant::now();
                        }
                    }
                }

                // Publish preview frame every 2nd vision frame (~30fps UI preview)
                preview_counter = preview_counter.wrapping_add(1);
                if preview_counter % 2 == 0 {
                    *shared.preview_frame.lock() = Some(frame);
                }
            }

            // Preserve loaded ONNX session across Stop -> Start so we don't reload weights
            if let Some(det) = pipeline.take_detector() {
                *detector_return_slot.lock() = Some(det);
            }
        })
        .expect("spawn vision thread")
}
