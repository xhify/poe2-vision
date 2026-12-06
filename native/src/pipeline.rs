use crate::capture::FrameMailbox;
use crate::capture::wgc::WgcSession;
use crate::config::AppConfig;
use crate::control::spawn_control_thread;
use crate::state::{SharedState, VisionSnapshot};
use crate::vision::{Detector, VisionPipeline, load_detector};
use anyhow::Result;
use crossbeam_channel::{Receiver, Sender, unbounded};
use parking_lot::RwLock;
use std::path::PathBuf;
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
    wgc_session: Option<WgcSession>,
    vision_tx: Option<Sender<VisionCommand>>,
    vision_thread: Option<JoinHandle<()>>,
    control_thread: Option<JoinHandle<()>>,
}

impl FollowerEngine {
    pub fn new(initial_config: AppConfig) -> Self {
        let engine = Self {
            config: Arc::new(RwLock::new(initial_config)),
            shared: Arc::new(SharedState::default()),
            running: Arc::new(AtomicBool::new(false)),
            model_loading: Arc::new(AtomicBool::new(false)),
            model_request_id: Arc::new(AtomicU64::new(0)),
            loaded_detector_slot: Arc::new(parking_lot::Mutex::new(None)),
            detector_label: Arc::new(RwLock::new(("未加载".to_string(), "NONE".to_string()))),
            mailbox: Arc::new(FrameMailbox::new()),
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
            wgc_rect,
            initial_detector,
            rx,
            self.loaded_detector_slot.clone(),
            self.detector_label.clone(),
        );

        // 3. Spawn decoupled 250Hz Control thread (XInput + Pure Pursuit + ViGEm)
        let control_handle = spawn_control_thread(
            self.running.clone(),
            self.config.clone(),
            self.shared.clone(),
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

            while running.load(Ordering::Relaxed) {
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

                *shared.vision.write() = VisionSnapshot {
                    frame_w: frame.width,
                    frame_h: frame.height,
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
