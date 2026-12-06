use chrono::Local;
use parking_lot::{Mutex, RwLock};
use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Point2f {
    pub x: f32,
    pub y: f32,
}

impl Point2f {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };

    #[inline]
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    #[inline]
    pub fn distance_to(self, other: Self) -> f32 {
        let dx = self.x - other.x;
        let dy = self.y - other.y;
        (dx * dx + dy * dy).sqrt()
    }

    #[inline]
    pub fn norm(self) -> f32 {
        (self.x * self.x + self.y * self.y).sqrt()
    }

    #[inline]
    pub fn sub(self, other: Self) -> Self {
        Self::new(self.x - other.x, self.y - other.y)
    }

    #[inline]
    pub fn add(self, other: Self) -> Self {
        Self::new(self.x + other.x, self.y + other.y)
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ScreenRect {
    pub left: i32,
    pub top: i32,
    pub width: i32,
    pub height: i32,
}

impl ScreenRect {
    pub fn is_valid(&self) -> bool {
        self.width > 0 && self.height > 0
    }
}

/// Tightly-packed RGBA8 frame from WGC capture.
#[derive(Debug, Clone)]
pub struct RawFrame {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub timestamp: Instant,
    pub capture_ms: f32,
    pub sequence: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DetectionSource {
    #[default]
    None,
    Onnx,
    TemplateTrack,
    KalmanCoast,
}

impl DetectionSource {
    pub fn label(self) -> &'static str {
        match self {
            Self::None => "--",
            Self::Onnx => "ONNX",
            Self::TemplateTrack => "NCC",
            Self::KalmanCoast => "KF",
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct PlayerEstimate {
    pub pos: Option<Point2f>,
    pub vel: Point2f,
    pub conf: f32,
    pub source: DetectionSource,
}

#[derive(Debug, Clone)]
pub struct VisionSnapshot {
    pub frame_w: u32,
    pub frame_h: u32,
    pub p1: PlayerEstimate,
    pub p2: PlayerEstimate,
    pub camera_delta: Point2f,
    pub timestamp: Instant,
    pub capture_ms: f32,
    pub detect_ms: f32,
    pub track_ms: f32,
    pub flow_ms: f32,
    pub vision_fps: f32,
    pub capture_fps: f32,
    pub backend_label: String,
    pub detector_name: String,
    pub sequence: u64,
}

impl Default for VisionSnapshot {
    fn default() -> Self {
        Self {
            frame_w: 0,
            frame_h: 0,
            p1: PlayerEstimate::default(),
            p2: PlayerEstimate::default(),
            camera_delta: Point2f::ZERO,
            timestamp: Instant::now(),
            capture_ms: 0.0,
            detect_ms: 0.0,
            track_ms: 0.0,
            flow_ms: 0.0,
            vision_fps: 0.0,
            capture_fps: 0.0,
            backend_label: "WGC".to_string(),
            detector_name: "未加载".to_string(),
            sequence: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ControlMode {
    #[default]
    Idle,
    Searching,
    AutoFollowDirect,
    AutoFollowTrail,
    StuckRecovery,
    ManualOverride,
    Blending,
}

impl ControlMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Idle => "待机 (IDLE)",
            Self::Searching => "搜寻目标 (SEARCHING)",
            Self::AutoFollowDirect => "自动跟随 (DIRECT)",
            Self::AutoFollowTrail => "路径追踪 (PURE PURSUIT)",
            Self::StuckRecovery => "脱困绕行 (STUCK RECOVERY)",
            Self::ManualOverride => "手动接管 (OVERRIDE)",
            Self::Blending => "平滑交接 (BLENDING)",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ControlSnapshot {
    pub mode: ControlMode,
    pub stick_x: i16,
    pub stick_y: i16,
    pub auto_x: i16,
    pub auto_y: i16,
    pub physical_lx: i16,
    pub physical_ly: i16,
    pub override_cooldown_rem: f32,
    pub control_hz: f32,
    pub vigem_connected: bool,
    pub vigem_status: String,
    pub breadcrumbs: Vec<Point2f>,
    pub lookahead: Option<Point2f>,
    pub p1_p2_dist: Option<f32>,
}

impl Default for ControlSnapshot {
    fn default() -> Self {
        Self {
            mode: ControlMode::Idle,
            stick_x: 0,
            stick_y: 0,
            auto_x: 0,
            auto_y: 0,
            physical_lx: 0,
            physical_ly: 0,
            override_cooldown_rem: 0.0,
            control_hz: 0.0,
            vigem_connected: false,
            vigem_status: "未初始化".to_string(),
            breadcrumbs: Vec::new(),
            lookahead: None,
            p1_p2_dist: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogLevel {
    Info,
    Warn,
    Error,
}

#[derive(Debug, Clone)]
pub struct LogEntry {
    pub time: String,
    pub level: LogLevel,
    pub message: String,
}

#[derive(Clone, Default)]
pub struct LogBuffer {
    inner: Arc<Mutex<VecDeque<LogEntry>>>,
}

impl LogBuffer {
    const MAX_LINES: usize = 200;

    pub fn push(&self, level: LogLevel, msg: impl Into<String>) {
        let mut q = self.inner.lock();
        if q.len() >= Self::MAX_LINES {
            q.pop_front();
        }
        q.push_back(LogEntry {
            time: Local::now().format("%H:%M:%S").to_string(),
            level,
            message: msg.into(),
        });
    }

    pub fn info(&self, msg: impl Into<String>) {
        self.push(LogLevel::Info, msg);
    }

    pub fn warn(&self, msg: impl Into<String>) {
        self.push(LogLevel::Warn, msg);
    }

    pub fn error(&self, msg: impl Into<String>) {
        self.push(LogLevel::Error, msg);
    }

    pub fn snapshot(&self) -> Vec<LogEntry> {
        self.inner.lock().iter().cloned().collect()
    }
}

/// Shared runtime state exchanged between Capture, Vision, 250Hz Control, and UI threads.
pub struct SharedState {
    pub vision: RwLock<VisionSnapshot>,
    pub control: RwLock<ControlSnapshot>,
    pub preview_frame: Mutex<Option<Arc<RawFrame>>>,
    pub target_rect: RwLock<ScreenRect>,
    pub logs: LogBuffer,
}

impl Default for SharedState {
    fn default() -> Self {
        Self {
            vision: RwLock::new(VisionSnapshot::default()),
            control: RwLock::new(ControlSnapshot::default()),
            preview_frame: Mutex::new(None),
            target_rect: RwLock::new(ScreenRect::default()),
            logs: LogBuffer::default(),
        }
    }
}
