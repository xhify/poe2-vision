use crate::game_log::ClientLogSnapshot;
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CombatState {
    #[default]
    OutOfCombat,
    NormalCombat,
    BossFight,
}

impl CombatState {
    pub fn short_label(self) -> &'static str {
        match self {
            Self::OutOfCombat => "脱战",
            Self::NormalCombat => "交战中",
            Self::BossFight => "BOSS 战",
        }
    }
}

/// Real-time top-HUD enemy health bar & combat state telemetry (<0.1 ms CPU).
#[derive(Debug, Clone, Copy, Default)]
pub struct CombatHudSnapshot {
    /// Debounced combat state (smoothly holds across brief target switches).
    pub state: CombatState,
    /// Instantaneous centered Boss HP bar detection (`y ≈ 5.8%..7.1%`).
    pub boss_bar: bool,
    /// Estimated Boss HP fraction `[0.0..=1.0]` when `boss_bar` is active.
    pub boss_hp_ratio: Option<f32>,
    /// Instantaneous normal-mob left (P1 target, `y ≈ 4.5%..5.5%`) HP bar.
    pub mob_left: bool,
    /// Instantaneous normal-mob right (P2 target, `y ≈ 4.5%..5.5%`) HP bar.
    pub mob_right: bool,
    /// Pushed-down add HP bar during Boss fight (`y ≈ 12.5%..13.9%`).
    pub boss_add_left: bool,
    pub boss_add_right: bool,
    /// Effective dynamic top exclusion ratio applied on this frame (`0.0`, `~0.08`, or `~0.16`).
    pub effective_top_exclude_ratio: f32,
    /// Effective horizontal span `[min_x_ratio, max_x_ratio]` of active top exclusion.
    pub exclude_min_x_ratio: f32,
    pub exclude_max_x_ratio: f32,
}

/// Real-time P2 bottom-right split globe Life / Energy Shield / Mana sampling snapshot (<0.25 ms CPU).
#[derive(Debug, Clone, Copy, Default)]
pub struct P2VitalsSnapshot {
    /// True only when the golden central divider & globe interior pass occlusion checks.
    pub hud_visible: bool,
    /// Continuous duration (seconds) that P2's HUD globe has remained cleanly visible.
    pub visible_streak_sec: f32,
    /// Smoothed P2 Life fill fraction `[0.0..=1.0]` when `hud_visible` is true.
    pub hp_ratio: Option<f32>,
    /// Smoothed P2 Energy Shield outer crescent fraction `[0.0..=1.0]` when `hud_visible` is true.
    pub es_ratio: Option<f32>,
    /// Smoothed P2 Mana fill fraction `[0.0..=1.0]` when `hud_visible` is true.
    pub mana_ratio: Option<f32>,
    /// True once Energy Shield (>8%) has been observed on this character.
    pub es_present: bool,
    /// Calibrated globe center X/Y and inner radius in full-frame pixel coordinates.
    pub globe_cx: f32,
    pub globe_cy: f32,
    pub globe_radius: f32,
}

/// High-level semantic UI state for one side (P1 left or P2 right) of a PoE 2 frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SideUiState {
    #[default]
    Unknown,
    /// Normal co-op gameplay HUD (split Life/Mana globe cleanly visible).
    CoopHud,
    /// Co-op gameplay HUD dimmed by pause or modal overlay (globe visible at reduced luminance).
    CoopHudDim,
    /// Standard PoE 2 controller side panel (Inventory / Skills / Vendor / Side Passive / Options).
    SidePanel,
    /// Single-player HUD (pure red left orb, pure blue right orb) — co-op menu sync suppressed.
    SinglePlayer,
    /// Fullscreen UI (World Map / Waypoint / Trial Map / Fullscreen Passive) or non-game screen
    /// (Loading / Character Select / Login / External Window).
    FullscreenOrNonGame,
}

impl SideUiState {
    pub fn short_label(self) -> &'static str {
        match self {
            Self::Unknown => "待检测",
            Self::CoopHud => "正常",
            Self::CoopHudDim => "暂停/压暗",
            Self::SidePanel => "面板已开",
            Self::SinglePlayer => "单人模式",
            Self::FullscreenOrNonGame => "全屏/非战斗",
        }
    }

    pub fn code(self) -> &'static str {
        match self {
            Self::Unknown => "unknown",
            Self::CoopHud => "coop_hud",
            Self::CoopHudDim => "coop_hud_dim",
            Self::SidePanel => "side_panel",
            Self::SinglePlayer => "single_player",
            Self::FullscreenOrNonGame => "fullscreen_or_nongame",
        }
    }
}

/// Visual P1/P2 side-panel (Inventory / Skills / Vendor / Passive / Options) detection snapshot (<0.25 ms CPU).
///
/// Uses a two-stage illumination-invariant split-globe + 3-border UI chrome structural detector:
/// - Stage 1 detects co-op split globes (surviving low HP, 0-HP death, and pause/modal dimming)
///   and explicitly identifies single-player HUDs.
/// - Stage 2 runs only when a side's globe is occluded, verifying positive PoE 2 side-panel
///   border geometry (top header separator, bottom prompt separator, and inner vertical edge)
///   so full colorful inventories stay 100% detected while loading screens, World Maps, and
///   character selection produce zero false positives.
#[derive(Debug, Clone, Copy, Default)]
pub struct UiPanelsSnapshot {
    /// True when P1's bottom-left split Life/Mana globe is visible (`CoopHud` or `CoopHudDim`).
    pub p1_globe_visible: bool,
    /// True when P2's bottom-right split Life/Mana globe is visible (`CoopHud` or `CoopHudDim`).
    pub p2_globe_visible: bool,
    /// Debounced visual determination that P1's left-side UI panel is open.
    pub p1_panel_open: bool,
    /// Debounced visual determination that P2's right-side UI panel is open.
    pub p2_panel_open: bool,
    /// Rich semantic UI state for P1 (left side).
    pub p1_state: SideUiState,
    /// Rich semantic UI state for P2 (right side).
    pub p2_state: SideUiState,
    /// True when the current frame shows PoE 2 single-player HUD (left pure-red, right pure-blue).
    pub is_single_player: bool,
    /// Continuous seconds that P1's globe is visible while P2's panel remains open (stray desync).
    pub p2_desync_open_sec: f32,
    /// Continuous seconds that both P1 & P2 globes are cleanly visible (both panels closed).
    pub both_closed_sec: f32,
    /// Continuous seconds (vision frames) that P1's bottom-left globe is cleanly visible and P1's side panel is not open.
    pub p1_globe_visible_sec: f32,
    /// Continuous seconds (vision frames) that P2's bottom-right globe is occluded (`!p2_globe_visible`).
    pub p2_globe_hidden_sec: f32,
    /// Diagnostic UI chrome border scores `[top, bot, vert]` for P1 (`0.0` when Stage 2 early-exits).
    pub p1_chrome_scores: [f32; 3],
    /// Diagnostic UI chrome border scores `[top, bot, vert]` for P2 (`0.0` when Stage 2 early-exits).
    pub p2_chrome_scores: [f32; 3],
}

#[derive(Debug, Clone)]
pub struct VisionSnapshot {
    pub frame_w: u32,
    pub frame_h: u32,
    pub active_top_y: u32,
    pub active_height: u32,
    pub combat: CombatHudSnapshot,
    pub p2_vitals: P2VitalsSnapshot,
    pub ui_panels: UiPanelsSnapshot,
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
            active_top_y: 0,
            active_height: 0,
            combat: CombatHudSnapshot::default(),
            p2_vitals: P2VitalsSnapshot::default(),
            ui_panels: UiPanelsSnapshot::default(),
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
    BlindMirror,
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
            Self::BlindMirror => "遮挡镜像 (P1 MIRROR)",
            Self::StuckRecovery => "脱困绕行 (STUCK RECOVERY)",
            Self::ManualOverride => "手动接管 (OVERRIDE)",
            Self::Blending => "平滑交接 (BLENDING)",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::Idle => "待机",
            Self::Searching => "搜寻目标",
            Self::AutoFollowDirect => "直线跟随",
            Self::AutoFollowTrail => "路径追踪",
            Self::BlindMirror => "遮挡镜像",
            Self::StuckRecovery => "绕行脱困",
            Self::ManualOverride => "手动接管",
            Self::Blending => "平滑交接",
        }
    }
}

/// Live 4-slot cooperative support skill diagnostics & per-slot cooldown telemetry.
#[derive(Debug, Clone, Copy, Default)]
pub struct SupportTelemetrySnapshot {
    pub armed: bool,
    pub gate_combat_ok: bool,
    pub gate_p1_attack_ok: bool,
    pub gate_distance_ok: bool,
    pub gate_safe_ok: bool,
    pub active_slot: Option<usize>,
    pub channeling_protected: bool,
    pub active_hold_rem: f32,
    pub slot_cooldowns: [f32; 4],
    pub slot_casts: [u32; 4],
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
    pub sprint_active: bool,
    pub menu_sync_paused: bool,
    pub menu_sync_radial: bool,
    pub menu_sync_auto_closed_count: u32,
    pub menu_sync_manual_grace_rem: f32,
    pub p1_sync_mod_active: bool,
    pub p1_sync_mod_summary: Option<String>,
    pub safe_zone_paused: bool,
    pub loading_paused: bool,
    pub active_skill_button: Option<&'static str>,
    pub support_armed: bool,
    pub support: SupportTelemetrySnapshot,
    pub active_flask_label: Option<&'static str>,
    pub life_flask_cooldown_rem: f32,
    pub mana_flask_cooldown_rem: f32,
    pub life_flask_holding_recovery: bool,
    pub mana_flask_holding_recovery: bool,
    pub life_flask_uses: u32,
    pub mana_flask_uses: u32,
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
            sprint_active: false,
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
            support: SupportTelemetrySnapshot::default(),
            active_flask_label: None,
            life_flask_cooldown_rem: 0.0,
            mana_flask_cooldown_rem: 0.0,
            life_flask_holding_recovery: false,
            mana_flask_holding_recovery: false,
            life_flask_uses: 0,
            mana_flask_uses: 0,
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

    pub fn clear(&self) {
        self.inner.lock().clear();
    }
}

/// Shared runtime state exchanged between Capture, Vision, 250Hz Control, Client.txt Watcher, and UI threads.
pub struct SharedState {
    pub vision: RwLock<VisionSnapshot>,
    pub control: RwLock<ControlSnapshot>,
    pub client_log: Arc<RwLock<ClientLogSnapshot>>,
    pub preview_frame: Mutex<Option<Arc<RawFrame>>>,
    pub target_rect: RwLock<ScreenRect>,
    pub logs: LogBuffer,
}

impl Default for SharedState {
    fn default() -> Self {
        Self {
            vision: RwLock::new(VisionSnapshot::default()),
            control: RwLock::new(ControlSnapshot::default()),
            client_log: Arc::new(RwLock::new(ClientLogSnapshot::default())),
            preview_frame: Mutex::new(None),
            target_rect: RwLock::new(ScreenRect::default()),
            logs: LogBuffer::default(),
        }
    }
}
