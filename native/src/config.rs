use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelKind {
    Auto,
    YoloOnnx,
    HeatmapOnnx,
}

impl Default for ModelKind {
    fn default() -> Self {
        Self::Auto
    }
}

impl ModelKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "自动",
            Self::YoloOnnx => "YOLO",
            Self::HeatmapOnnx => "热力图",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExecutionProviderChoice {
    Auto,
    TensorRt,
    Cuda,
    DirectMl,
    Cpu,
}

impl Default for ExecutionProviderChoice {
    fn default() -> Self {
        Self::Auto
    }
}

impl ExecutionProviderChoice {
    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "自动优先",
            Self::TensorRt => "TensorRT",
            Self::Cuda => "CUDA",
            Self::DirectMl => "DirectML",
            Self::Cpu => "CPU",
        }
    }
}

/// Xbox 360 virtual controller button bound to PoE 2 Dodge Roll / Hold-to-Sprint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SprintButton {
    B,
    A,
    X,
    Y,
    Lb,
    Rb,
    Lt,
    Rt,
}

impl Default for SprintButton {
    fn default() -> Self {
        Self::B
    }
}

impl SprintButton {
    pub const ALL: [Self; 8] = [
        Self::B,
        Self::A,
        Self::X,
        Self::Y,
        Self::Lb,
        Self::Rb,
        Self::Lt,
        Self::Rt,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::B => "B (默认闪避)",
            Self::A => "A",
            Self::X => "X",
            Self::Y => "Y",
            Self::Lb => "LB",
            Self::Rb => "RB",
            Self::Lt => "LT 扳机",
            Self::Rt => "RT 扳机",
        }
    }

    /// XInput `wButtons` bitmask for digital buttons (0 for analog triggers LT/RT).
    #[inline]
    pub fn button_mask(self) -> u16 {
        match self {
            Self::A => 0x1000,
            Self::B => 0x2000,
            Self::X => 0x4000,
            Self::Y => 0x8000,
            Self::Lb => 0x0100,
            Self::Rb => 0x0200,
            Self::Lt | Self::Rt => 0,
        }
    }
}

/// Virtual Xbox 360 button binding for a P2 support skill slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SkillButton {
    X,
    Y,
    A,
    B,
    Lb,
    Rb,
    Lt,
    Rt,
}

impl Default for SkillButton {
    fn default() -> Self {
        Self::X
    }
}

impl SkillButton {
    pub const ALL: [Self; 8] = [
        Self::X,
        Self::Y,
        Self::A,
        Self::B,
        Self::Lb,
        Self::Rb,
        Self::Lt,
        Self::Rt,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::X => "X 键",
            Self::Y => "Y 键",
            Self::A => "A 键",
            Self::B => "B 键",
            Self::Lb => "LB 肩键",
            Self::Rb => "RB 肩键",
            Self::Lt => "LT 扳机",
            Self::Rt => "RT 扳机",
        }
    }

    pub fn short_name(self) -> &'static str {
        match self {
            Self::X => "X",
            Self::Y => "Y",
            Self::A => "A",
            Self::B => "B",
            Self::Lb => "LB",
            Self::Rb => "RB",
            Self::Lt => "LT",
            Self::Rt => "RT",
        }
    }

    pub fn combo_short_name(self, hold_lt: bool) -> &'static str {
        if !hold_lt || self == Self::Lt {
            return self.short_name();
        }
        match self {
            Self::X => "LT+X",
            Self::Y => "LT+Y",
            Self::A => "LT+A",
            Self::B => "LT+B",
            Self::Lb => "LT+LB",
            Self::Rb => "LT+RB",
            Self::Rt => "LT+RT",
            Self::Lt => "LT",
        }
    }

    #[inline]
    pub fn button_mask(self) -> u16 {
        match self {
            Self::A => 0x1000,
            Self::B => 0x2000,
            Self::X => 0x4000,
            Self::Y => 0x8000,
            Self::Lb => 0x0100,
            Self::Rb => 0x0200,
            Self::Lt | Self::Rt => 0,
        }
    }
}

/// Virtual Xbox 360 button binding for P2 Life / Mana flasks (PoE 2 default: D-Pad Left / Right).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FlaskButton {
    DPadLeft,
    DPadRight,
    DPadUp,
    DPadDown,
    Lb,
    Rb,
    Lt,
    Rt,
    A,
    B,
    X,
    Y,
}

impl Default for FlaskButton {
    fn default() -> Self {
        Self::DPadLeft
    }
}

impl FlaskButton {
    pub const ALL: [Self; 12] = [
        Self::DPadLeft,
        Self::DPadRight,
        Self::DPadUp,
        Self::DPadDown,
        Self::Lb,
        Self::Rb,
        Self::Lt,
        Self::Rt,
        Self::A,
        Self::B,
        Self::X,
        Self::Y,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::DPadLeft => "方向左 ← (默认血瓶)",
            Self::DPadRight => "方向右 → (默认蓝瓶)",
            Self::DPadUp => "方向上 ↑",
            Self::DPadDown => "方向下 ↓",
            Self::Lb => "LB 肩键",
            Self::Rb => "RB 肩键",
            Self::Lt => "LT 扳机",
            Self::Rt => "RT 扳机",
            Self::A => "A 键",
            Self::B => "B 键",
            Self::X => "X 键",
            Self::Y => "Y 键",
        }
    }

    pub fn short_name(self) -> &'static str {
        match self {
            Self::DPadLeft => "←",
            Self::DPadRight => "→",
            Self::DPadUp => "↑",
            Self::DPadDown => "↓",
            Self::Lb => "LB",
            Self::Rb => "RB",
            Self::Lt => "LT",
            Self::Rt => "RT",
            Self::A => "A",
            Self::B => "B",
            Self::X => "X",
            Self::Y => "Y",
        }
    }

    #[inline]
    pub fn button_mask(self) -> u16 {
        match self {
            Self::DPadUp => 0x0001,
            Self::DPadDown => 0x0002,
            Self::DPadLeft => 0x0004,
            Self::DPadRight => 0x0008,
            Self::Lb => 0x0100,
            Self::Rb => 0x0200,
            Self::A => 0x1000,
            Self::B => 0x2000,
            Self::X => 0x4000,
            Self::Y => 0x8000,
            Self::Lt | Self::Rt => 0,
        }
    }
}

/// Holdable P1 gamepad button/trigger used as a modifier key to forward P1's other inputs to P2.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SyncModifierButton {
    Lb,
    Rb,
    Lt,
    Rt,
    L3,
    R3,
    DPadUp,
    DPadDown,
    DPadLeft,
    DPadRight,
    Back,
    Start,
    A,
    B,
    X,
    Y,
}

impl Default for SyncModifierButton {
    fn default() -> Self {
        Self::Lb
    }
}

impl SyncModifierButton {
    pub const ALL: [Self; 16] = [
        Self::Lb,
        Self::Rb,
        Self::Lt,
        Self::Rt,
        Self::L3,
        Self::R3,
        Self::DPadUp,
        Self::DPadDown,
        Self::DPadLeft,
        Self::DPadRight,
        Self::Back,
        Self::Start,
        Self::A,
        Self::B,
        Self::X,
        Self::Y,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Lb => "LB 肩键 (推荐)",
            Self::Rb => "RB 肩键",
            Self::Lt => "LT 扳机",
            Self::Rt => "RT 扳机",
            Self::L3 => "L3 按下左摇杆",
            Self::R3 => "R3 按下右摇杆",
            Self::DPadUp => "方向上 ↑",
            Self::DPadDown => "方向下 ↓",
            Self::DPadLeft => "方向左 ←",
            Self::DPadRight => "方向右 →",
            Self::Back => "Back / View 视图键",
            Self::Start => "Start / Menu 菜单键",
            Self::A => "A 键",
            Self::B => "B 键",
            Self::X => "X 键",
            Self::Y => "Y 键",
        }
    }

    pub fn short_name(self) -> &'static str {
        match self {
            Self::Lb => "LB",
            Self::Rb => "RB",
            Self::Lt => "LT",
            Self::Rt => "RT",
            Self::L3 => "L3",
            Self::R3 => "R3",
            Self::DPadUp => "↑",
            Self::DPadDown => "↓",
            Self::DPadLeft => "←",
            Self::DPadRight => "→",
            Self::Back => "Back",
            Self::Start => "Start",
            Self::A => "A",
            Self::B => "B",
            Self::X => "X",
            Self::Y => "Y",
        }
    }

    #[inline]
    pub fn button_mask(self) -> u16 {
        match self {
            Self::DPadUp => 0x0001,
            Self::DPadDown => 0x0002,
            Self::DPadLeft => 0x0004,
            Self::DPadRight => 0x0008,
            Self::Start => 0x0010,
            Self::Back => 0x0020,
            Self::L3 => 0x0040,
            Self::R3 => 0x0080,
            Self::Lb => 0x0100,
            Self::Rb => 0x0200,
            Self::A => 0x1000,
            Self::B => 0x2000,
            Self::X => 0x4000,
            Self::Y => 0x8000,
            Self::Lt | Self::Rt => 0,
        }
    }
}

/// Combat trigger gating strategy for cooperative P2 support skill casting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SupportTriggerMode {
    /// Arm P2 whenever top enemy HP bar is detected OR P1 presses a combat skill key
    /// (`X/Y/LB/RB/RT` or `LT+键`, excluding bare `A` loot/interact out of combat).
    HudOrP1Skill,
    /// Arm P2 purely from top enemy HP bar detection (no P1 controller required).
    HudOnly,
    /// Strict dual gate: require BOTH top enemy HP bar AND P1 actively pressing attack.
    StrictHudAndP1,
}

impl Default for SupportTriggerMode {
    fn default() -> Self {
        Self::HudOrP1Skill
    }
}

impl SupportTriggerMode {
    pub fn uses_p1_pad(self) -> bool {
        matches!(self, Self::HudOrP1Skill | Self::StrictHudAndP1)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::HudOrP1Skill => "血条或 P1 施法",
            Self::HudOnly => "仅顶部血条",
            Self::StrictHudAndP1 => "血条且 P1 攻击",
        }
    }
}

/// Combat condition scope for an individual support skill slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SkillCombatScope {
    AnyCombat,
    MobsOnly,
    BossOnly,
    AlwaysInMap,
}

impl Default for SkillCombatScope {
    fn default() -> Self {
        Self::AnyCombat
    }
}

impl SkillCombatScope {
    pub const ALL: [Self; 4] = [
        Self::AnyCombat,
        Self::MobsOnly,
        Self::BossOnly,
        Self::AlwaysInMap,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::AnyCombat => "小怪 + BOSS",
            Self::MobsOnly => "仅小怪 (非 BOSS)",
            Self::BossOnly => "仅 BOSS 战",
            Self::AlwaysInMap => "进图常驻 (含脱战)",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SupportSkillSlotConfig {
    pub enabled: bool,
    pub button: SkillButton,
    /// Hold LT (PoE 2 alternate gamepad skill bar) while pressing `button`.
    pub hold_lt: bool,
    /// Base cast interval in seconds (`0.5 ..= 30.0`).
    pub cooldown_sec: f32,
    /// Button press/hold duration in milliseconds (`60 ..= 6000`; ~95ms = tap, >=350ms = protected channel).
    pub hold_ms: u32,
    pub scope: SkillCombatScope,
}

impl Default for SupportSkillSlotConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            button: SkillButton::X,
            hold_lt: false,
            cooldown_sec: 5.0,
            hold_ms: 95,
            scope: SkillCombatScope::AnyCombat,
        }
    }
}

impl SupportSkillSlotConfig {
    pub fn short_binding(&self) -> &'static str {
        self.button.combo_short_name(self.hold_lt)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    // Vision / Model
    pub model_path: String,
    pub model_kind: ModelKind,
    pub execution_provider: ExecutionProviderChoice,
    pub conf_threshold: f32,
    pub iou_threshold: f32,
    pub detect_interval: u32,
    pub use_interframe_tracker: bool,
    pub ncc_min_score: f32,
    pub top_exclude_ratio: f32,

    // Capture
    pub capture_target: String,

    // Control / Follow
    pub controller_index: u32,
    pub follow_distance: f32,
    pub ramp_distance: f32,
    pub smooth_factor: f32,
    pub lead_seconds: f32,

    // Breadcrumb & Pure Pursuit + Smart Follow
    pub use_pure_pursuit: bool,
    pub breadcrumb_spacing: f32,
    pub lookahead_distance: f32,
    pub enable_stuck_recovery: bool,
    pub enable_p1_stick_feedforward: bool,
    pub enable_occluded_p1_mirror: bool,
    pub occluded_mirror_safe_zone_only: bool,
    pub combat_follow_distance_bonus: f32,

    // PoE 2 Hold-Dodge Auto Sprint
    pub enable_auto_sprint: bool,
    pub sprint_sync_with_p1: bool,
    pub sprint_disable_in_combat: bool,
    pub sprint_button: SprintButton,
    pub sprint_start_distance: f32,
    pub sprint_stop_distance: f32,

    // P1 -> P2 UI Menu Sync (Inventory / Passive Tree Radial Wheel + Visual Desync Guard)
    pub enable_menu_sync: bool,
    pub p1_controller_index: u32,
    pub menu_sync_back: bool,
    pub menu_sync_start: bool,
    pub menu_sync_radial_stick: bool,
    pub menu_sync_b_close: bool,
    pub menu_sync_pause_follow: bool,
    pub menu_sync_visual_guard: bool,

    // P1 Hold-to-Sync Modifier Key (hold configured key -> forward P1's other inputs to P2)
    pub enable_p1_sync_modifier: bool,
    pub p1_sync_modifier_button: SyncModifierButton,
    pub p1_sync_mirror_sticks: bool,

    // Cooperative P2 Support Skill Casting (4 independent slots, smart-gated + LT bar support)
    pub enable_support_skills: bool,
    pub support_trigger_mode: SupportTriggerMode,
    pub support_require_p1_attack: bool,
    pub support_aim_toward_p1: bool,
    pub support_max_cast_distance: f32,
    pub support_global_gap_sec: f32,
    pub support_cooldown_jitter: f32,
    /// Protect charging/channeling support skills (`hold_ms >= 350`) from mid-cast interruption.
    pub support_channel_protect: bool,
    /// Pause P2 auto-follow movement while executing a protected channeling skill.
    pub support_channel_pause_follow: bool,
    pub support_skill_1: SupportSkillSlotConfig,
    pub support_skill_2: SupportSkillSlotConfig,
    pub support_skill_3: SupportSkillSlotConfig,
    pub support_skill_4: SupportSkillSlotConfig,

    // PoE 2 Official Client.txt Live Log Watcher (Zone / Safe Hub / Loading)
    pub enable_client_log_watch: bool,
    pub client_log_path: String,
    pub pause_follow_in_safe_zone: bool,

    // P2 Life / ES / Mana Globe Auto Flask
    pub enable_auto_flask: bool,
    pub enable_life_flask: bool,
    pub life_flask_button: FlaskButton,
    pub life_flask_threshold: f32,
    pub life_flask_cooldown_sec: f32,
    pub life_flask_include_es: bool,
    pub es_flask_threshold: f32,
    pub enable_mana_flask: bool,
    pub mana_flask_button: FlaskButton,
    pub mana_flask_threshold: f32,
    pub mana_flask_cooldown_sec: f32,
    pub flask_wait_while_recovering: bool,
    pub life_flask_emergency_bypass: bool,
    pub flask_only_in_combat: bool,

    // Diagnostic Screenshot & Auto Failure Capture
    pub enable_auto_capture: bool,
    pub auto_capture_interval_sec: f32,
    pub auto_capture_max_files: u32,
    pub auto_capture_on_missing: bool,
    pub auto_capture_on_low_conf: bool,
    pub save_diag_overlay_jpg: bool,

    // Manual override
    pub override_threshold: f32,
    pub override_cooldown_sec: f32,
    pub override_blend_sec: f32,

    // UI & Overlay
    pub overlay_enabled: bool,
    pub show_exclusion_zones: bool,
    pub show_breadcrumbs: bool,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            model_path: discover_default_onnx_model()
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_else(|| "../runs/poe2_yolo11s_p2/weights/best.onnx".to_string()),
            model_kind: ModelKind::Auto,
            execution_provider: ExecutionProviderChoice::Auto,
            conf_threshold: 0.25,
            iou_threshold: 0.45,
            detect_interval: 1,
            use_interframe_tracker: true,
            ncc_min_score: 0.55,
            top_exclude_ratio: 0.16,

            capture_target: "auto".to_string(),

            controller_index: 0,
            follow_distance: 140.0,
            ramp_distance: 110.0,
            smooth_factor: 0.55,
            lead_seconds: 0.09,

            use_pure_pursuit: true,
            breadcrumb_spacing: 36.0,
            lookahead_distance: 160.0,
            enable_stuck_recovery: true,
            enable_p1_stick_feedforward: true,
            enable_occluded_p1_mirror: true,
            occluded_mirror_safe_zone_only: false,
            combat_follow_distance_bonus: 90.0,

            enable_auto_sprint: true,
            sprint_sync_with_p1: true,
            sprint_disable_in_combat: true,
            sprint_button: SprintButton::B,
            sprint_start_distance: 360.0,
            sprint_stop_distance: 220.0,

            enable_menu_sync: false,
            p1_controller_index: 0,
            menu_sync_back: true,
            menu_sync_start: false,
            menu_sync_radial_stick: true,
            menu_sync_b_close: true,
            menu_sync_pause_follow: true,
            menu_sync_visual_guard: true,

            enable_p1_sync_modifier: false,
            p1_sync_modifier_button: SyncModifierButton::Lb,
            p1_sync_mirror_sticks: false,

            enable_support_skills: false,
            support_trigger_mode: SupportTriggerMode::HudOrP1Skill,
            support_require_p1_attack: true,
            support_aim_toward_p1: true,
            support_max_cast_distance: 520.0,
            support_global_gap_sec: 0.55,
            support_cooldown_jitter: 0.20,
            support_channel_protect: true,
            support_channel_pause_follow: true,
            support_skill_1: SupportSkillSlotConfig {
                enabled: true,
                button: SkillButton::X,
                hold_lt: false,
                cooldown_sec: 5.0,
                hold_ms: 95,
                scope: SkillCombatScope::AnyCombat,
            },
            support_skill_2: SupportSkillSlotConfig {
                enabled: false,
                button: SkillButton::Y,
                hold_lt: false,
                cooldown_sec: 4.0,
                hold_ms: 95,
                scope: SkillCombatScope::BossOnly,
            },
            support_skill_3: SupportSkillSlotConfig {
                enabled: false,
                button: SkillButton::X,
                hold_lt: true,
                cooldown_sec: 8.0,
                hold_ms: 95,
                scope: SkillCombatScope::AnyCombat,
            },
            support_skill_4: SupportSkillSlotConfig {
                enabled: false,
                button: SkillButton::Rb,
                hold_lt: false,
                cooldown_sec: 12.0,
                hold_ms: 95,
                scope: SkillCombatScope::AlwaysInMap,
            },

            enable_client_log_watch: true,
            client_log_path: String::new(),
            pause_follow_in_safe_zone: true,

            enable_auto_flask: true,
            enable_life_flask: true,
            life_flask_button: FlaskButton::DPadLeft,
            life_flask_threshold: 0.65,
            life_flask_cooldown_sec: 3.8,
            life_flask_include_es: false,
            es_flask_threshold: 0.35,
            enable_mana_flask: true,
            mana_flask_button: FlaskButton::DPadRight,
            mana_flask_threshold: 0.35,
            mana_flask_cooldown_sec: 4.2,
            flask_wait_while_recovering: true,
            life_flask_emergency_bypass: false,
            flask_only_in_combat: false,

            enable_auto_capture: false,
            auto_capture_interval_sec: 3.0,
            auto_capture_max_files: 200,
            auto_capture_on_missing: true,
            auto_capture_on_low_conf: true,
            save_diag_overlay_jpg: true,

            override_threshold: 3000.0,
            override_cooldown_sec: 1.5,
            override_blend_sec: 0.5,

            overlay_enabled: false,
            show_exclusion_zones: true,
            show_breadcrumbs: true,
        }
    }
}

impl AppConfig {
    pub fn support_slots(&self) -> [&SupportSkillSlotConfig; 4] {
        [
            &self.support_skill_1,
            &self.support_skill_2,
            &self.support_skill_3,
            &self.support_skill_4,
        ]
    }

    pub fn config_path() -> PathBuf {
        PathBuf::from("poe2_follower_settings.json")
    }

    pub fn load() -> Self {
        let path = Self::config_path();
        if let Ok(content) = std::fs::read_to_string(&path) {
            if let Ok(mut cfg) = serde_json::from_str::<AppConfig>(&content) {
                if !Path::new(&cfg.model_path).exists() {
                    if let Some(found) = discover_default_onnx_model() {
                        cfg.model_path = found.to_string_lossy().to_string();
                    }
                }
                return cfg;
            }
        }
        Self::default()
    }

    pub fn save(&self) -> anyhow::Result<()> {
        let path = Self::config_path();
        let json = serde_json::to_string_pretty(self)?;
        std::fs::write(path, json)?;
        Ok(())
    }
}

/// Search common repo-relative and executable-relative locations for exported ONNX weights.
pub fn discover_default_onnx_model() -> Option<PathBuf> {
    let candidates = [
        "runs/poe2_yolo26s_960/weights/best.onnx",
        "../runs/poe2_yolo26s_960/weights/best.onnx",
        "runs/poe2_yolo26s_p2_960/weights/best.onnx",
        "../runs/poe2_yolo26s_p2_960/weights/best.onnx",
        "runs/poe2_yolo11s_p2/weights/best.onnx",
        "../runs/poe2_yolo11s_p2/weights/best.onnx",
        "runs/poe2_yolo11s/weights/best.onnx",
        "../runs/poe2_yolo11s/weights/best.onnx",
        "models/best.onnx",
    ];
    for c in candidates {
        let p = PathBuf::from(c);
        if p.exists() {
            return Some(p);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for rel in [
                "best.onnx",
                "models/best.onnx",
                "../../../runs/poe2_yolo26s_960/weights/best.onnx",
                "../../../runs/poe2_yolo11s_p2/weights/best.onnx",
            ] {
                let p = dir.join(rel);
                if p.exists() {
                    return Some(p);
                }
            }
        }
    }
    None
}

/// Recursively collect `.onnx` files under `dir` up to `max_depth` levels.
fn collect_onnx_recursive(dir: &Path, depth: usize, max_depth: usize, out: &mut Vec<PathBuf>) {
    if depth > max_depth || !dir.is_dir() {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file() {
            if path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("onnx"))
            {
                out.push(path);
            }
        } else if path.is_dir() && depth < max_depth {
            collect_onnx_recursive(&path, depth + 1, max_depth, out);
        }
    }
}

/// Scan workspace & executable-ancestor `runs/` and `models/` directories for all `.onnx` weights
/// (works reliably whether launched from repo root, `native/`, or `native/target/release/`).
pub fn scan_onnx_models() -> Vec<PathBuf> {
    let mut base_dirs: Vec<PathBuf> = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        let mut cur = Some(cwd.as_path());
        for _ in 0..5 {
            if let Some(d) = cur {
                base_dirs.push(d.to_path_buf());
                cur = d.parent();
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent();
        for _ in 0..5 {
            if let Some(d) = cur {
                base_dirs.push(d.to_path_buf());
                cur = d.parent();
            }
        }
    }

    let mut search_roots: Vec<PathBuf> = Vec::new();
    let mut seen_roots = std::collections::HashSet::new();
    for base in &base_dirs {
        for sub in ["runs", "models"] {
            let root = base.join(sub);
            if root.is_dir() {
                let key = std::fs::canonicalize(&root).unwrap_or_else(|_| root.clone());
                if seen_roots.insert(key) {
                    search_roots.push(root);
                }
            }
        }
    }

    let mut found = Vec::new();
    // Also include any `.onnx` placed right beside the executable
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            collect_onnx_recursive(dir, 0, 1, &mut found);
        }
    }
    for root in search_roots {
        collect_onnx_recursive(&root, 0, 3, &mut found);
    }

    // Deduplicate by canonical path, preferring cleaner absolute/canonical paths
    let mut unique = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for p in found {
        let canon = std::fs::canonicalize(&p).unwrap_or_else(|_| p.clone());
        if seen.insert(canon.clone()) {
            // Strip Windows verbatim `\\?\` prefix for cleaner display & ORT compatibility
            let clean = strip_windows_verbatim_prefix(&canon);
            unique.push(clean);
        }
    }
    unique.sort();
    unique
}

fn strip_windows_verbatim_prefix(p: &Path) -> PathBuf {
    let s = p.to_string_lossy();
    if let Some(stripped) = s.strip_prefix(r"\\?\") {
        PathBuf::from(stripped)
    } else {
        p.to_path_buf()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_roundtrip_serde() {
        let mut cfg = AppConfig::default();
        cfg.enable_p1_sync_modifier = true;
        cfg.p1_sync_modifier_button = SyncModifierButton::R3;
        cfg.p1_sync_mirror_sticks = true;
        cfg.support_channel_protect = false;
        cfg.support_channel_pause_follow = false;
        cfg.support_skill_1.hold_ms = 4000;

        let json = serde_json::to_string(&cfg).expect("serialize");
        let parsed: AppConfig = serde_json::from_str(&json).expect("deserialize");
        assert!((parsed.follow_distance - cfg.follow_distance).abs() < 1e-5);
        assert_eq!(parsed.detect_interval, cfg.detect_interval);
        assert_eq!(parsed.use_pure_pursuit, cfg.use_pure_pursuit);
        assert!(parsed.enable_p1_sync_modifier);
        assert_eq!(parsed.p1_sync_modifier_button, SyncModifierButton::R3);
        assert!(parsed.p1_sync_mirror_sticks);
        assert!(!parsed.support_channel_protect);
        assert!(!parsed.support_channel_pause_follow);
        assert_eq!(parsed.support_skill_1.hold_ms, 4000);
    }

    #[test]
    fn scan_onnx_models_finds_workspace_exports_from_any_subdir() {
        let models = scan_onnx_models();
        let runs_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("runs");
        if runs_dir.join("poe2_yolo26s_960/weights/best.onnx").is_file() {
            assert!(
                models.iter().any(|p| p.to_string_lossy().contains("poe2_yolo26s_960")),
                "expected poe2_yolo26s_960 in scanned models: {models:?}"
            );
            assert!(
                models.len() >= 2,
                "expected multiple ONNX models discovered, got {models:?}"
            );
        }
    }
}
