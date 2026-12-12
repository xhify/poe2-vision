pub mod components;
pub mod gamepad_tester;
pub mod overlay;
pub mod preview;
pub mod theme;

use crate::capture::recorder::GlobalHotkeyEdge;
use crate::capture::{CaptureTargetOption, list_capture_targets};
use crate::config::{
    AppConfig, ExecutionProviderChoice, FlaskButton, ModelKind, SkillButton, SkillCombatScope,
    SprintButton, SupportSkillSlotConfig, SupportTriggerMode, SyncModifierButton, scan_onnx_models,
};
use crate::control::gamepad_input::{GamepadSlotInfo, list_xinput_gamepads, read_xinput_state};
use crate::control::hidhide::{GameViewReport, HidHideStatus, probe_game_view};
use crate::control::p1_sync_modifier::detect_pressed_sync_modifier;
use crate::game_log::{ClientLogSnapshot, ZoneKind};
use crate::pipeline::FollowerEngine;
use crate::state::{
    CombatState, ControlMode, ControlSnapshot, LogEntry, LogLevel, SideUiState, VisionSnapshot,
};
use crate::ui::components::{
    GlyphIcon, apple_segmented_control, apple_slider_f32, apple_slider_u32, apple_toggle,
    disclosure_header_button, format_model_label, grouped_section, labeled_value_row,
    mini_stick_visualizer, page_header, primary_action_button, responsive_two_columns,
    secondary_button, section_divider, sidebar_group_header, sidebar_nav_item, status_badge,
    toggle_row, toolbar_button, vertical_divider, vitals_meter_row,
};
use crate::ui::gamepad_tester::{GamepadTesterAction, GamepadTesterPanel};
use crate::ui::overlay::show_native_overlay;
use crate::ui::preview::{PreviewPanel, PreviewStatus};
use crate::ui::theme::{Palette, grouped_frame, setup_theme_and_fonts};
use egui::{
    Align, Color32, ComboBox, CornerRadius, Frame, Key, Layout, Margin, RichText, ScrollArea,
    Sense, Stroke, StrokeKind, Ui, Vec2, vec2,
};
use std::path::PathBuf;
use std::time::{Duration, Instant};

/// Top-level workspace pages selectable from the left macOS navigation sidebar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AppPage {
    Monitor,
    General,
    Vision,
    Follow,
    Combat,
    Gamepad,
    Diagnostics,
    Logs,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LogFilter {
    All,
    WarnAndError,
}

pub struct PoE2App {
    engine: FollowerEngine,
    preview: PreviewPanel,
    capture_targets: Vec<CaptureTargetOption>,
    onnx_models: Vec<PathBuf>,
    gamepads: Vec<GamepadSlotInfo>,
    hidhide: HidHideStatus,
    /// Last "game view" self-test (what a non-whitelisted process such as PoE 2 can see).
    game_view: Option<Result<GameViewReport, String>>,
    dirty_config: bool,
    last_save: Instant,

    // Apple HIG left-rail multi-page workspace state
    active_page: AppPage,
    sidebar_open: bool,
    monitor_logs_open: bool,
    log_filter: LogFilter,
    gamepad_tester: GamepadTesterPanel,
    f9_hotkey: GlobalHotkeyEdge,
    confirm_reset_defaults: bool,
    capturing_sync_modifier: bool,
}

impl PoE2App {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        setup_theme_and_fonts(&cc.egui_ctx);
        let cfg = AppConfig::load();
        let engine = FollowerEngine::new(cfg);

        // Allow launching directly onto a specific page for quick access / visual QA
        let mut initial_page = AppPage::Monitor;
        for arg in std::env::args() {
            if arg == "--gamepad-test" {
                initial_page = AppPage::Gamepad;
            } else if let Some(val) = arg.strip_prefix("--page=") {
                initial_page = match val {
                    "general" => AppPage::General,
                    "vision" => AppPage::Vision,
                    "follow" => AppPage::Follow,
                    "combat" => AppPage::Combat,
                    "gamepad" => AppPage::Gamepad,
                    "diagnostics" => AppPage::Diagnostics,
                    "logs" => AppPage::Logs,
                    _ => AppPage::Monitor,
                };
            }
        }

        Self {
            engine,
            preview: PreviewPanel::default(),
            capture_targets: list_capture_targets(),
            onnx_models: scan_onnx_models(),
            gamepads: list_xinput_gamepads(),
            hidhide: HidHideStatus::detect(),
            game_view: None,
            dirty_config: false,
            last_save: Instant::now(),
            active_page: initial_page,
            sidebar_open: true,
            monitor_logs_open: false,
            log_filter: LogFilter::All,
            gamepad_tester: GamepadTesterPanel::default(),
            f9_hotkey: GlobalHotkeyEdge::new(GlobalHotkeyEdge::VK_F9),
            confirm_reset_defaults: false,
            capturing_sync_modifier: false,
        }
    }

    fn set_page(&mut self, next: AppPage) {
        self.capturing_sync_modifier = false;
        if self.active_page == AppPage::Gamepad && next != AppPage::Gamepad {
            self.gamepad_tester.stop_all_rumble();
        }
        if next == AppPage::Gamepad && self.active_page != AppPage::Gamepad {
            self.gamepads = list_xinput_gamepads();
        }
        self.active_page = next;
    }

    fn save_config_if_dirty(&mut self, force: bool) {
        if self.dirty_config && (force || self.last_save.elapsed() >= Duration::from_millis(600)) {
            let cfg = self.engine.config.read().clone();
            if let Err(e) = cfg.save() {
                self.engine
                    .shared
                    .logs
                    .warn(format!("保存配置失败: {e}"));
            }
            self.dirty_config = false;
            self.last_save = Instant::now();
        }
    }

    fn toggle_running(&mut self) {
        if self.engine.is_running() {
            self.engine.stop();
        } else if let Err(e) = self.engine.start() {
            self.engine.shared.logs.error(format!("启动失败: {e}"));
        }
    }

    fn hidhide_alert_dot(&self) -> Option<Color32> {
        // A real game-view measurement beats the (admin-only, usually unknown) CLI state.
        if let Some(Ok(report)) = &self.game_view {
            return if report.ok { None } else { Some(Palette::SYSTEM_RED) };
        }
        match (
            self.hidhide.driver_installed,
            self.hidhide.cloak_enabled,
            self.hidhide.self_whitelisted,
        ) {
            (true, Some(true), Some(true)) => None,
            (true, _, _) => Some(Palette::SYSTEM_AMBER),
            (false, _, _) => Some(Palette::SYSTEM_RED),
        }
    }

    fn current_target_label(&self, target_id: &str) -> String {
        self.capture_targets
            .iter()
            .find(|t| t.id == target_id)
            .map(|t| t.label.clone())
            .unwrap_or_else(|| target_id.to_string())
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        if ctx.wants_keyboard_input() {
            return;
        }
        let (
            toggle_run,
            toggle_sidebar,
            toggle_logs,
            toggle_gamepad,
            toggle_support,
            go_monitor,
            page_key,
        ) = ctx.input(|i| {
            let toggle_run = i.key_pressed(Key::F8);
            let cmd = i.modifiers.command;
            let toggle_sidebar = cmd && i.key_pressed(Key::B);
            let toggle_logs = cmd && i.key_pressed(Key::L);
            let toggle_gamepad = cmd && i.key_pressed(Key::G);
            let toggle_support = cmd && i.key_pressed(Key::K);
            let go_monitor = i.key_pressed(Key::Escape);
            let page_key = if cmd && i.key_pressed(Key::Num1) {
                Some(AppPage::Monitor)
            } else if cmd && i.key_pressed(Key::Num2) {
                Some(AppPage::General)
            } else if cmd && i.key_pressed(Key::Num3) {
                Some(AppPage::Vision)
            } else if cmd && i.key_pressed(Key::Num4) {
                Some(AppPage::Follow)
            } else if cmd && i.key_pressed(Key::Num5) {
                Some(AppPage::Combat)
            } else if cmd && i.key_pressed(Key::Num6) {
                Some(AppPage::Gamepad)
            } else if cmd && i.key_pressed(Key::Num7) {
                Some(AppPage::Diagnostics)
            } else if cmd && i.key_pressed(Key::Num8) {
                Some(AppPage::Logs)
            } else {
                None
            };
            (
                toggle_run,
                toggle_sidebar,
                toggle_logs,
                toggle_gamepad,
                toggle_support,
                go_monitor,
                page_key,
            )
        });

        if toggle_run {
            self.toggle_running();
        }
        if toggle_sidebar {
            self.sidebar_open = !self.sidebar_open;
        }
        if toggle_logs {
            if self.active_page == AppPage::Monitor {
                self.monitor_logs_open = !self.monitor_logs_open;
            } else {
                self.set_page(AppPage::Logs);
            }
        }
        if toggle_gamepad {
            if self.active_page == AppPage::Gamepad {
                self.set_page(AppPage::Monitor);
            } else {
                self.set_page(AppPage::Gamepad);
            }
        }
        if toggle_support {
            let mut cfg = self.engine.config.write();
            cfg.enable_support_skills = !cfg.enable_support_skills;
            let state_str = if cfg.enable_support_skills {
                "已开启"
            } else {
                "已暂停"
            };
            drop(cfg);
            self.dirty_config = true;
            self.engine
                .shared
                .logs
                .info(format!("辅助协同施法 {state_str} (Ctrl+K)"));
        }
        if go_monitor && self.active_page != AppPage::Monitor {
            self.set_page(AppPage::Monitor);
        }
        if let Some(p) = page_key {
            self.set_page(p);
        }
    }

    /// Unified, decluttered macOS top window toolbar (global runtime status + core live controls).
    #[allow(clippy::too_many_arguments)]
    fn show_toolbar(
        &mut self,
        ctx: &egui::Context,
        running: bool,
        model_loading: bool,
        vision: &VisionSnapshot,
        control: &ControlSnapshot,
        client_log: &ClientLogSnapshot,
        overlay_enabled: bool,
        support_enabled: bool,
    ) {
        egui::TopBottomPanel::top("macos_toolbar")
            .exact_height(48.0)
            .show_separator_line(false)
            .frame(
                Frame::new()
                    .fill(Palette::TOOLBAR_BG)
                    .inner_margin(Margin::symmetric(14, 0)),
            )
            .show(ctx, |ui| {
                // Single-edge macOS bottom hairline separator
                let panel_rect = ui.max_rect().expand2(vec2(14.0, 0.0));
                ui.painter().line_segment(
                    [panel_rect.left_bottom(), panel_rect.right_bottom()],
                    Stroke::new(1.0_f32, Palette::SEPARATOR),
                );

                ui.horizontal_centered(|ui| {
                    // Leading: Navigation Sidebar toggle + App Title + Live Status Pills
                    if toolbar_button(
                        ui,
                        GlyphIcon::Sidebar,
                        None,
                        self.sidebar_open,
                        None,
                        "展开或收起左侧导航栏 (Ctrl+B)",
                    )
                    .clicked()
                    {
                        self.sidebar_open = !self.sidebar_open;
                    }

                    vertical_divider(ui, 18.0);

                    ui.label(
                        RichText::new("PoE 2 跟随助手")
                            .size(14.5)
                            .strong()
                            .color(Palette::LABEL_PRIMARY),
                    );

                    ui.add_space(4.0);

                    if running {
                        status_badge(
                            ui,
                            "运行中",
                            Some(Palette::SYSTEM_GREEN),
                            Palette::SYSTEM_GREEN,
                            Palette::SYSTEM_GREEN_FILL,
                        );
                        if vision.combat.state != CombatState::OutOfCombat {
                            let (cb_text, cb_dot, cb_fg, cb_bg) = match vision.combat.state {
                                CombatState::BossFight => {
                                    let txt = match vision.combat.boss_hp_ratio {
                                        Some(hp) => format!("BOSS 战 {:.0}%", hp * 100.0),
                                        None => "BOSS 战".to_string(),
                                    };
                                    (
                                        txt,
                                        Palette::SYSTEM_RED,
                                        Palette::SYSTEM_RED,
                                        Palette::SYSTEM_RED_FILL,
                                    )
                                }
                                CombatState::NormalCombat => (
                                    "交战中".to_string(),
                                    Palette::SYSTEM_AMBER,
                                    Palette::SYSTEM_AMBER,
                                    Palette::SYSTEM_AMBER_FILL,
                                ),
                                CombatState::OutOfCombat => unreachable!(),
                            };
                            status_badge(ui, &cb_text, Some(cb_dot), cb_fg, cb_bg).on_hover_text(
                                format!(
                                    "当前顶部动态过滤高度: {:.0}% (脱战 0% / 小怪 8% / BOSS 战扩至设定上限)",
                                    vision.combat.effective_top_exclude_ratio * 100.0
                                ),
                            );
                        }

                        if control.menu_sync_paused {
                            let ms_txt = if control.menu_sync_radial {
                                "轮盘同步"
                            } else {
                                "界面同步暂停"
                            };
                            if status_badge(
                                ui,
                                ms_txt,
                                Some(Palette::ACCENT_BLUE),
                                Palette::ACCENT_BLUE,
                                Palette::ACCENT_BLUE_FILL,
                            )
                            .interact(Sense::click())
                            .on_hover_text("已暂停自动跟随以免拉偏界面光标，点击可立即恢复跟随")
                            .clicked()
                            {
                                self.engine.clear_menu_sync_pause();
                            }
                        }

                        if control.p1_sync_mod_active {
                            let mod_txt = control
                                .p1_sync_mod_summary
                                .as_deref()
                                .unwrap_or("同步遥控中");
                            status_badge(
                                ui,
                                mod_txt,
                                Some(Palette::P2_CYAN),
                                Palette::P2_CYAN,
                                Palette::P2_CYAN_FILL,
                            )
                            .on_hover_text("P1 正在按住同步键实时转发按键至 P2");
                        }
                    } else if model_loading {
                        status_badge(
                            ui,
                            "加载模型中",
                            Some(Palette::SYSTEM_AMBER),
                            Palette::SYSTEM_AMBER,
                            Palette::SYSTEM_AMBER_FILL,
                        );
                    } else {
                        status_badge(
                            ui,
                            "待机",
                            Some(Palette::LABEL_TERTIARY),
                            Palette::LABEL_SECONDARY,
                            Palette::CONTROL_BG,
                        );
                    }

                    // Live PoE 2 Client.txt Zone / Safe Hub badge
                    if client_log.enabled && client_log.connected {
                        let (z_txt, z_dot, z_fg, z_bg) = if client_log.is_loading {
                            (
                                "过图加载".to_string(),
                                Palette::SYSTEM_AMBER,
                                Palette::SYSTEM_AMBER,
                                Palette::SYSTEM_AMBER_FILL,
                            )
                        } else if client_log.zone_kind.is_safe_zone() {
                            (
                                format!("{} · 安全区", client_log.zone_kind.short_label()),
                                Palette::ACCENT_BLUE,
                                Palette::ACCENT_BLUE,
                                Palette::ACCENT_BLUE_FILL,
                            )
                        } else if client_log.zone_kind == ZoneKind::CombatArea {
                            let label = if let Some(lvl) = client_log.area_level {
                                format!("战斗图 Lv.{lvl}")
                            } else {
                                "战斗地图".to_string()
                            };
                            (
                                label,
                                Palette::SYSTEM_GREEN,
                                Palette::LABEL_SECONDARY,
                                Palette::CONTROL_BG,
                            )
                        } else {
                            (
                                "日志已连".to_string(),
                                Palette::LABEL_TERTIARY,
                                Palette::LABEL_SECONDARY,
                                Palette::CONTROL_BG,
                            )
                        };
                        let hover_tip = format!(
                            "Client.txt 实时区域感知\n当前区域: {}\n内部 ID: {}\n分类: {}\n文件: {}",
                            client_log.display_zone(),
                            client_log.area_id.as_deref().unwrap_or("--"),
                            client_log.zone_kind.short_label(),
                            client_log.log_path
                        );
                        status_badge(ui, &z_txt, Some(z_dot), z_fg, z_bg).on_hover_text(hover_tip);
                    }

                    // Trailing controls (right-to-left): only true global live actions
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if primary_action_button(ui, running, model_loading).clicked() {
                            self.toggle_running();
                        }

                        ui.add_space(2.0);
                        vertical_divider(ui, 18.0);
                        ui.add_space(2.0);

                        if toolbar_button(
                            ui,
                            GlyphIcon::Reset,
                            Some("重置"),
                            false,
                            None,
                            "手动重置 Kalman / NCC / 光流状态",
                        )
                        .clicked()
                        {
                            self.engine.reset_trackers();
                            self.engine
                                .shared
                                .logs
                                .info("已手动重置 Kalman / NCC / 光流状态");
                        }

                        if toolbar_button(
                            ui,
                            GlyphIcon::Camera,
                            Some("截图"),
                            false,
                            None,
                            "立刻保存当前画面原图 + 诊断标注图 + JSON（游戏内全局热键 F9）",
                        )
                        .clicked()
                        {
                            self.engine.capture_manual_snapshot();
                        }

                        if toolbar_button(
                            ui,
                            GlyphIcon::Spark,
                            Some("辅助"),
                            support_enabled,
                            if support_enabled && control.active_skill_button.is_some() {
                                Some(Palette::SYSTEM_GREEN)
                            } else {
                                None
                            },
                            "一键开关 2 槽辅助协同施法（快捷键 Ctrl+K）",
                        )
                        .clicked()
                        {
                            self.engine.config.write().enable_support_skills = !support_enabled;
                            self.dirty_config = true;
                        }

                        if toolbar_button(
                            ui,
                            GlyphIcon::Overlay,
                            Some("悬浮层"),
                            overlay_enabled,
                            None,
                            "快速开关原生硬件透明叠加层（置顶/鼠标穿透）",
                        )
                        .clicked()
                        {
                            self.engine.config.write().overlay_enabled = !overlay_enabled;
                            self.dirty_config = true;
                        }
                    });
                });
            });
    }

    /// Native macOS Source List Navigation Sidebar on the left edge (switches main workspace pages).
    #[allow(clippy::too_many_arguments)]
    fn show_navigation_sidebar(
        &mut self,
        ctx: &egui::Context,
        running: bool,
        model_loading: bool,
        det_name: &str,
        det_backend: &str,
        control: &ControlSnapshot,
        client_log: &ClientLogSnapshot,
        log_count: usize,
        log_alert_dot: Option<Color32>,
    ) {
        if !self.sidebar_open {
            return;
        }

        let hidhide_dot = self.hidhide_alert_dot();
        let saved_cnt = self.engine.capture_saved_count();
        let gp_connected = self.gamepads.len();

        egui::SidePanel::left("navigation_rail")
            .default_width(200.0)
            .min_width(180.0)
            .max_width(238.0)
            .resizable(true)
            .show_separator_line(false)
            .frame(
                Frame::new()
                    .fill(Palette::SIDEBAR_BG)
                    .inner_margin(Margin {
                        left: 10,
                        right: 10,
                        top: 8,
                        bottom: 10,
                    }),
            )
            .show(ctx, |ui| {
                // Single-edge macOS right hairline divider
                let panel_rect = ui.max_rect();
                let sep_x = panel_rect.right() + 10.0;
                ui.painter().line_segment(
                    [
                        egui::pos2(sep_x, panel_rect.top() - 8.0),
                        egui::pos2(sep_x, panel_rect.bottom() + 10.0),
                    ],
                    Stroke::new(1.0_f32, Palette::SEPARATOR),
                );

                // Pinned bottom runtime summary footer (reserve exact height so nav list scrolls cleanly)
                let footer_h = 68.0;
                let nav_h = (ui.available_height() - footer_h).max(120.0);

                ui.allocate_ui_with_layout(
                    vec2(ui.available_width(), nav_h),
                    Layout::top_down(Align::Min),
                    |ui| {
                        ScrollArea::vertical()
                            .id_salt("nav_rail_scroll")
                            .auto_shrink([false, false])
                            .show(ui, |ui| {
                                ui.spacing_mut().item_spacing.y = 2.0;

                                // Group 1: Live Monitoring
                                sidebar_group_header(ui, "运行视图");
                                let monitor_dot = running.then_some(Palette::SYSTEM_GREEN);
                                if sidebar_nav_item(
                                    ui,
                                    GlyphIcon::Monitor,
                                    "实时监控",
                                    self.active_page == AppPage::Monitor,
                                    monitor_dot,
                                    None,
                                    "全屏实时游戏画面预览与追踪标注 (Ctrl+1)",
                                )
                                .clicked()
                                {
                                    self.set_page(AppPage::Monitor);
                                }

                                // Group 2: Core Configuration
                                sidebar_group_header(ui, "功能配置");
                                let general_dot = if client_log.enabled && client_log.connected {
                                    if client_log.is_loading {
                                        Some(Palette::SYSTEM_AMBER)
                                    } else if client_log.zone_kind.is_safe_zone() {
                                        Some(Palette::ACCENT_BLUE)
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                };
                                if sidebar_nav_item(
                                    ui,
                                    GlyphIcon::Sliders,
                                    "基础设置",
                                    self.active_page == AppPage::General,
                                    general_dot,
                                    None,
                                    "采集目标、ONNX 模型、Client.txt 监听与悬浮层设置 (Ctrl+2)",
                                )
                                .clicked()
                                {
                                    self.set_page(AppPage::General);
                                }

                                let saved_badge = (saved_cnt > 0).then(|| format!("{saved_cnt}"));
                                if sidebar_nav_item(
                                    ui,
                                    GlyphIcon::Eye,
                                    "视觉识别",
                                    self.active_page == AppPage::Vision,
                                    None,
                                    saved_badge.as_deref(),
                                    "YOLO 置信度、血条动态屏蔽与 F9 诊断截图采样 (Ctrl+3)",
                                )
                                .clicked()
                                {
                                    self.set_page(AppPage::Vision);
                                }

                                let follow_dot = if control.p1_sync_mod_active {
                                    Some(Palette::P2_CYAN)
                                } else if control.sprint_active {
                                    Some(Palette::SYSTEM_AMBER)
                                } else if control.menu_sync_paused {
                                    Some(Palette::ACCENT_BLUE)
                                } else {
                                    None
                                };
                                if sidebar_nav_item(
                                    ui,
                                    GlyphIcon::Compass,
                                    "跟随控制",
                                    self.active_page == AppPage::Follow,
                                    follow_dot,
                                    None,
                                    "Pure Pursuit 路径跟随、远距离自动疾跑、按住同步键与 P1/P2 界面同步 (Ctrl+4)",
                                )
                                .clicked()
                                {
                                    self.set_page(AppPage::Follow);
                                }

                                let combat_dot = if control.active_flask_label.is_some() {
                                    Some(Palette::SYSTEM_RED)
                                } else if control.active_skill_button.is_some() {
                                    Some(Palette::SYSTEM_GREEN)
                                } else {
                                    None
                                };
                                let enabled_slots = {
                                    let cfg = self.engine.config.read();
                                    if cfg.enable_support_skills {
                                        cfg.support_slots().iter().filter(|s| s.enabled).count()
                                    } else {
                                        0
                                    }
                                };
                                let combat_badge =
                                    (enabled_slots > 0).then(|| format!("{enabled_slots}槽"));
                                if sidebar_nav_item(
                                    ui,
                                    GlyphIcon::Spark,
                                    "战斗辅助",
                                    self.active_page == AppPage::Combat,
                                    combat_dot,
                                    combat_badge.as_deref(),
                                    "P2 自动喝血蓝瓶、4 槽位辅助协同施法按键与释放频率配置 (Ctrl+5)",
                                )
                                .clicked()
                                {
                                    self.set_page(AppPage::Combat);
                                }

                                // Group 3: Peripherals & System
                                sidebar_group_header(ui, "外设与系统");
                                let gp_badge = format!("{gp_connected}/4");
                                if sidebar_nav_item(
                                    ui,
                                    GlyphIcon::Gamepad,
                                    "手柄管理",
                                    self.active_page == AppPage::Gamepad,
                                    None,
                                    Some(&gp_badge),
                                    "4 槽位手柄输入测试、震动辨识、P1/P2 绑定与手动接管 (Ctrl+6 / Ctrl+G)",
                                )
                                .clicked()
                                {
                                    self.set_page(AppPage::Gamepad);
                                }

                                if sidebar_nav_item(
                                    ui,
                                    GlyphIcon::Shield,
                                    "系统诊断",
                                    self.active_page == AppPage::Diagnostics,
                                    hidhide_dot,
                                    None,
                                    "HidHide 防冲突检测、运行环境与恢复默认配置 (Ctrl+7)",
                                )
                                .clicked()
                                {
                                    self.set_page(AppPage::Diagnostics);
                                }

                                let log_badge = (log_count > 0).then(|| format!("{log_count}"));
                                if sidebar_nav_item(
                                    ui,
                                    GlyphIcon::Terminal,
                                    "运行日志",
                                    self.active_page == AppPage::Logs,
                                    log_alert_dot,
                                    log_badge.as_deref(),
                                    "完整活动日志控制台与异常筛选 (Ctrl+8)",
                                )
                                .clicked()
                                {
                                    self.set_page(AppPage::Logs);
                                }
                            });
                    },
                );

                // Bottom pinned compact runtime status card (replaces noisy toolbar EP/ViGEm badges)
                section_divider(ui);
                let footer_w = ui.available_width();
                let (foot_rect, foot_resp) =
                    ui.allocate_exact_size(vec2(footer_w, 48.0), Sense::click());
                if ui.is_rect_visible(foot_rect) {
                    let painter = ui.painter();
                    let bg = if foot_resp.hovered() {
                        Palette::CONTROL_BG
                    } else {
                        Palette::GROUP_BG
                    };
                    painter.rect_filled(foot_rect, 8.0, bg);
                    painter.rect_stroke(
                        foot_rect,
                        8.0,
                        Stroke::new(1.0_f32, Palette::BORDER_SUBTLE),
                        StrokeKind::Inside,
                    );

                    // Row 1: Backend EP
                    let ep_dot = if model_loading {
                        Palette::SYSTEM_AMBER
                    } else if det_backend == "NONE" {
                        Palette::LABEL_TERTIARY
                    } else {
                        Palette::ACCENT_BLUE
                    };
                    let ep_txt = if model_loading {
                        "推理后端 · 加载中".to_string()
                    } else {
                        format!("推理 · {det_backend}")
                    };
                    painter.circle_filled(
                        egui::pos2(foot_rect.left() + 12.0, foot_rect.top() + 15.0),
                        3.0,
                        ep_dot,
                    );
                    let g1 = painter.layout_no_wrap(
                        ep_txt,
                        egui::FontId::monospace(10.5),
                        Palette::LABEL_SECONDARY,
                    );
                    painter.galley(
                        egui::pos2(foot_rect.left() + 21.0, foot_rect.top() + 15.0 - g1.size().y * 0.5),
                        g1,
                        Palette::LABEL_SECONDARY,
                    );

                    // Row 2: ViGEm virtual controller status
                    let (vg_dot, vg_txt, vg_col) = if !running {
                        (
                            Palette::LABEL_TERTIARY,
                            "ViGEm · 待机",
                            Palette::LABEL_TERTIARY,
                        )
                    } else if control.vigem_connected {
                        (
                            Palette::SYSTEM_GREEN,
                            "ViGEm · 已连接",
                            Palette::SYSTEM_GREEN,
                        )
                    } else {
                        (
                            Palette::SYSTEM_RED,
                            "ViGEm · 异常",
                            Palette::SYSTEM_RED,
                        )
                    };
                    painter.circle_filled(
                        egui::pos2(foot_rect.left() + 12.0, foot_rect.top() + 33.0),
                        3.0,
                        vg_dot,
                    );
                    let g2 = painter.layout_no_wrap(
                        vg_txt.to_owned(),
                        egui::FontId::monospace(10.5),
                        vg_col,
                    );
                    painter.galley(
                        egui::pos2(foot_rect.left() + 21.0, foot_rect.top() + 33.0 - g2.size().y * 0.5),
                        g2,
                        vg_col,
                    );
                }
                if foot_resp
                    .on_hover_text(format!(
                        "模型: {det_name}\n后端: {det_backend}\nViGEm: {}\n点击前往「系统诊断」",
                        control.vigem_status
                    ))
                    .clicked()
                {
                    self.set_page(AppPage::Diagnostics);
                }
            });
    }

    // -------------------------------------------------------------------------
    // Page 1: Live Monitor (Full-Stage Preview + Collapsible Compact Log Bar)
    // -------------------------------------------------------------------------
    #[allow(clippy::too_many_arguments)]
    fn show_page_monitor(
        &mut self,
        ui: &mut Ui,
        cfg: &AppConfig,
        vision: &VisionSnapshot,
        control: &ControlSnapshot,
        logs: &[LogEntry],
        running: bool,
        model_loading: bool,
        det_name: &str,
        det_backend: &str,
        target_label: &str,
    ) {
        let total_h = ui.available_height();
        let drawer_h = if self.monitor_logs_open {
            (total_h * 0.24).clamp(124.0, 196.0)
        } else {
            34.0
        };
        let preview_h = (total_h - drawer_h - 10.0).max(200.0);

        let preview_status = PreviewStatus {
            running,
            model_loading,
            det_name,
            det_backend,
            target_label,
        };
        ui.allocate_ui(Vec2::new(ui.available_width(), preview_h), |ui| {
            self.preview
                .show(ui, cfg, vision, control, &preview_status);
        });

        ui.add_space(10.0);
        self.show_log_drawer(ui, logs, drawer_h);
    }

    // -------------------------------------------------------------------------
    // Page 2: General Settings (Capture / Model / Client.txt / Display)
    // -------------------------------------------------------------------------
    fn show_page_general(
        &mut self,
        ui: &mut Ui,
        det_backend: &str,
        client_log: &ClientLogSnapshot,
        changed: &mut bool,
        reload_model: &mut bool,
        sync_client_log: &mut bool,
    ) {
        page_header(
            ui,
            "基础设置",
            "配置 WGC 捕捉窗口、ONNX 视觉加速、Client.txt 安全区监听与透明叠加层。",
            |ui| {
                if secondary_button(ui, "刷新捕捉目标")
                    .on_hover_text("重新枚举当前可见窗口与显示器")
                    .clicked()
                {
                    self.capture_targets = list_capture_targets();
                }
            },
        );

        ScrollArea::vertical()
            .id_salt("page_general_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                responsive_two_columns(ui, |ui, col| {
                    if col == 0 {
                        self.card_capture_and_engine(ui, det_backend, changed, reload_model);
                        self.card_display_and_overlay(ui, changed);
                    } else {
                        self.card_client_log_watcher(ui, client_log, changed, sync_client_log);
                    }
                });
            });
    }

    // -------------------------------------------------------------------------
    // Page 3: Vision & Detection (YOLO / Top HUD / Diagnostic Capture)
    // -------------------------------------------------------------------------
    fn show_page_vision(
        &mut self,
        ui: &mut Ui,
        det_name: &str,
        changed: &mut bool,
        reload_model: &mut bool,
    ) {
        page_header(
            ui,
            "视觉识别",
            "调节目标检测阈值、动态血条过滤上限与 F9 / 后台异常截图采样。",
            |ui| {
                if secondary_button(ui, "立即截图 (F9)").clicked() {
                    self.engine.capture_manual_snapshot();
                }
                if secondary_button(ui, "重置跟踪器").clicked() {
                    self.engine.reset_trackers();
                    self.engine
                        .shared
                        .logs
                        .info("已手动重置 Kalman / NCC / 光流状态");
                }
            },
        );

        ScrollArea::vertical()
            .id_salt("page_vision_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                responsive_two_columns(ui, |ui, col| {
                    if col == 0 {
                        self.card_detection_params(ui, changed, reload_model);
                        self.card_combat_hud_filter(ui, det_name, changed);
                    } else {
                        self.card_diagnostic_capture(ui, changed);
                    }
                });
            });
    }

    // -------------------------------------------------------------------------
    // Page 4: Follow Control (Pure Pursuit + Auto-Sprint + Menu Sync)
    // -------------------------------------------------------------------------
    fn show_page_follow(
        &mut self,
        ui: &mut Ui,
        vision: &VisionSnapshot,
        control: &ControlSnapshot,
        changed: &mut bool,
    ) {
        page_header(
            ui,
            "跟随控制",
            "精调 Pure Pursuit 路径手感、远距离长按闪避疾跑、P1 按住同步键单手遥控与 P1 / P2 视觉闭环背包同步。",
            |_ui| {},
        );

        ScrollArea::vertical()
            .id_salt("page_follow_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                responsive_two_columns(ui, |ui, col| {
                    if col == 0 {
                        self.card_follow_motion(ui, changed);
                        self.card_p1_sync_modifier(ui, control, changed);
                    } else {
                        self.card_auto_sprint(ui, changed);
                        self.card_menu_sync(ui, vision, control, changed);
                    }
                });
            });
    }

    // -------------------------------------------------------------------------
    // Page 5: Combat Assistance (P2 Auto-Flask + 4-Slot Support Skill Studio)
    // -------------------------------------------------------------------------
    fn show_page_combat(
        &mut self,
        ui: &mut Ui,
        vision: &VisionSnapshot,
        control: &ControlSnapshot,
        changed: &mut bool,
    ) {
        page_header(
            ui,
            "战斗辅助",
            "独立配置 P2 血球护盾自动喝药，以及 4 槽位辅助协同施法的按键、LT 组合栏、触发时机与释放频率。",
            |ui| {
                let (cb_txt, cb_dot, cb_fg, cb_bg) = match vision.combat.state {
                    CombatState::BossFight => (
                        "BOSS 战",
                        Palette::SYSTEM_RED,
                        Palette::SYSTEM_RED,
                        Palette::SYSTEM_RED_FILL,
                    ),
                    CombatState::NormalCombat => (
                        "交战中",
                        Palette::SYSTEM_AMBER,
                        Palette::SYSTEM_AMBER,
                        Palette::SYSTEM_AMBER_FILL,
                    ),
                    CombatState::OutOfCombat => (
                        "脱战",
                        Palette::LABEL_TERTIARY,
                        Palette::LABEL_SECONDARY,
                        Palette::GROUP_BG,
                    ),
                };
                status_badge(ui, cb_txt, Some(cb_dot), cb_fg, cb_bg);

                if vision.p2_vitals.hud_visible {
                    let hp = (vision.p2_vitals.hp_ratio.unwrap_or(0.0) * 100.0).round();
                    let mp = (vision.p2_vitals.mana_ratio.unwrap_or(0.0) * 100.0).round();
                    let txt = if vision.p2_vitals.es_present {
                        let es = (vision.p2_vitals.es_ratio.unwrap_or(0.0) * 100.0).round();
                        format!("P2 HP {hp:.0}% · ES {es:.0}% · MP {mp:.0}%")
                    } else {
                        format!("P2 HP {hp:.0}% · MP {mp:.0}%")
                    };
                    status_badge(
                        ui,
                        &txt,
                        Some(Palette::SYSTEM_GREEN),
                        Palette::LABEL_PRIMARY,
                        Palette::GROUP_BG,
                    );
                }
            },
        );

        ScrollArea::vertical()
            .id_salt("page_combat_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                responsive_two_columns(ui, |ui, col| {
                    if col == 0 {
                        self.card_auto_flask(ui, vision, control, changed);
                    } else {
                        self.card_support_skills_global(ui, control, changed);
                        self.card_support_skill_slots(ui, control, changed);
                    }
                });
            });
    }

    // -------------------------------------------------------------------------
    // Page 5: Gamepad Management (Live 4-Slot Tester + Slot Binding + Manual Override)
    // -------------------------------------------------------------------------
    fn show_page_gamepad(
        &mut self,
        ui: &mut Ui,
        cfg_snapshot: &AppConfig,
        control: &ControlSnapshot,
        changed: &mut bool,
    ) {
        page_header(
            ui,
            "手柄管理",
            "实时检测 4 路 XInput 手柄与震动辨识，集中配置 P1 / P2 槽位绑定及 250Hz 手动接管。",
            |ui| {
                if secondary_button(ui, "刷新扫描")
                    .on_hover_text("重新扫描已连接的 XInput 控制器")
                    .clicked()
                {
                    self.gamepads = list_xinput_gamepads();
                }
            },
        );

        ScrollArea::vertical()
            .id_salt("page_gamepad_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                let tester_action = self.gamepad_tester.show(
                    ui,
                    cfg_snapshot.p1_controller_index,
                    cfg_snapshot.controller_index,
                    control.vigem_connected,
                    self.hidhide.driver_installed,
                );

                match tester_action {
                    GamepadTesterAction::SelectP1(slot) => {
                        self.engine.config.write().p1_controller_index = slot;
                        self.gamepads = list_xinput_gamepads();
                        *changed = true;
                        self.engine.shared.logs.info(format!(
                            "已将物理 P1 手柄设为槽位 {slot} (用于界面同步与协同施法)"
                        ));
                    }
                    GamepadTesterAction::SelectP2(slot) => {
                        self.engine.config.write().controller_index = slot;
                        self.gamepads = list_xinput_gamepads();
                        *changed = true;
                        self.engine.shared.logs.info(format!(
                            "已将物理 P2 手柄设为槽位 {slot} (XInput 控制器 {})",
                            slot + 1
                        ));
                    }
                    GamepadTesterAction::Close => {
                        self.set_page(AppPage::Monitor);
                    }
                    GamepadTesterAction::None => {}
                }

                ui.add_space(12.0);

                responsive_two_columns(ui, |ui, col| {
                    if col == 0 {
                        self.card_gamepad_slot_binding(ui, control, changed);
                    } else {
                        self.card_manual_override(ui, changed);
                    }
                });
            });
    }

    // -------------------------------------------------------------------------
    // Page 6: System Diagnostics (HidHide + Runtime Environment + Reset)
    // -------------------------------------------------------------------------
    #[allow(clippy::too_many_arguments)]
    fn show_page_diagnostics(
        &mut self,
        ui: &mut Ui,
        det_name: &str,
        det_backend: &str,
        control: &ControlSnapshot,
        client_log: &ClientLogSnapshot,
        changed: &mut bool,
        reload_model: &mut bool,
        sync_client_log: &mut bool,
    ) {
        page_header(
            ui,
            "系统诊断",
            "检查 HidHide 防双输入配置、推理后端、ViGEmBus 驱动状态及配置文件管理。",
            |ui| {
                if secondary_button(ui, "刷新环境检测").clicked() {
                    self.hidhide = HidHideStatus::detect();
                    self.gamepads = list_xinput_gamepads();
                }
            },
        );

        ScrollArea::vertical()
            .id_salt("page_diagnostics_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                responsive_two_columns(ui, |ui, col| {
                    if col == 0 {
                        self.card_hidhide_protection(ui);
                    } else {
                        self.card_runtime_environment(
                            ui,
                            det_name,
                            det_backend,
                            control,
                            client_log,
                            changed,
                            reload_model,
                            sync_client_log,
                        );
                    }
                });
            });
    }

    // -------------------------------------------------------------------------
    // Page 7: Full-Page Activity Logs Console
    // -------------------------------------------------------------------------
    fn show_page_logs(&mut self, ui: &mut Ui, logs: &[LogEntry]) {
        page_header(
            ui,
            "运行日志",
            "完整记录模型热重载、Client.txt 切图、自动喝药触发、手动截图与系统提示。",
            |ui| {
                if secondary_button(ui, "清空日志").clicked() {
                    self.engine.shared.logs.clear();
                }
                ui.add_space(6.0);
                ui.allocate_ui(vec2(172.0, 26.0), |ui| {
                    apple_segmented_control(
                        ui,
                        "log_filter_seg",
                        &mut self.log_filter,
                        &[
                            ("全部", LogFilter::All, None),
                            ("警告 / 错误", LogFilter::WarnAndError, None),
                        ],
                    );
                });
            },
        );

        let avail = ui.available_size();
        Frame::new()
            .fill(Palette::CANVAS_BG)
            .stroke(Stroke::new(1.0_f32, Palette::BORDER_SUBTLE))
            .corner_radius(CornerRadius::same(10))
            .inner_margin(Margin::same(12))
            .show(ui, |ui| {
                ui.set_min_size(vec2(
                    (avail.x - 24.0).max(260.0),
                    (avail.y - 24.0).max(160.0),
                ));

                let filtered: Vec<&LogEntry> = logs
                    .iter()
                    .filter(|e| match self.log_filter {
                        LogFilter::All => true,
                        LogFilter::WarnAndError => matches!(e.level, LogLevel::Warn | LogLevel::Error),
                    })
                    .collect();

                ScrollArea::vertical()
                    .id_salt("full_page_logs_scroll")
                    .stick_to_bottom(true)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        if filtered.is_empty() {
                            ui.label(
                                RichText::new("当前筛选条件下暂无日志记录")
                                    .size(12.0)
                                    .color(Palette::LABEL_TERTIARY),
                            );
                            return;
                        }
                        for entry in filtered {
                            let (dot_col, msg_col) = match entry.level {
                                LogLevel::Info => {
                                    (Palette::LABEL_QUATERNARY, Palette::LABEL_SECONDARY)
                                }
                                LogLevel::Warn => (Palette::SYSTEM_AMBER, Palette::SYSTEM_AMBER),
                                LogLevel::Error => (Palette::SYSTEM_RED, Palette::SYSTEM_RED),
                            };
                            ui.horizontal(|ui| {
                                let (r, _) =
                                    ui.allocate_exact_size(vec2(7.0, 16.0), Sense::hover());
                                ui.painter().circle_filled(r.center(), 2.5, dot_col);
                                ui.label(
                                    RichText::new(&entry.time)
                                        .size(11.5)
                                        .monospace()
                                        .color(Palette::LABEL_TERTIARY),
                                );
                                ui.label(
                                    RichText::new(&entry.message)
                                        .size(12.0)
                                        .monospace()
                                        .color(msg_col),
                                );
                            });
                            ui.add_space(2.0);
                        }
                    });
            });
    }

    // =========================================================================
    // Modular Grouped Settings Cards (Clean, Reusable, Predictable Rhythm)
    // =========================================================================

    fn card_capture_and_engine(
        &mut self,
        ui: &mut Ui,
        det_backend: &str,
        changed: &mut bool,
        reload_model: &mut bool,
    ) {
        grouped_section(
            ui,
            "采集与视觉引擎",
            Some("切换模型或推理加速后将在后台热重载，无需重启。"),
            |ui| {
                let mut cfg = self.engine.config.write();

                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("捕捉目标 (WGC)")
                            .size(12.5)
                            .color(Palette::LABEL_PRIMARY),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if toolbar_button(
                            ui,
                            GlyphIcon::Refresh,
                            None,
                            false,
                            None,
                            "刷新窗口与显示器列表",
                        )
                        .clicked()
                        {
                            self.capture_targets = list_capture_targets();
                        }
                    });
                });
                ui.add_space(2.0);
                let current_label = self
                    .capture_targets
                    .iter()
                    .find(|t| t.id == cfg.capture_target)
                    .map(|t| t.label.clone())
                    .unwrap_or_else(|| cfg.capture_target.clone());
                ComboBox::from_id_salt("wgc_target")
                    .width(ui.available_width())
                    .selected_text(current_label)
                    .show_ui(ui, |ui| {
                        for opt in &self.capture_targets {
                            if ui
                                .selectable_label(cfg.capture_target == opt.id, &opt.label)
                                .clicked()
                            {
                                cfg.capture_target = opt.id.clone();
                                *changed = true;
                            }
                        }
                    });

                section_divider(ui);

                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("ONNX 模型")
                            .size(12.5)
                            .color(Palette::LABEL_PRIMARY),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if secondary_button(ui, "重载")
                            .on_hover_text("重新扫描模型目录并重载当前权重")
                            .clicked()
                        {
                            self.onnx_models = scan_onnx_models();
                            *reload_model = true;
                        }
                        if secondary_button(ui, "浏览…")
                            .on_hover_text("选择本地 .onnx 权重文件")
                            .clicked()
                        {
                            if let Some(p) = rfd::FileDialog::new()
                                .add_filter("ONNX Model", &["onnx"])
                                .pick_file()
                            {
                                cfg.model_path = p.to_string_lossy().to_string();
                                *changed = true;
                                *reload_model = true;
                            }
                        }
                    });
                });
                ui.add_space(2.0);
                let model_display = format_model_label(&cfg.model_path);
                let model_full = cfg.model_path.clone();
                let cur_canon = std::fs::canonicalize(&cfg.model_path).ok();
                ComboBox::from_id_salt("onnx_model")
                    .width(ui.available_width())
                    .selected_text(model_display)
                    .show_ui(ui, |ui| {
                        for path in &self.onnx_models {
                            let s = path.to_string_lossy().to_string();
                            let pretty = format_model_label(&s);
                            let is_sel = cfg.model_path == s
                                || cur_canon
                                    .as_ref()
                                    .is_some_and(|c| std::fs::canonicalize(path).ok().as_ref() == Some(c));
                            if ui
                                .selectable_label(is_sel, pretty)
                                .on_hover_text(&s)
                                .clicked()
                            {
                                cfg.model_path = s;
                                *changed = true;
                                *reload_model = true;
                            }
                        }
                    })
                    .response
                    .on_hover_text(model_full);

                section_divider(ui);

                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("推理加速")
                            .size(12.5)
                            .color(Palette::LABEL_PRIMARY),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ComboBox::from_id_salt("ep_choice")
                            .width(146.0)
                            .selected_text(cfg.execution_provider.label())
                            .show_ui(ui, |ui| {
                                for ep in [
                                    ExecutionProviderChoice::Auto,
                                    ExecutionProviderChoice::TensorRt,
                                    ExecutionProviderChoice::Cuda,
                                    ExecutionProviderChoice::DirectMl,
                                    ExecutionProviderChoice::Cpu,
                                ] {
                                    if ui
                                        .selectable_label(cfg.execution_provider == ep, ep.label())
                                        .clicked()
                                    {
                                        cfg.execution_provider = ep;
                                        *changed = true;
                                        *reload_model = true;
                                    }
                                }
                            });
                    });
                });
                ui.label(
                    RichText::new(format!("当前活动后端: {det_backend}"))
                        .size(11.0)
                        .color(Palette::LABEL_TERTIARY),
                );
            },
        );
    }

    fn card_display_and_overlay(&mut self, ui: &mut Ui, changed: &mut bool) {
        grouped_section(ui, "叠加层与画面显示", None, |ui| {
            let mut cfg = self.engine.config.write();

            if toggle_row(
                ui,
                "硬件透明悬浮层",
                Some("置顶绘制追踪框与 P2 血蓝状态，完全鼠标穿透"),
                &mut cfg.overlay_enabled,
            ) {
                *changed = true;
            }

            section_divider(ui);

            if toggle_row(
                ui,
                "显示面包屑路径",
                Some("展示 P1 历史轨迹与 Pure Pursuit 前瞻点"),
                &mut cfg.show_breadcrumbs,
            ) {
                *changed = true;
            }

            section_divider(ui);

            if toggle_row(
                ui,
                "显示 HUD 忽略区域",
                Some("在预览画面标出顶部血条屏蔽区与小地图过滤框"),
                &mut cfg.show_exclusion_zones,
            ) {
                *changed = true;
            }
        });
    }

    fn card_client_log_watcher(
        &mut self,
        ui: &mut Ui,
        client_log: &ClientLogSnapshot,
        changed: &mut bool,
        sync_client_log: &mut bool,
    ) {
        grouped_section(
            ui,
            "Client.txt 区域与安全区监听",
            Some("只读监听 PoE 2 官方客户端日志，精准感知城镇/藏身处与过图加载；安全区内自动静默疾跑、喝药与辅助施法。"),
            |ui| {
                let (dot, fg, bg, status_str) = if !client_log.enabled {
                    (
                        Palette::LABEL_TERTIARY,
                        Palette::LABEL_SECONDARY,
                        Palette::CONTROL_BG,
                        "已暂停监听".to_string(),
                    )
                } else if client_log.connected {
                    let zone_disp = client_log.display_zone();
                    let kind_lbl = client_log.zone_kind.short_label();
                    let (d, f, b) = if client_log.is_loading {
                        (
                            Palette::SYSTEM_AMBER,
                            Palette::SYSTEM_AMBER,
                            Palette::SYSTEM_AMBER_FILL,
                        )
                    } else if client_log.zone_kind.is_safe_zone() {
                        (
                            Palette::ACCENT_BLUE,
                            Palette::ACCENT_BLUE,
                            Palette::ACCENT_BLUE_FILL,
                        )
                    } else {
                        (
                            Palette::SYSTEM_GREEN,
                            Palette::SYSTEM_GREEN,
                            Palette::SYSTEM_GREEN_FILL,
                        )
                    };
                    (d, f, b, format!("{kind_lbl} · {zone_disp}"))
                } else {
                    (
                        Palette::SYSTEM_AMBER,
                        Palette::SYSTEM_AMBER,
                        Palette::SYSTEM_AMBER_FILL,
                        client_log.status_text.clone(),
                    )
                };
                status_badge(ui, &status_str, Some(dot), fg, bg);

                section_divider(ui);

                let mut trigger_redetect = false;
                {
                    let mut cfg = self.engine.config.write();

                    if toggle_row(
                        ui,
                        "启用 Client.txt 实时监听",
                        Some("自动定位运行中的 PoE 2 或 Steam/独立客户端日志"),
                        &mut cfg.enable_client_log_watch,
                    ) {
                        *changed = true;
                        *sync_client_log = true;
                    }

                    let log_on = cfg.enable_client_log_watch;
                    section_divider(ui);

                    if toggle_row(
                        ui,
                        "安全区 (城镇/藏身处) 暂停跟随",
                        Some("进城后 P2 原地静默，进入战斗图自动恢复"),
                        &mut cfg.pause_follow_in_safe_zone,
                    ) {
                        *changed = true;
                    }

                    section_divider(ui);

                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("日志文件路径")
                                .size(12.0)
                                .color(if log_on {
                                    Palette::LABEL_PRIMARY
                                } else {
                                    Palette::LABEL_QUATERNARY
                                }),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if secondary_button(ui, "浏览…")
                                .on_hover_text("手动选择 Path of Exile 2\\logs\\Client.txt")
                                .clicked()
                            {
                                if let Some(p) = rfd::FileDialog::new()
                                    .add_filter("PoE 2 Log", &["txt"])
                                    .pick_file()
                                {
                                    cfg.client_log_path = p.to_string_lossy().to_string();
                                    *changed = true;
                                    *sync_client_log = true;
                                }
                            }
                            if secondary_button(ui, "自动定位")
                                .on_hover_text("清空手动路径并重新扫描运行中的 PoE 2 / Steam 目录")
                                .clicked()
                            {
                                cfg.client_log_path.clear();
                                *changed = true;
                                trigger_redetect = true;
                            }
                        });
                    });
                    let shown_path = if !client_log.log_path.is_empty() {
                        client_log.log_path.as_str()
                    } else if !cfg.client_log_path.is_empty() {
                        cfg.client_log_path.as_str()
                    } else {
                        "自动扫描 Steam / Standalone / 运行进程"
                    };
                    ui.add(
                        egui::Label::new(
                            RichText::new(shown_path)
                                .size(10.5)
                                .monospace()
                                .color(Palette::LABEL_TERTIARY),
                        )
                        .truncate(),
                    )
                    .on_hover_text(shown_path);
                }
                if trigger_redetect {
                    self.engine.redetect_client_log();
                }
            },
        );
    }

    fn card_detection_params(
        &mut self,
        ui: &mut Ui,
        changed: &mut bool,
        reload_model: &mut bool,
    ) {
        grouped_section(
            ui,
            "目标检测参数",
            Some("推荐 0.25 置信度与每帧检测（间隔=1），TensorRT FP16 下单帧推理约 11 ms。"),
            |ui| {
                let mut cfg = self.engine.config.write();

                ui.label(
                    RichText::new("模型架构")
                        .size(12.5)
                        .color(Palette::LABEL_PRIMARY),
                );
                ui.add_space(4.0);
                if apple_segmented_control(
                    ui,
                    "model_kind_seg",
                    &mut cfg.model_kind,
                    &[
                        ("自动", ModelKind::Auto, None),
                        ("YOLO", ModelKind::YoloOnnx, None),
                        ("热力图", ModelKind::HeatmapOnnx, None),
                    ],
                ) {
                    *changed = true;
                    *reload_model = true;
                }

                section_divider(ui);

                let conf_str = format!("{:.2}", cfg.conf_threshold);
                if apple_slider_f32(
                    ui,
                    "slider_conf",
                    "置信度阈值",
                    &mut cfg.conf_threshold,
                    0.15..=0.85,
                    &conf_str,
                    true,
                ) {
                    *changed = true;
                }

                section_divider(ui);

                let interval_str = if cfg.detect_interval <= 1 {
                    "每帧 (1)".to_string()
                } else {
                    format!("每 {} 帧", cfg.detect_interval)
                };
                if apple_slider_u32(
                    ui,
                    "slider_interval",
                    "ONNX 抽帧间隔",
                    &mut cfg.detect_interval,
                    1..=10,
                    &interval_str,
                    true,
                ) {
                    *changed = true;
                }

                section_divider(ui);

                if toggle_row(
                    ui,
                    "动态帧间跟踪 (NCC)",
                    Some("抽帧间隔大于 1 时用模板匹配平滑补帧"),
                    &mut cfg.use_interframe_tracker,
                ) {
                    *changed = true;
                }
            },
        );
    }

    fn card_combat_hud_filter(&mut self, ui: &mut Ui, det_name: &str, changed: &mut bool) {
        grouped_section(
            ui,
            "智能血条感知与 HUD 过滤",
            Some("实时识别顶部怪物/BOSS 血条：脱战自动收缩为 0%（零盲区），普通怪屏蔽 8%，BOSS 战压低下层血条时自动扩至此处上限；已锁定角色移入时自动穿透。"),
            |ui| {
                let mut cfg = self.engine.config.write();

                let ratio_str = if cfg.top_exclude_ratio <= 0.001 {
                    "关闭 (0%)".to_string()
                } else {
                    format!("{:.0}%", cfg.top_exclude_ratio * 100.0)
                };
                if apple_slider_f32(
                    ui,
                    "slider_top_excl",
                    "BOSS 战血条过滤上限",
                    &mut cfg.top_exclude_ratio,
                    0.0..=0.25,
                    &ratio_str,
                    true,
                ) {
                    *changed = true;
                }

                section_divider(ui);

                labeled_value_row(ui, "当前检测器", det_name, Palette::LABEL_PRIMARY);
            },
        );
    }

    fn card_diagnostic_capture(&mut self, ui: &mut Ui, changed: &mut bool) {
        let saved_cnt = self.engine.capture_saved_count();
        grouped_section(
            ui,
            "诊断截图与后台异常采样",
            Some("游戏内随时按全局热键 F9 可直接截图（无需切屏）；保存的干净 .png 原图可直接用于后续标注重训 YOLO。"),
            |ui| {
                ui.horizontal(|ui| {
                    if secondary_button(ui, "立即截图 (F9)").clicked() {
                        self.engine.capture_manual_snapshot();
                    }
                    if secondary_button(ui, "打开目录")
                        .on_hover_text("在文件资源管理器中打开 debug_captures 截图目录")
                        .clicked()
                    {
                        let dir = self.engine.capture_dir().to_path_buf();
                        let _ = std::fs::create_dir_all(&dir);
                        let _ = std::process::Command::new("explorer.exe").arg(dir).spawn();
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(
                            RichText::new(format!("本次 {saved_cnt} 张"))
                                .size(11.5)
                                .monospace()
                                .color(Palette::LABEL_TERTIARY),
                        );
                    });
                });

                section_divider(ui);

                let mut cfg = self.engine.config.write();

                if toggle_row(
                    ui,
                    "附带诊断标注图 (_diag.jpg)",
                    Some("在干净原图 .png 与 .json 之外额外保存带框预览图"),
                    &mut cfg.save_diag_overlay_jpg,
                ) {
                    *changed = true;
                }

                section_divider(ui);

                if toggle_row(
                    ui,
                    "启用后台自动异常采样",
                    Some("识别丢失或低置信度时后台异步保存（自动忽略黑屏过场）"),
                    &mut cfg.enable_auto_capture,
                ) {
                    *changed = true;
                }

                let auto_on = cfg.enable_auto_capture;

                section_divider(ui);

                let iv_str = format!("{:.1} s", cfg.auto_capture_interval_sec);
                if apple_slider_f32(
                    ui,
                    "slider_auto_cap_iv",
                    "自动采样冷却间隔",
                    &mut cfg.auto_capture_interval_sec,
                    1.0..=15.0,
                    &iv_str,
                    auto_on,
                ) {
                    *changed = true;
                }

                section_divider(ui);

                let max_str = format!("{} 张", cfg.auto_capture_max_files);
                if apple_slider_u32(
                    ui,
                    "slider_auto_cap_max",
                    "最大保留截图数",
                    &mut cfg.auto_capture_max_files,
                    50..=500,
                    &max_str,
                    auto_on,
                ) {
                    *changed = true;
                }

                if auto_on {
                    section_divider(ui);
                    if toggle_row(
                        ui,
                        "丢失 P1 或 P2 时自动抓取",
                        None,
                        &mut cfg.auto_capture_on_missing,
                    ) {
                        *changed = true;
                    }
                    section_divider(ui);
                    if toggle_row(
                        ui,
                        "置信度偏低时自动抓取",
                        Some("捕获刚过阈值的边缘难例样本"),
                        &mut cfg.auto_capture_on_low_conf,
                    ) {
                        *changed = true;
                    }
                }
            },
        );
    }

    fn card_follow_motion(&mut self, ui: &mut Ui, changed: &mut bool) {
        grouped_section(
            ui,
            "路径追踪与移动手感",
            Some("已内置 2.5D 俯角校正、滞回防抽搐、真·世界位移卡墙绕障与死胡同回环剪枝，过门绕柱更顺滑。"),
            |ui| {
                let mut cfg = self.engine.config.write();

                if toggle_row(
                    ui,
                    "光流面包屑 Pure Pursuit (仅拐角启用)",
                    Some("平地直接满速直追 P1，仅在绕墙/过门大拐弯时启用轨迹绕障，单调剪枝不绕圈"),
                    &mut cfg.use_pure_pursuit,
                ) {
                    *changed = true;
                }

                section_divider(ui);

                if toggle_row(
                    ui,
                    "卡地形真位移检测与绕障",
                    Some("按 P2 真实世界位移判卡墙（平地绝不误触），带 4 秒碰壁排斥记忆"),
                    &mut cfg.enable_stuck_recovery,
                ) {
                    *changed = true;
                }

                section_divider(ui);

                if toggle_row(
                    ui,
                    "P1 手柄摇杆前馈协同",
                    Some("融合 P1 移动意图零延迟同步起步，减少跑图橡皮筋滞后"),
                    &mut cfg.enable_p1_stick_feedforward,
                ) {
                    *changed = true;
                }

                section_divider(ui);

                if toggle_row(
                    ui,
                    "目标遮挡时镜像 P1 移动",
                    Some("传送门或名称栏挡住 P1/P2 时自动套用 P1 左摇杆走出遮挡，重新识别后无缝恢复跟随"),
                    &mut cfg.enable_occluded_p1_mirror,
                ) {
                    *changed = true;
                }

                if cfg.enable_occluded_p1_mirror {
                    section_divider(ui);

                    if toggle_row(
                        ui,
                        "仅在城镇 / 藏身处生效",
                        Some("关闭时在刷图被特效或掉落物遮挡时同样生效；打开后仅限安全区生效"),
                        &mut cfg.occluded_mirror_safe_zone_only,
                    ) {
                        *changed = true;
                    }
                }

                section_divider(ui);

                let dist_str = format!("{:.0} px", cfg.follow_distance);
                if apple_slider_f32(
                    ui,
                    "slider_follow_dist",
                    "跑图跟随死区",
                    &mut cfg.follow_distance,
                    50.0..=400.0,
                    &dist_str,
                    true,
                ) {
                    *changed = true;
                }

                section_divider(ui);

                let bonus_str = if cfg.combat_follow_distance_bonus < 1.0 {
                    "0 px (贴身)".to_string()
                } else {
                    format!("+{:.0} px", cfg.combat_follow_distance_bonus)
                };
                if apple_slider_f32(
                    ui,
                    "slider_combat_bonus",
                    "战斗额外安全留距",
                    &mut cfg.combat_follow_distance_bonus,
                    0.0..=220.0,
                    &bonus_str,
                    true,
                ) {
                    *changed = true;
                }

                section_divider(ui);

                let la_str = format!("{:.0} px", cfg.lookahead_distance);
                let pp_enabled = cfg.use_pure_pursuit;
                if apple_slider_f32(
                    ui,
                    "slider_lookahead",
                    "前瞻半径",
                    &mut cfg.lookahead_distance,
                    60.0..=300.0,
                    &la_str,
                    pp_enabled,
                ) {
                    *changed = true;
                }

                section_divider(ui);

                let smooth_str = format!("{:.2}", cfg.smooth_factor);
                if apple_slider_f32(
                    ui,
                    "slider_smooth",
                    "摇杆响应速度 (越高越跟手)",
                    &mut cfg.smooth_factor,
                    0.15..=0.90,
                    &smooth_str,
                    true,
                ) {
                    *changed = true;
                }

                section_divider(ui);

                let lead_str = format!("{:.2} s", cfg.lead_seconds);
                if apple_slider_f32(
                    ui,
                    "slider_lead",
                    "速度前瞻",
                    &mut cfg.lead_seconds,
                    0.0..=0.22,
                    &lead_str,
                    true,
                ) {
                    *changed = true;
                }
            },
        );
    }

    fn card_auto_sprint(&mut self, ui: &mut Ui, changed: &mut bool) {
        grouped_section(
            ui,
            "远距离自动疾跑 (长按闪避)",
            Some("拉远超过触发距离持续 0.25s 后自动长按闪避键进入疾跑，接近至松开距离提前释放平滑减速；手动接管、安全区、脱困或交战防晕时立即松开。"),
            |ui| {
                let mut cfg = self.engine.config.write();

                if toggle_row(
                    ui,
                    "启用远距离自动疾跑",
                    Some("追不上 P1 时长按闪避加速，接近后自动松开减速"),
                    &mut cfg.enable_auto_sprint,
                ) {
                    *changed = true;
                }

                let sprint_on = cfg.enable_auto_sprint;

                section_divider(ui);

                if toggle_row(
                    ui,
                    "同步 P1 疾跑 (P1 长按即刻跟跑)",
                    Some("检测到 P1 长按闪避键 >=0.30s 进疾跑时，P2 无需等距离拉远立刻同步进疾跑（短按翻滚不误触）"),
                    &mut cfg.sprint_sync_with_p1,
                ) {
                    *changed = true;
                }

                section_divider(ui);

                if toggle_row(
                    ui,
                    "交战 / 刚受击时禁止疾跑",
                    Some("防止 PoE 2 疾跑期间挨打触发重度眩晕倒地（推荐开启）"),
                    &mut cfg.sprint_disable_in_combat,
                ) {
                    *changed = true;
                }

                section_divider(ui);

                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("闪避 / 疾跑按键")
                            .size(12.5)
                            .color(if sprint_on {
                                Palette::LABEL_PRIMARY
                            } else {
                                Palette::LABEL_QUATERNARY
                            }),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.add_enabled_ui(sprint_on, |ui| {
                            ComboBox::from_id_salt("sprint_button_choice")
                                .width(142.0)
                                .selected_text(cfg.sprint_button.label())
                                .show_ui(ui, |ui| {
                                    for btn in SprintButton::ALL {
                                        if ui
                                            .selectable_label(cfg.sprint_button == btn, btn.label())
                                            .clicked()
                                        {
                                            cfg.sprint_button = btn;
                                            *changed = true;
                                        }
                                    }
                                });
                        });
                    });
                });

                section_divider(ui);

                let start_str = format!("{:.0} px", cfg.sprint_start_distance);
                if apple_slider_f32(
                    ui,
                    "slider_sprint_start",
                    "触发疾跑距离",
                    &mut cfg.sprint_start_distance,
                    220.0..=700.0,
                    &start_str,
                    sprint_on,
                ) {
                    if cfg.sprint_stop_distance > cfg.sprint_start_distance - 40.0 {
                        cfg.sprint_stop_distance = (cfg.sprint_start_distance - 40.0).max(120.0);
                    }
                    *changed = true;
                }

                section_divider(ui);

                let stop_str = format!("{:.0} px", cfg.sprint_stop_distance);
                if apple_slider_f32(
                    ui,
                    "slider_sprint_stop",
                    "松开减速距离",
                    &mut cfg.sprint_stop_distance,
                    120.0..=520.0,
                    &stop_str,
                    sprint_on,
                ) {
                    if cfg.sprint_stop_distance > cfg.sprint_start_distance - 30.0 {
                        cfg.sprint_start_distance = (cfg.sprint_stop_distance + 30.0).min(700.0);
                    }
                    *changed = true;
                }
            },
        );
    }

    fn card_auto_flask(
        &mut self,
        ui: &mut Ui,
        vision: &VisionSnapshot,
        control: &ControlSnapshot,
        changed: &mut bool,
    ) {
        grouped_section(
            ui,
            "P2 血球护盾采样与自动喝药",
            Some("实时采样右下角 P2 生命球、外圈护盾弧与魔力球；默认严格等待药效持续结束再续喝，满血/满蓝自动提前解锁，城镇与弹窗自动静默。"),
            |ui| {
                let mut cfg = self.engine.config.write();

                ui.horizontal(|ui| {
                    let (dot, fg, bg, txt) = if vision.p2_vitals.hud_visible {
                        (
                            Palette::SYSTEM_GREEN,
                            Palette::SYSTEM_GREEN,
                            Palette::SYSTEM_GREEN_FILL,
                            "P2 血球已锁定",
                        )
                    } else {
                        (
                            Palette::LABEL_TERTIARY,
                            Palette::LABEL_SECONDARY,
                            Palette::CONTROL_BG,
                            "等待游戏画面",
                        )
                    };
                    status_badge(ui, txt, Some(dot), fg, bg);
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(
                            RichText::new(format!(
                                "血 {} · 蓝 {}",
                                control.life_flask_uses, control.mana_flask_uses
                            ))
                            .size(11.0)
                            .monospace()
                            .color(Palette::LABEL_TERTIARY),
                        )
                        .on_hover_text("本次运行自动触发血瓶 / 蓝瓶次数");
                    });
                });

                if control.life_flask_cooldown_rem > 0.05
                    || control.life_flask_holding_recovery
                    || control.mana_flask_cooldown_rem > 0.05
                    || control.mana_flask_holding_recovery
                {
                    ui.add_space(4.0);
                    ui.horizontal_wrapped(|ui| {
                        if control.life_flask_cooldown_rem > 0.05 {
                            status_badge(
                                ui,
                                &format!("血瓶药效中 {:.1}s", control.life_flask_cooldown_rem),
                                Some(Palette::SYSTEM_AMBER),
                                Palette::SYSTEM_AMBER,
                                Palette::SYSTEM_AMBER_FILL,
                            );
                        } else if control.life_flask_holding_recovery {
                            status_badge(
                                ui,
                                "血量回升中 · 暂缓续喝",
                                Some(Palette::SYSTEM_GREEN),
                                Palette::SYSTEM_GREEN,
                                Palette::SYSTEM_GREEN_FILL,
                            );
                        }
                        if control.mana_flask_cooldown_rem > 0.05 {
                            status_badge(
                                ui,
                                &format!("蓝瓶药效中 {:.1}s", control.mana_flask_cooldown_rem),
                                Some(Palette::ACCENT_BLUE),
                                Palette::ACCENT_BLUE,
                                Palette::ACCENT_BLUE_FILL,
                            );
                        } else if control.mana_flask_holding_recovery {
                            status_badge(
                                ui,
                                "魔力回升中 · 暂缓续喝",
                                Some(Palette::ACCENT_BLUE),
                                Palette::ACCENT_BLUE,
                                Palette::ACCENT_BLUE_FILL,
                            );
                        }
                    });
                }
                ui.add_space(6.0);

                vitals_meter_row(
                    ui,
                    "生命 HP",
                    vision.p2_vitals.hp_ratio,
                    Palette::SYSTEM_RED,
                    cfg.enable_life_flask.then_some(cfg.life_flask_threshold),
                );
                vitals_meter_row(
                    ui,
                    "护盾 ES",
                    if vision.p2_vitals.hud_visible && vision.p2_vitals.es_present {
                        vision.p2_vitals.es_ratio
                    } else if vision.p2_vitals.hud_visible {
                        Some(0.0)
                    } else {
                        None
                    },
                    Palette::P2_CYAN,
                    (cfg.enable_life_flask && cfg.life_flask_include_es)
                        .then_some(cfg.es_flask_threshold),
                );
                vitals_meter_row(
                    ui,
                    "魔力 MP",
                    vision.p2_vitals.mana_ratio,
                    Palette::ACCENT_BLUE,
                    cfg.enable_mana_flask.then_some(cfg.mana_flask_threshold),
                );

                section_divider(ui);

                if toggle_row(
                    ui,
                    "启用自动喝血瓶 / 蓝瓶",
                    Some("血瓶优先级高于蓝瓶，含 55–95ms 拟人按键与安全区保护"),
                    &mut cfg.enable_auto_flask,
                ) {
                    *changed = true;
                }

                if cfg.enable_auto_flask {
                    section_divider(ui);

                    if toggle_row(
                        ui,
                        "自动喝血瓶 (Life Flask)",
                        Some("生命跌破阈值触发；药效持续期内不重复浪费充能"),
                        &mut cfg.enable_life_flask,
                    ) {
                        *changed = true;
                    }

                    if cfg.enable_life_flask {
                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("血瓶按键")
                                    .size(12.0)
                                    .color(Palette::LABEL_SECONDARY),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ComboBox::from_id_salt("life_flask_btn")
                                    .width(164.0)
                                    .selected_text(cfg.life_flask_button.label())
                                    .show_ui(ui, |ui| {
                                        for btn in FlaskButton::ALL {
                                            if ui
                                                .selectable_label(
                                                    cfg.life_flask_button == btn,
                                                    btn.label(),
                                                )
                                                .clicked()
                                            {
                                                cfg.life_flask_button = btn;
                                                *changed = true;
                                            }
                                        }
                                    });
                            });
                        });
                        ui.add_space(4.0);
                        let mut hp_pct = cfg.life_flask_threshold * 100.0;
                        let hp_str = format!("{hp_pct:.0}%");
                        if apple_slider_f32(
                            ui,
                            "slider_life_thresh",
                            "生命触发阈值",
                            &mut hp_pct,
                            20.0..=95.0,
                            &hp_str,
                            true,
                        ) {
                            cfg.life_flask_threshold = (hp_pct / 100.0).clamp(0.20, 0.95);
                            *changed = true;
                        }
                        let lcd_str = format!("{:.1} s", cfg.life_flask_cooldown_sec);
                        if apple_slider_f32(
                            ui,
                            "slider_life_cd",
                            "血瓶药效持续 / 间隔",
                            &mut cfg.life_flask_cooldown_sec,
                            1.0..=10.0,
                            &lcd_str,
                            true,
                        ) {
                            *changed = true;
                        }
                        if toggle_row(
                            ui,
                            "护盾过低时联动喝血瓶",
                            Some("适用于点出「永生青春」等血瓶回盾构筑"),
                            &mut cfg.life_flask_include_es,
                        ) {
                            *changed = true;
                        }
                        if cfg.life_flask_include_es {
                            let mut es_pct = cfg.es_flask_threshold * 100.0;
                            let es_str = format!("{es_pct:.0}%");
                            if apple_slider_f32(
                                ui,
                                "slider_es_thresh",
                                "护盾触发阈值",
                                &mut es_pct,
                                10.0..=80.0,
                                &es_str,
                                true,
                            ) {
                                cfg.es_flask_threshold = (es_pct / 100.0).clamp(0.10, 0.80);
                                *changed = true;
                            }
                        }
                    }

                    section_divider(ui);

                    if toggle_row(
                        ui,
                        "自动喝蓝瓶 (Mana Flask)",
                        Some("魔力跌破阈值触发；等待上一口蓝瓶药效结束再续喝"),
                        &mut cfg.enable_mana_flask,
                    ) {
                        *changed = true;
                    }

                    if cfg.enable_mana_flask {
                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("蓝瓶按键")
                                    .size(12.0)
                                    .color(Palette::LABEL_SECONDARY),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ComboBox::from_id_salt("mana_flask_btn")
                                    .width(164.0)
                                    .selected_text(cfg.mana_flask_button.label())
                                    .show_ui(ui, |ui| {
                                        for btn in FlaskButton::ALL {
                                            if ui
                                                .selectable_label(
                                                    cfg.mana_flask_button == btn,
                                                    btn.label(),
                                                )
                                                .clicked()
                                            {
                                                cfg.mana_flask_button = btn;
                                                *changed = true;
                                            }
                                        }
                                    });
                            });
                        });
                        ui.add_space(4.0);
                        let mut mp_pct = cfg.mana_flask_threshold * 100.0;
                        let mp_str = format!("{mp_pct:.0}%");
                        if apple_slider_f32(
                            ui,
                            "slider_mana_thresh",
                            "魔力触发阈值",
                            &mut mp_pct,
                            10.0..=85.0,
                            &mp_str,
                            true,
                        ) {
                            cfg.mana_flask_threshold = (mp_pct / 100.0).clamp(0.10, 0.85);
                            *changed = true;
                        }
                        let mcd_str = format!("{:.1} s", cfg.mana_flask_cooldown_sec);
                        if apple_slider_f32(
                            ui,
                            "slider_mana_cd",
                            "蓝瓶药效持续 / 间隔",
                            &mut cfg.mana_flask_cooldown_sec,
                            1.0..=12.0,
                            &mcd_str,
                            true,
                        ) {
                            *changed = true;
                        }
                    }

                    section_divider(ui);

                    if toggle_row(
                        ui,
                        "回复上涨期间暂缓续喝",
                        Some("到达设定间隔后，若血/蓝仍在持续上涨则继续等待本口回完"),
                        &mut cfg.flask_wait_while_recovering,
                    ) {
                        *changed = true;
                    }

                    section_divider(ui);

                    if toggle_row(
                        ui,
                        "危急低血允许提前补血 (仅瞬回药剂)",
                        Some("普通慢回药剂请保持关闭，仅装备瞬间回复血瓶时建议开启"),
                        &mut cfg.life_flask_emergency_bypass,
                    ) {
                        *changed = true;
                    }

                    section_divider(ui);

                    if toggle_row(
                        ui,
                        "仅交战期间允许自动喝药",
                        Some("关闭时脱战流血/中毒也会补血（城镇/藏身处始终静默）"),
                        &mut cfg.flask_only_in_combat,
                    ) {
                        *changed = true;
                    }
                }
            },
        );
    }

    fn card_support_skills_global(
        &mut self,
        ui: &mut Ui,
        control: &ControlSnapshot,
        changed: &mut bool,
    ) {
        grouped_section(
            ui,
            "辅助施法全局门控与节拍",
            Some("所有参数始终可见并可提前配置；城镇/藏身处、过图加载、开背包、疾跑及手动接管期间均自动静默。"),
            |ui| {
                let mut cfg = self.engine.config.write();

                ui.horizontal(|ui| {
                    let (dot, fg, bg, txt) = if !cfg.enable_support_skills {
                        (
                            Palette::LABEL_TERTIARY,
                            Palette::LABEL_SECONDARY,
                            Palette::CONTROL_BG,
                            "已暂停 · 可直接编辑右侧技能槽",
                        )
                    } else if let Some(btn) = control.active_skill_button {
                        let _ = btn;
                        if control.support.channeling_protected
                            && control.support.active_hold_rem > 0.05
                        {
                            (
                                Palette::P2_CYAN,
                                Palette::P2_CYAN,
                                Palette::P2_CYAN_FILL,
                                "蓄力保护中 (防打断)",
                            )
                        } else {
                            (
                                Palette::SYSTEM_GREEN,
                                Palette::SYSTEM_GREEN,
                                Palette::SYSTEM_GREEN_FILL,
                                "正在释放辅助技能",
                            )
                        }
                    } else if control.support_armed {
                        (
                            Palette::SYSTEM_GREEN,
                            Palette::SYSTEM_GREEN,
                            Palette::SYSTEM_GREEN_FILL,
                            "战斗就绪 · 按频率自动释放",
                        )
                    } else {
                        (
                            Palette::ACCENT_BLUE,
                            Palette::ACCENT_BLUE,
                            Palette::ACCENT_BLUE_FILL,
                            "已启用 · 等待触发条件",
                        )
                    };
                    status_badge(ui, txt, Some(dot), fg, bg);

                    let total_casts: u32 = control.support.slot_casts.iter().sum();
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(
                            RichText::new(format!("本局 {total_casts} 次"))
                                .size(11.0)
                                .monospace()
                                .color(Palette::LABEL_TERTIARY),
                        );
                    });
                });

                ui.add_space(6.0);

                // Live 4-gate diagnostic pill strip so user knows immediately why skills fire or wait
                ui.horizontal_wrapped(|ui| {
                    let gate_chip = |ui: &mut Ui, label: &str, ok: bool, neutral: bool| {
                        let (dot, fg, bg) = if neutral {
                            (
                                Palette::ACCENT_BLUE,
                                Palette::ACCENT_BLUE,
                                Palette::ACCENT_BLUE_FILL,
                            )
                        } else if ok {
                            (
                                Palette::SYSTEM_GREEN,
                                Palette::SYSTEM_GREEN,
                                Palette::SYSTEM_GREEN_FILL,
                            )
                        } else {
                            (
                                Palette::LABEL_TERTIARY,
                                Palette::LABEL_TERTIARY,
                                Palette::SEGMENT_TRACK,
                            )
                        };
                        status_badge(ui, label, Some(dot), fg, bg);
                    };

                    gate_chip(
                        ui,
                        if control.support.gate_safe_ok {
                            "状态允许"
                        } else {
                            "安全/忙碌暂停"
                        },
                        control.support.gate_safe_ok,
                        false,
                    );
                    gate_chip(
                        ui,
                        if control.support.gate_combat_ok {
                            "顶部有血条"
                        } else {
                            "无顶部血条"
                        },
                        control.support.gate_combat_ok,
                        false,
                    );
                    match cfg.support_trigger_mode {
                        SupportTriggerMode::HudOnly => {
                            gate_chip(ui, "P1 按键免检", true, true);
                        }
                        SupportTriggerMode::HudOrP1Skill => {
                            gate_chip(
                                ui,
                                if control.support.gate_p1_attack_ok {
                                    "P1 施法中"
                                } else {
                                    "P1 待机"
                                },
                                control.support.gate_p1_attack_ok,
                                false,
                            );
                        }
                        SupportTriggerMode::StrictHudAndP1 => {
                            gate_chip(
                                ui,
                                if control.support.gate_p1_attack_ok {
                                    "P1 攻击中"
                                } else {
                                    "等 P1 攻击"
                                },
                                control.support.gate_p1_attack_ok,
                                false,
                            );
                        }
                    }
                    gate_chip(
                        ui,
                        if control.support.gate_distance_ok {
                            "距离有效"
                        } else {
                            "超出距离"
                        },
                        control.support.gate_distance_ok,
                        false,
                    );
                });

                section_divider(ui);

                if toggle_row(
                    ui,
                    "启用辅助协同施法",
                    Some("可在顶部工具栏「辅助」或 Ctrl+K 一键暂停/恢复"),
                    &mut cfg.enable_support_skills,
                ) {
                    *changed = true;
                }

                let slot_conflict = cfg.support_trigger_mode.uses_p1_pad()
                    && cfg.p1_controller_index == cfg.controller_index;
                if slot_conflict {
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new("注意：P1 与 P2 当前设为同一手柄槽位，无法独立读取 P1 按键（智能模式下会自动退化为仅按顶部血条触发）；建议去「手柄管理」分别绑定 P1/P2。")
                            .size(11.0)
                            .color(Palette::SYSTEM_AMBER),
                    );
                }

                section_divider(ui);

                ui.label(
                    RichText::new("战斗触发判定方式")
                        .size(12.5)
                        .color(Palette::LABEL_PRIMARY),
                );
                ui.add_space(4.0);
                let prev_mode = cfg.support_trigger_mode;
                apple_segmented_control(
                    ui,
                    "support_trigger_mode",
                    &mut cfg.support_trigger_mode,
                    &[
                        ("血条或 P1 施法", SupportTriggerMode::HudOrP1Skill, None),
                        ("仅顶部血条", SupportTriggerMode::HudOnly, None),
                        ("血条且 P1 攻击", SupportTriggerMode::StrictHudAndP1, None),
                    ],
                );
                if cfg.support_trigger_mode != prev_mode {
                    cfg.support_require_p1_attack =
                        cfg.support_trigger_mode == SupportTriggerMode::StrictHudAndP1;
                    *changed = true;
                }
                ui.add_space(3.0);
                let mode_desc = match cfg.support_trigger_mode {
                    SupportTriggerMode::HudOrP1Skill => {
                        "推荐：地图内顶部出现怪物血条，或 P1 按技能键 (X/Y/LB/RB/RT/LT组合) 均立刻触发（单按 A 捡东西不误触）。"
                    }
                    SupportTriggerMode::HudOnly => {
                        "仅在屏幕顶部检测到怪物血条时触发（不读取 P1 手柄，适合 P1 用键鼠游玩）。"
                    }
                    SupportTriggerMode::StrictHudAndP1 => {
                        "最保守：必须同时检测到顶部怪物血条，且 P1 在 2.2s 内按过攻击键才会施法。"
                    }
                };
                ui.add(
                    egui::Label::new(
                        RichText::new(mode_desc)
                            .size(11.0)
                            .color(Palette::LABEL_TERTIARY),
                    )
                    .wrap(),
                );

                section_divider(ui);

                if toggle_row(
                    ui,
                    "施法前轻对齐 P1 战场方向",
                    Some("按技能前 ~80ms 轻推朝向，防止诅咒/图腾空放"),
                    &mut cfg.support_aim_toward_p1,
                ) {
                    *changed = true;
                }

                section_divider(ui);

                if toggle_row(
                    ui,
                    "蓄力技能防打断保护 (长按 ≥350ms 生效)",
                    Some("屏蔽自动翻滚/疾跑(B)、卡死脱离、视距丢失与超距取消，保证骸骨风暴等长按蓄力完整释放"),
                    &mut cfg.support_channel_protect,
                ) {
                    *changed = true;
                }

                ui.add_enabled_ui(cfg.support_channel_protect, |ui| {
                    if toggle_row(
                        ui,
                        "蓄力期间暂停自动跟随 (原地稳定蓄力)",
                        Some("蓄力时暂停左摇杆跟随P1与速度积分（保留施法前短暂转向，LT组合栏同步回避喝药）"),
                        &mut cfg.support_channel_pause_follow,
                    ) {
                        *changed = true;
                    }
                });

                section_divider(ui);

                let dist_str = format!("{:.0} px", cfg.support_max_cast_distance);
                if apple_slider_f32(
                    ui,
                    "slider_sup_dist",
                    "最大施法距离",
                    &mut cfg.support_max_cast_distance,
                    150.0..=900.0,
                    &dist_str,
                    true,
                ) {
                    *changed = true;
                }

                section_divider(ui);

                let gap_str = format!("{:.2} s", cfg.support_global_gap_sec);
                if apple_slider_f32(
                    ui,
                    "slider_sup_gap",
                    "技能间最小间隔",
                    &mut cfg.support_global_gap_sec,
                    0.15..=2.0,
                    &gap_str,
                    true,
                ) {
                    *changed = true;
                }

                section_divider(ui);

                let mut jitter_pct = cfg.support_cooldown_jitter * 100.0;
                let jitter_str = if jitter_pct < 0.5 {
                    "固定节拍 (0%)".to_string()
                } else {
                    format!("±{jitter_pct:.0}%")
                };
                if apple_slider_f32(
                    ui,
                    "slider_sup_jitter",
                    "频率随机抖动",
                    &mut jitter_pct,
                    0.0..=35.0,
                    &jitter_str,
                    true,
                ) {
                    cfg.support_cooldown_jitter = (jitter_pct / 100.0).clamp(0.0, 0.35);
                    *changed = true;
                }
            },
        );
    }

    fn card_support_skill_slots(
        &mut self,
        ui: &mut Ui,
        control: &ControlSnapshot,
        changed: &mut bool,
    ) {
        grouped_section(
            ui,
            "辅助技能槽位配置 (4 槽位 · 支持 LT 第二技能栏)",
            Some("每个槽位可独立设置按键、是否按住 LT 切第二栏、触发时机、释放间隔与按住时长；按 1 → 4 顺序轮询触发。"),
            |ui| {
                let mut cfg = self.engine.config.write();
                let jitter_pct = (cfg.support_cooldown_jitter * 100.0).round() as u32;
                let channel_protect = cfg.support_channel_protect;
                let sup = control.support;

                if show_support_skill_slot_ui(
                    ui,
                    "sup_slot_1",
                    "技能槽 1",
                    "主辅助 / 诅咒 / 图腾",
                    &mut cfg.support_skill_1,
                    sup.active_slot == Some(0),
                    channel_protect,
                    sup.active_hold_rem,
                    sup.slot_cooldowns[0],
                    sup.slot_casts[0],
                    jitter_pct,
                ) {
                    *changed = true;
                }

                section_divider(ui);

                if show_support_skill_slot_ui(
                    ui,
                    "sup_slot_2",
                    "技能槽 2",
                    "副辅助 / BOSS 增伤",
                    &mut cfg.support_skill_2,
                    sup.active_slot == Some(1),
                    channel_protect,
                    sup.active_hold_rem,
                    sup.slot_cooldowns[1],
                    sup.slot_casts[1],
                    jitter_pct,
                ) {
                    *changed = true;
                }

                section_divider(ui);

                if show_support_skill_slot_ui(
                    ui,
                    "sup_slot_3",
                    "技能槽 3",
                    "LT 组合栏 / 战吼 / 副攻击",
                    &mut cfg.support_skill_3,
                    sup.active_slot == Some(2),
                    channel_protect,
                    sup.active_hold_rem,
                    sup.slot_cooldowns[2],
                    sup.slot_casts[2],
                    jitter_pct,
                ) {
                    *changed = true;
                }

                section_divider(ui);

                if show_support_skill_slot_ui(
                    ui,
                    "sup_slot_4",
                    "技能槽 4",
                    "进图常驻 Buff / 召唤",
                    &mut cfg.support_skill_4,
                    sup.active_slot == Some(3),
                    channel_protect,
                    sup.active_hold_rem,
                    sup.slot_cooldowns[3],
                    sup.slot_casts[3],
                    jitter_pct,
                ) {
                    *changed = true;
                }
            },
        );
    }

    fn card_p1_sync_modifier(
        &mut self,
        ui: &mut Ui,
        control: &ControlSnapshot,
        changed: &mut bool,
    ) {
        grouped_section(
            ui,
            "P1 按住同步键 (单手遥控 P2)",
            Some("按住设定的同步键后，P1 按下的其他按键与扳机（如 X / Y / A / B / LT+键 / 方向键）将剥离同步键本身并实时透传给 P2。"),
            |ui| {
                let mut cfg = self.engine.config.write();
                let slot_conflict =
                    cfg.enable_p1_sync_modifier && cfg.p1_controller_index == cfg.controller_index;

                // Live status badge
                ui.horizontal_wrapped(|ui| {
                    if control.p1_sync_mod_active {
                        let txt = control
                            .p1_sync_mod_summary
                            .as_deref()
                            .unwrap_or("同步遥控中");
                        status_badge(
                            ui,
                            txt,
                            Some(Palette::P2_CYAN),
                            Palette::P2_CYAN,
                            Palette::P2_CYAN_FILL,
                        );
                    } else if slot_conflict {
                        status_badge(
                            ui,
                            "槽位冲突",
                            Some(Palette::SYSTEM_AMBER),
                            Palette::SYSTEM_AMBER,
                            Palette::SYSTEM_AMBER_FILL,
                        );
                    } else if cfg.enable_p1_sync_modifier {
                        status_badge(
                            ui,
                            &format!("待命 · 按住 {} 同步至 P2", cfg.p1_sync_modifier_button.short_name()),
                            Some(Palette::SYSTEM_GREEN),
                            Palette::SYSTEM_GREEN,
                            Palette::SYSTEM_GREEN_FILL,
                        );
                    } else {
                        status_badge(
                            ui,
                            "未启用",
                            Some(Palette::LABEL_TERTIARY),
                            Palette::LABEL_SECONDARY,
                            Palette::CONTROL_BG,
                        );
                    }
                });
                ui.add_space(6.0);

                if toggle_row(
                    ui,
                    "启用 P1 按住同步键",
                    Some("按住指定键期间把 P1 其他按键/扳机单独转发到 P2"),
                    &mut cfg.enable_p1_sync_modifier,
                ) {
                    *changed = true;
                    if !cfg.enable_p1_sync_modifier {
                        self.capturing_sync_modifier = false;
                    }
                }

                if slot_conflict {
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new("P1 与 P2 当前设为同一槽位，同步键已保护性暂停；请去「手柄管理」分别指定 P1 和 P2。")
                            .size(11.0)
                            .color(Palette::SYSTEM_AMBER),
                    );
                }

                if cfg.enable_p1_sync_modifier {
                    section_divider(ui);

                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("同步触发键 (按住生效)")
                                .size(12.5)
                                .color(Palette::LABEL_PRIMARY),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            let cap_label = if self.capturing_sync_modifier {
                                "等待按键… (点击取消)"
                            } else {
                                "按 P1 手柄绑定"
                            };
                            if secondary_button(ui, cap_label).clicked() {
                                self.capturing_sync_modifier = !self.capturing_sync_modifier;
                            }

                            ComboBox::from_id_salt("p1_sync_modifier_button_choice")
                                .width(146.0)
                                .selected_text(cfg.p1_sync_modifier_button.label())
                                .show_ui(ui, |ui| {
                                    for btn in SyncModifierButton::ALL {
                                        if ui
                                            .selectable_label(
                                                cfg.p1_sync_modifier_button == btn,
                                                btn.label(),
                                            )
                                            .clicked()
                                        {
                                            cfg.p1_sync_modifier_button = btn;
                                            self.capturing_sync_modifier = false;
                                            *changed = true;
                                        }
                                    }
                                });
                        });
                    });

                    if self.capturing_sync_modifier {
                        ui.ctx().request_repaint_after(Duration::from_millis(25));
                        if ui.input(|i| i.key_pressed(Key::Escape)) {
                            self.capturing_sync_modifier = false;
                        } else if let Some(pad) = read_xinput_state(cfg.p1_controller_index) {
                            if let Some(btn) = detect_pressed_sync_modifier(pad) {
                                cfg.p1_sync_modifier_button = btn;
                                self.capturing_sync_modifier = false;
                                *changed = true;
                                self.engine
                                    .shared
                                    .logs
                                    .info(format!("已将 P1 同步键绑定为 {}", btn.short_name()));
                            }
                        }
                    }

                    section_divider(ui);

                    if toggle_row(
                        ui,
                        "按住时同时同步左/右摇杆 (暂停自动跟随)",
                        Some("关闭时仅转发按键与扳机，不影响 P2 跟随；开启后按住同步键可直接移动 P2 或操控菜单光标"),
                        &mut cfg.p1_sync_mirror_sticks,
                    ) {
                        *changed = true;
                    }

                    ui.add_space(4.0);
                    ui.label(
                        RichText::new("提示：建议选择 P1 游戏中未绑定技能的空闲按键（如 LB / L3 / R3），按住 LB + X 即相当于 P2 单独按 X。")
                            .size(11.0)
                            .color(Palette::LABEL_TERTIARY),
                    );
                }
            },
        );
    }

    fn card_menu_sync(
        &mut self,
        ui: &mut Ui,
        vision: &VisionSnapshot,
        control: &ControlSnapshot,
        changed: &mut bool,
    ) {
        grouped_section(
            ui,
            "P1 / P2 界面同步 (视觉闭环背包 / 轮盘)",
            Some("监听 P1 视图键 (View/Back) 与菜单键 (Start)，支持长按双摇杆选区与松键 95ms 保持；通过双球光照不变检测 + 面板三边框结构特征统一识别背包/技能/商店/天赋侧边面板，按背包键同步开关并校验残留，按 B 键仅在确认 P1 面板真正消失后再同步关闭 P2。"),
            |ui| {
                let mut cfg = self.engine.config.write();

                // Live visual side-panel telemetry badges
                ui.horizontal_wrapped(|ui| {
                    let up = vision.ui_panels;
                    if up.is_single_player {
                        status_badge(
                            ui,
                            "单人模式 (已自动暂停双人同步)",
                            Some(Palette::ACCENT_BLUE),
                            Palette::ACCENT_BLUE,
                            Palette::ACCENT_BLUE_FILL,
                        );
                    } else {
                        let badge_for = |prefix: &str, state: SideUiState| match state {
                            SideUiState::SidePanel => (
                                Palette::SYSTEM_AMBER,
                                Palette::SYSTEM_AMBER,
                                Palette::SYSTEM_AMBER_FILL,
                                format!("{prefix} 面板已开"),
                            ),
                            SideUiState::CoopHud => (
                                Palette::SYSTEM_GREEN,
                                Palette::SYSTEM_GREEN,
                                Palette::SYSTEM_GREEN_FILL,
                                format!("{prefix} 正常"),
                            ),
                            SideUiState::CoopHudDim => (
                                Palette::ACCENT_BLUE,
                                Palette::ACCENT_BLUE,
                                Palette::ACCENT_BLUE_FILL,
                                format!("{prefix} 暂停/压暗"),
                            ),
                            SideUiState::FullscreenOrNonGame => (
                                Palette::LABEL_TERTIARY,
                                Palette::LABEL_SECONDARY,
                                Palette::CONTROL_BG,
                                format!("{prefix} 全屏/非战斗"),
                            ),
                            SideUiState::SinglePlayer => (
                                Palette::ACCENT_BLUE,
                                Palette::ACCENT_BLUE,
                                Palette::ACCENT_BLUE_FILL,
                                format!("{prefix} 单人模式"),
                            ),
                            SideUiState::Unknown => (
                                Palette::LABEL_TERTIARY,
                                Palette::LABEL_SECONDARY,
                                Palette::CONTROL_BG,
                                format!("{prefix} 待检测"),
                            ),
                        };

                        let (p1_dot, p1_fg, p1_bg, p1_txt) = badge_for("P1", up.p1_state);
                        status_badge(ui, &p1_txt, Some(p1_dot), p1_fg, p1_bg);

                        let (p2_dot, p2_fg, p2_bg, p2_txt) = badge_for("P2", up.p2_state);
                        status_badge(ui, &p2_txt, Some(p2_dot), p2_fg, p2_bg);
                    }

                    if control.menu_sync_auto_closed_count > 0 {
                        status_badge(
                            ui,
                            &format!("自动纠偏 {} 次", control.menu_sync_auto_closed_count),
                            Some(Palette::ACCENT_BLUE),
                            Palette::ACCENT_BLUE,
                            Palette::ACCENT_BLUE_FILL,
                        );
                    }

                    if control.menu_sync_manual_grace_rem > 0.05 && up.p2_panel_open {
                        status_badge(
                            ui,
                            &format!("手动保护 {:.1}s", control.menu_sync_manual_grace_rem),
                            Some(Palette::SYSTEM_AMBER),
                            Palette::SYSTEM_AMBER,
                            Palette::SYSTEM_AMBER_FILL,
                        );
                    }
                });
                ui.add_space(6.0);

                if toggle_row(
                    ui,
                    "启用 P1/P2 界面开关同步",
                    Some("P1 开/关背包或长按视图/菜单轮盘，P2 同步联动"),
                    &mut cfg.enable_menu_sync,
                ) {
                    *changed = true;
                }

                let sync_on = cfg.enable_menu_sync;
                let slot_conflict = sync_on && cfg.p1_controller_index == cfg.controller_index;

                if slot_conflict {
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new("P1 与 P2 当前设为同一槽位，同步已保护性暂停；请去「手柄管理」分别指定 P1 和 P2。")
                            .size(11.0)
                            .color(Palette::SYSTEM_AMBER),
                    );
                }

                if sync_on {
                    section_divider(ui);
                    if toggle_row(
                        ui,
                        "图像识别背包与错位自动纠正",
                        Some("实时识别 P1/P2 血球与面板状态：确认 P1 界面消失后再关 P2，错位短按自动跳过重复切换，残留面板自动补关"),
                        &mut cfg.menu_sync_visual_guard,
                    ) {
                        *changed = true;
                    }
                    section_divider(ui);
                    if toggle_row(
                        ui,
                        "同步 View / Back 键 (背包 / 视图轮盘)",
                        Some("短按同步开关背包，长按呼出视图环形选单"),
                        &mut cfg.menu_sync_back,
                    ) {
                        *changed = true;
                    }
                    section_divider(ui);
                    if toggle_row(
                        ui,
                        "同步 Start / Menu 键 (仅长按轮盘，不抢 P1 选项)",
                        Some("PoE 2 短按菜单键为单人独占选项，默认关闭防 P2 抢占；开启后亦仅长按 >=0.24s 才同步"),
                        &mut cfg.menu_sync_start,
                    ) {
                        *changed = true;
                    }
                    section_divider(ui);
                    if toggle_row(
                        ui,
                        "长按轮盘同步双摇杆选区 (LS + RS)",
                        Some("同时镜像左/右摇杆与 A 键，松键后保持方向 95ms 确保精准选中"),
                        &mut cfg.menu_sync_radial_stick,
                    ) {
                        *changed = true;
                    }
                    section_divider(ui);
                    if toggle_row(
                        ui,
                        "同步 B 键关闭界面",
                        Some("P1 按 B 键后，等视觉确认 P1 界面已消失再按 B 同步关闭 P2 面板（子菜单返回不误关，也不影响战斗闪避）"),
                        &mut cfg.menu_sync_b_close,
                    ) {
                        *changed = true;
                    }
                    section_divider(ui);
                    if toggle_row(
                        ui,
                        "打开界面期间暂停自动跟随",
                        Some("防止左摇杆乱动光标；视觉确认双侧关闭或 P1 走动后自动恢复"),
                        &mut cfg.menu_sync_pause_follow,
                    ) {
                        *changed = true;
                    }
                }
            },
        );
    }

    fn card_gamepad_slot_binding(
        &mut self,
        ui: &mut Ui,
        control: &ControlSnapshot,
        changed: &mut bool,
    ) {
        grouped_section(
            ui,
            "P1 / P2 物理槽位与虚拟手柄",
            Some("建议 P2 实体手柄配合 HidHide 仅对本程序可见，再由 ViGEm 虚拟 Xbox 360 手柄统一输出给游戏。"),
            |ui| {
                let mut cfg = self.engine.config.write();

                ui.label(
                    RichText::new("P2 实体手柄槽位 (跟随与穿透源)")
                        .size(12.5)
                        .color(Palette::LABEL_PRIMARY),
                );
                ui.add_space(2.0);
                let selected_p2 = self
                    .gamepads
                    .iter()
                    .find(|g| g.index == cfg.controller_index)
                    .map(|g| format!("槽位 {} · {} (已连接)", g.index, g.name))
                    .unwrap_or_else(|| {
                        format!(
                            "槽位 {} · XInput 控制器 {}",
                            cfg.controller_index,
                            cfg.controller_index + 1
                        )
                    });
                ComboBox::from_id_salt("gamepad_slot_p2")
                    .width(ui.available_width())
                    .selected_text(selected_p2)
                    .show_ui(ui, |ui| {
                        for slot in 0..4u32 {
                            let label = self
                                .gamepads
                                .iter()
                                .find(|g| g.index == slot)
                                .map(|g| format!("槽位 {} · {} (已连接)", g.index, g.name))
                                .unwrap_or_else(|| {
                                    format!("槽位 {slot} · XInput 控制器 {}", slot + 1)
                                });
                            if ui
                                .selectable_label(cfg.controller_index == slot, label)
                                .clicked()
                            {
                                cfg.controller_index = slot;
                                *changed = true;
                            }
                        }
                    });

                section_divider(ui);

                ui.label(
                    RichText::new("P1 实体手柄槽位 (界面同步与协同门控)")
                        .size(12.5)
                        .color(Palette::LABEL_PRIMARY),
                );
                ui.add_space(2.0);
                let selected_p1 = self
                    .gamepads
                    .iter()
                    .find(|g| g.index == cfg.p1_controller_index)
                    .map(|g| format!("槽位 {} · {} (已连接)", g.index, g.name))
                    .unwrap_or_else(|| {
                        format!(
                            "槽位 {} · XInput 控制器 {}",
                            cfg.p1_controller_index,
                            cfg.p1_controller_index + 1
                        )
                    });
                ComboBox::from_id_salt("gamepad_slot_p1")
                    .width(ui.available_width())
                    .selected_text(selected_p1)
                    .show_ui(ui, |ui| {
                        for slot in 0..4u32 {
                            let label = self
                                .gamepads
                                .iter()
                                .find(|g| g.index == slot)
                                .map(|g| format!("槽位 {} · {} (已连接)", g.index, g.name))
                                .unwrap_or_else(|| {
                                    format!("槽位 {slot} · XInput 控制器 {}", slot + 1)
                                });
                            if ui
                                .selectable_label(cfg.p1_controller_index == slot, label)
                                .clicked()
                            {
                                cfg.p1_controller_index = slot;
                                *changed = true;
                            }
                        }
                    });

                if cfg.p1_controller_index == cfg.controller_index {
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new("提示：当前 P1 与 P2 指向同一槽位；如需开启界面同步或 P1 攻击门控，请分别设为不同槽位。")
                            .size(11.0)
                            .color(Palette::SYSTEM_AMBER),
                    );
                }

                section_divider(ui);

                let (vg_label, vg_col) = if control.vigem_connected {
                    ("ViGEmBus 虚拟手柄已连接", Palette::SYSTEM_GREEN)
                } else {
                    (control.vigem_status.as_str(), Palette::LABEL_SECONDARY)
                };
                labeled_value_row(ui, "虚拟输出状态", vg_label, vg_col);
            },
        );
    }

    fn card_manual_override(&mut self, ui: &mut Ui, changed: &mut bool) {
        grouped_section(
            ui,
            "250Hz 手柄穿透与手动接管",
            Some("推动实体 P2 摇杆超过阈值后立即交由手动操作，松手经平滑交接恢复自动跟随。"),
            |ui| {
                let mut cfg = self.engine.config.write();

                let thresh_str = format!("{:.0}", cfg.override_threshold);
                if apple_slider_f32(
                    ui,
                    "slider_ov_thresh",
                    "手动接管阈值",
                    &mut cfg.override_threshold,
                    1500.0..=12000.0,
                    &thresh_str,
                    true,
                ) {
                    *changed = true;
                }

                section_divider(ui);

                let cd_str = format!("{:.1} s", cfg.override_cooldown_sec);
                if apple_slider_f32(
                    ui,
                    "slider_ov_cd",
                    "接管冷却时长",
                    &mut cfg.override_cooldown_sec,
                    0.3..=4.0,
                    &cd_str,
                    true,
                ) {
                    *changed = true;
                }

                section_divider(ui);

                let blend_str = format!("{:.2} s", cfg.override_blend_sec);
                if apple_slider_f32(
                    ui,
                    "slider_ov_blend",
                    "平滑交接时长",
                    &mut cfg.override_blend_sec,
                    0.0..=1.5,
                    &blend_str,
                    true,
                ) {
                    *changed = true;
                }
            },
        );
    }

    fn run_game_view_probe(&mut self) {
        let (p1, p2) = {
            let cfg = self.engine.config.read();
            (cfg.p1_controller_index, cfg.controller_index)
        };
        let result = probe_game_view(p1, p2).map_err(|e| e.to_string());
        match &result {
            Ok(r) if r.ok => self.engine.shared.logs.info(format!("[HidHide] {}", r.verdict)),
            Ok(r) => self.engine.shared.logs.error(format!("[HidHide] {}", r.verdict)),
            Err(e) => self.engine.shared.logs.error(format!("[HidHide] 游戏视角检测失败: {e}")),
        }
        self.game_view = Some(result);
    }

    fn card_hidhide_protection(&mut self, ui: &mut Ui) {
        grouped_section(ui, "HidHide 双输入防冲突检测", None, |ui| {
            let (dot, fg, bg) = match (
                self.hidhide.driver_installed,
                self.hidhide.cloak_enabled,
                self.hidhide.self_whitelisted,
            ) {
                (true, Some(true), Some(true)) => (
                    Palette::SYSTEM_GREEN,
                    Palette::SYSTEM_GREEN,
                    Palette::SYSTEM_GREEN_FILL,
                ),
                (true, _, _) => (
                    Palette::SYSTEM_AMBER,
                    Palette::SYSTEM_AMBER,
                    Palette::SYSTEM_AMBER_FILL,
                ),
                (false, _, _) => (
                    Palette::SYSTEM_RED,
                    Palette::SYSTEM_RED,
                    Palette::SYSTEM_RED_FILL,
                ),
            };

            status_badge(ui, &self.hidhide.summary, Some(dot), fg, bg);

            if !self.hidhide.guidance.is_empty() {
                section_divider(ui);
                for tip in &self.hidhide.guidance {
                    let (bullet_color, clean_tip) = strip_status_prefix(tip);
                    ui.horizontal_top(|ui| {
                        let (dot_rect, _) = ui.allocate_exact_size(vec2(8.0, 16.0), Sense::hover());
                        ui.painter().circle_filled(
                            egui::pos2(dot_rect.center().x, dot_rect.top() + 8.0),
                            2.6,
                            bullet_color,
                        );
                        ui.label(
                            RichText::new(clean_tip)
                                .size(11.5)
                                .color(Palette::LABEL_SECONDARY),
                        );
                    });
                    ui.add_space(3.0);
                }
            }

            section_divider(ui);

            match &self.game_view {
                None => {
                    ui.label(
                        RichText::new("游戏视角：未检测。点击“检测游戏视角”，用未入白名单的探针进程实测 PoE2 能看到哪些手柄。")
                            .size(11.5)
                            .color(Palette::LABEL_SECONDARY),
                    );
                }
                Some(Err(e)) => {
                    status_badge(
                        ui,
                        &format!("游戏视角检测失败：{e}"),
                        Some(Palette::SYSTEM_AMBER),
                        Palette::SYSTEM_AMBER,
                        Palette::SYSTEM_AMBER_FILL,
                    );
                }
                Some(Ok(report)) => {
                    let (dot, fg, bg) = if report.ok {
                        (Palette::SYSTEM_GREEN, Palette::SYSTEM_GREEN, Palette::SYSTEM_GREEN_FILL)
                    } else {
                        (Palette::SYSTEM_RED, Palette::SYSTEM_RED, Palette::SYSTEM_RED_FILL)
                    };
                    status_badge(ui, &format!("游戏视角：{}", report.verdict), Some(dot), fg, bg);
                    ui.add_space(4.0);
                    for tip in &report.details {
                        let (bullet_color, clean_tip) = strip_status_prefix(tip);
                        ui.horizontal_top(|ui| {
                            let (dot_rect, _) = ui.allocate_exact_size(vec2(8.0, 16.0), Sense::hover());
                            ui.painter().circle_filled(
                                egui::pos2(dot_rect.center().x, dot_rect.top() + 8.0),
                                2.6,
                                bullet_color,
                            );
                            ui.label(
                                RichText::new(clean_tip)
                                    .size(11.5)
                                    .color(Palette::LABEL_SECONDARY),
                            );
                        });
                        ui.add_space(3.0);
                    }
                }
            }

            section_divider(ui);

            ui.horizontal_wrapped(|ui| {
                if secondary_button(ui, "检测游戏视角").clicked() {
                    self.run_game_view_probe();
                }
                if secondary_button(ui, "刷新检测").clicked() {
                    self.hidhide = HidHideStatus::detect();
                }
                if self.hidhide.client_gui_path.is_some()
                    && secondary_button(ui, "打开 HidHideClient").clicked()
                {
                    if let Err(e) = self.hidhide.launch_client_gui() {
                        self.engine.shared.logs.error(e.to_string());
                    }
                }
                if self.hidhide.cli_path.is_some()
                    && secondary_button(ui, "注册白名单").clicked()
                {
                    match self.hidhide.whitelist_current_exe() {
                        Ok(msg) => {
                            self.engine.shared.logs.info(msg);
                            self.hidhide = HidHideStatus::detect();
                        }
                        Err(e) => {
                            self.engine.shared.logs.error(e.to_string());
                        }
                    }
                }
            });
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn card_runtime_environment(
        &mut self,
        ui: &mut Ui,
        det_name: &str,
        det_backend: &str,
        control: &ControlSnapshot,
        client_log: &ClientLogSnapshot,
        changed: &mut bool,
        reload_model: &mut bool,
        sync_client_log: &mut bool,
    ) {
        grouped_section(
            ui,
            "运行环境与快捷键",
            Some("快捷键: F8 启动/停止 · F9 全局截图 · Ctrl+1..8 切页 · Ctrl+K 辅助施法 · Ctrl+B 侧栏 · Esc 回监控"),
            |ui| {
                labeled_value_row(ui, "推理后端", det_backend, Palette::ACCENT_BLUE);
                section_divider(ui);
                labeled_value_row(ui, "检测模型", det_name, Palette::LABEL_PRIMARY);
                section_divider(ui);
                let (vg_label, vg_col) = if control.vigem_connected {
                    ("ViGEmBus 已连接", Palette::SYSTEM_GREEN)
                } else {
                    ("未连接", Palette::SYSTEM_AMBER)
                };
                labeled_value_row(ui, "虚拟手柄", vg_label, vg_col);
                section_divider(ui);
                let (log_lbl, log_col) = if client_log.connected {
                    (client_log.display_zone(), Palette::SYSTEM_GREEN)
                } else {
                    (client_log.status_text.clone(), Palette::LABEL_TERTIARY)
                };
                labeled_value_row(ui, "Client.txt", &log_lbl, log_col);
                section_divider(ui);
                labeled_value_row(
                    ui,
                    "配置文件",
                    "poe2_follower_settings.json",
                    Palette::LABEL_TERTIARY,
                );
                section_divider(ui);

                if !self.confirm_reset_defaults {
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new("恢复推荐默认参数")
                                    .size(12.0)
                                    .color(Palette::LABEL_SECONDARY),
                            )
                            .corner_radius(CornerRadius::same(7))
                            .min_size(vec2(ui.available_width(), 28.0)),
                        )
                        .clicked()
                    {
                        self.confirm_reset_defaults = true;
                    }
                } else {
                    ui.horizontal(|ui| {
                        let confirm_btn = egui::Button::new(
                            RichText::new("确认恢复默认")
                                .size(12.0)
                                .color(Color32::from_rgb(0xFC, 0xFC, 0xFE)),
                        )
                        .fill(Palette::SYSTEM_RED)
                        .corner_radius(CornerRadius::same(7))
                        .min_size(vec2(ui.available_width() * 0.56, 28.0));
                        if ui.add(confirm_btn).clicked() {
                            *self.engine.config.write() = AppConfig::default();
                            *changed = true;
                            *reload_model = true;
                            *sync_client_log = true;
                            self.confirm_reset_defaults = false;
                            self.engine.shared.logs.info("已恢复所有推荐默认参数");
                        }
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new("取消")
                                        .size(12.0)
                                        .color(Palette::LABEL_PRIMARY),
                                )
                                .corner_radius(CornerRadius::same(7))
                                .min_size(vec2(ui.available_width(), 28.0)),
                            )
                            .clicked()
                        {
                            self.confirm_reset_defaults = false;
                        }
                    });
                }
            },
        );
    }

    /// Unified 4-zone live instrument telemetry strip pinned at the top of the main stage.
    fn show_telemetry_strip(
        &self,
        ui: &mut Ui,
        vision: &VisionSnapshot,
        control: &ControlSnapshot,
    ) {
        grouped_frame()
            .inner_margin(Margin::symmetric(14, 9))
            .show(ui, |ui| {
                let total_w = ui.available_width();
                ui.set_width(total_w);
                let compact = total_w < 740.0;
                let mode_color = match control.mode {
                    ControlMode::ManualOverride | ControlMode::Blending => Palette::SYSTEM_RED,
                    ControlMode::StuckRecovery => Palette::SYSTEM_AMBER,
                    ControlMode::BlindMirror => Palette::P2_CYAN,
                    ControlMode::AutoFollowDirect | ControlMode::AutoFollowTrail => {
                        Palette::SYSTEM_GREEN
                    }
                    _ => Palette::LABEL_SECONDARY,
                };

                ui.allocate_ui_with_layout(
                    vec2(total_w, 38.0),
                    Layout::left_to_right(Align::Center),
                    |ui| {
                        let overhead = 3.0 * 1.0 + 6.0 * ui.spacing().item_spacing.x;
                        let usable = (total_w - overhead).max(400.0);
                        let w_p1 = (usable * 0.22).max(108.0);
                        let w_p2 = (usable * 0.26).max(124.0);
                        let w_ctrl = (usable * 0.27).max(142.0);
                        let w_perf = (usable - w_p1 - w_p2 - w_ctrl).max(140.0);

                        // Zone 1: P1 Leader
                        ui.allocate_ui_with_layout(
                            vec2(w_p1, 38.0),
                            Layout::top_down(Align::Min),
                            |ui| {
                                ui.horizontal(|ui| {
                                    let (r, _) =
                                        ui.allocate_exact_size(vec2(7.0, 15.0), Sense::hover());
                                    ui.painter().circle_filled(r.center(), 3.2, Palette::P1_GOLD);
                                    ui.label(
                                        RichText::new("P1 领航")
                                            .size(11.5)
                                            .strong()
                                            .color(Palette::LABEL_PRIMARY),
                                    );
                                    ui.label(
                                        RichText::new(vision.p1.source.label())
                                            .size(10.5)
                                            .monospace()
                                            .color(Palette::P1_GOLD),
                                    );
                                });
                                let p1_coord = vision
                                    .p1
                                    .pos
                                    .map(|p| {
                                        format!("({:.0}, {:.0}) {:.2}", p.x, p.y, vision.p1.conf)
                                    })
                                    .unwrap_or_else(|| "未检出".to_string());
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(p1_coord)
                                            .size(11.5)
                                            .monospace()
                                            .color(Palette::LABEL_SECONDARY),
                                    )
                                    .truncate(),
                                );
                            },
                        );

                        vertical_divider(ui, 32.0);

                        // Zone 2: P2 Follower + Live HP/ES/MP
                        ui.allocate_ui_with_layout(
                            vec2(w_p2, 38.0),
                            Layout::top_down(Align::Min),
                            |ui| {
                                ui.horizontal(|ui| {
                                    let (r, _) =
                                        ui.allocate_exact_size(vec2(7.0, 15.0), Sense::hover());
                                    ui.painter().circle_filled(r.center(), 3.2, Palette::P2_CYAN);
                                    ui.label(
                                        RichText::new("P2 跟随")
                                            .size(11.5)
                                            .strong()
                                            .color(Palette::LABEL_PRIMARY),
                                    );
                                    ui.label(
                                        RichText::new(vision.p2.source.label())
                                            .size(10.5)
                                            .monospace()
                                            .color(Palette::P2_CYAN),
                                    );
                                    if vision.p2_vitals.hud_visible {
                                        let hp = (vision.p2_vitals.hp_ratio.unwrap_or(0.0) * 100.0)
                                            .round();
                                        let mp = (vision.p2_vitals.mana_ratio.unwrap_or(0.0) * 100.0)
                                            .round();
                                        let hp_col = if hp <= 65.0 {
                                            Palette::SYSTEM_RED
                                        } else {
                                            Palette::SYSTEM_GREEN
                                        };
                                        ui.label(
                                            RichText::new(format!("H{hp:.0}"))
                                                .size(10.0)
                                                .monospace()
                                                .color(hp_col),
                                        );
                                        if vision.p2_vitals.es_present {
                                            let es = (vision.p2_vitals.es_ratio.unwrap_or(0.0)
                                                * 100.0)
                                                .round();
                                            ui.label(
                                                RichText::new(format!("E{es:.0}"))
                                                    .size(10.0)
                                                    .monospace()
                                                    .color(Palette::P2_CYAN),
                                            );
                                        }
                                        ui.label(
                                            RichText::new(format!("M{mp:.0}"))
                                                .size(10.0)
                                                .monospace()
                                                .color(Palette::ACCENT_BLUE),
                                        );
                                    }
                                });
                                let p2_line = match (vision.p2.pos, control.p1_p2_dist) {
                                    (Some(p), Some(d)) => {
                                        format!("({:.0}, {:.0}) {:.0}px", p.x, p.y, d)
                                    }
                                    (Some(p), None) => format!("({:.0}, {:.0})", p.x, p.y),
                                    _ => "未检出".to_string(),
                                };
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(p2_line)
                                            .size(11.5)
                                            .monospace()
                                            .color(Palette::LABEL_SECONDARY),
                                    )
                                    .truncate(),
                                );
                            },
                        );

                        vertical_divider(ui, 32.0);

                        // Zone 3: Control Mode + Live Analog Stick Instrument
                        ui.allocate_ui_with_layout(
                            vec2(w_ctrl, 38.0),
                            Layout::left_to_right(Align::Center),
                            |ui| {
                                mini_stick_visualizer(
                                    ui,
                                    control.stick_x,
                                    control.stick_y,
                                    mode_color,
                                );
                                ui.add_space(4.0);
                                ui.vertical(|ui| {
                                    ui.horizontal(|ui| {
                                        let mode_txt = if control.loading_paused {
                                            "过图暂停"
                                        } else if control.safe_zone_paused {
                                            "安全区待命"
                                        } else if control.menu_sync_radial {
                                            "轮盘同步"
                                        } else if control.menu_sync_paused {
                                            "界面暂停"
                                        } else {
                                            control.mode.short_label()
                                        };
                                        let col = if control.loading_paused {
                                            Palette::SYSTEM_AMBER
                                        } else if control.safe_zone_paused
                                            || control.menu_sync_paused
                                        {
                                            Palette::ACCENT_BLUE
                                        } else {
                                            mode_color
                                        };
                                        ui.label(
                                            RichText::new(mode_txt)
                                                .size(12.0)
                                                .strong()
                                                .color(col),
                                        );
                                        if let Some(flask) = control.active_flask_label {
                                            ui.label(
                                                RichText::new(format!("· {flask}"))
                                                    .size(11.0)
                                                    .strong()
                                                    .color(Palette::SYSTEM_RED),
                                            );
                                        }
                                        if let Some(skill_btn) = control.active_skill_button {
                                            let (text, color) = if control.support.channeling_protected
                                                && control.support.active_hold_rem > 0.05
                                            {
                                                (
                                                    format!(
                                                        "· 蓄力保护 {skill_btn} {:.1}s",
                                                        control.support.active_hold_rem
                                                    ),
                                                    Palette::P2_CYAN,
                                                )
                                            } else {
                                                (
                                                    format!("· 施法 {skill_btn}"),
                                                    Palette::SYSTEM_GREEN,
                                                )
                                            };
                                            ui.label(
                                                RichText::new(text)
                                                    .size(11.0)
                                                    .strong()
                                                    .color(color),
                                            );
                                        }
                                        if control.sprint_active {
                                            ui.label(
                                                RichText::new("· 疾跑")
                                                    .size(11.0)
                                                    .strong()
                                                    .color(Palette::SYSTEM_AMBER),
                                            );
                                        }
                                        if control.override_cooldown_rem > 0.05 {
                                            ui.label(
                                                RichText::new(format!(
                                                    "{:.1}s",
                                                    control.override_cooldown_rem
                                                ))
                                                .size(10.5)
                                                .monospace()
                                                .color(Palette::SYSTEM_RED),
                                            );
                                        }
                                    });
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(format!(
                                                "{:.0} Hz · ({}, {})",
                                                control.control_hz,
                                                control.stick_x,
                                                control.stick_y
                                            ))
                                            .size(11.0)
                                            .monospace()
                                            .color(Palette::LABEL_SECONDARY),
                                        )
                                        .truncate(),
                                    );
                                });
                            },
                        );

                        vertical_divider(ui, 32.0);

                        // Zone 4: Pipeline Latency & FPS
                        ui.allocate_ui_with_layout(
                            vec2(w_perf, 38.0),
                            Layout::top_down(Align::Min),
                            |ui| {
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new(format!("{:.0} FPS", vision.vision_fps))
                                            .size(12.0)
                                            .strong()
                                            .monospace()
                                            .color(Palette::LABEL_PRIMARY),
                                    );
                                    ui.label(
                                        RichText::new(format!("· 轨迹 {}", control.breadcrumbs.len()))
                                            .size(11.0)
                                            .color(Palette::LABEL_TERTIARY),
                                    );
                                });
                                let timing = if compact {
                                    format!(
                                        "Cap {:.1} · AI {:.1} · Flow {:.1} ms",
                                        vision.capture_ms, vision.detect_ms, vision.flow_ms
                                    )
                                } else {
                                    format!(
                                        "Cap {:.1} · AI {:.1} · NCC {:.1} · Flow {:.1} ms",
                                        vision.capture_ms,
                                        vision.detect_ms,
                                        vision.track_ms,
                                        vision.flow_ms
                                    )
                                };
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(timing)
                                            .size(11.0)
                                            .monospace()
                                            .color(Palette::LABEL_SECONDARY),
                                    )
                                    .truncate(),
                                )
                                .on_hover_text(format!(
                                    "后端: {}\n抓屏: {:.2} ms\nONNX 推理: {:.2} ms\nNCC 跟踪: {:.2} ms\n光流计算: {:.2} ms",
                                    vision.backend_label,
                                    vision.capture_ms,
                                    vision.detect_ms,
                                    vision.track_ms,
                                    vision.flow_ms
                                ));
                            },
                        );
                    },
                );
            });
    }

    /// Compact collapsible activity log bar at the bottom of the Live Monitor page.
    fn show_log_drawer(&mut self, ui: &mut Ui, logs: &[LogEntry], height: f32) {
        ui.allocate_ui(vec2(ui.available_width(), height), |ui| {
            grouped_frame()
                .inner_margin(Margin::symmetric(12, 7))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        let header_resp = disclosure_header_button(
                            ui,
                            "activity_log_disclosure",
                            "活动日志",
                            self.monitor_logs_open,
                        )
                        .on_hover_text("展开或收起底部日志条 (Ctrl+L)");
                        if header_resp.clicked() {
                            self.monitor_logs_open = !self.monitor_logs_open;
                        }

                        ui.label(
                            RichText::new(format!("{}", logs.len()))
                                .size(11.0)
                                .monospace()
                                .color(Palette::LABEL_TERTIARY),
                        );

                        if !self.monitor_logs_open {
                            if let Some(last) = logs.last() {
                                let c = match last.level {
                                    LogLevel::Info => Palette::LABEL_TERTIARY,
                                    LogLevel::Warn => Palette::SYSTEM_AMBER,
                                    LogLevel::Error => Palette::SYSTEM_RED,
                                };
                                ui.add_space(6.0);
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(format!("[{}] {}", last.time, last.message))
                                            .size(11.0)
                                            .monospace()
                                            .color(c),
                                    )
                                    .truncate(),
                                );
                            }
                        }

                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new("完整日志")
                                            .size(11.0)
                                            .color(Palette::ACCENT_BLUE),
                                    )
                                    .frame(false),
                                )
                                .clicked()
                            {
                                self.set_page(AppPage::Logs);
                            }
                            if self.monitor_logs_open {
                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new("清空")
                                                .size(11.0)
                                                .color(Palette::LABEL_SECONDARY),
                                        )
                                        .frame(false),
                                    )
                                    .clicked()
                                {
                                    self.engine.shared.logs.clear();
                                }
                            }
                        });
                    });

                    if !self.monitor_logs_open {
                        return;
                    }

                    section_divider(ui);

                    ScrollArea::vertical()
                        .id_salt("activity_log_scroll")
                        .stick_to_bottom(true)
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            if logs.is_empty() {
                                ui.label(
                                    RichText::new("暂无运行日志")
                                        .size(11.5)
                                        .color(Palette::LABEL_TERTIARY),
                                );
                                return;
                            }
                            for entry in logs {
                                let (dot_col, msg_col) = match entry.level {
                                    LogLevel::Info => {
                                        (Palette::LABEL_QUATERNARY, Palette::LABEL_SECONDARY)
                                    }
                                    LogLevel::Warn => (Palette::SYSTEM_AMBER, Palette::SYSTEM_AMBER),
                                    LogLevel::Error => (Palette::SYSTEM_RED, Palette::SYSTEM_RED),
                                };
                                ui.horizontal(|ui| {
                                    let (r, _) =
                                        ui.allocate_exact_size(vec2(6.0, 14.0), Sense::hover());
                                    ui.painter().circle_filled(r.center(), 2.3, dot_col);
                                    ui.label(
                                        RichText::new(&entry.time)
                                            .size(11.0)
                                            .monospace()
                                            .color(Palette::LABEL_TERTIARY),
                                    );
                                    ui.label(
                                        RichText::new(&entry.message)
                                            .size(11.5)
                                            .monospace()
                                            .color(msg_col),
                                    );
                                });
                            }
                        });
                });
        });
    }
}

/// Always-visible Apple HIG sub-editor for one cooperative support skill slot
/// (key binding + LT Bar-2 combo + combat scope + frequency + hold duration + live CD status).
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
fn show_support_skill_slot_ui(
    ui: &mut Ui,
    id_prefix: &str,
    title: &str,
    hint: &str,
    slot: &mut SupportSkillSlotConfig,
    is_casting: bool,
    channel_protect_enabled: bool,
    active_hold_rem: f32,
    cd_rem: f32,
    cast_count: u32,
    jitter_pct: u32,
) -> bool {
    let mut changed = false;

    // Row 1: Slot title + live binding pill + live CD/casting status + enable switch
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(title)
                .size(13.0)
                .strong()
                .color(if slot.enabled {
                    Palette::LABEL_PRIMARY
                } else {
                    Palette::LABEL_SECONDARY
                }),
        );

        let key_tag = slot.short_binding();
        let (k_fg, k_bg) = if slot.enabled {
            (Palette::P2_CYAN, Palette::P2_CYAN_FILL)
        } else {
            (Palette::LABEL_TERTIARY, Palette::CONTROL_BG)
        };
        status_badge(ui, key_tag, None, k_fg, k_bg);

        ui.label(
            RichText::new(hint)
                .size(11.0)
                .color(Palette::LABEL_TERTIARY),
        );

        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if apple_toggle(ui, &mut slot.enabled).changed() {
                changed = true;
            }
            ui.add_space(4.0);
            if is_casting {
                if channel_protect_enabled && slot.hold_ms >= 350 && active_hold_rem > 0.05 {
                    status_badge(
                        ui,
                        &format!("蓄力中 {active_hold_rem:.1}s"),
                        Some(Palette::P2_CYAN),
                        Palette::P2_CYAN,
                        Palette::P2_CYAN_FILL,
                    );
                } else {
                    status_badge(
                        ui,
                        "释放中",
                        Some(Palette::SYSTEM_GREEN),
                        Palette::SYSTEM_GREEN,
                        Palette::SYSTEM_GREEN_FILL,
                    );
                }
            } else if cd_rem > 0.05 {
                status_badge(
                    ui,
                    &format!("CD {cd_rem:.1}s"),
                    Some(Palette::SYSTEM_AMBER),
                    Palette::SYSTEM_AMBER,
                    Palette::SYSTEM_AMBER_FILL,
                );
            } else if slot.enabled {
                let txt = if cast_count > 0 {
                    format!("就绪 · {cast_count}次")
                } else {
                    "就绪".to_string()
                };
                ui.label(
                    RichText::new(txt)
                        .size(11.0)
                        .monospace()
                        .color(Palette::LABEL_TERTIARY),
                );
            } else {
                ui.label(
                    RichText::new("未启用")
                        .size(11.0)
                        .color(Palette::LABEL_QUATERNARY),
                );
            }
        });
    });

    ui.add_space(6.0);

    // Row 2: Always-visible key binding + LT Bar-2 combo toggle + combat trigger scope
    ui.horizontal(|ui| {
        ui.label(
            RichText::new("按键")
                .size(11.5)
                .color(Palette::LABEL_SECONDARY),
        );
        ComboBox::from_id_salt(format!("{id_prefix}_btn"))
            .width(96.0)
            .selected_text(slot.button.label())
            .show_ui(ui, |ui| {
                for btn in SkillButton::ALL {
                    if ui
                        .selectable_label(slot.button == btn, btn.label())
                        .clicked()
                    {
                        slot.button = btn;
                        if btn == SkillButton::Lt {
                            slot.hold_lt = false;
                        }
                        changed = true;
                    }
                }
            });

        let can_lt = slot.button != SkillButton::Lt;
        ui.add_enabled_ui(can_lt, |ui| {
            let mut lt_on = can_lt && slot.hold_lt;
            if ui
                .checkbox(&mut lt_on, RichText::new("LT 组合栏").size(11.5))
                .on_hover_text("勾选后提前 36ms 按住 LT 再按对应键，触发手柄第二技能栏")
                .changed()
            {
                slot.hold_lt = lt_on;
                changed = true;
            }
        });

        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ComboBox::from_id_salt(format!("{id_prefix}_scope"))
                .width(134.0)
                .selected_text(slot.scope.label())
                .show_ui(ui, |ui| {
                    for sc in SkillCombatScope::ALL {
                        if ui
                            .selectable_label(slot.scope == sc, sc.label())
                            .clicked()
                        {
                            slot.scope = sc;
                            changed = true;
                        }
                    }
                });
        });
    });

    ui.add_space(4.0);

    // Row 3: Cast frequency / interval slider with exact casts-per-minute readout
    let cpm = (60.0 / slot.cooldown_sec.max(0.5)).round();
    let cd_str = if jitter_pct > 0 {
        format!("{:.1} s (约{cpm:.0}次/分 · ±{jitter_pct}%)", slot.cooldown_sec)
    } else {
        format!("{:.1} s ({cpm:.0}次/分)", slot.cooldown_sec)
    };
    if apple_slider_f32(
        ui,
        &format!("{id_prefix}_cd"),
        "释放频率 (间隔)",
        &mut slot.cooldown_sec,
        0.5..=30.0,
        &cd_str,
        true,
    ) {
        changed = true;
    }

    // Row 4: Button press / charge hold duration
    let hold_desc = if slot.hold_ms <= 160 {
        "点按"
    } else if slot.hold_ms < 350 {
        "长按"
    } else if channel_protect_enabled {
        "蓄力·防打断"
    } else {
        "长按/蓄力"
    };
    let hold_str = if slot.hold_ms >= 1000 {
        format!("{:.2} s ({hold_desc})", slot.hold_ms as f32 / 1000.0)
    } else {
        format!("{} ms ({hold_desc})", slot.hold_ms)
    };
    if apple_slider_u32(
        ui,
        &format!("{id_prefix}_hold"),
        "单次按住时长",
        &mut slot.hold_ms,
        60..=6000,
        &hold_str,
        true,
    ) {
        changed = true;
    }

    changed
}

/// Strip Unicode emoji prefixes from HidHide guidance strings and map them to semantic dot colors.
fn strip_status_prefix(s: &str) -> (Color32, &str) {
    if let Some(rest) = s.strip_prefix("✔") {
        (Palette::SYSTEM_GREEN, rest.trim())
    } else if let Some(rest) = s.strip_prefix("⚠") {
        (Palette::SYSTEM_AMBER, rest.trim())
    } else if let Some(rest) = s.strip_prefix("ℹ") {
        (Palette::ACCENT_BLUE, rest.trim())
    } else {
        (Palette::LABEL_TERTIARY, s.trim())
    }
}

impl eframe::App for PoE2App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.handle_shortcuts(ctx);
        // Global F9 snapshot hotkey (works even when PoE 2 has OS window focus)
        if self.f9_hotkey.poll_pressed() {
            self.engine.capture_manual_snapshot();
        }

        // Snapshot latest runtime state
        let vision = self.engine.shared.vision.read().clone();
        let control = self.engine.shared.control.read().clone();
        let client_log = self.engine.shared.client_log.read().clone();
        let target_rect = *self.engine.shared.target_rect.read();
        let running = self.engine.is_running();
        let model_loading = self.engine.is_model_loading();
        let (det_name, det_backend) = self.engine.detector_status();
        let logs = self.engine.shared.logs.snapshot();

        let log_alert_dot = logs.iter().rev().take(20).find_map(|e| match e.level {
            LogLevel::Error => Some(Palette::SYSTEM_RED),
            LogLevel::Warn => Some(Palette::SYSTEM_AMBER),
            LogLevel::Info => None,
        });

        // Upload latest captured frame to GPU texture (only needed when Monitor page is active or previewing)
        let latest_frame = self.engine.shared.preview_frame.lock().clone();
        self.preview.sync_frame(ctx, latest_frame);

        let cfg_snapshot = self.engine.config.read().clone();

        // Hardware-accelerated transparent game overlay
        if running && cfg_snapshot.overlay_enabled {
            show_native_overlay(ctx, &cfg_snapshot, target_rect, &vision, &control);
        }

        // 1. Unified macOS Top Window Toolbar
        self.show_toolbar(
            ctx,
            running,
            model_loading,
            &vision,
            &control,
            &client_log,
            cfg_snapshot.overlay_enabled,
            cfg_snapshot.enable_support_skills,
        );

        // 2. Left Navigation Sidebar (switches pages in the spacious main stage)
        self.show_navigation_sidebar(
            ctx,
            running,
            model_loading,
            &det_name,
            &det_backend,
            &control,
            &client_log,
            logs.len(),
            log_alert_dot,
        );

        // 3. Central Stage: Persistent Telemetry Strip + Active Workspace Page
        let target_label = self.current_target_label(&cfg_snapshot.capture_target);
        let mut changed = false;
        let mut reload_model = false;
        let mut sync_client_log = false;

        egui::CentralPanel::default()
            .frame(
                Frame::new()
                    .fill(Palette::WINDOW_BG)
                    .inner_margin(Margin::same(14)),
            )
            .show(ctx, |ui| {
                self.show_telemetry_strip(ui, &vision, &control);
                ui.add_space(12.0);

                match self.active_page {
                    AppPage::Monitor => {
                        self.show_page_monitor(
                            ui,
                            &cfg_snapshot,
                            &vision,
                            &control,
                            &logs,
                            running,
                            model_loading,
                            &det_name,
                            &det_backend,
                            &target_label,
                        );
                    }
                    AppPage::General => {
                        self.show_page_general(
                            ui,
                            &det_backend,
                            &client_log,
                            &mut changed,
                            &mut reload_model,
                            &mut sync_client_log,
                        );
                    }
                    AppPage::Vision => {
                        self.show_page_vision(ui, &det_name, &mut changed, &mut reload_model);
                    }
                    AppPage::Follow => {
                        self.show_page_follow(ui, &vision, &control, &mut changed);
                    }
                    AppPage::Combat => {
                        self.show_page_combat(ui, &vision, &control, &mut changed);
                    }
                    AppPage::Gamepad => {
                        self.show_page_gamepad(ui, &cfg_snapshot, &control, &mut changed);
                    }
                    AppPage::Diagnostics => {
                        self.show_page_diagnostics(
                            ui,
                            &det_name,
                            &det_backend,
                            &control,
                            &client_log,
                            &mut changed,
                            &mut reload_model,
                            &mut sync_client_log,
                        );
                    }
                    AppPage::Logs => {
                        self.show_page_logs(ui, &logs);
                    }
                }
            });

        if changed {
            self.dirty_config = true;
        }
        if sync_client_log {
            self.engine.sync_client_log_config();
        }
        if reload_model {
            self.engine.reload_model_async();
        }

        self.save_config_if_dirty(false);

        // Smooth UI repaint cadence (60Hz on live Gamepad page, 30Hz active, 8Hz idle)
        if self.active_page == AppPage::Gamepad || self.gamepad_tester.is_rumbling() {
            ctx.request_repaint_after(Duration::from_millis(16));
        } else if running || model_loading {
            ctx.request_repaint_after(Duration::from_millis(33));
        } else {
            ctx.request_repaint_after(Duration::from_millis(125));
        }
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.gamepad_tester.stop_all_rumble();
        self.save_config_if_dirty(true);
        self.engine.stop();
    }
}
