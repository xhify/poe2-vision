pub mod overlay;
pub mod preview;
pub mod theme;

use crate::capture::{CaptureTargetOption, list_capture_targets};
use crate::config::{AppConfig, ExecutionProviderChoice, ModelKind, scan_onnx_models};
use crate::control::gamepad_input::{GamepadSlotInfo, list_xinput_gamepads};
use crate::control::hidhide::HidHideStatus;
use crate::pipeline::FollowerEngine;
use crate::state::LogLevel;
use crate::ui::overlay::show_native_overlay;
use crate::ui::preview::PreviewPanel;
use crate::ui::theme::{Palette, card_frame, section_header, setup_theme_and_fonts, status_pill};
use egui::{ComboBox, RichText, ScrollArea, Slider, Vec2};
use std::path::PathBuf;
use std::time::{Duration, Instant};

pub struct PoE2App {
    engine: FollowerEngine,
    preview: PreviewPanel,
    capture_targets: Vec<CaptureTargetOption>,
    onnx_models: Vec<PathBuf>,
    gamepads: Vec<GamepadSlotInfo>,
    hidhide: HidHideStatus,
    dirty_config: bool,
    last_save: Instant,
}

impl PoE2App {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        setup_theme_and_fonts(&cc.egui_ctx);
        let cfg = AppConfig::load();
        let engine = FollowerEngine::new(cfg);

        Self {
            engine,
            preview: PreviewPanel::default(),
            capture_targets: list_capture_targets(),
            onnx_models: scan_onnx_models(),
            gamepads: list_xinput_gamepads(),
            hidhide: HidHideStatus::detect(),
            dirty_config: false,
            last_save: Instant::now(),
        }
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
}

impl eframe::App for PoE2App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // Pull latest telemetry snapshots (lock-free-like short reads)
        let vision = self.engine.shared.vision.read().clone();
        let control = self.engine.shared.control.read().clone();
        let target_rect = *self.engine.shared.target_rect.read();
        let running = self.engine.is_running();
        let model_loading = self.engine.is_model_loading();
        let (det_name, det_backend) = self.engine.detector_status();

        // Upload latest preview frame to GPU texture
        let latest_frame = self.engine.shared.preview_frame.lock().clone();
        self.preview.sync_frame(ctx, latest_frame);

        let cfg_snapshot = self.engine.config.read().clone();

        // Render hardware-accelerated transparent overlay when active
        if running && cfg_snapshot.overlay_enabled {
            show_native_overlay(ctx, &cfg_snapshot, target_rect, &vision, &control);
        }

        // === LEFT PANEL: Settings & Control Console ===
        egui::SidePanel::left("control_panel")
            .exact_width(390.0)
            .resizable(false)
            .frame(
                egui::Frame::new()
                    .fill(Palette::BG_PRIMARY)
                    .inner_margin(egui::Margin::same(10)),
            )
            .show(ctx, |ui| {
                // Header card
                card_frame().show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("PoE 2 跟随控制台")
                                .size(19.0)
                                .strong()
                                .color(Palette::TEXT_PRIMARY),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            status_pill(ui, "Rust Native", Palette::INFO, Palette::INFO_BG);
                        });
                    });
                    ui.add_space(6.0);

                    ui.horizontal_wrapped(|ui| {
                        if running {
                            status_pill(ui, "● 运行中", Palette::SUCCESS, Palette::SUCCESS_BG);
                        } else {
                            status_pill(ui, "● 已停止", Palette::ERROR, Palette::ERROR_BG);
                        }

                        if control.vigem_connected {
                            status_pill(ui, "● ViGEm 就绪", Palette::SUCCESS, Palette::SUCCESS_BG);
                        } else {
                            status_pill(ui, "● ViGEm 未连接", Palette::WARNING, Palette::WARNING_BG);
                        }

                        if model_loading {
                            status_pill(ui, "⟳ 模型加载中...", Palette::WARNING, Palette::WARNING_BG);
                        } else {
                            status_pill(
                                ui,
                                &format!("EP: {det_backend}"),
                                Palette::INFO,
                                Palette::INFO_BG,
                            );
                        }
                    });

                    ui.add_space(10.0);

                    // Prominent Start/Stop button
                    let (btn_text, btn_fill) = if running {
                        ("⏸ 停止跟随", Palette::ERROR)
                    } else {
                        ("▶ 启动跟随", Palette::SUCCESS)
                    };
                    let btn = egui::Button::new(
                        RichText::new(btn_text)
                            .size(14.5)
                            .strong()
                            .color(Palette::BG_PRIMARY),
                    )
                    .fill(btn_fill)
                    .min_size(Vec2::new(ui.available_width(), 40.0));

                    if ui.add(btn).clicked() {
                        if running {
                            self.engine.stop();
                        } else if let Err(e) = self.engine.start() {
                            self.engine.shared.logs.error(format!("启动失败: {e}"));
                        }
                    }
                });

                ui.add_space(8.0);

                // Scrollable configuration cards
                ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        let mut reload_model = false;
                        let mut changed = false;

                        // --- 1. WGC Capture & ONNX Detector ---
                        card_frame().show(ui, |ui| {
                            section_header(ui, "WGC 硬件抓屏与视觉引擎");
                            let mut cfg = self.engine.config.write();

                            // Capture target selector
                            ui.label(RichText::new("捕捉目标 (WGC)").color(Palette::TEXT_SECONDARY));
                            ui.horizontal(|ui| {
                                let current_label = self
                                    .capture_targets
                                    .iter()
                                    .find(|t| t.id == cfg.capture_target)
                                    .map(|t| t.label.clone())
                                    .unwrap_or_else(|| cfg.capture_target.clone());

                                ComboBox::from_id_salt("wgc_target")
                                    .width(ui.available_width() - 62.0)
                                    .selected_text(current_label)
                                    .show_ui(ui, |ui| {
                                        for opt in &self.capture_targets {
                                            if ui
                                                .selectable_label(
                                                    cfg.capture_target == opt.id,
                                                    &opt.label,
                                                )
                                                .clicked()
                                            {
                                                cfg.capture_target = opt.id.clone();
                                                changed = true;
                                            }
                                        }
                                    });
                                if ui.button("刷新").clicked() {
                                    self.capture_targets = list_capture_targets();
                                }
                            });

                            ui.add_space(6.0);

                            // ONNX model selector
                            ui.label(
                                RichText::new(format!("ONNX 模型 ({det_name})"))
                                    .color(Palette::TEXT_SECONDARY),
                            );
                            ui.horizontal(|ui| {
                                ComboBox::from_id_salt("onnx_model")
                                    .width(ui.available_width() - 115.0)
                                    .selected_text(
                                        PathBuf::from(&cfg.model_path)
                                            .file_name()
                                            .map(|s| s.to_string_lossy().to_string())
                                            .unwrap_or_else(|| cfg.model_path.clone()),
                                    )
                                    .show_ui(ui, |ui| {
                                        for path in &self.onnx_models {
                                            let s = path.to_string_lossy().to_string();
                                            if ui
                                                .selectable_label(cfg.model_path == s, &s)
                                                .clicked()
                                            {
                                                cfg.model_path = s;
                                                changed = true;
                                                reload_model = true;
                                            }
                                        }
                                    });
                                if ui.button("浏览").clicked() {
                                    if let Some(p) = rfd::FileDialog::new()
                                        .add_filter("ONNX Model", &["onnx"])
                                        .pick_file()
                                    {
                                        cfg.model_path = p.to_string_lossy().to_string();
                                        changed = true;
                                        reload_model = true;
                                    }
                                }
                                if ui.button("重载").clicked() {
                                    self.onnx_models = scan_onnx_models();
                                    reload_model = true;
                                }
                            });

                            ui.add_space(6.0);

                            // Execution provider & model kind
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("推理加速:").color(Palette::TEXT_SECONDARY));
                                ComboBox::from_id_salt("ep_choice")
                                    .width(108.0)
                                    .selected_text(format!("{:?}", cfg.execution_provider))
                                    .show_ui(ui, |ui| {
                                        for ep in [
                                            ExecutionProviderChoice::Auto,
                                            ExecutionProviderChoice::DirectMl,
                                            ExecutionProviderChoice::Cuda,
                                            ExecutionProviderChoice::Cpu,
                                        ] {
                                            if ui
                                                .selectable_label(
                                                    cfg.execution_provider == ep,
                                                    format!("{ep:?}"),
                                                )
                                                .clicked()
                                            {
                                                cfg.execution_provider = ep;
                                                changed = true;
                                                reload_model = true;
                                            }
                                        }
                                    });

                                ui.label(RichText::new("架构:").color(Palette::TEXT_SECONDARY));
                                ComboBox::from_id_salt("model_kind")
                                    .width(96.0)
                                    .selected_text(format!("{:?}", cfg.model_kind))
                                    .show_ui(ui, |ui| {
                                        for kind in [
                                            ModelKind::Auto,
                                            ModelKind::YoloOnnx,
                                            ModelKind::HeatmapOnnx,
                                        ] {
                                            if ui
                                                .selectable_label(
                                                    cfg.model_kind == kind,
                                                    format!("{kind:?}"),
                                                )
                                                .clicked()
                                            {
                                                cfg.model_kind = kind;
                                                changed = true;
                                                reload_model = true;
                                            }
                                        }
                                    });
                            });

                            ui.add_space(6.0);

                            if ui
                                .add(
                                    Slider::new(&mut cfg.conf_threshold, 0.15..=0.85)
                                        .text("置信度阈值"),
                                )
                                .changed()
                            {
                                changed = true;
                            }
                            if ui
                                .add(
                                    Slider::new(&mut cfg.detect_interval, 1..=10)
                                        .text("ONNX 抽帧间隔 (中间帧走 NCC)"),
                                )
                                .changed()
                            {
                                changed = true;
                            }
                            if ui
                                .checkbox(
                                    &mut cfg.use_interframe_tracker,
                                    "启用动态模板帧间跟踪 (NCC)",
                                )
                                .changed()
                            {
                                changed = true;
                            }
                        });

                        ui.add_space(8.0);

                        // --- 2. Pure Pursuit & Follow Parameters ---
                        card_frame().show(ui, |ui| {
                            section_header(ui, "路径追踪 (Pure Pursuit) 与跟随手感");
                            let mut cfg = self.engine.config.write();

                            if ui
                                .checkbox(
                                    &mut cfg.use_pure_pursuit,
                                    "启用光流面包屑 Pure Pursuit（防卡门框/墙角）",
                                )
                                .changed()
                            {
                                changed = true;
                            }
                            if ui
                                .checkbox(
                                    &mut cfg.enable_stuck_recovery,
                                    "启用卡地形自动侧向绕行脱困",
                                )
                                .changed()
                            {
                                changed = true;
                            }

                            if ui
                                .add(
                                    Slider::new(&mut cfg.follow_distance, 50.0..=400.0)
                                        .text("跟随死区 (px)"),
                                )
                                .changed()
                            {
                                changed = true;
                            }
                            if ui
                                .add(
                                    Slider::new(&mut cfg.lookahead_distance, 60.0..=300.0)
                                        .text("前瞻半径 (px)"),
                                )
                                .changed()
                            {
                                changed = true;
                            }
                            if ui
                                .add(
                                    Slider::new(&mut cfg.smooth_factor, 0.05..=0.60)
                                        .text("摇杆平滑度"),
                                )
                                .changed()
                            {
                                changed = true;
                            }
                            if ui
                                .add(
                                    Slider::new(&mut cfg.lead_seconds, 0.0..=0.22)
                                        .text("速度前瞻 (s)"),
                                )
                                .changed()
                            {
                                changed = true;
                            }
                        });

                        ui.add_space(8.0);

                        // --- 3. Physical Gamepad & Manual Override ---
                        card_frame().show(ui, |ui| {
                            section_header(ui, "250Hz 手柄穿透与手动接管");
                            let mut cfg = self.engine.config.write();

                            ui.horizontal(|ui| {
                                ui.label(RichText::new("物理手柄:").color(Palette::TEXT_SECONDARY));
                                let selected_text = self
                                    .gamepads
                                    .iter()
                                    .find(|g| g.index == cfg.controller_index)
                                    .map(|g| format!("{}: {}", g.index, g.name))
                                    .unwrap_or_else(|| format!("槽位 {}", cfg.controller_index));

                                ComboBox::from_id_salt("gamepad_slot")
                                    .width(ui.available_width() - 115.0)
                                    .selected_text(selected_text)
                                    .show_ui(ui, |ui| {
                                        for slot in 0..4u32 {
                                            let label = self
                                                .gamepads
                                                .iter()
                                                .find(|g| g.index == slot)
                                                .map(|g| format!("{}: {} (已连)", g.index, g.name))
                                                .unwrap_or_else(|| format!("{slot}: XInput 槽位 {}", slot + 1));
                                            if ui
                                                .selectable_label(cfg.controller_index == slot, label)
                                                .clicked()
                                            {
                                                cfg.controller_index = slot;
                                                changed = true;
                                            }
                                        }
                                    });
                                if ui.button("刷新").clicked() {
                                    self.gamepads = list_xinput_gamepads();
                                }
                            });

                            if ui
                                .add(
                                    Slider::new(&mut cfg.override_threshold, 1500.0..=12000.0)
                                        .text("手动接管阈值"),
                                )
                                .changed()
                            {
                                changed = true;
                            }
                            if ui
                                .add(
                                    Slider::new(&mut cfg.override_cooldown_sec, 0.3..=4.0)
                                        .text("接管冷却 (s)"),
                                )
                                .changed()
                            {
                                changed = true;
                            }
                            if ui
                                .add(
                                    Slider::new(&mut cfg.override_blend_sec, 0.0..=1.5)
                                        .text("平滑交接 (s)"),
                                )
                                .changed()
                            {
                                changed = true;
                            }
                        });

                        ui.add_space(8.0);

                        // --- 4. Overlay & Visualization ---
                        card_frame().show(ui, |ui| {
                            section_header(ui, "原生透明叠加层与显示");
                            let mut cfg = self.engine.config.write();
                            if ui
                                .checkbox(
                                    &mut cfg.overlay_enabled,
                                    "启用原生硬件加速透明 Overlay（置顶/鼠标穿透）",
                                )
                                .changed()
                            {
                                changed = true;
                            }
                            ui.horizontal(|ui| {
                                if ui.checkbox(&mut cfg.show_breadcrumbs, "显示面包屑路径").changed()
                                {
                                    changed = true;
                                }
                                if ui
                                    .checkbox(&mut cfg.show_exclusion_zones, "显示顶部过滤区")
                                    .changed()
                                {
                                    changed = true;
                                }
                            });
                        });

                        ui.add_space(8.0);

                        // --- 5. HidHide Status & Guidance ---
                        card_frame().show(ui, |ui| {
                            section_header(ui, "HidHide 双输入防冲突检测");
                            let (fg, bg) = match (
                                self.hidhide.driver_installed,
                                self.hidhide.cloak_enabled,
                                self.hidhide.self_whitelisted,
                            ) {
                                (true, Some(true), Some(true)) => {
                                    (Palette::SUCCESS, Palette::SUCCESS_BG)
                                }
                                (true, _, _) => (Palette::WARNING, Palette::WARNING_BG),
                                (false, _, _) => (Palette::ERROR, Palette::ERROR_BG),
                            };
                            status_pill(ui, &self.hidhide.summary, fg, bg);
                            ui.add_space(4.0);
                            for tip in &self.hidhide.guidance {
                                ui.label(
                                    RichText::new(tip)
                                        .size(11.5)
                                        .color(Palette::TEXT_SECONDARY),
                                );
                            }
                            ui.add_space(6.0);
                            ui.horizontal(|ui| {
                                if ui.button("刷新检测").clicked() {
                                    self.hidhide = HidHideStatus::detect();
                                }
                                if self.hidhide.client_gui_path.is_some()
                                    && ui.button("打开 HidHideClient").clicked()
                                {
                                    if let Err(e) = self.hidhide.launch_client_gui() {
                                        self.engine.shared.logs.error(e.to_string());
                                    }
                                }
                                if self.hidhide.cli_path.is_some()
                                    && ui.button("注册本程序白名单").clicked()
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

                        if changed {
                            self.dirty_config = true;
                        }
                        if reload_model {
                            self.engine.reload_model_async();
                        }
                    });
            });

        // === RIGHT PANEL: GPU Live Preview + Telemetry + Logs ===
        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(Palette::BG_PRIMARY)
                    .inner_margin(egui::Margin {
                        left: 0,
                        right: 10,
                        top: 10,
                        bottom: 10,
                    }),
            )
            .show(ctx, |ui| {
                // Telemetry header bar
                card_frame().show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        let p1_str = vision
                            .p1
                            .pos
                            .map(|p| format!("({:.0},{:.0})", p.x, p.y))
                            .unwrap_or_else(|| "--".to_string());
                        let p2_str = vision
                            .p2
                            .pos
                            .map(|p| format!("({:.0},{:.0})", p.x, p.y))
                            .unwrap_or_else(|| "--".to_string());

                        status_pill(
                            ui,
                            &format!("P1: {p1_str} [{}]", vision.p1.source.label()),
                            Palette::P1_GOLD,
                            Palette::WARNING_BG,
                        );
                        status_pill(
                            ui,
                            &format!("P2: {p2_str} [{}]", vision.p2.source.label()),
                            Palette::P2_CYAN,
                            Palette::INFO_BG,
                        );
                        status_pill(
                            ui,
                            control.mode.label(),
                            Palette::TEXT_PRIMARY,
                            Palette::BG_TERTIARY,
                        );
                    });

                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(format!(
                            "后端: {} | 视觉: {:.0} FPS | 控制: {:.0} Hz | Cap: {:.1}ms | ONNX: {:.1}ms | NCC: {:.2}ms | Flow: {:.2}ms | 摇杆: ({}, {}) | 面包屑: {}",
                            vision.backend_label,
                            vision.vision_fps,
                            control.control_hz,
                            vision.capture_ms,
                            vision.detect_ms,
                            vision.track_ms,
                            vision.flow_ms,
                            control.stick_x,
                            control.stick_y,
                            control.breadcrumbs.len(),
                        ))
                        .monospace()
                        .size(11.0)
                        .color(Palette::TEXT_SECONDARY),
                    );
                });

                ui.add_space(8.0);

                let total_h = ui.available_height();
                let log_h = (total_h * 0.27).clamp(130.0, 220.0);
                let preview_h = (total_h - log_h - 10.0).max(200.0);

                // GPU Preview Canvas
                ui.allocate_ui(Vec2::new(ui.available_width(), preview_h), |ui| {
                    self.preview.show(ui, &cfg_snapshot, &vision, &control);
                });

                ui.add_space(8.0);

                // Log console
                ui.allocate_ui(Vec2::new(ui.available_width(), log_h), |ui| {
                    card_frame().show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("运行日志")
                                    .size(12.5)
                                    .strong()
                                    .color(Palette::SECTION_HEADER),
                            );
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui.small_button("重置跟踪器").clicked() {
                                    self.engine.reset_trackers();
                                    self.engine.shared.logs.info("已手动重置 Kalman / NCC / 光流状态");
                                }
                            });
                        });
                        ui.separator();

                        let logs = self.engine.shared.logs.snapshot();
                        ScrollArea::vertical()
                            .stick_to_bottom(true)
                            .auto_shrink([false, false])
                            .show(ui, |ui| {
                                for entry in &logs {
                                    let color = match entry.level {
                                        LogLevel::Info => Palette::TEXT_SECONDARY,
                                        LogLevel::Warn => Palette::WARNING,
                                        LogLevel::Error => Palette::ERROR,
                                    };
                                    ui.label(
                                        RichText::new(format!(
                                            "[{}] {}",
                                            entry.time, entry.message
                                        ))
                                        .monospace()
                                        .size(11.0)
                                        .color(color),
                                    );
                                }
                            });
                    });
                });
            });

        self.save_config_if_dirty(false);

        // Request smooth UI repaint rate (30Hz when active, 5Hz when idle)
        if running || model_loading {
            ctx.request_repaint_after(Duration::from_millis(33));
        } else {
            ctx.request_repaint_after(Duration::from_millis(200));
        }
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.save_config_if_dirty(true);
        self.engine.stop();
    }
}
