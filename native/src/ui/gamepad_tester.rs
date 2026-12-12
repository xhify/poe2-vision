use crate::control::gamepad_input::{
    PhysicalGamepadState, poll_all_xinput_slots, set_xinput_vibration,
};
use crate::ui::components::{
    GlyphIcon, paint_icon, section_divider, status_badge,
};
use crate::ui::theme::{Palette, lerp_color};
use egui::{
    Align, Color32, CornerRadius, FontId, Frame, Layout, Margin, Pos2, Rect, RichText,
    Sense, Stroke, StrokeKind, Ui, vec2,
};
use std::time::{Duration, Instant};

const ACTIVITY_HOLD_SECS: f32 = 1.5;
const RUMBLE_DURATION_MS: u64 = 350;

/// User actions emitted by the live Gamepad Input Tester view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GamepadTesterAction {
    None,
    SelectP1(u32),
    SelectP2(u32),
    Close,
}

/// Interactive all-4-slot XInput controller tester & physical identifier.
pub struct GamepadTesterPanel {
    slots: [Option<PhysicalGamepadState>; 4],
    last_active_at: [Option<Instant>; 4],
    last_summary: [String; 4],
    rumble_until: [Option<Instant>; 4],
}

impl Default for GamepadTesterPanel {
    fn default() -> Self {
        Self {
            slots: [None; 4],
            last_active_at: [None; 4],
            last_summary: Default::default(),
            rumble_until: [None; 4],
        }
    }
}

impl GamepadTesterPanel {
    /// Poll all 4 XInput slots and auto-stop any expired rumble test pulses.
    pub fn poll(&mut self) {
        let now = Instant::now();
        self.slots = poll_all_xinput_slots();

        for i in 0..4 {
            if let Some(state) = self.slots[i] {
                if let Some(summary) = state.active_input_summary() {
                    self.last_active_at[i] = Some(now);
                    self.last_summary[i] = summary;
                }
            } else {
                self.last_active_at[i] = None;
                self.last_summary[i].clear();
            }

            if let Some(until) = self.rumble_until[i] {
                if now >= until || self.slots[i].is_none() {
                    set_xinput_vibration(i as u32, 0, 0);
                    self.rumble_until[i] = None;
                }
            }
        }
    }

    /// Ensure any active rumble motors are immediately silenced (called on close / app exit).
    pub fn stop_all_rumble(&mut self) {
        for i in 0..4 {
            if self.rumble_until[i].take().is_some() {
                set_xinput_vibration(i as u32, 0, 0);
            }
        }
    }

    /// True if any rumble test pulse is currently active.
    pub fn is_rumbling(&self) -> bool {
        self.rumble_until.iter().any(Option::is_some)
    }

    fn trigger_rumble(&mut self, slot: usize) {
        if slot >= 4 {
            return;
        }
        if set_xinput_vibration(slot as u32, 32000, 42000) {
            self.rumble_until[slot] =
                Some(Instant::now() + Duration::from_millis(RUMBLE_DURATION_MS));
        }
    }

    /// Render the Apple HIG live 4-slot Gamepad Input Tester & Slot Identifier
    /// (flows naturally inside the Gamepad Management page with zero nested scrollbars).
    pub fn show(
        &mut self,
        ui: &mut Ui,
        selected_p1_slot: u32,
        selected_p2_slot: u32,
        vigem_connected: bool,
        hidhide_installed: bool,
    ) -> GamepadTesterAction {
        self.poll();

        let mut action = GamepadTesterAction::None;
        let connected_count = self.slots.iter().filter(|s| s.is_some()).count();

        Frame::new()
            .fill(Palette::CANVAS_BG)
            .stroke(Stroke::new(1.0_f32, Palette::BORDER_SUBTLE))
            .corner_radius(CornerRadius::same(10))
            .inner_margin(Margin::same(14))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());

                // 1. Compact section header bar
                ui.horizontal(|ui| {
                    let (icon_rect, _) = ui.allocate_exact_size(vec2(18.0, 18.0), Sense::hover());
                    paint_icon(ui.painter(), icon_rect, GlyphIcon::Gamepad, Palette::ACCENT_BLUE);

                    ui.label(
                        RichText::new("4 槽位实时输入监测与震动辨识")
                            .size(13.5)
                            .strong()
                            .color(Palette::LABEL_PRIMARY),
                    );

                    ui.add_space(4.0);
                    let (dot_col, badge_fg, badge_bg) = if connected_count > 0 {
                        (
                            Palette::SYSTEM_GREEN,
                            Palette::SYSTEM_GREEN,
                            Palette::SYSTEM_GREEN_FILL,
                        )
                    } else {
                        (
                            Palette::LABEL_TERTIARY,
                            Palette::LABEL_SECONDARY,
                            Palette::CONTROL_BG,
                        )
                    };
                    status_badge(
                        ui,
                        &format!("已连接 {connected_count} / 4"),
                        Some(dot_col),
                        badge_fg,
                        badge_bg,
                    );

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(
                            RichText::new("按任意按键高亮对应卡片 · 点击「震动」确认实体手柄")
                                .size(11.0)
                                .color(Palette::LABEL_TERTIARY),
                        );
                    });
                });

                ui.add_space(10.0);

                // 2. Responsive 2x2 grid of all 4 XInput slots (natural height, no nested scroll)
                let full_w = ui.available_width();
                let two_cols = full_w >= 620.0;
                let gap = 10.0;

                if two_cols {
                    let card_w = ((full_w - gap) * 0.5).floor();
                    for row in 0..2 {
                        let row_has_connected = self.slots[row * 2].is_some()
                            || self.slots[row * 2 + 1].is_some();
                        let row_min_h = if row_has_connected { 164.0 } else { 98.0 };
                        ui.horizontal_top(|ui| {
                            ui.spacing_mut().item_spacing.x = gap;
                            for col in 0..2 {
                                let slot_idx = row * 2 + col;
                                ui.allocate_ui_with_layout(
                                    vec2(card_w, row_min_h),
                                    Layout::top_down(Align::Min),
                                    |ui| {
                                        ui.set_width(card_w);
                                        let card_action = self.show_slot_card(
                                            ui,
                                            slot_idx,
                                            selected_p1_slot,
                                            selected_p2_slot,
                                            row_min_h,
                                        );
                                        if card_action != GamepadTesterAction::None {
                                            action = card_action;
                                        }
                                    },
                                );
                            }
                        });
                        if row == 0 {
                            ui.add_space(gap);
                        }
                    }
                } else {
                    for slot_idx in 0..4 {
                        let min_h = if self.slots[slot_idx].is_some() {
                            164.0
                        } else {
                            98.0
                        };
                        let card_action = self.show_slot_card(
                            ui,
                            slot_idx,
                            selected_p1_slot,
                            selected_p2_slot,
                            min_h,
                        );
                        if card_action != GamepadTesterAction::None {
                            action = card_action;
                        }
                        if slot_idx < 3 {
                            ui.add_space(gap);
                        }
                    }
                }

                ui.add_space(10.0);

                // 3. Contextual footer tip connecting Physical / Virtual / HidHide
                Frame::new()
                    .fill(Palette::GROUP_BG)
                    .stroke(Stroke::new(1.0_f32, Palette::BORDER_SUBTLE))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(Margin::symmetric(12, 8))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        let tip = if vigem_connected {
                            "提示：当前已连接 ViGEm 虚拟手柄，列表中会多出一个不会震动的虚拟槽位；请点击「震动」或按实体手柄按键来区分实体 P1 / P2。"
                        } else if hidhide_installed {
                            "提示：若实体手柄已连接但未显示，请检查 HidHide 是否开启了隐藏且尚未将本程序加入白名单。"
                        } else {
                            "提示：确认实体 P2 手柄槽位后点击卡片右上角「设为 P2」即可立即保存；点击「震动」可让对应手柄短震 0.35 秒。"
                        };
                        ui.label(RichText::new(tip).size(11.5).color(Palette::LABEL_TERTIARY));
                    });
            });

        action
    }

    fn show_slot_card(
        &mut self,
        ui: &mut Ui,
        slot_idx: usize,
        selected_p1_slot: u32,
        selected_p2_slot: u32,
        min_height: f32,
    ) -> GamepadTesterAction {
        let state = self.slots[slot_idx];
        let is_p1 = selected_p1_slot == slot_idx as u32 && selected_p1_slot != selected_p2_slot;
        let is_selected = selected_p2_slot == slot_idx as u32;
        let now = Instant::now();

        let activity_strength = self.last_active_at[slot_idx]
            .map(|t| {
                let elapsed = now.saturating_duration_since(t).as_secs_f32();
                (1.0 - elapsed / ACTIVITY_HOLD_SECS).clamp(0.0, 1.0)
            })
            .unwrap_or(0.0);
        let is_live_input = state.is_some_and(|s| s.has_meaningful_input());
        let highlight = if is_live_input { 1.0 } else { activity_strength };
        let is_rumbling = self.rumble_until[slot_idx].is_some();

        let base_fill = if state.is_some() {
            Palette::GROUP_BG
        } else {
            Color32::from_rgb(0x1D, 0x1D, 0x21)
        };
        let card_fill = lerp_color(base_fill, Color32::from_rgb(0x21, 0x2B, 0x38), highlight * 0.85);
        let border_color = if highlight > 0.05 {
            lerp_color(Palette::BORDER_SUBTLE, Palette::ACCENT_BLUE, highlight)
        } else if is_selected && state.is_some() {
            Color32::from_rgba_unmultiplied(10, 132, 255, 110)
        } else if is_p1 && state.is_some() {
            Color32::from_rgba_unmultiplied(245, 196, 81, 95)
        } else {
            Palette::BORDER_SUBTLE
        };
        let border_width = if highlight > 0.25 { 1.5_f32 } else { 1.0_f32 };

        let mut card_action = GamepadTesterAction::None;

        Frame::new()
            .fill(card_fill)
            .stroke(Stroke::new(border_width, border_color))
            .corner_radius(CornerRadius::same(10))
            .inner_margin(Margin::symmetric(12, 10))
            .show(ui, |ui| {
                let inner_w = ui.available_width();
                ui.set_min_size(vec2(inner_w, (min_height - 20.0).max(60.0)));
                ui.set_width(inner_w);

                // Top Row: Slot identity + badges + actions
                ui.horizontal(|ui| {
                    let dot_color = if is_live_input || highlight > 0.3 {
                        Palette::ACCENT_BLUE
                    } else if state.is_some() {
                        Palette::SYSTEM_GREEN
                    } else {
                        Palette::LABEL_QUATERNARY
                    };
                    let (dr, _) = ui.allocate_exact_size(vec2(8.0, 18.0), Sense::hover());
                    ui.painter().circle_filled(dr.center(), 3.5, dot_color);

                    ui.label(
                        RichText::new(format!("槽位 {slot_idx}"))
                            .size(13.5)
                            .strong()
                            .color(if state.is_some() {
                                Palette::LABEL_PRIMARY
                            } else {
                                Palette::LABEL_TERTIARY
                            }),
                    );
                    ui.label(
                        RichText::new(format!("XInput {}", slot_idx + 1))
                            .size(11.0)
                            .monospace()
                            .color(Palette::LABEL_TERTIARY),
                    );

                    if is_selected {
                        let (fg, bg) = if state.is_some() {
                            (Palette::ACCENT_BLUE, Palette::ACCENT_BLUE_FILL)
                        } else {
                            (Palette::SYSTEM_AMBER, Palette::SYSTEM_AMBER_FILL)
                        };
                        status_badge(ui, "当前 P2", None, fg, bg);
                    } else if is_p1 && state.is_some() {
                        status_badge(ui, "当前 P1", None, Palette::P1_GOLD, Palette::P1_GOLD_FILL);
                    }

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if state.is_some() {
                            if !is_selected {
                                let set_btn = egui::Button::new(
                                    RichText::new("设为 P2")
                                        .size(11.5)
                                        .color(Color32::from_rgb(0xFC, 0xFC, 0xFE)),
                                )
                                .fill(Palette::ACCENT_BLUE)
                                .corner_radius(CornerRadius::same(6))
                                .min_size(vec2(0.0, 24.0));
                                if ui.add(set_btn).clicked() {
                                    card_action = GamepadTesterAction::SelectP2(slot_idx as u32);
                                }
                            }

                            if !is_p1 && !is_selected {
                                let p1_btn = egui::Button::new(
                                    RichText::new("设为 P1")
                                        .size(11.5)
                                        .color(Palette::P1_GOLD),
                                )
                                .fill(Palette::P1_GOLD_FILL)
                                .corner_radius(CornerRadius::same(6))
                                .min_size(vec2(0.0, 24.0));
                                if ui
                                    .add(p1_btn)
                                    .on_hover_text("设为 P1 实体手柄，用于背包/天赋界面同步")
                                    .clicked()
                                {
                                    card_action = GamepadTesterAction::SelectP1(slot_idx as u32);
                                }
                            }

                            let vib_label = if is_rumbling { "震动中…" } else { "震动" };
                            let vib_btn = egui::Button::new(
                                RichText::new(vib_label).size(11.5).color(if is_rumbling {
                                    Palette::ACCENT_BLUE
                                } else {
                                    Palette::LABEL_PRIMARY
                                }),
                            )
                            .fill(if is_rumbling {
                                Palette::ACCENT_BLUE_FILL
                            } else {
                                Palette::CONTROL_BG
                            })
                            .corner_radius(CornerRadius::same(6))
                            .min_size(vec2(0.0, 24.0));
                            if ui
                                .add(vib_btn)
                                .on_hover_text("让该槽位手柄震动 0.35 秒，方便确认手中设备")
                                .clicked()
                            {
                                self.trigger_rumble(slot_idx);
                            }
                        } else {
                            ui.label(
                                RichText::new("未连接")
                                    .size(11.5)
                                    .color(Palette::LABEL_QUATERNARY),
                            );
                        }
                    });
                });

                let Some(gp) = state else {
                    section_divider(ui);
                    let empty_h = (ui.available_height()).max(46.0);
                    ui.allocate_ui_with_layout(
                        vec2(ui.available_width(), empty_h),
                        Layout::centered_and_justified(egui::Direction::TopDown),
                        |ui| {
                            ui.label(
                                RichText::new(if is_selected {
                                    "当前配置指向此槽位，但未检测到手柄接入\n请插入手柄或在已连接槽位点击「设为 P2」"
                                } else {
                                    "未检测到手柄接入 · 插入或唤醒后自动显示"
                                })
                                .size(11.5)
                                .color(Palette::LABEL_QUATERNARY),
                            );
                        },
                    );
                    return;
                };

                // Fixed-height live activity readout row (prevents layout jitter)
                ui.add_space(4.0);
                ui.allocate_ui_with_layout(
                    vec2(ui.available_width(), 18.0),
                    Layout::left_to_right(Align::Center),
                    |ui| {
                        if highlight > 0.05 && !self.last_summary[slot_idx].is_empty() {
                            let tag = if is_live_input { "实时输入" } else { "刚刚活动" };
                            ui.label(
                                RichText::new(format!("{tag}: {}", self.last_summary[slot_idx]))
                                    .size(11.5)
                                    .strong()
                                    .color(Palette::ACCENT_BLUE),
                            );
                        } else {
                            ui.label(
                                RichText::new("等待输入… 拨动摇杆或按下任意按键以识别此手柄")
                                    .size(11.0)
                                    .color(Palette::LABEL_TERTIARY),
                            );
                        }
                    },
                );

                section_divider(ui);

                // Middle live instruments: Dual Analog Radars + Triggers + Button Matrix
                ui.horizontal_top(|ui| {
                    // Left Stick radar
                    ui.vertical(|ui| {
                        paint_stick_radar(ui, gp.lx, gp.ly, "LS");
                    });
                    ui.add_space(4.0);
                    // Right Stick radar
                    ui.vertical(|ui| {
                        paint_stick_radar(ui, gp.rx, gp.ry, "RS");
                    });
                    ui.add_space(8.0);

                    // Right column: LT/RT bars + Button matrix
                    ui.vertical(|ui| {
                        ui.set_width(ui.available_width());

                        // Triggers side by side (top-aligned for pixel-exact symmetry)
                        ui.horizontal_top(|ui| {
                            let bar_w = ((ui.available_width() - 8.0) * 0.5).max(52.0);
                            paint_trigger_bar(ui, "LT", gp.lt, bar_w);
                            paint_trigger_bar(ui, "RT", gp.rt, bar_w);
                        });

                        ui.add_space(7.0);

                        // Row 1: Face & Shoulders
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            for &(mask, label) in &[
                                (0x1000u16, "A"),
                                (0x2000, "B"),
                                (0x4000, "X"),
                                (0x8000, "Y"),
                                (0x0100, "LB"),
                                (0x0200, "RB"),
                            ] {
                                paint_keycap(ui, label, gp.is_button_pressed(mask), 26.0);
                            }
                        });

                        ui.add_space(4.0);

                        // Row 2: D-Pad + Thumb clicks + System
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            for &(mask, label, min_w) in &[
                                (0x0001u16, "上", 22.0),
                                (0x0002, "下", 22.0),
                                (0x0004, "左", 22.0),
                                (0x0008, "右", 22.0),
                                (0x0040, "L3", 24.0),
                                (0x0080, "R3", 24.0),
                                (0x0020, "Bk", 24.0),
                                (0x0010, "St", 24.0),
                            ] {
                                paint_keycap(ui, label, gp.is_button_pressed(mask), min_w);
                            }
                        });
                    });
                });
            });

        card_action
    }
}

/// Crisp 54x54 analog stick radar with deadzone ring and single-line tabular readout.
fn paint_stick_radar(ui: &mut Ui, x: i16, y: i16, tag: &str) {
    let size = 54.0;
    let (rect, _) = ui.allocate_exact_size(vec2(size, size), Sense::hover());
    let nx = (x as f32 / 32767.0).clamp(-1.0, 1.0);
    let ny = (y as f32 / 32767.0).clamp(-1.0, 1.0);
    let mag = (nx * nx + ny * ny).sqrt().min(1.0);
    let active = mag > 0.16;

    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        let center = rect.center();
        let radius = size * 0.5 - 2.0;

        painter.circle_filled(center, radius, Palette::INPUT_BG);
        painter.circle_stroke(
            center,
            radius,
            Stroke::new(
                1.0_f32,
                if active {
                    Color32::from_rgba_unmultiplied(10, 132, 255, 145)
                } else {
                    Palette::BORDER_SUBTLE
                },
            ),
        );

        // Subtle inner deadzone reference ring (~17%)
        painter.circle_stroke(
            center,
            radius * 0.17,
            Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 16)),
        );

        // Hairline crosshair
        let cross = Color32::from_rgba_unmultiplied(255, 255, 255, 20);
        painter.line_segment(
            [
                Pos2::new(center.x - radius + 4.0, center.y),
                Pos2::new(center.x + radius - 4.0, center.y),
            ],
            Stroke::new(1.0_f32, cross),
        );
        painter.line_segment(
            [
                Pos2::new(center.x, center.y - radius + 4.0),
                Pos2::new(center.x, center.y + radius - 4.0),
            ],
            Stroke::new(1.0_f32, cross),
        );

        let dot = Pos2::new(
            center.x + nx * (radius - 4.5),
            center.y - ny * (radius - 4.5),
        );
        if mag > 0.04 {
            let col = if active {
                Palette::ACCENT_BLUE
            } else {
                Palette::LABEL_TERTIARY
            };
            painter.line_segment([center, dot], Stroke::new(1.6_f32, col));
            if active {
                painter.circle_filled(
                    dot,
                    6.5,
                    Color32::from_rgba_unmultiplied(10, 132, 255, 55),
                );
            }
            painter.circle_filled(dot, 3.6, col);
        } else {
            painter.circle_filled(center, 2.6, Palette::LABEL_QUATERNARY);
        }
    }

    let pct_x = (nx * 100.0).round() as i32;
    let pct_y = (ny * 100.0).round() as i32;
    ui.add_space(2.0);
    let (lbl_rect, _) = ui.allocate_exact_size(vec2(size, 14.0), Sense::hover());
    if ui.is_rect_visible(lbl_rect) {
        let col = if active {
            Palette::ACCENT_BLUE
        } else {
            Palette::LABEL_TERTIARY
        };
        ui.painter().text(
            lbl_rect.center(),
            egui::Align2::CENTER_CENTER,
            format!("{tag} {pct_x},{pct_y}"),
            FontId::monospace(9.5),
            col,
        );
    }
}

/// Sleek Apple pill progress bar for analog triggers (LT / RT).
fn paint_trigger_bar(ui: &mut Ui, label: &str, value: u8, width: f32) {
    let pct = value as f32 / 255.0;
    let active = value > 20;

    ui.allocate_ui_with_layout(vec2(width, 26.0), Layout::top_down(Align::Min), |ui| {
        ui.set_width(width);
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(label)
                    .size(10.5)
                    .monospace()
                    .color(if active {
                        Palette::ACCENT_BLUE
                    } else {
                        Palette::LABEL_SECONDARY
                    }),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.label(
                    RichText::new(format!("{:>3}%", (pct * 100.0).round() as u32))
                        .size(10.0)
                        .monospace()
                        .color(if active {
                            Palette::ACCENT_BLUE
                        } else {
                            Palette::LABEL_TERTIARY
                        }),
                );
            });
        });

        let (rect, _) = ui.allocate_exact_size(vec2(width, 6.0), Sense::hover());
        if ui.is_rect_visible(rect) {
            let painter = ui.painter();
            painter.rect_filled(rect, 3.0, Palette::INPUT_BG);
            painter.rect_stroke(
                rect,
                3.0,
                Stroke::new(1.0_f32, Palette::BORDER_SUBTLE),
                StrokeKind::Inside,
            );
            if pct > 0.01 {
                let fill_w = (rect.width() * pct).max(6.0);
                let fill_rect = Rect::from_min_size(rect.min, vec2(fill_w, rect.height()));
                painter.rect_filled(fill_rect, 3.0, Palette::ACCENT_BLUE);
            }
        }
    });
}

/// Compact Apple-style rounded keycap pill that illuminates on press.
fn paint_keycap(ui: &mut Ui, label: &str, pressed: bool, min_w: f32) {
    let fg = if pressed {
        Color32::from_rgb(0xFC, 0xFC, 0xFE)
    } else {
        Palette::LABEL_SECONDARY
    };
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_owned(), FontId::proportional(10.5), fg);
    let w = (galley.size().x + 9.0).max(min_w);
    let (rect, _) = ui.allocate_exact_size(vec2(w, 20.0), Sense::hover());

    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        let fill = if pressed {
            Palette::ACCENT_BLUE
        } else {
            Palette::INPUT_BG
        };
        let stroke = if pressed {
            Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 45))
        } else {
            Stroke::new(1.0_f32, Palette::BORDER_SUBTLE)
        };
        painter.rect_filled(rect, 5.0, fill);
        painter.rect_stroke(rect, 5.0, stroke, StrokeKind::Inside);
        painter.galley(
            Pos2::new(
                rect.center().x - galley.size().x * 0.5,
                rect.center().y - galley.size().y * 0.5,
            ),
            galley,
            fg,
        );
    }
}
