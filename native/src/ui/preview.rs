use crate::config::AppConfig;
use crate::state::{CombatState, ControlMode, ControlSnapshot, Point2f, RawFrame, VisionSnapshot};
use crate::ui::theme::Palette;
use egui::{
    Align2, Color32, ColorImage, FontId, Pos2, Rect, Shape, Stroke, StrokeKind, TextureHandle,
    TextureOptions, Ui, Vec2, vec2,
};
use std::sync::Arc;

pub struct PreviewStatus<'a> {
    pub running: bool,
    pub model_loading: bool,
    pub det_name: &'a str,
    pub det_backend: &'a str,
    pub target_label: &'a str,
}

pub struct PreviewPanel {
    texture: Option<TextureHandle>,
    last_seq: u64,
}

impl Default for PreviewPanel {
    fn default() -> Self {
        Self {
            texture: None,
            last_seq: 0,
        }
    }
}

impl PreviewPanel {
    /// Upload latest RGBA8 frame straight to GPU texture (zero BGR/PIL conversion).
    pub fn sync_frame(&mut self, ctx: &egui::Context, frame: Option<Arc<RawFrame>>) {
        let Some(frame) = frame else { return };
        if frame.sequence == self.last_seq || frame.width == 0 || frame.height == 0 {
            return;
        }
        self.last_seq = frame.sequence;

        let image = ColorImage::from_rgba_unmultiplied(
            [frame.width as usize, frame.height as usize],
            &frame.rgba,
        );

        match &mut self.texture {
            Some(tex) => tex.set(image, TextureOptions::LINEAR),
            None => {
                self.texture = Some(ctx.load_texture(
                    "poe2_live_preview",
                    image,
                    TextureOptions::LINEAR,
                ));
            }
        }
    }

    pub fn show(
        &self,
        ui: &mut Ui,
        cfg: &AppConfig,
        vision: &VisionSnapshot,
        control: &ControlSnapshot,
        status: &PreviewStatus<'_>,
    ) {
        let avail = ui.available_size();
        let (rect, _resp) = ui.allocate_exact_size(avail.max(vec2(320.0, 200.0)), egui::Sense::hover());
        let painter = ui.painter_at(rect);

        painter.rect_filled(rect, 10.0, Palette::CANVAS_BG);
        painter.rect_stroke(
            rect,
            10.0,
            Stroke::new(1.0_f32, Palette::BORDER_SUBTLE),
            StrokeKind::Inside,
        );

        let Some(tex) = &self.texture else {
            paint_empty_state(&painter, rect, status);
            return;
        };

        let tex_size = tex.size_vec2();
        let inner_rect = rect.shrink(6.0);
        let scale = (inner_rect.width() / tex_size.x).min(inner_rect.height() / tex_size.y);
        let draw_size = tex_size * scale;
        let offset = Pos2::new(
            inner_rect.left() + (inner_rect.width() - draw_size.x) * 0.5,
            inner_rect.top() + (inner_rect.height() - draw_size.y) * 0.5,
        );
        let img_rect = Rect::from_min_size(offset, draw_size);

        painter.image(
            tex.id(),
            img_rect,
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
            Color32::WHITE,
        );

        let map_pt = |p: Point2f| -> Pos2 {
            Pos2::new(img_rect.left() + p.x * scale, img_rect.top() + p.y * scale)
        };

        // 1. Dynamic combat-aware HUD exclusion zones (0% out of combat, ~8% normal mob, ~16% Boss fight)
        if cfg.show_exclusion_zones && cfg.top_exclude_ratio > 0.0 {
            let (active_top_px, active_h_px) = if vision.active_height > 0 {
                (vision.active_top_y as f32, vision.active_height as f32)
            } else {
                (0.0, tex_size.y)
            };

            let eff_ratio = vision.combat.effective_top_exclude_ratio;
            if eff_ratio > 0.0 {
                let excl_h_px = active_h_px * eff_ratio;
                let min_x_r = if vision.combat.exclude_max_x_ratio > vision.combat.exclude_min_x_ratio {
                    vision.combat.exclude_min_x_ratio
                } else {
                    0.20
                };
                let max_x_r = if vision.combat.exclude_max_x_ratio > vision.combat.exclude_min_x_ratio {
                    vision.combat.exclude_max_x_ratio
                } else {
                    0.80
                };
                let excl_rect = Rect::from_min_max(
                    Pos2::new(
                        img_rect.left() + img_rect.width() * min_x_r,
                        img_rect.top() + active_top_px * scale,
                    ),
                    Pos2::new(
                        img_rect.left() + img_rect.width() * max_x_r,
                        img_rect.top() + (active_top_px + excl_h_px) * scale,
                    ),
                );
                let (fill_col, border_col, text_col, label) = match vision.combat.state {
                    CombatState::BossFight => {
                        let hp_txt = vision
                            .combat
                            .boss_hp_ratio
                            .map(|hp| format!(" · BOSS {:.0}%", hp * 100.0))
                            .unwrap_or_default();
                        (
                            Color32::from_rgba_unmultiplied(255, 69, 58, 30),
                            Color32::from_rgba_unmultiplied(255, 69, 58, 115),
                            Color32::from_rgb(0xFF, 0x9F, 0x9A),
                            format!(
                                "BOSS 战双层血条屏蔽 ({:.0}%){hp_txt}",
                                eff_ratio * 100.0
                            ),
                        )
                    }
                    _ => (
                        Color32::from_rgba_unmultiplied(255, 159, 10, 24),
                        Color32::from_rgba_unmultiplied(255, 159, 10, 105),
                        Palette::SYSTEM_AMBER,
                        format!("小怪血条屏蔽 ({:.0}%) · 连续追踪穿透", eff_ratio * 100.0),
                    ),
                };
                painter.rect_filled(excl_rect, 0.0, fill_col);
                let edge_stroke = Stroke::new(1.0_f32, border_col);
                painter.line_segment([excl_rect.left_top(), excl_rect.left_bottom()], edge_stroke);
                painter.line_segment([excl_rect.right_top(), excl_rect.right_bottom()], edge_stroke);
                painter.line_segment([excl_rect.left_bottom(), excl_rect.right_bottom()], edge_stroke);

                paint_hud_pill(
                    &painter,
                    Pos2::new(excl_rect.center().x, excl_rect.bottom() - 6.0),
                    Align2::CENTER_BOTTOM,
                    &label,
                    FontId::proportional(10.0),
                    text_col,
                );
            }

            // Top-right minimap HUD exclusion corner (x >= 80%, active y in [0..32%])
            let mm_top_px = active_top_px;
            let mm_bottom_px = active_top_px + active_h_px * 0.32;
            if mm_bottom_px > mm_top_px {
                let mm_rect = Rect::from_min_max(
                    Pos2::new(
                        img_rect.left() + img_rect.width() * 0.80,
                        img_rect.top() + mm_top_px * scale,
                    ),
                    Pos2::new(img_rect.right(), img_rect.top() + mm_bottom_px * scale),
                );
                painter.rect_filled(
                    mm_rect,
                    0.0,
                    Color32::from_rgba_unmultiplied(255, 69, 58, 22),
                );
                painter.line_segment(
                    [mm_rect.left_top(), mm_rect.left_bottom()],
                    Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 69, 58, 85)),
                );
                painter.line_segment(
                    [mm_rect.left_bottom(), mm_rect.right_bottom()],
                    Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 69, 58, 85)),
                );
                paint_hud_pill(
                    &painter,
                    mm_rect.center(),
                    Align2::CENTER_CENTER,
                    "小地图忽略",
                    FontId::proportional(10.0),
                    Color32::from_rgb(0xFF, 0x9F, 0x9A),
                );
            }
        }

        // 2. Breadcrumb Trail & Pure Pursuit Lookahead
        if cfg.show_breadcrumbs && !control.breadcrumbs.is_empty() {
            let pts: Vec<Pos2> = control.breadcrumbs.iter().copied().map(map_pt).collect();
            let count = pts.len().max(1);
            for (i, win) in pts.windows(2).enumerate() {
                let alpha = (48 + (i * 145 / count)).min(195) as u8;
                painter.line_segment(
                    [win[0], win[1]],
                    Stroke::new(2.0_f32, Color32::from_rgba_unmultiplied(245, 196, 81, alpha)),
                );
            }
            for (i, pt) in pts.iter().enumerate() {
                let alpha = (65 + (i * 165 / count)).min(230) as u8;
                painter.circle_filled(
                    *pt,
                    2.6,
                    Color32::from_rgba_unmultiplied(245, 196, 81, alpha),
                );
            }

            if let Some(la) = control.lookahead {
                let lp = map_pt(la);
                painter.circle_filled(
                    lp,
                    9.0,
                    Color32::from_rgba_unmultiplied(48, 209, 88, 36),
                );
                painter.circle_stroke(lp, 7.0, Stroke::new(1.8_f32, Palette::DIRECTION));
            }
        }

        // 3. P1 Reticle
        if let Some(p1) = vision.p1.pos {
            let c = map_pt(p1);
            let box_rect = Rect::from_center_size(c, Vec2::splat(30.0));
            draw_corner_reticle(&painter, box_rect, Palette::P1_GOLD, 2.0);
            paint_hud_pill(
                &painter,
                Pos2::new(c.x, box_rect.top() - 6.0),
                Align2::CENTER_BOTTOM,
                &format!("P1 · {} {:.2}", vision.p1.source.label(), vision.p1.conf),
                FontId::monospace(10.5),
                Palette::P1_GOLD,
            );
        }

        // 4. P2 Reticle, Follow Deadzone Ring & Steering Vector
        if let Some(p2) = vision.p2.pos {
            let c = map_pt(p2);
            let box_rect = Rect::from_center_size(c, Vec2::splat(30.0));
            draw_corner_reticle(&painter, box_rect, Palette::P2_CYAN, 2.0);
            let p2_tag = if control.sprint_active {
                format!("P2 · {} {:.2} · 疾跑", vision.p2.source.label(), vision.p2.conf)
            } else {
                format!("P2 · {} {:.2}", vision.p2.source.label(), vision.p2.conf)
            };
            paint_hud_pill(
                &painter,
                Pos2::new(c.x, box_rect.top() - 6.0),
                Align2::CENTER_BOTTOM,
                &p2_tag,
                FontId::monospace(10.5),
                if control.sprint_active {
                    Palette::SYSTEM_AMBER
                } else {
                    Palette::P2_CYAN
                },
            );

            // Follow distance ring around P2
            painter.circle_stroke(
                c,
                cfg.follow_distance * scale,
                Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(100, 210, 255, 65)),
            );

            // Steering arrow
            let vx = control.stick_x as f32;
            let vy = control.stick_y as f32;
            if vx.abs() > 400.0 || vy.abs() > 400.0 {
                let arrow_scale = 0.0028;
                let end = Pos2::new(c.x + vx * arrow_scale, c.y - vy * arrow_scale);
                let color = match control.mode {
                    ControlMode::ManualOverride | ControlMode::Blending => Palette::SYSTEM_RED,
                    ControlMode::StuckRecovery => Palette::SYSTEM_AMBER,
                    ControlMode::BlindMirror => Palette::P2_CYAN,
                    _ => Palette::DIRECTION,
                };
                draw_arrow(&painter, c, end, color, 2.4);
            }
        }

        // 4b. P2 Bottom-Right Globe Vitals Sampling Overlay (verifies pixel lock visually)
        if vision.p2_vitals.hud_visible && vision.p2_vitals.globe_radius > 8.0 {
            let gc = map_pt(Point2f::new(
                vision.p2_vitals.globe_cx,
                vision.p2_vitals.globe_cy,
            ));
            let gr = vision.p2_vitals.globe_radius * scale;
            painter.circle_stroke(
                gc,
                gr,
                Stroke::new(1.2_f32, Color32::from_rgba_unmultiplied(245, 196, 81, 120)),
            );
            // Subtle outer Energy Shield sampling arc (94°..168° at 1.31R)
            if vision.p2_vitals.es_present {
                let mut arc_pts = Vec::with_capacity(16);
                for i in 0..=15 {
                    let deg = 94.0 + (168.0 - 94.0) * (i as f32 / 15.0);
                    let rad = deg.to_radians();
                    arc_pts.push(Pos2::new(
                        gc.x + gr * 1.31 * rad.cos(),
                        gc.y + gr * 1.31 * rad.sin(),
                    ));
                }
                painter.add(egui::Shape::line(
                    arc_pts,
                    Stroke::new(1.6_f32, Color32::from_rgba_unmultiplied(100, 210, 255, 140)),
                ));
            }

            let hp_pct = (vision.p2_vitals.hp_ratio.unwrap_or(0.0) * 100.0).round();
            let mp_pct = (vision.p2_vitals.mana_ratio.unwrap_or(0.0) * 100.0).round();
            let vitals_label = if vision.p2_vitals.es_present {
                let es_pct = (vision.p2_vitals.es_ratio.unwrap_or(0.0) * 100.0).round();
                format!("P2 HP {hp_pct:.0}% · ES {es_pct:.0}% · MP {mp_pct:.0}%")
            } else {
                format!("P2 HP {hp_pct:.0}% · MP {mp_pct:.0}%")
            };
            let pill_col = if control.active_flask_label.is_some() {
                Palette::SYSTEM_AMBER
            } else if vision.p2_vitals.hp_ratio.is_some_and(|v| v <= cfg.life_flask_threshold) {
                Palette::SYSTEM_RED
            } else {
                Palette::LABEL_PRIMARY
            };
            paint_hud_pill(
                &painter,
                Pos2::new((gc.x).min(img_rect.right() - 8.0), (gc.y - gr - 8.0).max(img_rect.top() + 18.0)),
                Align2::CENTER_BOTTOM,
                &vitals_label,
                FontId::monospace(10.0),
                pill_col,
            );
        }

        // 5. Subtle viewport resolution & frame-crop indicator (bottom-right)
        let dim_label = if vision.active_height > 0 && vision.active_top_y > 0 {
            format!(
                "{}×{} (有效 {}px)",
                tex_size.x as u32, tex_size.y as u32, vision.active_height
            )
        } else {
            format!("{}×{}", tex_size.x as u32, tex_size.y as u32)
        };
        paint_hud_pill(
            &painter,
            rect.right_bottom() + vec2(-10.0, -10.0),
            Align2::RIGHT_BOTTOM,
            &dim_label,
            FontId::monospace(10.5),
            Palette::LABEL_SECONDARY,
        );
    }
}

fn paint_empty_state(painter: &egui::Painter, rect: Rect, status: &PreviewStatus<'_>) {
    let center = rect.center();

    // Subtle Apple-style wireframe display / tracking reticle illustration
    let frame_center = center + vec2(0.0, -48.0);
    let monitor = Rect::from_center_size(frame_center, vec2(66.0, 44.0));
    painter.rect_filled(monitor, 8.0, Color32::from_rgba_unmultiplied(255, 255, 255, 7));
    painter.rect_stroke(
        monitor,
        8.0,
        Stroke::new(1.25_f32, Palette::BORDER_STRONG),
        StrokeKind::Inside,
    );
    // Subtle stand line
    painter.line_segment(
        [
            Pos2::new(frame_center.x - 14.0, monitor.bottom() + 6.0),
            Pos2::new(frame_center.x + 14.0, monitor.bottom() + 6.0),
        ],
        Stroke::new(1.5_f32, Palette::LABEL_QUATERNARY),
    );
    // Inside mini P1 -> P2 tracking diagram
    let p1 = frame_center + vec2(12.0, -6.0);
    let p2 = frame_center + vec2(-13.0, 7.0);
    painter.line_segment(
        [p2, p1],
        Stroke::new(1.2_f32, Color32::from_rgba_unmultiplied(48, 209, 88, 120)),
    );
    painter.circle_filled(p1, 4.0, Palette::P1_GOLD);
    painter.circle_filled(p2, 4.0, Palette::P2_CYAN);

    let headline = if status.running {
        "正在等待游戏画面输出"
    } else {
        "准备就绪，等待实时画面"
    };
    painter.text(
        center + vec2(0.0, 12.0),
        Align2::CENTER_CENTER,
        headline,
        FontId::proportional(15.0),
        Palette::LABEL_PRIMARY,
    );

    let subtext = if status.running {
        "WGC 捕获会话已启动，请确保游戏窗口未最小化"
    } else {
        "可在左侧「基础设置」确认捕捉目标与模型，点击右上角「启动跟随」(F8) 开始预览"
    };
    painter.text(
        center + vec2(0.0, 35.0),
        Align2::CENTER_CENTER,
        subtext,
        FontId::proportional(12.0),
        Palette::LABEL_TERTIARY,
    );

    let ready_summary = if status.model_loading {
        format!("目标: {}  ·  模型后台加载中...", status.target_label)
    } else {
        format!(
            "目标: {}  ·  {} ({})",
            status.target_label, status.det_name, status.det_backend
        )
    };
    paint_hud_pill(
        painter,
        center + vec2(0.0, 66.0),
        Align2::CENTER_CENTER,
        &ready_summary,
        FontId::proportional(11.5),
        Palette::LABEL_SECONDARY,
    );
}

/// Draw a sleek translucent dark capsule HUD tag behind overlaid text.
pub fn paint_hud_pill(
    painter: &egui::Painter,
    anchor: Pos2,
    align: Align2,
    text: &str,
    font: FontId,
    text_color: Color32,
) {
    let galley = painter.layout_no_wrap(text.to_owned(), font, text_color);
    let pad = vec2(7.0, 3.0);
    let size = galley.size() + pad * 2.0;
    let rect = align.anchor_size(anchor, size);

    painter.rect_filled(rect, size.y * 0.45, Palette::HUD_BACKDROP);
    painter.rect_stroke(
        rect,
        size.y * 0.45,
        Stroke::new(1.0_f32, Palette::BORDER_SUBTLE),
        StrokeKind::Inside,
    );
    painter.galley(rect.min + pad, galley, text_color);
}

/// Draw a clean HUD corner-bracket reticle (precision optical look without obstructing character center).
pub fn draw_corner_reticle(painter: &egui::Painter, rect: Rect, color: Color32, width: f32) {
    // Subtle full bounding outline
    painter.rect_stroke(
        rect,
        6.0,
        Stroke::new(
            1.0_f32,
            Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 85),
        ),
        StrokeKind::Outside,
    );

    // Crisp corner brackets
    let len = (rect.width().min(rect.height()) * 0.28).clamp(5.0, 10.0);
    let stroke = Stroke::new(width, color);
    let l = rect.left();
    let r = rect.right();
    let t = rect.top();
    let b = rect.bottom();

    // Top-left
    painter.line_segment([Pos2::new(l, t + len), Pos2::new(l, t)], stroke);
    painter.line_segment([Pos2::new(l, t), Pos2::new(l + len, t)], stroke);
    // Top-right
    painter.line_segment([Pos2::new(r - len, t), Pos2::new(r, t)], stroke);
    painter.line_segment([Pos2::new(r, t), Pos2::new(r, t + len)], stroke);
    // Bottom-left
    painter.line_segment([Pos2::new(l, b - len), Pos2::new(l, b)], stroke);
    painter.line_segment([Pos2::new(l, b), Pos2::new(l + len, b)], stroke);
    // Bottom-right
    painter.line_segment([Pos2::new(r - len, b), Pos2::new(r, b)], stroke);
    painter.line_segment([Pos2::new(r, b), Pos2::new(r, b - len)], stroke);
}

/// Anti-aliased steering vector arrow with crisp filled triangular head.
pub fn draw_arrow(painter: &egui::Painter, start: Pos2, end: Pos2, color: Color32, width: f32) {
    let dir = end - start;
    let len = dir.length();
    if len < 8.0 {
        painter.line_segment([start, end], Stroke::new(width, color));
        return;
    }
    let u = dir / len;
    let perp = vec2(-u.y, u.x);
    let head_len = 9.5;
    let base = end - u * head_len;
    painter.line_segment([start, base], Stroke::new(width, color));
    let tri = vec![
        end,
        base + perp * 4.5,
        base - perp * 4.5,
    ];
    painter.add(Shape::convex_polygon(tri, color, Stroke::NONE));
}
