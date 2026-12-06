use crate::config::AppConfig;
use crate::state::{ControlMode, ControlSnapshot, Point2f, RawFrame, VisionSnapshot};
use crate::ui::theme::Palette;
use egui::{Align2, Color32, ColorImage, FontId, Pos2, Rect, Stroke, TextureHandle, TextureOptions, Ui, Vec2};
use std::sync::Arc;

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
    ) {
        let avail = ui.available_size();
        let (rect, _resp) = ui.allocate_exact_size(avail.max(Vec2::new(320.0, 220.0)), egui::Sense::hover());
        let painter = ui.painter_at(rect);

        painter.rect_filled(rect, 6.0, Palette::BG_CANVAS);
        painter.rect_stroke(
            rect,
            6.0,
            Stroke::new(1.0_f32, Palette::BORDER),
            egui::StrokeKind::Inside,
        );

        let Some(tex) = &self.texture else {
            painter.text(
                rect.center(),
                Align2::CENTER_CENTER,
                "等待 WGC 画面输入...\n点击左侧「启动」开始实时捕获与检测",
                FontId::proportional(15.0),
                Palette::TEXT_MUTED,
            );
            return;
        };

        let tex_size = tex.size_vec2();
        let scale = (rect.width() / tex_size.x).min(rect.height() / tex_size.y);
        let draw_size = tex_size * scale;
        let offset = Pos2::new(
            rect.left() + (rect.width() - draw_size.x) * 0.5,
            rect.top() + (rect.height() - draw_size.y) * 0.5,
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

        // 1. Optional exclusion zone overlay (top monster HP region)
        if cfg.show_exclusion_zones {
            let excl_h = img_rect.height() * cfg.top_exclude_ratio;
            let excl_rect = Rect::from_min_size(img_rect.min, Vec2::new(img_rect.width(), excl_h));
            painter.rect_filled(
                excl_rect,
                0.0,
                Color32::from_rgba_unmultiplied(220, 60, 60, 42),
            );
            painter.text(
                excl_rect.left_bottom() + Vec2::new(6.0, -4.0),
                Align2::LEFT_BOTTOM,
                format!("顶部怪物血条过滤区 ({:.0}%)", cfg.top_exclude_ratio * 100.0),
                FontId::proportional(10.5),
                Color32::from_rgba_unmultiplied(255, 160, 160, 190),
            );
        }

        // 2. Breadcrumb Trail & Pure Pursuit Lookahead
        if cfg.show_breadcrumbs && !control.breadcrumbs.is_empty() {
            let pts: Vec<Pos2> = control.breadcrumbs.iter().copied().map(map_pt).collect();
            for win in pts.windows(2) {
                painter.line_segment(
                    [win[0], win[1]],
                    Stroke::new(2.0_f32, Color32::from_rgba_unmultiplied(232, 200, 102, 130)),
                );
            }
            for (i, pt) in pts.iter().enumerate() {
                let alpha = (70 + (i * 160 / pts.len().max(1))).min(230) as u8;
                painter.circle_filled(
                    *pt,
                    3.0,
                    Color32::from_rgba_unmultiplied(232, 200, 102, alpha),
                );
            }

            if let Some(la) = control.lookahead {
                let lp = map_pt(la);
                painter.circle_stroke(lp, 7.0, Stroke::new(1.8_f32, Palette::DIRECTION));
            }
        }

        // 3. P1 marker
        if let Some(p1) = vision.p1.pos {
            let c = map_pt(p1);
            let box_rect = Rect::from_center_size(c, Vec2::splat(28.0));
            painter.rect_stroke(
                box_rect,
                4.0,
                Stroke::new(2.2_f32, Palette::P1_GOLD),
                egui::StrokeKind::Outside,
            );
            painter.text(
                Pos2::new(c.x, box_rect.top() - 4.0),
                Align2::CENTER_BOTTOM,
                format!("P1 {} {:.2}", vision.p1.source.label(), vision.p1.conf),
                FontId::monospace(11.0),
                Palette::P1_GOLD,
            );
        }

        // 4. P2 marker & steering vector
        if let Some(p2) = vision.p2.pos {
            let c = map_pt(p2);
            let box_rect = Rect::from_center_size(c, Vec2::splat(28.0));
            painter.rect_stroke(
                box_rect,
                4.0,
                Stroke::new(2.2_f32, Palette::P2_CYAN),
                egui::StrokeKind::Outside,
            );
            painter.text(
                Pos2::new(c.x, box_rect.top() - 4.0),
                Align2::CENTER_BOTTOM,
                format!("P2 {} {:.2}", vision.p2.source.label(), vision.p2.conf),
                FontId::monospace(11.0),
                Palette::P2_CYAN,
            );

            // Follow distance ring around P2
            painter.circle_stroke(
                c,
                cfg.follow_distance * scale,
                Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(95, 202, 211, 55)),
            );

            // Steering arrow
            let vx = control.stick_x as f32;
            let vy = control.stick_y as f32;
            if vx.abs() > 400.0 || vy.abs() > 400.0 {
                let arrow_scale = 0.0028;
                let end = Pos2::new(c.x + vx * arrow_scale, c.y - vy * arrow_scale);
                let color = match control.mode {
                    ControlMode::ManualOverride | ControlMode::Blending => Palette::ERROR,
                    ControlMode::StuckRecovery => Palette::WARNING,
                    _ => Palette::DIRECTION,
                };
                draw_arrow(&painter, c, end, color, 2.5);
            }
        }
    }
}

pub fn draw_arrow(painter: &egui::Painter, start: Pos2, end: Pos2, color: Color32, width: f32) {
    painter.line_segment([start, end], Stroke::new(width, color));
    let dir = end - start;
    let len = dir.length();
    if len < 8.0 {
        return;
    }
    let u = dir / len;
    let perp = Vec2::new(-u.y, u.x);
    let head = 9.0;
    let p1 = end - u * head + perp * (head * 0.55);
    let p2 = end - u * head - perp * (head * 0.55);
    painter.line_segment([end, p1], Stroke::new(width, color));
    painter.line_segment([end, p2], Stroke::new(width, color));
}
