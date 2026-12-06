use crate::config::AppConfig;
use crate::state::{ControlMode, ControlSnapshot, Point2f, ScreenRect, VisionSnapshot};
use crate::ui::preview::draw_arrow;
use crate::ui::theme::Palette;
use egui::{Align2, Color32, FontId, Pos2, Rect, Stroke, Vec2, ViewportBuilder, ViewportId};

/// Hardware-accelerated transparent, borderless, topmost, click-through overlay viewport.
/// Replaces the legacy GDI/tkinter overlay with GPU-composited anti-aliased rendering.
pub fn show_native_overlay(
    ctx: &egui::Context,
    cfg: &AppConfig,
    target_rect: ScreenRect,
    vision: &VisionSnapshot,
    control: &ControlSnapshot,
) {
    if !cfg.overlay_enabled || !target_rect.is_valid() {
        return;
    }

    let ppp = ctx.pixels_per_point().max(1.0);
    let pos = Pos2::new(target_rect.left as f32 / ppp, target_rect.top as f32 / ppp);
    let size = Vec2::new(
        target_rect.width as f32 / ppp,
        target_rect.height as f32 / ppp,
    );

    let viewport_id = ViewportId::from_hash_of("poe2_native_transparent_overlay");
    let builder = ViewportBuilder::default()
        .with_title("PoE2 Follower Overlay")
        .with_transparent(true)
        .with_decorations(false)
        .with_always_on_top()
        .with_mouse_passthrough(true)
        .with_taskbar(false)
        .with_position(pos)
        .with_inner_size(size);

    ctx.show_viewport_immediate(viewport_id, builder, |ov_ctx, _class| {
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(Color32::TRANSPARENT))
            .show(ov_ctx, |ui| {
                let rect = ui.max_rect();
                let painter = ui.painter();

                let fw = vision.frame_w.max(1) as f32;
                let fh = vision.frame_h.max(1) as f32;
                let sx = rect.width() / fw;
                let sy = rect.height() / fh;
                let map_pt = |p: Point2f| -> Pos2 {
                    Pos2::new(rect.left() + p.x * sx, rect.top() + p.y * sy)
                };

                // Status badge (top-left, compact translucent dark capsule)
                let (badge_color, badge_bg) = match control.mode {
                    ControlMode::ManualOverride | ControlMode::Blending => {
                        (Palette::ERROR, Color32::from_rgba_unmultiplied(45, 16, 18, 195))
                    }
                    ControlMode::StuckRecovery => (
                        Palette::WARNING,
                        Color32::from_rgba_unmultiplied(44, 38, 16, 195),
                    ),
                    ControlMode::AutoFollowDirect | ControlMode::AutoFollowTrail => (
                        Palette::SUCCESS,
                        Color32::from_rgba_unmultiplied(16, 40, 24, 195),
                    ),
                    _ => (
                        Palette::TEXT_PRIMARY,
                        Color32::from_rgba_unmultiplied(16, 19, 17, 175),
                    ),
                };

                let badge_text = format!(
                    "PoE2 Native | {} | Vis:{:.0}fps Ctrl:{:.0}Hz",
                    control.mode.label(),
                    vision.vision_fps,
                    control.control_hz
                );
                let badge_rect = Rect::from_min_size(
                    rect.min + Vec2::new(18.0, 18.0),
                    Vec2::new(410.0, 28.0),
                );
                painter.rect_filled(badge_rect, 6.0, badge_bg);
                painter.rect_stroke(
                    badge_rect,
                    6.0,
                    Stroke::new(1.0_f32, badge_color),
                    egui::StrokeKind::Inside,
                );
                painter.text(
                    badge_rect.left_center() + Vec2::new(10.0, 0.0),
                    Align2::LEFT_CENTER,
                    badge_text,
                    FontId::monospace(12.0),
                    badge_color,
                );

                // Breadcrumb trail
                if cfg.show_breadcrumbs && !control.breadcrumbs.is_empty() {
                    let pts: Vec<Pos2> = control.breadcrumbs.iter().copied().map(map_pt).collect();
                    for win in pts.windows(2) {
                        painter.line_segment(
                            [win[0], win[1]],
                            Stroke::new(2.0_f32, Color32::from_rgba_unmultiplied(232, 200, 102, 160)),
                        );
                    }
                    if let Some(la) = control.lookahead {
                        painter.circle_stroke(
                            map_pt(la),
                            8.0,
                            Stroke::new(2.0_f32, Palette::DIRECTION),
                        );
                    }
                }

                // P1 reticle (Magenta-Amber contrast)
                if let Some(p1) = vision.p1.pos {
                    let c = map_pt(p1);
                    let r = Rect::from_center_size(c, Vec2::splat(36.0));
                    painter.rect_stroke(
                        r,
                        5.0,
                        Stroke::new(2.2_f32, Color32::from_rgb(0xFF, 0x4D, 0xD2)),
                        egui::StrokeKind::Outside,
                    );
                    painter.text(
                        Pos2::new(c.x, r.top() - 4.0),
                        Align2::CENTER_BOTTOM,
                        format!("P1 [{}]", vision.p1.source.label()),
                        FontId::monospace(12.0),
                        Color32::from_rgb(0xFF, 0x4D, 0xD2),
                    );
                }

                // P2 reticle + steering arrow
                if let Some(p2) = vision.p2.pos {
                    let c = map_pt(p2);
                    let r = Rect::from_center_size(c, Vec2::splat(36.0));
                    painter.rect_stroke(
                        r,
                        5.0,
                        Stroke::new(2.2_f32, Color32::from_rgb(0xFF, 0x99, 0x22)),
                        egui::StrokeKind::Outside,
                    );
                    painter.text(
                        Pos2::new(c.x, r.top() - 4.0),
                        Align2::CENTER_BOTTOM,
                        format!("P2 [{}]", vision.p2.source.label()),
                        FontId::monospace(12.0),
                        Color32::from_rgb(0xFF, 0x99, 0x22),
                    );

                    let vx = control.stick_x as f32;
                    let vy = control.stick_y as f32;
                    if vx.abs() > 400.0 || vy.abs() > 400.0 {
                        let scale = 0.0042;
                        let end = Pos2::new(c.x + vx * scale, c.y - vy * scale);
                        draw_arrow(painter, c, end, badge_color, 3.0);
                    }
                }
            });
    });
}
