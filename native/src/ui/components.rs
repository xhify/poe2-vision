use crate::ui::theme::{Palette, grouped_frame, lerp_color};
use egui::{
    Align, Color32, CornerRadius, FontId, Id, Layout, Pos2, Rect, Response, RichText,
    Sense, Shape, Stroke, StrokeKind, Ui, Vec2, vec2,
};
use std::ops::RangeInclusive;
use std::path::Path;

/// SF-Symbol-inspired geometric icons drawn natively with crisp anti-aliased vector strokes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlyphIcon {
    Sidebar,
    Monitor,
    Sliders,
    Eye,
    Compass,
    Shield,
    Overlay,
    Spark,
    Camera,
    Gamepad,
    Terminal,
    Reset,
    Refresh,
}

/// Paint a crisp geometric icon centered inside `rect`.
pub fn paint_icon(painter: &egui::Painter, rect: Rect, icon: GlyphIcon, color: Color32) {
    let stroke = Stroke::new(1.35_f32, color);
    let c = rect.center();
    let s = rect.width().min(rect.height()) * 0.42;

    match icon {
        GlyphIcon::Sidebar => {
            let r = Rect::from_center_size(c, vec2(s * 2.1, s * 1.65));
            painter.rect_stroke(r, 2.5, stroke, StrokeKind::Inside);
            let split_x = r.left() + r.width() * 0.36;
            painter.line_segment(
                [Pos2::new(split_x, r.top() + 1.0), Pos2::new(split_x, r.bottom() - 1.0)],
                stroke,
            );
            // Tiny sidebar lines
            for i in 0..2 {
                let y = r.top() + r.height() * (0.36 + i as f32 * 0.28);
                painter.line_segment(
                    [Pos2::new(r.left() + 2.4, y), Pos2::new(split_x - 2.0, y)],
                    Stroke::new(1.1_f32, color),
                );
            }
        }
        GlyphIcon::Monitor => {
            let screen = Rect::from_center_size(c + vec2(0.0, -s * 0.16), vec2(s * 2.1, s * 1.42));
            painter.rect_stroke(screen, 2.2, stroke, StrokeKind::Inside);
            painter.line_segment(
                [Pos2::new(c.x, screen.bottom()), Pos2::new(c.x, c.y + s * 0.92)],
                stroke,
            );
            painter.line_segment(
                [
                    Pos2::new(c.x - s * 0.56, c.y + s * 0.92),
                    Pos2::new(c.x + s * 0.56, c.y + s * 0.92),
                ],
                stroke,
            );
        }
        GlyphIcon::Sliders => {
            let rows = [(-0.62_f32, -0.35_f32), (0.0, 0.38), (0.62, -0.10)];
            for (ry, kx) in rows {
                let y = c.y + s * ry;
                let left = c.x - s * 0.96;
                let right = c.x + s * 0.96;
                let knob_x = c.x + s * kx;
                painter.line_segment([Pos2::new(left, y), Pos2::new(knob_x - 2.2, y)], stroke);
                painter.line_segment([Pos2::new(knob_x + 2.2, y), Pos2::new(right, y)], stroke);
                painter.circle_stroke(Pos2::new(knob_x, y), 2.1, stroke);
            }
        }
        GlyphIcon::Eye => {
            let mut top_arc = Vec::with_capacity(9);
            let mut bot_arc = Vec::with_capacity(9);
            for i in 0..=8 {
                let t = i as f32 / 8.0;
                let x = c.x + (t * 2.0 - 1.0) * s * 1.05;
                let arch = (1.0 - (t * 2.0 - 1.0).powi(2)) * s * 0.68;
                top_arc.push(Pos2::new(x, c.y - arch));
                bot_arc.push(Pos2::new(x, c.y + arch));
            }
            painter.add(Shape::line(top_arc, stroke));
            painter.add(Shape::line(bot_arc, stroke));
            painter.circle_stroke(c, s * 0.34, stroke);
        }
        GlyphIcon::Compass => {
            painter.circle_stroke(c, s * 0.96, stroke);
            let needle = vec![
                Pos2::new(c.x + s * 0.44, c.y - s * 0.44),
                Pos2::new(c.x + s * 0.16, c.y + s * 0.16),
                Pos2::new(c.x - s * 0.44, c.y + s * 0.44),
                Pos2::new(c.x - s * 0.16, c.y - s * 0.16),
            ];
            painter.add(Shape::closed_line(needle, Stroke::new(1.15_f32, color)));
        }
        GlyphIcon::Shield => {
            let pts = vec![
                Pos2::new(c.x, c.y - s * 0.98),
                Pos2::new(c.x + s * 0.84, c.y - s * 0.62),
                Pos2::new(c.x + s * 0.74, c.y + s * 0.16),
                Pos2::new(c.x, c.y + s * 0.98),
                Pos2::new(c.x - s * 0.74, c.y + s * 0.16),
                Pos2::new(c.x - s * 0.84, c.y - s * 0.62),
            ];
            painter.add(Shape::closed_line(pts, stroke));
        }
        GlyphIcon::Overlay => {
            // Layered diamond / HUD panes
            let top_pts = vec![
                Pos2::new(c.x, c.y - s * 0.95),
                Pos2::new(c.x + s * 1.05, c.y - s * 0.25),
                Pos2::new(c.x, c.y + s * 0.45),
                Pos2::new(c.x - s * 1.05, c.y - s * 0.25),
            ];
            painter.add(Shape::closed_line(top_pts, stroke));
            let lower_pts = vec![
                Pos2::new(c.x - s * 0.95, c.y + s * 0.25),
                Pos2::new(c.x, c.y + s * 0.92),
                Pos2::new(c.x + s * 0.95, c.y + s * 0.25),
            ];
            painter.add(Shape::line(lower_pts, stroke));
        }
        GlyphIcon::Spark => {
            // Crisp 4-point SF-Symbol-inspired sparkle glyph for Support Skills toggle
            let outer = s * 1.05;
            let inner = s * 0.30;
            let pts = vec![
                Pos2::new(c.x, c.y - outer),
                Pos2::new(c.x + inner, c.y - inner),
                Pos2::new(c.x + outer, c.y),
                Pos2::new(c.x + inner, c.y + inner),
                Pos2::new(c.x, c.y + outer),
                Pos2::new(c.x - inner, c.y + inner),
                Pos2::new(c.x - outer, c.y),
                Pos2::new(c.x - inner, c.y - inner),
            ];
            painter.add(Shape::closed_line(pts, stroke));
        }
        GlyphIcon::Camera => {
            // Crisp SF-Symbol-inspired camera glyph
            let body = Rect::from_center_size(c + vec2(0.0, s * 0.14), vec2(s * 2.1, s * 1.42));
            painter.rect_stroke(body, 2.5, stroke, StrokeKind::Inside);
            // Top viewfinder hump
            let bump = vec![
                Pos2::new(c.x - s * 0.48, body.top()),
                Pos2::new(c.x - s * 0.28, body.top() - s * 0.38),
                Pos2::new(c.x + s * 0.28, body.top() - s * 0.38),
                Pos2::new(c.x + s * 0.48, body.top()),
            ];
            painter.add(Shape::line(bump, stroke));
            // Lens ring
            painter.circle_stroke(body.center(), s * 0.42, stroke);
        }
        GlyphIcon::Gamepad => {
            // Crisp SF-Symbol-inspired gamecontroller silhouette
            let body = Rect::from_center_size(c, vec2(s * 2.25, s * 1.38));
            painter.rect_stroke(body, s * 0.65, stroke, StrokeKind::Inside);
            // Left mini D-pad cross
            let dp = Pos2::new(c.x - s * 0.52, c.y);
            painter.line_segment(
                [dp + vec2(-2.2, 0.0), dp + vec2(2.2, 0.0)],
                Stroke::new(1.2_f32, color),
            );
            painter.line_segment(
                [dp + vec2(0.0, -2.2), dp + vec2(0.0, 2.2)],
                Stroke::new(1.2_f32, color),
            );
            // Right twin face dots
            let fb = Pos2::new(c.x + s * 0.52, c.y);
            painter.circle_filled(fb + vec2(-1.4, 1.2), 1.15, color);
            painter.circle_filled(fb + vec2(1.5, -1.2), 1.15, color);
        }
        GlyphIcon::Terminal => {
            let r = Rect::from_center_size(c, vec2(s * 2.05, s * 1.65));
            painter.rect_stroke(r, 2.5, stroke, StrokeKind::Inside);
            // `>` chevron
            let cx = r.left() + r.width() * 0.30;
            let cy = c.y;
            painter.add(Shape::line(
                vec![
                    Pos2::new(cx - 1.8, cy - 2.4),
                    Pos2::new(cx + 1.4, cy),
                    Pos2::new(cx - 1.8, cy + 2.4),
                ],
                stroke,
            ));
            // `_` prompt line
            painter.line_segment(
                [Pos2::new(c.x + 0.5, cy + 2.2), Pos2::new(r.right() - 3.0, cy + 2.2)],
                stroke,
            );
        }
        GlyphIcon::Reset => {
            // Open circular arrow (counter-clockwise)
            let rad = s * 0.88;
            let mut pts = Vec::with_capacity(14);
            let start_ang = -0.35_f32;
            let end_ang = 4.35_f32;
            for i in 0..=12 {
                let a = start_ang + (end_ang - start_ang) * (i as f32 / 12.0);
                pts.push(Pos2::new(c.x + rad * a.cos(), c.y + rad * a.sin()));
            }
            painter.add(Shape::line(pts, stroke));
            // Arrow head near start
            let tip = Pos2::new(c.x + rad * end_ang.cos(), c.y + rad * end_ang.sin());
            painter.line_segment([tip, tip + vec2(3.2, -1.6)], stroke);
            painter.line_segment([tip, tip + vec2(0.8, 3.3)], stroke);
        }
        GlyphIcon::Refresh => {
            let rad = s * 0.85;
            let mut top_arc = Vec::with_capacity(9);
            for i in 0..=8 {
                let a = -2.6 + 2.1 * (i as f32 / 8.0);
                top_arc.push(Pos2::new(c.x + rad * a.cos(), c.y + rad * a.sin()));
            }
            painter.add(Shape::line(top_arc, stroke));
            let mut bot_arc = Vec::with_capacity(9);
            for i in 0..=8 {
                let a = 0.54 + 2.1 * (i as f32 / 8.0);
                bot_arc.push(Pos2::new(c.x + rad * a.cos(), c.y + rad * a.sin()));
            }
            painter.add(Shape::line(bot_arc, stroke));
            // Tiny arrowheads
            let t1 = Pos2::new(c.x + rad * (-0.5_f32).cos(), c.y + rad * (-0.5_f32).sin());
            painter.line_segment([t1, t1 + vec2(-3.0, -0.4)], stroke);
            painter.line_segment([t1, t1 + vec2(-0.6, -3.0)], stroke);
        }
    }
}

/// SwiftUI `Form { Section(header:footer:) }` grouped inset card.
pub fn grouped_section(
    ui: &mut Ui,
    header: &str,
    footer: Option<&str>,
    add_contents: impl FnOnce(&mut Ui),
) {
    let col_w = ui.available_width();
    ui.horizontal(|ui| {
        ui.add_space(6.0);
        ui.label(
            RichText::new(header)
                .size(11.5)
                .strong()
                .color(Palette::LABEL_TERTIARY),
        );
    });
    ui.add_space(3.0);

    grouped_frame().show(ui, |ui| {
        ui.set_width((col_w - 24.0).max(180.0));
        ui.set_max_width((col_w - 24.0).max(180.0));
        add_contents(ui);
    });

    if let Some(foot) = footer {
        ui.add_space(4.0);
        egui::Frame::NONE
            .inner_margin(egui::Margin {
                left: 6,
                right: 6,
                top: 0,
                bottom: 0,
            })
            .show(ui, |ui| {
                ui.set_max_width((col_w - 12.0).max(180.0));
                ui.add(
                    egui::Label::new(
                        RichText::new(foot)
                            .size(11.0)
                            .color(Palette::LABEL_TERTIARY),
                    )
                    .wrap(),
                );
            });
    }
    ui.add_space(10.0);
}

/// Hairline horizontal divider between rows inside a grouped section.
pub fn section_divider(ui: &mut Ui) {
    ui.add_space(5.0);
    let width = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(vec2(width, 1.0), Sense::hover());
    ui.painter().line_segment(
        [rect.left_center(), rect.right_center()],
        Stroke::new(1.0_f32, Palette::SEPARATOR),
    );
    ui.add_space(5.0);
}

/// Apple iOS/macOS pill Toggle switch (`38×22`) with smooth thumb slide animation.
pub fn apple_toggle(ui: &mut Ui, on: &mut bool) -> Response {
    let desired_size = vec2(38.0, 22.0);
    let (rect, mut response) = ui.allocate_exact_size(desired_size, Sense::click());

    if response.clicked() {
        *on = !*on;
        response.mark_changed();
    }

    if ui.is_rect_visible(rect) {
        let how_on = ui.ctx().animate_bool_with_time(response.id, *on, 0.16);
        let painter = ui.painter();

        let off_fill = if response.hovered() {
            Palette::CONTROL_HOVER
        } else {
            Palette::CONTROL_BG
        };
        let on_fill = if response.hovered() {
            Color32::from_rgb(0x3B, 0xDB, 0x62)
        } else {
            Palette::SYSTEM_GREEN
        };
        let track_fill = lerp_color(off_fill, on_fill, how_on);

        let radius = rect.height() * 0.5;
        painter.rect_filled(rect, radius, track_fill);
        painter.rect_stroke(
            rect,
            radius,
            Stroke::new(
                1.0_f32,
                lerp_color(
                    Palette::BORDER_SUBTLE,
                    Color32::from_rgba_unmultiplied(255, 255, 255, 30),
                    how_on,
                ),
            ),
            StrokeKind::Inside,
        );

        let thumb_r = radius - 2.2;
        let cx = egui::lerp((rect.left() + radius)..=(rect.right() - radius), how_on);
        let center = Pos2::new(cx, rect.center().y);

        // Soft drop shadow beneath knob
        painter.circle_filled(
            center + vec2(0.0, 1.0),
            thumb_r,
            Color32::from_rgba_unmultiplied(0, 0, 0, 80),
        );
        painter.circle_filled(center, thumb_r, Color32::from_rgb(0xF5, 0xF5, 0xF7));
    }

    response
}

/// SwiftUI-style Form Toggle Row with optional secondary caption.
pub fn toggle_row(ui: &mut Ui, title: &str, subtitle: Option<&str>, on: &mut bool) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.vertical(|ui| {
            ui.set_max_width((ui.available_width() - 48.0).max(100.0));
            ui.label(
                RichText::new(title)
                    .size(13.0)
                    .color(Palette::LABEL_PRIMARY),
            );
            if let Some(sub) = subtitle {
                ui.label(
                    RichText::new(sub)
                        .size(11.0)
                        .color(Palette::LABEL_TERTIARY),
                );
            }
        });
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if apple_toggle(ui, on).changed() {
                changed = true;
            }
        });
    });
    changed
}

/// SwiftUI `LabeledContent` key-value row.
pub fn labeled_value_row(ui: &mut Ui, label: &str, value: &str, value_color: Color32) {
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(label)
                .size(12.5)
                .color(Palette::LABEL_SECONDARY),
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.label(
                RichText::new(value)
                    .size(12.0)
                    .monospace()
                    .color(value_color),
            );
        });
    });
}

/// SwiftUI `Picker.segmented` control with animated sliding selection pill and optional alert dots.
pub fn apple_segmented_control<T: Copy + PartialEq>(
    ui: &mut Ui,
    id_salt: &str,
    current: &mut T,
    items: &[(&str, T, Option<Color32>)],
) -> bool {
    if items.is_empty() {
        return false;
    }

    let mut changed = false;
    let width = ui.available_width();
    let height = 30.0;
    let (outer_rect, _) = ui.allocate_exact_size(vec2(width, height), Sense::hover());

    let painter = ui.painter();
    painter.rect_filled(outer_rect, 8.0, Palette::SEGMENT_TRACK);
    painter.rect_stroke(
        outer_rect,
        8.0,
        Stroke::new(1.0_f32, Palette::BORDER_SUBTLE),
        StrokeKind::Inside,
    );

    let pad = 2.5;
    let inner = outer_rect.shrink(pad);
    let seg_w = inner.width() / items.len() as f32;

    let selected_idx = items
        .iter()
        .position(|(_, v, _)| v == current)
        .unwrap_or(0) as f32;
    let anim_idx = ui.ctx().animate_value_with_time(
        Id::new(id_salt).with("seg_pill"),
        selected_idx,
        0.16,
    );

    // Sliding selection pill
    let pill_rect = Rect::from_min_size(
        Pos2::new(inner.left() + anim_idx * seg_w, inner.top()),
        vec2(seg_w, inner.height()),
    );
    painter.rect_filled(
        pill_rect.translate(vec2(0.0, 0.8)),
        6.0,
        Color32::from_rgba_unmultiplied(0, 0, 0, 70),
    );
    painter.rect_filled(pill_rect, 6.0, Palette::SEGMENT_PILL);
    painter.rect_stroke(
        pill_rect,
        6.0,
        Stroke::new(1.0_f32, Palette::TOP_HIGHLIGHT),
        StrokeKind::Inside,
    );

    // Segment hit targets & labels
    for (idx, &(label, val, dot_color)) in items.iter().enumerate() {
        let seg_rect = Rect::from_min_size(
            Pos2::new(inner.left() + idx as f32 * seg_w, inner.top()),
            vec2(seg_w, inner.height()),
        );
        let resp = ui.interact(seg_rect, Id::new(id_salt).with(idx), Sense::click());
        if resp.clicked() && *current != val {
            *current = val;
            changed = true;
        }

        let is_selected = *current == val;
        let text_color = if is_selected {
            Palette::LABEL_PRIMARY
        } else if resp.hovered() {
            Color32::from_rgb(0xD4, 0xD4, 0xDA)
        } else {
            Palette::LABEL_SECONDARY
        };

        let galley = painter.layout_no_wrap(
            label.to_owned(),
            FontId::proportional(12.5),
            text_color,
        );
        let text_w = galley.size().x;
        let dot_extra = if dot_color.is_some() { 12.0 } else { 0.0 };
        let start_x = seg_rect.center().x - (text_w + dot_extra) * 0.5;

        painter.galley(
            Pos2::new(start_x, seg_rect.center().y - galley.size().y * 0.5),
            galley,
            text_color,
        );

        if let Some(dc) = dot_color {
            painter.circle_filled(
                Pos2::new(start_x + text_w + 7.5, seg_rect.center().y),
                3.0,
                dc,
            );
        }
    }

    changed
}

/// Custom macOS Settings Slider Row with right-aligned tabular readout and precision scrubbing.
pub fn apple_slider_f32(
    ui: &mut Ui,
    id_salt: &str,
    label: &str,
    value: &mut f32,
    range: RangeInclusive<f32>,
    formatted_value: &str,
    enabled: bool,
) -> bool {
    let mut changed = false;
    let id = ui.make_persistent_id(id_salt);
    let min = *range.start();
    let max = *range.end();
    let span = (max - min).max(1e-6);

    // Reserve track rect right after header row; check interaction state from previous frame via memory or live
    let drag_state_id = id.with("dragging");
    let was_dragging = ui.ctx().data(|d| d.get_temp::<bool>(drag_state_id)).unwrap_or(false);

    let title_color = if enabled {
        Palette::LABEL_PRIMARY
    } else {
        Palette::LABEL_QUATERNARY
    };
    let val_color = if !enabled {
        Palette::LABEL_QUATERNARY
    } else if was_dragging {
        Palette::ACCENT_BLUE
    } else {
        Palette::LABEL_SECONDARY
    };

    ui.horizontal(|ui| {
        ui.label(RichText::new(label).size(12.5).color(title_color));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.label(
                RichText::new(formatted_value)
                    .size(12.0)
                    .monospace()
                    .color(val_color),
            );
        });
    });

    let width = ui.available_width();
    let sense = if enabled {
        Sense::click_and_drag()
    } else {
        Sense::hover()
    };
    let (rect, response) = ui.allocate_exact_size(vec2(width, 20.0), sense);

    let knob_r = if response.dragged() || response.hovered() {
        7.4
    } else {
        6.8
    };
    let track_left = rect.left() + 7.5;
    let track_right = (rect.right() - 7.5).max(track_left + 1.0);
    let track_w = track_right - track_left;

    if enabled && (response.clicked() || response.dragged()) {
        if let Some(pointer) = response.interact_pointer_pos() {
            let t = ((pointer.x - track_left) / track_w).clamp(0.0, 1.0);
            let new_val = min + t * span;
            if (new_val - *value).abs() > 1e-6 {
                *value = new_val;
                changed = true;
            }
        }
    }

    let is_dragging = enabled && response.dragged();
    ui.ctx()
        .data_mut(|d| d.insert_temp(drag_state_id, is_dragging));

    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        let norm = ((*value - min) / span).clamp(0.0, 1.0);
        let cy = rect.center().y;
        let knob_x = track_left + norm * track_w;

        // Background track rail
        let full_rail = Rect::from_min_max(
            Pos2::new(track_left, cy - 2.0),
            Pos2::new(track_right, cy + 2.0),
        );
        painter.rect_filled(full_rail, 2.0, Color32::from_rgba_unmultiplied(255, 255, 255, 30));

        // Active filled rail
        let active_color = if enabled {
            Palette::ACCENT_BLUE
        } else {
            Palette::LABEL_QUATERNARY
        };
        let fill_rail = Rect::from_min_max(
            Pos2::new(track_left, cy - 2.0),
            Pos2::new(knob_x.max(track_left + 2.0), cy + 2.0),
        );
        painter.rect_filled(fill_rail, 2.0, active_color);

        // Focus / drag ring
        if is_dragging {
            painter.circle_filled(
                Pos2::new(knob_x, cy),
                knob_r + 4.0,
                Color32::from_rgba_unmultiplied(10, 132, 255, 55),
            );
        }

        // Knob shadow & circular thumb
        let knob_center = Pos2::new(knob_x, cy);
        painter.circle_filled(
            knob_center + vec2(0.0, 1.0),
            knob_r,
            Color32::from_rgba_unmultiplied(0, 0, 0, 95),
        );
        let knob_color = if enabled {
            Color32::from_rgb(0xF5, 0xF5, 0xF7)
        } else {
            Palette::LABEL_TERTIARY
        };
        painter.circle_filled(knob_center, knob_r, knob_color);
        painter.circle_stroke(
            knob_center,
            knob_r,
            Stroke::new(0.8_f32, Color32::from_rgba_unmultiplied(0, 0, 0, 45)),
        );
    }

    changed
}

/// Integer wrapper over `apple_slider_f32` (snaps cleanly to integer steps).
pub fn apple_slider_u32(
    ui: &mut Ui,
    id_salt: &str,
    label: &str,
    value: &mut u32,
    range: RangeInclusive<u32>,
    formatted_value: &str,
    enabled: bool,
) -> bool {
    let mut f = *value as f32;
    let f_range = (*range.start() as f32)..=(*range.end() as f32);
    if apple_slider_f32(ui, id_salt, label, &mut f, f_range, formatted_value, enabled) {
        let rounded = f.round().clamp(*range.start() as f32, *range.end() as f32) as u32;
        if rounded != *value {
            *value = rounded;
            return true;
        }
    }
    false
}

/// Compact Apple capsule status badge with crisp vector dot.
pub fn status_badge(
    ui: &mut Ui,
    text: &str,
    dot_color: Option<Color32>,
    fg: Color32,
    bg: Color32,
) -> Response {
    let font = FontId::proportional(11.5);
    let galley = ui.painter().layout_no_wrap(text.to_owned(), font, fg);
    let dot_space = if dot_color.is_some() { 11.0 } else { 0.0 };
    let size = vec2(galley.size().x + dot_space + 16.0, 22.0);
    let (rect, response) = ui.allocate_exact_size(size, Sense::hover());

    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        let radius = rect.height() * 0.5;
        painter.rect_filled(rect, radius, bg);
        painter.rect_stroke(
            rect,
            radius,
            Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 16)),
            StrokeKind::Inside,
        );

        let mut x = rect.left() + 8.0;
        if let Some(dc) = dot_color {
            painter.circle_filled(Pos2::new(x + 3.0, rect.center().y), 3.0, dc);
            x += 11.0;
        }
        painter.galley(
            Pos2::new(x, rect.center().y - galley.size().y * 0.5),
            galley,
            fg,
        );
    }

    response
}

/// Prominent macOS toolbar action button for Start / Stop following.
pub fn primary_action_button(ui: &mut Ui, running: bool, model_loading: bool) -> Response {
    let label = if running { "停止跟随" } else { "启动跟随" };
    let (base_fill, hover_fill) = if running {
        (Palette::SYSTEM_RED, Palette::SYSTEM_RED_HOVER)
    } else {
        (Palette::ACCENT_BLUE, Palette::ACCENT_BLUE_HOVER)
    };

    let font = FontId::proportional(13.0);
    let fg = Color32::from_rgb(0xFC, 0xFC, 0xFE);
    let galley = ui.painter().layout_no_wrap(label.to_owned(), font, fg);
    let size = vec2(galley.size().x + 40.0, 30.0);
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());

    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        let fill = if response.is_pointer_button_down_on() {
            lerp_color(base_fill, Color32::BLACK, 0.14)
        } else if response.hovered() {
            hover_fill
        } else {
            base_fill
        };

        painter.rect_filled(rect, 8.0, fill);
        painter.rect_stroke(
            rect,
            8.0,
            Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 38)),
            StrokeKind::Inside,
        );

        // Vector Play triangle or Stop rounded square
        let icon_center = Pos2::new(rect.left() + 16.0, rect.center().y);
        if running {
            let sq = Rect::from_center_size(icon_center, vec2(8.5, 8.5));
            painter.rect_filled(sq, 2.0, fg);
        } else {
            let tri = vec![
                icon_center + vec2(-3.2, -4.6),
                icon_center + vec2(4.6, 0.0),
                icon_center + vec2(-3.2, 4.6),
            ];
            painter.add(Shape::convex_polygon(tri, fg, Stroke::NONE));
        }

        painter.galley(
            Pos2::new(rect.left() + 27.0, rect.center().y - galley.size().y * 0.5),
            galley,
            fg,
        );
    }

    let hint = if model_loading && !running {
        "模型正在后台加载，点击后将在就绪时自动接管 (快捷键 F8)"
    } else if running {
        "停止画面捕获与虚拟手柄输出 (快捷键 F8)"
    } else {
        "开始 WGC 抓屏、目标检测与自动跟随 (快捷键 F8)"
    };
    response.on_hover_text(hint)
}

/// Unified macOS toolbar icon (+ optional text) button with subtle active tint.
pub fn toolbar_button(
    ui: &mut Ui,
    icon: GlyphIcon,
    label: Option<&str>,
    active: bool,
    alert_dot: Option<Color32>,
    tooltip: &str,
) -> Response {
    let fg = if active {
        Palette::ACCENT_BLUE
    } else {
        Palette::LABEL_PRIMARY
    };
    let galley = label.map(|txt| {
        ui.painter()
            .layout_no_wrap(txt.to_owned(), FontId::proportional(12.0), fg)
    });

    let width = match &galley {
        Some(g) => 28.0 + g.size().x + 10.0,
        None => 30.0,
    };
    let (rect, response) = ui.allocate_exact_size(vec2(width, 28.0), Sense::click());

    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        let fill = if active {
            if response.hovered() {
                Color32::from_rgba_unmultiplied(10, 132, 255, 62)
            } else {
                Palette::ACCENT_BLUE_FILL
            }
        } else if response.is_pointer_button_down_on() {
            Palette::CONTROL_ACTIVE
        } else if response.hovered() {
            Palette::CONTROL_BG
        } else {
            Color32::TRANSPARENT
        };

        if fill != Color32::TRANSPARENT {
            painter.rect_filled(rect, 7.0, fill);
        }
        if active {
            painter.rect_stroke(
                rect,
                7.0,
                Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(10, 132, 255, 95)),
                StrokeKind::Inside,
            );
        } else if response.hovered() {
            painter.rect_stroke(
                rect,
                7.0,
                Stroke::new(1.0_f32, Palette::BORDER_SUBTLE),
                StrokeKind::Inside,
            );
        }

        let icon_rect = match &galley {
            Some(_) => Rect::from_center_size(Pos2::new(rect.left() + 15.0, rect.center().y), vec2(15.0, 15.0)),
            None => Rect::from_center_size(rect.center(), vec2(15.0, 15.0)),
        };
        let glyph_color = if active {
            Palette::ACCENT_BLUE
        } else if response.hovered() {
            Palette::LABEL_PRIMARY
        } else {
            Palette::LABEL_SECONDARY
        };
        paint_icon(painter, icon_rect, icon, glyph_color);

        if let Some(g) = galley {
            painter.galley(
                Pos2::new(rect.left() + 26.0, rect.center().y - g.size().y * 0.5),
                g,
                glyph_color,
            );
        }

        if let Some(dc) = alert_dot {
            painter.circle_filled(Pos2::new(rect.right() - 5.5, rect.top() + 5.5), 3.0, dc);
        }
    }

    response.on_hover_text(tooltip)
}

/// Compact circular virtual Xbox left-stick instrument widget (34×34).
pub fn mini_stick_visualizer(ui: &mut Ui, stick_x: i16, stick_y: i16, accent: Color32) {
    let (rect, _resp) = ui.allocate_exact_size(vec2(34.0, 34.0), Sense::hover());
    if !ui.is_rect_visible(rect) {
        return;
    }

    let painter = ui.painter();
    let center = rect.center();
    let radius = 15.0;

    painter.circle_filled(center, radius, Palette::INPUT_BG);
    painter.circle_stroke(center, radius, Stroke::new(1.0_f32, Palette::BORDER_SUBTLE));

    // Hairline crosshair
    let cross = Color32::from_rgba_unmultiplied(255, 255, 255, 22);
    painter.line_segment(
        [Pos2::new(center.x - radius + 3.0, center.y), Pos2::new(center.x + radius - 3.0, center.y)],
        Stroke::new(1.0_f32, cross),
    );
    painter.line_segment(
        [Pos2::new(center.x, center.y - radius + 3.0), Pos2::new(center.x, center.y + radius - 3.0)],
        Stroke::new(1.0_f32, cross),
    );

    let nx = (stick_x as f32 / 32767.0).clamp(-1.0, 1.0);
    let ny = (stick_y as f32 / 32767.0).clamp(-1.0, 1.0);
    let mag = (nx * nx + ny * ny).sqrt().min(1.0);
    let dot_pos = Pos2::new(
        center.x + nx * (radius - 3.5),
        center.y - ny * (radius - 3.5),
    );

    if mag > 0.04 {
        painter.line_segment([center, dot_pos], Stroke::new(1.6_f32, accent));
        painter.circle_filled(dot_pos, 3.2, accent);
    } else {
        painter.circle_filled(center, 2.4, Palette::LABEL_QUATERNARY);
    }
}

/// Format an ONNX model path into a short, distinguishable display label
/// (e.g. `poe2_yolo11s_p2 / best.onnx` instead of ambiguous `best.onnx`).
pub fn format_model_label(path_str: &str) -> String {
    let path = Path::new(path_str);
    let file = path
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| path_str.to_string());

    if let Some(parent) = path.parent() {
        let p_name = parent
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default();
        if p_name == "weights" {
            if let Some(grand) = parent.parent().and_then(|g| g.file_name()) {
                return format!("{} / {}", grand.to_string_lossy(), file);
            }
        } else if !p_name.is_empty() && p_name != "." && p_name != ".." {
            return format!("{p_name} / {file}");
        }
    }
    file
}

/// Secondary subtle rounded button matching Apple macOS bordered control style.
pub fn secondary_button(ui: &mut Ui, label: &str) -> Response {
    ui.add(
        egui::Button::new(
            RichText::new(label)
                .size(12.0)
                .color(Palette::LABEL_PRIMARY),
        )
        .corner_radius(CornerRadius::same(7))
        .min_size(Vec2::new(0.0, 26.0)),
    )
}

/// Hairline vertical divider for horizontal telemetry strips.
pub fn vertical_divider(ui: &mut Ui, height: f32) {
    let (rect, _) = ui.allocate_exact_size(vec2(1.0, height), Sense::hover());
    ui.painter().line_segment(
        [rect.center_top(), rect.center_bottom()],
        Stroke::new(1.0_f32, Palette::SEPARATOR),
    );
}

/// SwiftUI `DisclosureGroup`-style clickable header with smoothly rotating vector chevron.
pub fn disclosure_header_button(ui: &mut Ui, id_salt: &str, title: &str, open: bool) -> Response {
    let font = FontId::proportional(12.0);
    let galley = ui
        .painter()
        .layout_no_wrap(title.to_owned(), font, Palette::LABEL_PRIMARY);
    let size = vec2(16.0 + galley.size().x + 4.0, 20.0);
    let (rect, response) = ui.allocate_exact_size(size, Sense::click());

    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        let t = ui
            .ctx()
            .animate_bool_with_time(Id::new(id_salt).with("chevron"), open, 0.16);
        let angle = egui::lerp(0.0_f32..=std::f32::consts::FRAC_PI_2, t);
        let (sin_a, cos_a) = angle.sin_cos();

        let center = Pos2::new(rect.left() + 6.5, rect.center().y);
        let rot = |dx: f32, dy: f32| -> Pos2 {
            Pos2::new(
                center.x + dx * cos_a - dy * sin_a,
                center.y + dx * sin_a + dy * cos_a,
            )
        };
        let chevron_color = if response.hovered() {
            Palette::LABEL_PRIMARY
        } else {
            Palette::LABEL_SECONDARY
        };
        painter.add(Shape::line(
            vec![rot(-1.8, -3.4), rot(2.0, 0.0), rot(-1.8, 3.4)],
            Stroke::new(1.4_f32, chevron_color),
        ));

        let text_color = if response.hovered() {
            Color32::from_rgb(0xFC, 0xFC, 0xFE)
        } else {
            Palette::LABEL_PRIMARY
        };
        painter.galley(
            Pos2::new(rect.left() + 16.0, rect.center().y - galley.size().y * 0.5),
            galley,
            text_color,
        );
    }

    response
}

/// Compact Apple HIG vitals gauge row with optional threshold tick mark and tabular percentage.
pub fn vitals_meter_row(
    ui: &mut Ui,
    label: &str,
    ratio: Option<f32>,
    bar_color: Color32,
    threshold: Option<f32>,
) {
    let total_w = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(vec2(total_w, 18.0), Sense::hover());
    if !ui.is_rect_visible(rect) {
        return;
    }

    let painter = ui.painter();
    let lbl_galley = painter.layout_no_wrap(
        label.to_owned(),
        FontId::proportional(11.5),
        Palette::LABEL_SECONDARY,
    );
    painter.galley(
        Pos2::new(rect.left(), rect.center().y - lbl_galley.size().y * 0.5),
        lbl_galley,
        Palette::LABEL_SECONDARY,
    );

    let pct_str = match ratio {
        Some(v) => format!("{:3.0}%", v.clamp(0.0, 1.0) * 100.0),
        None => "  --".to_string(),
    };
    let val_color = match (ratio, threshold) {
        (Some(v), Some(th)) if v <= th => Palette::SYSTEM_AMBER,
        (Some(_), _) => Palette::LABEL_PRIMARY,
        (None, _) => Palette::LABEL_QUATERNARY,
    };
    let val_galley = painter.layout_no_wrap(pct_str, FontId::monospace(11.0), val_color);
    let val_x = rect.right() - val_galley.size().x;
    painter.galley(
        Pos2::new(val_x, rect.center().y - val_galley.size().y * 0.5),
        val_galley,
        val_color,
    );

    let track_left = rect.left() + 56.0;
    let track_right = (val_x - 8.0).max(track_left + 40.0);
    let track_h = 5.5;
    let track_rect = Rect::from_min_max(
        Pos2::new(track_left, rect.center().y - track_h * 0.5),
        Pos2::new(track_right, rect.center().y + track_h * 0.5),
    );
    let radius = track_h * 0.5;
    painter.rect_filled(track_rect, radius, Palette::SEGMENT_TRACK);

    if let Some(v) = ratio {
        let clamped = v.clamp(0.0, 1.0);
        if clamped > 0.005 {
            let fill_rect = Rect::from_min_max(
                track_rect.left_top(),
                Pos2::new(
                    track_rect.left() + track_rect.width() * clamped,
                    track_rect.bottom(),
                ),
            );
            painter.rect_filled(fill_rect, radius, bar_color);
        }
    }

    if let Some(th) = threshold {
        let tx = track_rect.left() + track_rect.width() * th.clamp(0.0, 1.0);
        painter.line_segment(
            [
                Pos2::new(tx, track_rect.top() - 2.0),
                Pos2::new(tx, track_rect.bottom() + 2.0),
            ],
            Stroke::new(1.2_f32, Palette::LABEL_PRIMARY),
        );
    }
}

/// Subtle uppercase-style section heading inside the left navigation rail.
pub fn sidebar_group_header(ui: &mut Ui, label: &str) {
    ui.add_space(8.0);
    ui.horizontal(|ui| {
        ui.add_space(10.0);
        ui.label(
            RichText::new(label)
                .size(11.0)
                .strong()
                .color(Palette::LABEL_TERTIARY),
        );
    });
    ui.add_space(3.0);
}

/// Native macOS Source List navigation item (full-pill highlight, crisp icon, optional right badge/dot).
pub fn sidebar_nav_item(
    ui: &mut Ui,
    icon: GlyphIcon,
    label: &str,
    selected: bool,
    status_dot: Option<Color32>,
    badge_text: Option<&str>,
    tooltip: &str,
) -> Response {
    let w = ui.available_width();
    let (rect, response) = ui.allocate_exact_size(vec2(w, 32.0), Sense::click());

    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        let (fill, stroke_col) = if selected {
            (
                Palette::ACCENT_BLUE_FILL,
                Color32::from_rgba_unmultiplied(10, 132, 255, 86),
            )
        } else if response.hovered() {
            (Palette::CONTROL_BG, Color32::TRANSPARENT)
        } else {
            (Color32::TRANSPARENT, Color32::TRANSPARENT)
        };

        if fill != Color32::TRANSPARENT {
            painter.rect_filled(rect, 7.0, fill);
        }
        if stroke_col != Color32::TRANSPARENT {
            painter.rect_stroke(rect, 7.0, Stroke::new(1.0_f32, stroke_col), StrokeKind::Inside);
        }

        let icon_col = if selected {
            Palette::ACCENT_BLUE
        } else if response.hovered() {
            Palette::LABEL_PRIMARY
        } else {
            Palette::LABEL_SECONDARY
        };
        let icon_rect = Rect::from_center_size(
            Pos2::new(rect.left() + 18.0, rect.center().y),
            vec2(14.5, 14.5),
        );
        paint_icon(painter, icon_rect, icon, icon_col);

        let text_col = if selected || response.hovered() {
            Palette::LABEL_PRIMARY
        } else {
            Palette::LABEL_SECONDARY
        };
        let galley = painter.layout_no_wrap(label.to_owned(), FontId::proportional(13.0), text_col);
        painter.galley(
            Pos2::new(rect.left() + 33.0, rect.center().y - galley.size().y * 0.5),
            galley,
            text_col,
        );

        let mut right_cursor = rect.right() - 10.0;
        if let Some(dot) = status_dot {
            painter.circle_filled(Pos2::new(right_cursor - 3.0, rect.center().y), 3.2, dot);
            right_cursor -= 12.0;
        }
        if let Some(tag) = badge_text {
            let tag_galley = painter.layout_no_wrap(
                tag.to_owned(),
                FontId::monospace(10.0),
                if selected {
                    Palette::ACCENT_BLUE
                } else {
                    Palette::LABEL_TERTIARY
                },
            );
            let tx = right_cursor - tag_galley.size().x;
            painter.galley(
                Pos2::new(tx, rect.center().y - tag_galley.size().y * 0.5),
                tag_galley,
                if selected {
                    Palette::ACCENT_BLUE
                } else {
                    Palette::LABEL_TERTIARY
                },
            );
        }
    }

    response.on_hover_text(tooltip)
}

/// Restrained macOS Settings-style page title header with optional trailing actions.
pub fn page_header(
    ui: &mut Ui,
    title: &str,
    subtitle: &str,
    trailing: impl FnOnce(&mut Ui),
) {
    ui.horizontal(|ui| {
        ui.vertical(|ui| {
            ui.label(
                RichText::new(title)
                    .size(17.0)
                    .strong()
                    .color(Palette::LABEL_PRIMARY),
            );
            ui.label(
                RichText::new(subtitle)
                    .size(12.0)
                    .color(Palette::LABEL_TERTIARY),
            );
        });
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            trailing(ui);
        });
    });
    ui.add_space(10.0);
}

/// Responsive 2-column settings grid (>=720px: balanced twin columns; <720px: clean single column).
/// Uses a single `FnMut(&mut Ui, usize)` callback (`col = 0` left, `1` right) for clean `&mut self` borrows.
pub fn responsive_two_columns(
    ui: &mut Ui,
    mut render_col: impl FnMut(&mut Ui, usize),
) {
    let full_w = (ui.available_width() - 6.0).max(260.0);
    if full_w >= 700.0 {
        let gap = 14.0;
        let col_w = ((full_w - gap) * 0.5).floor();
        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing.x = gap;
            for col in 0..2 {
                ui.allocate_ui_with_layout(
                    vec2(col_w, 0.0),
                    Layout::top_down(Align::Min),
                    |ui| {
                        ui.set_width(col_w);
                        ui.set_max_width(col_w);
                        render_col(ui, col);
                    },
                );
            }
        });
    } else {
        ui.vertical(|ui| {
            ui.set_width(full_w);
            ui.set_max_width(full_w);
            render_col(ui, 0);
            render_col(ui, 1);
        });
    }
}
