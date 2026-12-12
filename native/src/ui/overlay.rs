use crate::config::AppConfig;
use crate::state::{CombatState, ControlMode, ControlSnapshot, Point2f, ScreenRect, VisionSnapshot};
use crate::ui::preview::{draw_arrow, draw_corner_reticle, paint_hud_pill};
use crate::ui::theme::Palette;
use egui::{Align2, Color32, FontId, Pos2, Rect, Stroke, StrokeKind, Vec2, ViewportBuilder, ViewportId, vec2};

/// Hardware-accelerated transparent, borderless, topmost, click-through overlay viewport.
/// Harmonized with the Apple Dark HUD language (frosted capsules, P1 Gold / P2 Cyan reticles).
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
    let size = vec2(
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

                // Dynamic-width frosted capsule status HUD (top-left)
                let accent = if !control.loading_paused
                    && (control.p1_sync_mod_active || control.support.channeling_protected)
                {
                    Palette::P2_CYAN
                } else {
                    match control.mode {
                        ControlMode::ManualOverride | ControlMode::Blending => Palette::SYSTEM_RED,
                        ControlMode::StuckRecovery => Palette::SYSTEM_AMBER,
                        ControlMode::BlindMirror => Palette::P2_CYAN,
                        ControlMode::AutoFollowDirect | ControlMode::AutoFollowTrail => {
                            Palette::SYSTEM_GREEN
                        }
                        _ => Palette::LABEL_SECONDARY,
                    }
                };

                let mode_str = if control.loading_paused {
                    "过图加载暂停".to_string()
                } else if control.p1_sync_mod_active {
                    match control.p1_sync_mod_summary.as_deref() {
                        Some(summary) => format!("同步遥控 · {summary}"),
                        None => "同步遥控中".to_string(),
                    }
                } else if control.safe_zone_paused {
                    "安全区待命".to_string()
                } else if control.menu_sync_radial {
                    "轮盘同步中".to_string()
                } else if control.menu_sync_paused {
                    "界面同步暂停".to_string()
                } else if let Some(flask) = control.active_flask_label {
                    format!("{} · {flask}", control.mode.short_label())
                } else if let Some(skill) = control.active_skill_button {
                    if control.support.channeling_protected && control.support.active_hold_rem > 0.05
                    {
                        format!("蓄力保护 {skill} {:.1}s", control.support.active_hold_rem)
                    } else {
                        format!("{} · 施法 {skill}", control.mode.short_label())
                    }
                } else if control.sprint_active {
                    format!("{} · 疾跑", control.mode.short_label())
                } else {
                    control.mode.short_label().to_string()
                };
                let vitals_suffix = if vision.p2_vitals.hud_visible {
                    let hp = (vision.p2_vitals.hp_ratio.unwrap_or(0.0) * 100.0).round();
                    let mp = (vision.p2_vitals.mana_ratio.unwrap_or(0.0) * 100.0).round();
                    if vision.p2_vitals.es_present {
                        let es = (vision.p2_vitals.es_ratio.unwrap_or(0.0) * 100.0).round();
                        format!("  ·  HP {hp:.0}% ES {es:.0}% MP {mp:.0}%")
                    } else {
                        format!("  ·  HP {hp:.0}% MP {mp:.0}%")
                    }
                } else {
                    String::new()
                };
                let combat_suffix = match vision.combat.state {
                    CombatState::BossFight => match vision.combat.boss_hp_ratio {
                        Some(hp) => format!("  ·  BOSS {:.0}%", hp * 100.0),
                        None => "  ·  BOSS 战".to_string(),
                    },
                    CombatState::NormalCombat => "  ·  交战".to_string(),
                    CombatState::OutOfCombat => String::new(),
                };
                let hud_text = format!(
                    "{}{}{}  ·  {:.0} FPS  ·  {:.0} Hz",
                    mode_str,
                    vitals_suffix,
                    combat_suffix,
                    vision.vision_fps,
                    control.control_hz
                );
                let galley = painter.layout_no_wrap(
                    hud_text,
                    FontId::monospace(12.0),
                    Palette::LABEL_PRIMARY,
                );
                let pill_w = galley.size().x + 34.0;
                let pill_h = 28.0;
                let pill_rect = Rect::from_min_size(rect.min + vec2(20.0, 20.0), vec2(pill_w, pill_h));

                painter.rect_filled(pill_rect, pill_h * 0.5, Palette::HUD_BACKDROP);
                painter.rect_stroke(
                    pill_rect,
                    pill_h * 0.5,
                    Stroke::new(1.0_f32, Palette::BORDER_STRONG),
                    StrokeKind::Inside,
                );
                painter.circle_filled(
                    Pos2::new(pill_rect.left() + 13.0, pill_rect.center().y),
                    4.0,
                    accent,
                );
                painter.galley(
                    Pos2::new(
                        pill_rect.left() + 23.0,
                        pill_rect.center().y - galley.size().y * 0.5,
                    ),
                    galley,
                    Palette::LABEL_PRIMARY,
                );

                // Breadcrumb trail & Pure Pursuit lookahead
                if cfg.show_breadcrumbs && !control.breadcrumbs.is_empty() {
                    let pts: Vec<Pos2> = control.breadcrumbs.iter().copied().map(map_pt).collect();
                    let count = pts.len().max(1);
                    for (i, win) in pts.windows(2).enumerate() {
                        let alpha = (60 + (i * 150 / count)).min(210) as u8;
                        painter.line_segment(
                            [win[0], win[1]],
                            Stroke::new(2.2_f32, Color32::from_rgba_unmultiplied(245, 196, 81, alpha)),
                        );
                    }
                    if let Some(la) = control.lookahead {
                        let lp = map_pt(la);
                        painter.circle_filled(
                            lp,
                            10.0,
                            Color32::from_rgba_unmultiplied(48, 209, 88, 42),
                        );
                        painter.circle_stroke(lp, 8.0, Stroke::new(2.0_f32, Palette::DIRECTION));
                    }
                }

                // P1 reticle (harmonized Apple Gold)
                if let Some(p1) = vision.p1.pos {
                    let c = map_pt(p1);
                    let r = Rect::from_center_size(c, Vec2::splat(36.0));
                    draw_corner_reticle(painter, r, Palette::P1_GOLD, 2.2);
                    paint_hud_pill(
                        painter,
                        Pos2::new(c.x, r.top() - 6.0),
                        Align2::CENTER_BOTTOM,
                        &format!("P1 · {}", vision.p1.source.label()),
                        FontId::monospace(11.0),
                        Palette::P1_GOLD,
                    );
                }

                // P2 reticle (harmonized Apple Cyan) + steering arrow
                if let Some(p2) = vision.p2.pos {
                    let c = map_pt(p2);
                    let r = Rect::from_center_size(c, Vec2::splat(36.0));
                    draw_corner_reticle(painter, r, Palette::P2_CYAN, 2.2);
                    paint_hud_pill(
                        painter,
                        Pos2::new(c.x, r.top() - 6.0),
                        Align2::CENTER_BOTTOM,
                        &format!("P2 · {}", vision.p2.source.label()),
                        FontId::monospace(11.0),
                        Palette::P2_CYAN,
                    );

                    let vx = control.stick_x as f32;
                    let vy = control.stick_y as f32;
                    if vx.abs() > 400.0 || vy.abs() > 400.0 {
                        let scale = 0.0042;
                        let end = Pos2::new(c.x + vx * scale, c.y - vy * scale);
                        draw_arrow(painter, c, end, accent, 2.8);
                    }
                }
            });
    });
}
