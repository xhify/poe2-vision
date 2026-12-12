use egui::{
    Color32, CornerRadius, FontData, FontDefinitions, FontFamily, Frame, Margin, Stroke, Visuals,
    style::ScrollStyle,
};
use std::path::Path;

/// Compile-time helper for properly premultiplied alpha `Color32` constants.
#[inline]
const fn rgba(r: u8, g: u8, b: u8, a: u8) -> Color32 {
    let pr = ((r as u16 * a as u16 + 127) / 255) as u8;
    let pg = ((g as u16 * a as u16 + 127) / 255) as u8;
    let pb = ((b as u16 * a as u16 + 127) / 255) as u8;
    Color32::from_rgba_premultiplied(pr, pg, pb, a)
}

/// Apple macOS Dark Appearance (HIG / SwiftUI) calibrated palette.
/// Restrained cool-charcoal elevation tiers, whisper-quiet translucent hairlines,
/// and semantic system colors harmonized with P1 Gold and P2 Cyan entities.
pub struct Palette;

impl Palette {
    // Elevation surface stack (never pure #000000)
    pub const WINDOW_BG: Color32 = Color32::from_rgb(0x18, 0x18, 0x1B);
    pub const SIDEBAR_BG: Color32 = Color32::from_rgb(0x1F, 0x1F, 0x23);
    pub const TOOLBAR_BG: Color32 = Color32::from_rgb(0x22, 0x22, 0x26);
    pub const GROUP_BG: Color32 = Color32::from_rgb(0x26, 0x26, 0x2B);
    pub const ELEVATED_BG: Color32 = Color32::from_rgb(0x31, 0x31, 0x37);
    pub const CANVAS_BG: Color32 = Color32::from_rgb(0x11, 0x11, 0x14);
    pub const INPUT_BG: Color32 = Color32::from_rgb(0x1B, 0x1B, 0x1F);

    // Interactive control fills
    pub const CONTROL_BG: Color32 = Color32::from_rgb(0x32, 0x32, 0x38);
    pub const CONTROL_HOVER: Color32 = Color32::from_rgb(0x3D, 0x3D, 0x44);
    pub const CONTROL_ACTIVE: Color32 = Color32::from_rgb(0x47, 0x47, 0x50);
    pub const SEGMENT_TRACK: Color32 = Color32::from_rgb(0x19, 0x19, 0x1D);
    pub const SEGMENT_PILL: Color32 = Color32::from_rgb(0x38, 0x38, 0x40);

    // Hairline translucent borders & separators (Apple macOS Dark signature)
    pub const SEPARATOR: Color32 = rgba(255, 255, 255, 20);
    pub const BORDER_SUBTLE: Color32 = rgba(255, 255, 255, 26);
    pub const BORDER_STRONG: Color32 = rgba(255, 255, 255, 44);
    pub const TOP_HIGHLIGHT: Color32 = rgba(255, 255, 255, 24);

    // Typography hierarchy (Apple dark label scale, never pure #FFFFFF)
    pub const LABEL_PRIMARY: Color32 = Color32::from_rgb(0xF2, 0xF2, 0xF7);
    pub const LABEL_SECONDARY: Color32 = Color32::from_rgb(0xAE, 0xAE, 0xB4);
    pub const LABEL_TERTIARY: Color32 = Color32::from_rgb(0x7C, 0x7C, 0x84);
    pub const LABEL_QUATERNARY: Color32 = Color32::from_rgb(0x54, 0x54, 0x5B);

    // Apple HIG System Semantic Colors (Dark Mode calibrated)
    pub const ACCENT_BLUE: Color32 = Color32::from_rgb(0x0A, 0x84, 0xFF);
    pub const ACCENT_BLUE_HOVER: Color32 = Color32::from_rgb(0x28, 0x95, 0xFF);
    pub const ACCENT_BLUE_FILL: Color32 = rgba(10, 132, 255, 44);

    pub const SYSTEM_GREEN: Color32 = Color32::from_rgb(0x30, 0xD1, 0x58);
    pub const SYSTEM_GREEN_FILL: Color32 = rgba(48, 209, 88, 38);

    pub const SYSTEM_RED: Color32 = Color32::from_rgb(0xFF, 0x45, 0x3A);
    pub const SYSTEM_RED_HOVER: Color32 = Color32::from_rgb(0xFF, 0x5C, 0x52);
    pub const SYSTEM_RED_FILL: Color32 = rgba(255, 69, 58, 42);

    pub const SYSTEM_AMBER: Color32 = Color32::from_rgb(0xFF, 0x9F, 0x0A);
    pub const SYSTEM_AMBER_FILL: Color32 = rgba(255, 159, 10, 42);

    // Domain-specific player & tracking accents
    pub const P1_GOLD: Color32 = Color32::from_rgb(0xF5, 0xC4, 0x51);
    pub const P1_GOLD_FILL: Color32 = rgba(245, 196, 81, 40);

    pub const P2_CYAN: Color32 = Color32::from_rgb(0x64, 0xD2, 0xFF);
    pub const P2_CYAN_FILL: Color32 = rgba(100, 210, 255, 40);

    pub const DIRECTION: Color32 = Self::SYSTEM_GREEN;

    // Frosted dark HUD backing for canvas & transparent overlay pills
    pub const HUD_BACKDROP: Color32 = rgba(22, 22, 26, 218);
}

/// Linearly interpolate between two `Color32` values in sRGB space.
#[inline]
pub fn lerp_color(a: Color32, b: Color32, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    let lerp_u8 = |x: u8, y: u8| -> u8 {
        (x as f32 + (y as f32 - x as f32) * t).round().clamp(0.0, 255.0) as u8
    };
    Color32::from_rgba_unmultiplied(
        lerp_u8(a.r(), b.r()),
        lerp_u8(a.g(), b.g()),
        lerp_u8(a.b(), b.b()),
        lerp_u8(a.a(), b.a()),
    )
}

/// Configure crisp CJK + tabular monospace fonts and macOS Dark Appearance visuals.
pub fn setup_theme_and_fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();

    // Primary UI font: prefer Microsoft YaHei UI for balanced CJK + Latin baseline alignment on Windows
    let ui_candidates = [
        "C:\\Windows\\Fonts\\msyh.ttc",
        "C:\\Windows\\Fonts\\msyh.ttf",
        "C:\\Windows\\Fonts\\simhei.ttf",
    ];
    for path in ui_candidates {
        if Path::new(path).exists() {
            if let Ok(bytes) = std::fs::read(path) {
                fonts
                    .font_data
                    .insert("ui_cjk".to_owned(), FontData::from_owned(bytes).into());
                fonts
                    .families
                    .entry(FontFamily::Proportional)
                    .or_default()
                    .insert(0, "ui_cjk".to_owned());
                fonts
                    .families
                    .entry(FontFamily::Monospace)
                    .or_default()
                    .push("ui_cjk".to_owned());
                break;
            }
        }
    }

    // Crisp tabular monospace for telemetry readouts & logs (Cascadia Mono -> Consolas)
    let mono_candidates = [
        "C:\\Windows\\Fonts\\CascadiaMono.ttf",
        "C:\\Windows\\Fonts\\consola.ttf",
    ];
    for path in mono_candidates {
        if Path::new(path).exists() {
            if let Ok(bytes) = std::fs::read(path) {
                fonts
                    .font_data
                    .insert("ui_mono".to_owned(), FontData::from_owned(bytes).into());
                fonts
                    .families
                    .entry(FontFamily::Monospace)
                    .or_default()
                    .insert(0, "ui_mono".to_owned());
                break;
            }
        }
    }

    ctx.set_fonts(fonts);

    let mut visuals = Visuals::dark();
    visuals.window_fill = Palette::GROUP_BG;
    visuals.panel_fill = Palette::WINDOW_BG;
    visuals.extreme_bg_color = Palette::INPUT_BG;
    visuals.faint_bg_color = Palette::GROUP_BG;
    visuals.code_bg_color = Palette::INPUT_BG;
    visuals.override_text_color = Some(Palette::LABEL_PRIMARY);

    visuals.window_corner_radius = CornerRadius::same(10);
    visuals.window_stroke = Stroke::new(1.0_f32, Palette::BORDER_STRONG);
    visuals.menu_corner_radius = CornerRadius::same(8);
    visuals.popup_shadow.blur = 14;
    visuals.popup_shadow.color = Color32::from_rgba_unmultiplied(0, 0, 0, 120);

    // Non-interactive surfaces (labels, separators)
    visuals.widgets.noninteractive.bg_fill = Palette::GROUP_BG;
    visuals.widgets.noninteractive.weak_bg_fill = Palette::GROUP_BG;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, Palette::SEPARATOR);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, Palette::LABEL_SECONDARY);
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(7);

    // Inactive controls (buttons, combo boxes)
    visuals.widgets.inactive.bg_fill = Palette::CONTROL_BG;
    visuals.widgets.inactive.weak_bg_fill = Palette::CONTROL_BG;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, Palette::BORDER_SUBTLE);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, Palette::LABEL_PRIMARY);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(7);

    // Hovered controls (subtle luminance elevation, no loud outline)
    visuals.widgets.hovered.bg_fill = Palette::CONTROL_HOVER;
    visuals.widgets.hovered.weak_bg_fill = Palette::CONTROL_HOVER;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, Palette::BORDER_STRONG);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0_f32, Palette::LABEL_PRIMARY);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(7);
    visuals.widgets.hovered.expansion = 0.0;

    // Pressed / Active controls
    visuals.widgets.active.bg_fill = Palette::CONTROL_ACTIVE;
    visuals.widgets.active.weak_bg_fill = Palette::CONTROL_ACTIVE;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0_f32, Palette::ACCENT_BLUE);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0_f32, Palette::LABEL_PRIMARY);
    visuals.widgets.active.corner_radius = CornerRadius::same(7);
    visuals.widgets.active.expansion = 0.0;

    // Open dropdown menus
    visuals.widgets.open.bg_fill = Palette::CONTROL_HOVER;
    visuals.widgets.open.weak_bg_fill = Palette::CONTROL_HOVER;
    visuals.widgets.open.bg_stroke = Stroke::new(1.0_f32, Palette::ACCENT_BLUE);
    visuals.widgets.open.fg_stroke = Stroke::new(1.0_f32, Palette::LABEL_PRIMARY);
    visuals.widgets.open.corner_radius = CornerRadius::same(7);

    // Selection accent (Apple System Blue)
    visuals.selection.bg_fill = Palette::ACCENT_BLUE;
    visuals.selection.stroke = Stroke::new(1.0_f32, Palette::LABEL_PRIMARY);
    visuals.hyperlink_color = Palette::ACCENT_BLUE;

    ctx.set_visuals(visuals);

    ctx.style_mut(|style| {
        style.spacing.item_spacing = egui::vec2(8.0, 6.0);
        style.spacing.button_padding = egui::vec2(10.0, 5.0);
        style.spacing.interact_size.y = 26.0;
        style.spacing.combo_height = 240.0;
        style.spacing.scroll = ScrollStyle::floating();
        style.animation_time = 0.16;
    });
}

/// Elevated grouped inset container frame (SwiftUI `Form { Section }`).
pub fn grouped_frame() -> Frame {
    Frame::new()
        .fill(Palette::GROUP_BG)
        .stroke(Stroke::new(1.0_f32, Palette::BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(12, 10))
}
