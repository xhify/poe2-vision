use egui::{Color32, CornerRadius, FontData, FontDefinitions, FontFamily, Frame, Margin, RichText, Stroke, Ui, Visuals};
use std::path::Path;

/// PoE 2 Dark Obsidian / Emerald / Amber / Cyan design palette (aligned with `design_system.py`).
pub struct Palette;

impl Palette {
    pub const BG_PRIMARY: Color32 = Color32::from_rgb(0x10, 0x13, 0x11);
    pub const BG_SECONDARY: Color32 = Color32::from_rgb(0x17, 0x1B, 0x18);
    pub const BG_TERTIARY: Color32 = Color32::from_rgb(0x22, 0x28, 0x21);
    pub const BG_CANVAS: Color32 = Color32::from_rgb(0x0B, 0x0E, 0x0D);
    pub const BG_INPUT: Color32 = Color32::from_rgb(0x11, 0x15, 0x12);

    pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(0xED, 0xF1, 0xEC);
    pub const TEXT_SECONDARY: Color32 = Color32::from_rgb(0xAA, 0xB5, 0xAA);
    pub const TEXT_MUTED: Color32 = Color32::from_rgb(0x6D, 0x76, 0x6D);

    pub const BORDER: Color32 = Color32::from_rgb(0x2C, 0x35, 0x2E);
    pub const BORDER_LIGHT: Color32 = Color32::from_rgb(0x3B, 0x47, 0x3D);

    pub const SUCCESS: Color32 = Color32::from_rgb(0x6E, 0xD3, 0x8E);
    pub const SUCCESS_BG: Color32 = Color32::from_rgb(0x17, 0x35, 0x23);
    pub const ERROR: Color32 = Color32::from_rgb(0xFF, 0x7C, 0x7C);
    pub const ERROR_BG: Color32 = Color32::from_rgb(0x3A, 0x1F, 0x22);
    pub const WARNING: Color32 = Color32::from_rgb(0xE8, 0xC8, 0x66);
    pub const WARNING_BG: Color32 = Color32::from_rgb(0x34, 0x2E, 0x18);
    pub const INFO: Color32 = Color32::from_rgb(0x76, 0xB6, 0xFF);
    pub const INFO_BG: Color32 = Color32::from_rgb(0x17, 0x2A, 0x3C);

    pub const P1_GOLD: Color32 = Color32::from_rgb(0xE8, 0xC8, 0x66);
    pub const P2_CYAN: Color32 = Color32::from_rgb(0x5F, 0xCA, 0xD3);
    pub const DIRECTION: Color32 = Color32::from_rgb(0x6E, 0xD3, 0x8E);
    pub const SECTION_HEADER: Color32 = Color32::from_rgb(0xD5, 0xB8, 0x73);
}

/// Install Windows CJK system fonts (Microsoft YaHei / SimHei) and apply the PoE2 dark visuals.
pub fn setup_theme_and_fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();

    let cjk_candidates = [
        "C:\\Windows\\Fonts\\msyh.ttc",
        "C:\\Windows\\Fonts\\msyh.ttf",
        "C:\\Windows\\Fonts\\simhei.ttf",
        "C:\\Windows\\Fonts\\msyhbd.ttc",
    ];

    for path in cjk_candidates {
        if Path::new(path).exists() {
            if let Ok(bytes) = std::fs::read(path) {
                fonts
                    .font_data
                    .insert("cjk_ui".to_owned(), FontData::from_owned(bytes).into());
                fonts
                    .families
                    .entry(FontFamily::Proportional)
                    .or_default()
                    .insert(0, "cjk_ui".to_owned());
                fonts
                    .families
                    .entry(FontFamily::Monospace)
                    .or_default()
                    .push("cjk_ui".to_owned());
                break;
            }
        }
    }

    if Path::new("C:\\Windows\\Fonts\\consola.ttf").exists() {
        if let Ok(bytes) = std::fs::read("C:\\Windows\\Fonts\\consola.ttf") {
            fonts
                .font_data
                .insert("consolas".to_owned(), FontData::from_owned(bytes).into());
            fonts
                .families
                .entry(FontFamily::Monospace)
                .or_default()
                .insert(0, "consolas".to_owned());
        }
    }

    ctx.set_fonts(fonts);

    let mut visuals = Visuals::dark();
    visuals.window_fill = Palette::BG_PRIMARY;
    visuals.panel_fill = Palette::BG_PRIMARY;
    visuals.extreme_bg_color = Palette::BG_INPUT;
    visuals.faint_bg_color = Palette::BG_SECONDARY;
    visuals.code_bg_color = Palette::BG_INPUT;
    visuals.override_text_color = Some(Palette::TEXT_PRIMARY);
    visuals.window_stroke = Stroke::new(1.0_f32, Palette::BORDER);
    visuals.widgets.noninteractive.bg_fill = Palette::BG_SECONDARY;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, Palette::BORDER);
    visuals.widgets.inactive.bg_fill = Palette::BG_TERTIARY;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, Palette::BORDER);
    visuals.widgets.hovered.bg_fill = Palette::BORDER_LIGHT;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, Palette::INFO);
    visuals.widgets.active.bg_fill = Palette::INFO_BG;
    visuals.selection.bg_fill = Palette::INFO_BG;
    visuals.selection.stroke = Stroke::new(1.0_f32, Palette::INFO);
    ctx.set_visuals(visuals);
}

pub fn card_frame() -> Frame {
    Frame::new()
        .fill(Palette::BG_SECONDARY)
        .stroke(Stroke::new(1.0_f32, Palette::BORDER))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::same(10))
}

pub fn section_header(ui: &mut Ui, title: &str) {
    ui.add_space(4.0);
    ui.label(
        RichText::new(title)
            .size(13.0)
            .strong()
            .color(Palette::SECTION_HEADER),
    );
    ui.separator();
}

pub fn status_pill(ui: &mut Ui, text: &str, fg: Color32, bg: Color32) {
    Frame::new()
        .fill(bg)
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::symmetric(8, 3))
        .show(ui, |ui| {
            ui.label(RichText::new(text).size(11.5).strong().color(fg));
        });
}
