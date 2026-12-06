#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use poe2_follower::ui::PoE2App;

fn main() -> eframe::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("PoE 2 自动跟随助手 (Rust Native)")
            .with_inner_size([1240.0, 820.0])
            .with_min_inner_size([980.0, 680.0]),
        ..Default::default()
    };

    eframe::run_native(
        "PoE 2 自动跟随助手 (Rust Native)",
        options,
        Box::new(|cc| Ok(Box::new(PoE2App::new(cc)))),
    )
}
