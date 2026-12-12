use crate::state::{CombatState, ControlSnapshot, Point2f, RawFrame, VisionSnapshot};
use chrono::Local;
use crossbeam_channel::{Sender, bounded};
use image::{ImageBuffer, Rgb, RgbImage, RgbaImage};
use parking_lot::RwLock;
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::thread;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureTrigger {
    Manual,
    MissingP1,
    MissingP2,
    MissingBoth,
    LowConfidence,
}

impl CaptureTrigger {
    pub fn prefix(self) -> &'static str {
        match self {
            Self::Manual => "manual",
            Self::MissingP1 => "miss_p1",
            Self::MissingP2 => "miss_p2",
            Self::MissingBoth => "miss_both",
            Self::LowConfidence => "low_conf",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Manual => "主动截图",
            Self::MissingP1 => "丢失 P1",
            Self::MissingP2 => "丢失 P2",
            Self::MissingBoth => "P1/P2 均丢失",
            Self::LowConfidence => "低置信度边缘样本",
        }
    }
}

struct CaptureJob {
    frame: Arc<RawFrame>,
    vision: VisionSnapshot,
    control: ControlSnapshot,
    trigger: CaptureTrigger,
    save_diag_jpg: bool,
    max_files: u32,
}

#[derive(Debug, Serialize)]
struct DiagnosticSidecar {
    timestamp: String,
    trigger: &'static str,
    trigger_label: &'static str,
    frame_w: u32,
    frame_h: u32,
    active_top_y: u32,
    active_height: u32,
    detector_name: String,
    backend_label: String,
    detect_ms: f32,
    vision_fps: f32,
    p1_pos: Option<[f32; 2]>,
    p1_conf: f32,
    p1_source: &'static str,
    p2_pos: Option<[f32; 2]>,
    p2_conf: f32,
    p2_source: &'static str,
    combat_state: &'static str,
    boss_hp_ratio: Option<f32>,
    effective_top_exclude_ratio: f32,
    control_mode: &'static str,
    sprint_active: bool,
    menu_sync_paused: bool,
    p1_globe_visible: bool,
    p2_panel_open: bool,
    p1_ui_state: &'static str,
    p2_ui_state: &'static str,
    is_single_player: bool,
    p1_chrome_scores: [f32; 3],
    p2_chrome_scores: [f32; 3],
    p2_desync_open_sec: f32,
    menu_sync_manual_grace_rem: f32,
    stick: [i16; 2],
}

/// Non-blocking async background screenshot & diagnostic recorder.
///
/// Saves pristine raw `.png` frames (directly reusable for YOLO training), paired `.json`
/// diagnostic metadata, and optional annotated `_diag.jpg` overlays on a dedicated worker thread
/// so screen capture and vision inference never stutter.
pub struct DiagnosticRecorder {
    tx: Sender<CaptureJob>,
    base_dir: PathBuf,
    saved_count: Arc<AtomicU32>,
    last_saved: Arc<RwLock<Option<PathBuf>>>,
}

impl DiagnosticRecorder {
    pub fn new(base_dir: PathBuf, logs: crate::state::LogBuffer) -> Self {
        let (tx, rx) = bounded::<CaptureJob>(8);
        let saved_count = Arc::new(AtomicU32::new(0));
        let last_saved = Arc::new(RwLock::new(None));

        let worker_dir = base_dir.clone();
        let worker_count = saved_count.clone();
        let worker_last = last_saved.clone();

        let _ = thread::Builder::new()
            .name("poe2-diag-recorder".to_string())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    match write_capture_bundle(&worker_dir, &job) {
                        Ok(png_path) => {
                            let n = worker_count.fetch_add(1, Ordering::Relaxed) + 1;
                            *worker_last.write() = Some(png_path.clone());
                            if job.trigger == CaptureTrigger::Manual {
                                logs.info(format!(
                                    "已保存诊断截图 #{n}: {}",
                                    png_path.display()
                                ));
                            } else {
                                logs.info(format!(
                                    "自动异常采样 [{}] #{n}: {}",
                                    job.trigger.label(),
                                    png_path
                                        .file_name()
                                        .map(|s| s.to_string_lossy().to_string())
                                        .unwrap_or_default()
                                ));
                            }
                            if job.max_files > 0 {
                                prune_oldest_captures(&worker_dir, job.max_files as usize);
                            }
                        }
                        Err(e) => {
                            logs.warn(format!("保存诊断截图失败: {e}"));
                        }
                    }
                }
            });

        Self {
            tx,
            base_dir,
            saved_count,
            last_saved,
        }
    }

    pub fn base_dir(&self) -> &Path {
        &self.base_dir
    }

    pub fn saved_count(&self) -> u32 {
        self.saved_count.load(Ordering::Relaxed)
    }

    pub fn last_saved_path(&self) -> Option<PathBuf> {
        self.last_saved.read().clone()
    }

    /// Queue a capture asynchronously; returns `false` if the background queue is currently saturated.
    pub fn enqueue(
        &self,
        frame: Arc<RawFrame>,
        vision: VisionSnapshot,
        control: ControlSnapshot,
        trigger: CaptureTrigger,
        save_diag_jpg: bool,
        max_files: u32,
    ) -> bool {
        self.tx
            .try_send(CaptureJob {
                frame,
                vision,
                control,
                trigger,
                save_diag_jpg,
                max_files,
            })
            .is_ok()
    }
}

/// Fast sampled brightness check to avoid spamming captures during black loading screens.
pub fn is_dark_loading_frame(rgba: &[u8], width: u32, height: u32) -> bool {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || rgba.len() < w * h * 4 {
        return true;
    }
    let step_x = (w / 24).max(1);
    let step_y = (h / 16).max(1);
    let mut sum = 0u64;
    let mut cnt = 0u64;
    let mut y = h / 8;
    while y < (h * 7) / 8 {
        let mut x = w / 8;
        while x < (w * 7) / 8 {
            let idx = (y * w + x) * 4;
            sum += rgba[idx] as u64 + rgba[idx + 1] as u64 + rgba[idx + 2] as u64;
            cnt += 3;
            x += step_x;
        }
        y += step_y;
    }
    if cnt == 0 {
        return true;
    }
    (sum as f32 / cnt as f32) < 12.0
}

fn write_capture_bundle(base_dir: &Path, job: &CaptureJob) -> anyhow::Result<PathBuf> {
    let now = Local::now();
    let day_dir = base_dir.join(now.format("%Y%m%d").to_string());
    std::fs::create_dir_all(&day_dir)?;

    let stem = format!("{}_{}", job.trigger.prefix(), now.format("%H%M%S_%3f"));
    let png_path = day_dir.join(format!("{stem}.png"));
    let json_path = day_dir.join(format!("{stem}.json"));

    let w = job.frame.width;
    let h = job.frame.height;
    let rgba_img: RgbaImage = ImageBuffer::from_raw(w, h, job.frame.rgba.clone())
        .ok_or_else(|| anyhow::anyhow!("invalid frame dimensions {w}x{h}"))?;

    // 1. Clean raw PNG (directly usable for YOLO training / X-AnyLabeling)
    let rgb_img: RgbImage = ImageBuffer::from_fn(w, h, |x, y| {
        let p = rgba_img.get_pixel(x, y);
        Rgb([p[0], p[1], p[2]])
    });
    rgb_img.save(&png_path)?;

    // 2. Optional annotated visual diagnostic JPEG
    if job.save_diag_jpg {
        let mut diag = rgb_img;
        draw_diagnostic_overlay(&mut diag, &job.vision, &job.control);
        let jpg_path = day_dir.join(format!("{stem}_diag.jpg"));
        diag.save(&jpg_path)?;
    }

    // 3. Structured diagnostic metadata JSON
    let sidecar = DiagnosticSidecar {
        timestamp: now.to_rfc3339(),
        trigger: job.trigger.prefix(),
        trigger_label: job.trigger.label(),
        frame_w: w,
        frame_h: h,
        active_top_y: job.vision.active_top_y,
        active_height: job.vision.active_height,
        detector_name: job.vision.detector_name.clone(),
        backend_label: job.vision.backend_label.clone(),
        detect_ms: job.vision.detect_ms,
        vision_fps: job.vision.vision_fps,
        p1_pos: job.vision.p1.pos.map(|p| [p.x, p.y]),
        p1_conf: job.vision.p1.conf,
        p1_source: job.vision.p1.source.label(),
        p2_pos: job.vision.p2.pos.map(|p| [p.x, p.y]),
        p2_conf: job.vision.p2.conf,
        p2_source: job.vision.p2.source.label(),
        combat_state: job.vision.combat.state.short_label(),
        boss_hp_ratio: job.vision.combat.boss_hp_ratio,
        effective_top_exclude_ratio: job.vision.combat.effective_top_exclude_ratio,
        control_mode: job.control.mode.short_label(),
        sprint_active: job.control.sprint_active,
        menu_sync_paused: job.control.menu_sync_paused,
        p1_globe_visible: job.vision.ui_panels.p1_globe_visible,
        p2_panel_open: job.vision.ui_panels.p2_panel_open,
        p1_ui_state: job.vision.ui_panels.p1_state.code(),
        p2_ui_state: job.vision.ui_panels.p2_state.code(),
        is_single_player: job.vision.ui_panels.is_single_player,
        p1_chrome_scores: job.vision.ui_panels.p1_chrome_scores,
        p2_chrome_scores: job.vision.ui_panels.p2_chrome_scores,
        p2_desync_open_sec: job.vision.ui_panels.p2_desync_open_sec,
        menu_sync_manual_grace_rem: job.control.menu_sync_manual_grace_rem,
        stick: [job.control.stick_x, job.control.stick_y],
    };
    let json_text = serde_json::to_string_pretty(&sidecar)?;
    std::fs::write(&json_path, json_text)?;

    Ok(png_path)
}

/// Lightweight pixel drawing for offline `_diag.jpg` visual inspection.
fn draw_diagnostic_overlay(img: &mut RgbImage, vision: &VisionSnapshot, control: &ControlSnapshot) {
    let w = img.width() as i32;
    let h = img.height() as i32;
    let active_top = vision.active_top_y as i32;
    let active_h = if vision.active_height > 0 {
        vision.active_height as i32
    } else {
        h
    };

    let eff = vision.combat.effective_top_exclude_ratio;
    if eff > 0.0 {
        let x0 = (w as f32 * vision.combat.exclude_min_x_ratio) as i32;
        let x1 = (w as f32 * vision.combat.exclude_max_x_ratio) as i32;
        let y1 = active_top + (active_h as f32 * eff) as i32;
        let col = if vision.combat.state == CombatState::BossFight {
            Rgb([255, 70, 60])
        } else {
            Rgb([255, 165, 20])
        };
        draw_rect_outline(img, x0, active_top, x1, y1, col, 2);
    }

    for pt in &control.breadcrumbs {
        draw_filled_square(img, pt.x as i32, pt.y as i32, 3, Rgb([245, 196, 81]));
    }

    if let Some(p1) = vision.p1.pos {
        draw_reticle_rgb(img, p1, Rgb([245, 196, 81]));
    }
    if let Some(p2) = vision.p2.pos {
        draw_reticle_rgb(img, p2, Rgb([100, 210, 255]));
    }
}

fn draw_reticle_rgb(img: &mut RgbImage, c: Point2f, col: Rgb<u8>) {
    let cx = c.x.round() as i32;
    let cy = c.y.round() as i32;
    draw_rect_outline(img, cx - 22, cy - 22, cx + 22, cy + 22, col, 3);
    draw_filled_square(img, cx, cy, 3, col);
}

fn draw_filled_square(img: &mut RgbImage, cx: i32, cy: i32, r: i32, col: Rgb<u8>) {
    let w = img.width() as i32;
    let h = img.height() as i32;
    for y in (cy - r).max(0)..=(cy + r).min(h - 1) {
        for x in (cx - r).max(0)..=(cx + r).min(w - 1) {
            img.put_pixel(x as u32, y as u32, col);
        }
    }
}

fn draw_rect_outline(
    img: &mut RgbImage,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    col: Rgb<u8>,
    thickness: i32,
) {
    let w = img.width() as i32;
    let h = img.height() as i32;
    let lx = x0.clamp(0, w - 1);
    let rx = x1.clamp(0, w - 1);
    let ty = y0.clamp(0, h - 1);
    let by = y1.clamp(0, h - 1);
    if rx <= lx || by <= ty {
        return;
    }
    for t in 0..thickness {
        let y_top = (ty + t).min(by);
        let y_bot = (by - t).max(ty);
        for x in lx..=rx {
            img.put_pixel(x as u32, y_top as u32, col);
            img.put_pixel(x as u32, y_bot as u32, col);
        }
        let x_left = (lx + t).min(rx);
        let x_right = (rx - t).max(lx);
        for y in ty..=by {
            img.put_pixel(x_left as u32, y as u32, col);
            img.put_pixel(x_right as u32, y as u32, col);
        }
    }
}

/// Prune oldest capture bundles when total `.png` count exceeds `max_files`.
fn prune_oldest_captures(base_dir: &Path, max_files: usize) {
    let mut pngs: Vec<(std::time::SystemTime, PathBuf)> = Vec::new();
    let Ok(day_entries) = std::fs::read_dir(base_dir) else {
        return;
    };
    for day in day_entries.flatten() {
        let p = day.path();
        if !p.is_dir() {
            continue;
        }
        if let Ok(files) = std::fs::read_dir(&p) {
            for f in files.flatten() {
                let fp = f.path();
                if fp.extension().is_some_and(|e| e == "png") {
                    let mtime = f
                        .metadata()
                        .and_then(|m| m.modified())
                        .unwrap_or(std::time::UNIX_EPOCH);
                    pngs.push((mtime, fp));
                }
            }
        }
    }
    if pngs.len() <= max_files {
        return;
    }
    pngs.sort_by_key(|(t, _)| *t);
    let remove_count = pngs.len() - max_files;
    for (_, png_path) in pngs.into_iter().take(remove_count) {
        let _ = std::fs::remove_file(&png_path);
        let json_path = png_path.with_extension("json");
        let _ = std::fs::remove_file(&json_path);
        if let Some(stem) = png_path.file_stem() {
            let diag_path =
                png_path.with_file_name(format!("{}_diag.jpg", stem.to_string_lossy()));
            let _ = std::fs::remove_file(&diag_path);
        }
    }
}

/// Edge-triggered global Windows virtual key detector (works even while PoE 2 is focused).
pub struct GlobalHotkeyEdge {
    vkey: i32,
    was_down: bool,
}

impl GlobalHotkeyEdge {
    pub const VK_F9: i32 = 0x78;

    pub fn new(vkey: i32) -> Self {
        Self {
            vkey,
            was_down: false,
        }
    }

    pub fn poll_pressed(&mut self) -> bool {
        #[link(name = "user32")]
        unsafe extern "system" {
            fn GetAsyncKeyState(vkey: i32) -> i16;
        }
        let down = (unsafe { GetAsyncKeyState(self.vkey) } as u16 & 0x8000) != 0;
        let triggered = down && !self.was_down;
        self.was_down = down;
        triggered
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dark_loading_screen_detector_separates_black_from_gameplay() {
        let black = vec![2u8; 320 * 240 * 4];
        assert!(is_dark_loading_frame(&black, 320, 240));

        let bright = vec![80u8; 320 * 240 * 4];
        assert!(!is_dark_loading_frame(&bright, 320, 240));
    }
}
