use crate::capture::{FrameMailbox, resolve_window_client_rect};
use crate::state::{LogBuffer, RawFrame, ScreenRect};
use anyhow::{Result, anyhow};
use parking_lot::RwLock;
use std::error::Error;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use windows_capture::capture::{CaptureControl, Context, GraphicsCaptureApiHandler};
use windows_capture::frame::Frame;
use windows_capture::graphics_capture_api::InternalCaptureControl;
use windows_capture::monitor::Monitor;
use windows_capture::settings::{
    ColorFormat, CursorCaptureSettings, DirtyRegionSettings, DrawBorderSettings,
    MinimumUpdateIntervalSettings, SecondaryWindowSettings, Settings,
};
use windows_capture::window::Window;

type BoxError = Box<dyn Error + Send + Sync>;

pub struct WgcFlags {
    pub mailbox: Arc<FrameMailbox>,
    pub target_rect: Arc<RwLock<ScreenRect>>,
    pub hwnd_raw: Option<isize>,
    pub monitor_rect: Option<ScreenRect>,
    pub logs: LogBuffer,
    pub stop_flag: Arc<AtomicBool>,
}

pub struct WgcHandler {
    mailbox: Arc<FrameMailbox>,
    target_rect: Arc<RwLock<ScreenRect>>,
    hwnd_raw: Option<isize>,
    logs: LogBuffer,
    stop_flag: Arc<AtomicBool>,
    sequence: u64,
    last_frame_at: Instant,
}

impl GraphicsCaptureApiHandler for WgcHandler {
    type Flags = WgcFlags;
    type Error = BoxError;

    fn new(ctx: Context<Self::Flags>) -> std::result::Result<Self, Self::Error> {
        let flags = ctx.flags;
        if let Some(hwnd) = flags.hwnd_raw {
            if let Some(rect) = resolve_window_client_rect(hwnd) {
                *flags.target_rect.write() = rect;
            }
        } else if let Some(rect) = flags.monitor_rect {
            *flags.target_rect.write() = rect;
        }
        flags.logs.info("WGC 硬件捕获会话已建立");
        Ok(Self {
            mailbox: flags.mailbox,
            target_rect: flags.target_rect,
            hwnd_raw: flags.hwnd_raw,
            logs: flags.logs,
            stop_flag: flags.stop_flag,
            sequence: 0,
            last_frame_at: Instant::now(),
        })
    }

    fn on_frame_arrived(
        &mut self,
        frame: &mut Frame,
        capture_control: InternalCaptureControl,
    ) -> std::result::Result<(), Self::Error> {
        if self.stop_flag.load(Ordering::Relaxed) {
            capture_control.stop();
            return Ok(());
        }

        let t0 = Instant::now();
        let width = frame.width();
        let height = frame.height();
        if width == 0 || height == 0 {
            return Ok(());
        }

        let mut buffer = frame.buffer()?;
        let raw = buffer.as_raw_buffer();
        let w = width as usize;
        let h = height as usize;
        let row_bytes = w * 4;
        let tight_len = row_bytes * h;

        let rgba = if raw.len() == tight_len {
            raw.to_vec()
        } else {
            let stride = raw.len() / h.max(1);
            let mut tight = Vec::with_capacity(tight_len);
            for y in 0..h {
                let start = y * stride;
                let end = (start + row_bytes).min(raw.len());
                if end > start {
                    tight.extend_from_slice(&raw[start..end]);
                }
            }
            if tight.len() != tight_len {
                return Ok(());
            }
            tight
        };

        let capture_ms = t0.elapsed().as_secs_f32() * 1000.0;
        self.sequence += 1;

        // Periodically refresh target window client rect so Overlay stays aligned if PoE2 moves
        if self.sequence % 20 == 1 {
            if let Some(hwnd) = self.hwnd_raw {
                if let Some(rect) = resolve_window_client_rect(hwnd) {
                    *self.target_rect.write() = rect;
                }
            }
        }

        let now = Instant::now();
        self.last_frame_at = now;
        self.mailbox.publish(Arc::new(RawFrame {
            width,
            height,
            rgba,
            timestamp: now,
            capture_ms,
            sequence: self.sequence,
        }));

        Ok(())
    }

    fn on_closed(&mut self) -> std::result::Result<(), Self::Error> {
        self.logs.warn("WGC 捕获目标窗口已关闭或会话结束");
        self.mailbox.close();
        Ok(())
    }
}

/// Active Windows.Graphics.Capture background session.
pub struct WgcSession {
    control: Option<CaptureControl<WgcHandler, BoxError>>,
    stop_flag: Arc<AtomicBool>,
    pub description: String,
}

impl WgcSession {
    pub fn start(
        target: &str,
        mailbox: Arc<FrameMailbox>,
        target_rect: Arc<RwLock<ScreenRect>>,
        logs: LogBuffer,
    ) -> Result<Self> {
        let stop_flag = Arc::new(AtomicBool::new(false));
        let min_interval = MinimumUpdateIntervalSettings::Custom(Duration::from_millis(16));

        let trimmed = target.trim();
        if let Some(idx_str) = trimmed.strip_prefix("monitor:") {
            let idx = idx_str
                .parse::<usize>()
                .map_err(|_| anyhow!("无效的显示器编号: {trimmed}"))?;
            let monitor = Monitor::from_index(idx)
                .map_err(|e| anyhow!("无法打开显示器 {idx}: {e}"))?;
            let w = monitor.width().unwrap_or(1920) as i32;
            let h = monitor.height().unwrap_or(1080) as i32;
            let flags = WgcFlags {
                mailbox,
                target_rect,
                hwnd_raw: None,
                monitor_rect: Some(ScreenRect {
                    left: 0,
                    top: 0,
                    width: w,
                    height: h,
                }),
                logs,
                stop_flag: stop_flag.clone(),
            };
            let settings = Settings::new(
                monitor,
                CursorCaptureSettings::WithoutCursor,
                DrawBorderSettings::WithoutBorder,
                SecondaryWindowSettings::Default,
                min_interval,
                DirtyRegionSettings::Default,
                ColorFormat::Rgba8,
                flags,
            );
            let control = WgcHandler::start_free_threaded(settings)
                .map_err(|e| anyhow!("WGC 显示器捕获启动失败: {e}"))?;
            return Ok(Self {
                control: Some(control),
                stop_flag,
                description: format!("WGC 显示器 {idx}"),
            });
        }

        let query = if let Some(title) = trimmed.strip_prefix("window:") {
            title.trim()
        } else {
            "Path of Exile 2"
        };

        let window = Window::from_contains_name(query).map_err(|_| {
            anyhow!("未找到目标窗口 \"{query}\"，请先启动游戏或在下拉框中手动选择捕捉目标。")
        })?;
        let hwnd_raw = window.as_raw_hwnd() as isize;
        let win_title = window
            .title()
            .unwrap_or_else(|_| query.to_string());

        let flags = WgcFlags {
            mailbox,
            target_rect,
            hwnd_raw: Some(hwnd_raw),
            monitor_rect: None,
            logs,
            stop_flag: stop_flag.clone(),
        };

        let settings = Settings::new(
            window,
            CursorCaptureSettings::WithoutCursor,
            DrawBorderSettings::WithoutBorder,
            SecondaryWindowSettings::Default,
            min_interval,
            DirtyRegionSettings::Default,
            ColorFormat::Rgba8,
            flags,
        );

        let control = WgcHandler::start_free_threaded(settings)
            .map_err(|e| anyhow!("WGC 窗口捕获启动失败: {e}"))?;

        Ok(Self {
            control: Some(control),
            stop_flag,
            description: format!("WGC 窗口: {win_title}"),
        })
    }

    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        if let Some(ctrl) = self.control.take() {
            let _ = ctrl.stop();
        }
    }
}

impl Drop for WgcSession {
    fn drop(&mut self) {
        self.stop();
    }
}
