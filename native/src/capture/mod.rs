pub mod recorder;
pub mod wgc;

use crate::state::{RawFrame, ScreenRect};
use parking_lot::{Condvar, Mutex};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use windows::Win32::Foundation::{HWND, POINT, RECT};
use windows::Win32::Graphics::Gdi::ClientToScreen;
use windows::Win32::UI::WindowsAndMessaging::GetClientRect;
use windows_capture::monitor::Monitor;
use windows_capture::window::Window;

#[derive(Debug, Clone)]
pub struct CaptureTargetOption {
    pub id: String,
    pub label: String,
}

/// Enumerate available WGC capture targets: auto PoE2, visible windows, and monitors.
pub fn list_capture_targets() -> Vec<CaptureTargetOption> {
    let mut out = vec![CaptureTargetOption {
        id: "auto".to_string(),
        label: "自动查找 Path of Exile 2".to_string(),
    }];

    if let Ok(windows) = Window::enumerate() {
        for win in windows {
            if let Ok(title) = win.title() {
                let trimmed = title.trim();
                if !trimmed.is_empty() {
                    out.push(CaptureTargetOption {
                        id: format!("window:{trimmed}"),
                        label: format!("窗口: {trimmed}"),
                    });
                }
            }
        }
    }

    if let Ok(monitors) = Monitor::enumerate() {
        for (i, mon) in monitors.into_iter().enumerate() {
            let idx = i + 1;
            let w = mon.width().unwrap_or(0);
            let h = mon.height().unwrap_or(0);
            let name = mon.name().unwrap_or_else(|_| format!("Monitor {idx}"));
            out.push(CaptureTargetOption {
                id: format!("monitor:{idx}"),
                label: format!("显示器 {idx}: {name} ({w}x{h})"),
            });
        }
    }

    out
}

/// Query exact desktop coordinates of a window's client area (no hardcoded title-bar offsets).
pub fn resolve_window_client_rect(hwnd_raw: isize) -> Option<ScreenRect> {
    if hwnd_raw == 0 {
        return None;
    }
    let hwnd = HWND(hwnd_raw as *mut std::ffi::c_void);
    let mut rc = RECT::default();
    let mut pt = POINT { x: 0, y: 0 };
    unsafe {
        if GetClientRect(hwnd, &mut rc).is_err() {
            return None;
        }
        if !ClientToScreen(hwnd, &mut pt).as_bool() {
            return None;
        }
    }
    let width = rc.right - rc.left;
    let height = rc.bottom - rc.top;
    if width <= 0 || height <= 0 {
        return None;
    }
    Some(ScreenRect {
        left: pt.x,
        top: pt.y,
        width,
        height,
    })
}

/// Zero-backlog latest-frame mailbox connecting the WGC producer thread to the Vision thread.
pub struct FrameMailbox {
    latest: Mutex<Option<Arc<RawFrame>>>,
    cv: Condvar,
    closed: AtomicBool,
}

impl Default for FrameMailbox {
    fn default() -> Self {
        Self::new()
    }
}

impl FrameMailbox {
    pub fn new() -> Self {
        Self {
            latest: Mutex::new(None),
            cv: Condvar::new(),
            closed: AtomicBool::new(false),
        }
    }

    pub fn publish(&self, frame: Arc<RawFrame>) {
        let mut slot = self.latest.lock();
        *slot = Some(frame);
        self.cv.notify_one();
    }

    pub fn take_blocking(&self, timeout: Duration) -> Option<Arc<RawFrame>> {
        let mut slot = self.latest.lock();
        if slot.is_none() && !self.closed.load(Ordering::Relaxed) {
            self.cv.wait_for(&mut slot, timeout);
        }
        slot.take()
    }

    pub fn close(&self) {
        self.closed.store(true, Ordering::Relaxed);
        self.cv.notify_all();
    }

    pub fn reset(&self) {
        self.closed.store(false, Ordering::Relaxed);
        *self.latest.lock() = None;
    }
}
