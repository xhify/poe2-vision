//! PoE 2 Native Rust Auto-Follow Engine
//!
//! Architecture:
//! - WGC Capture Thread (`windows-capture`) -> zero-backlog latest-frame mailbox
//! - Vision Thread (`ort` ONNX YOLO/Heatmap + dynamic NCC tracker + optical flow + variable-dt Kalman)
//! - Decoupled 250Hz Control Thread (XInput + Pure Pursuit Breadcrumb + Override Blending + ViGEmBus)
//! - Native GPU-accelerated `egui` console + transparent click-through overlay viewport

pub mod capture;
pub mod config;
pub mod control;
pub mod game_log;
pub mod pipeline;
pub mod state;
pub mod ui;
pub mod vision;
