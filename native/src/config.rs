use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelKind {
    Auto,
    YoloOnnx,
    HeatmapOnnx,
}

impl Default for ModelKind {
    fn default() -> Self {
        Self::Auto
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExecutionProviderChoice {
    Auto,
    DirectMl,
    Cuda,
    Cpu,
}

impl Default for ExecutionProviderChoice {
    fn default() -> Self {
        Self::Auto
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    // Vision / Model
    pub model_path: String,
    pub model_kind: ModelKind,
    pub execution_provider: ExecutionProviderChoice,
    pub conf_threshold: f32,
    pub iou_threshold: f32,
    pub detect_interval: u32,
    pub use_interframe_tracker: bool,
    pub ncc_min_score: f32,
    pub top_exclude_ratio: f32,

    // Capture
    pub capture_target: String,

    // Control / Follow
    pub controller_index: u32,
    pub follow_distance: f32,
    pub ramp_distance: f32,
    pub smooth_factor: f32,
    pub lead_seconds: f32,

    // Breadcrumb & Pure Pursuit
    pub use_pure_pursuit: bool,
    pub breadcrumb_spacing: f32,
    pub lookahead_distance: f32,
    pub enable_stuck_recovery: bool,

    // Manual override
    pub override_threshold: f32,
    pub override_cooldown_sec: f32,
    pub override_blend_sec: f32,

    // UI & Overlay
    pub overlay_enabled: bool,
    pub show_exclusion_zones: bool,
    pub show_breadcrumbs: bool,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            model_path: discover_default_onnx_model()
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_else(|| "../runs/poe2_yolo11s_p2/weights/best.onnx".to_string()),
            model_kind: ModelKind::Auto,
            execution_provider: ExecutionProviderChoice::Auto,
            conf_threshold: 0.40,
            iou_threshold: 0.45,
            detect_interval: 3,
            use_interframe_tracker: true,
            ncc_min_score: 0.55,
            top_exclude_ratio: 0.15,

            capture_target: "auto".to_string(),

            controller_index: 0,
            follow_distance: 140.0,
            ramp_distance: 420.0,
            smooth_factor: 0.18,
            lead_seconds: 0.09,

            use_pure_pursuit: true,
            breadcrumb_spacing: 36.0,
            lookahead_distance: 130.0,
            enable_stuck_recovery: true,

            override_threshold: 3000.0,
            override_cooldown_sec: 1.5,
            override_blend_sec: 0.5,

            overlay_enabled: false,
            show_exclusion_zones: true,
            show_breadcrumbs: true,
        }
    }
}

impl AppConfig {
    pub fn config_path() -> PathBuf {
        PathBuf::from("poe2_follower_settings.json")
    }

    pub fn load() -> Self {
        let path = Self::config_path();
        if let Ok(content) = std::fs::read_to_string(&path) {
            if let Ok(mut cfg) = serde_json::from_str::<AppConfig>(&content) {
                if !Path::new(&cfg.model_path).exists() {
                    if let Some(found) = discover_default_onnx_model() {
                        cfg.model_path = found.to_string_lossy().to_string();
                    }
                }
                return cfg;
            }
        }
        Self::default()
    }

    pub fn save(&self) -> anyhow::Result<()> {
        let path = Self::config_path();
        let json = serde_json::to_string_pretty(self)?;
        std::fs::write(path, json)?;
        Ok(())
    }
}

/// Search common repo-relative and executable-relative locations for exported ONNX weights.
pub fn discover_default_onnx_model() -> Option<PathBuf> {
    let candidates = [
        "runs/poe2_yolo11s_p2/weights/best.onnx",
        "../runs/poe2_yolo11s_p2/weights/best.onnx",
        "runs/poe2_yolo11s/weights/best.onnx",
        "../runs/poe2_yolo11s/weights/best.onnx",
        "models/best.onnx",
    ];
    for c in candidates {
        let p = PathBuf::from(c);
        if p.exists() {
            return Some(p);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for rel in [
                "best.onnx",
                "models/best.onnx",
                "../../../runs/poe2_yolo11s_p2/weights/best.onnx",
            ] {
                let p = dir.join(rel);
                if p.exists() {
                    return Some(p);
                }
            }
        }
    }
    None
}

/// Scan the workspace `runs/` and `models/` folders for `.onnx` models.
pub fn scan_onnx_models() -> Vec<PathBuf> {
    let mut found = Vec::new();
    let search_roots = [
        PathBuf::from("runs"),
        PathBuf::from("../runs"),
        PathBuf::from("models"),
        PathBuf::from("../models"),
    ];

    for root in search_roots {
        if !root.exists() {
            continue;
        }
        if let Ok(entries) = std::fs::read_dir(&root) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_file() && path.extension().is_some_and(|e| e == "onnx") {
                    found.push(path);
                } else if path.is_dir() {
                    let weights_onnx = path.join("weights").join("best.onnx");
                    if weights_onnx.exists() {
                        found.push(weights_onnx);
                    }
                }
            }
        }
    }

    // Deduplicate by canonical path while preserving readability
    let mut unique = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for p in found {
        let key = std::fs::canonicalize(&p).unwrap_or_else(|_| p.clone());
        if seen.insert(key) {
            unique.push(p);
        }
    }
    unique.sort();
    unique
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_roundtrip_serde() {
        let cfg = AppConfig::default();
        let json = serde_json::to_string(&cfg).expect("serialize");
        let parsed: AppConfig = serde_json::from_str(&json).expect("deserialize");
        assert!((parsed.follow_distance - cfg.follow_distance).abs() < 1e-5);
        assert_eq!(parsed.detect_interval, cfg.detect_interval);
        assert_eq!(parsed.use_pure_pursuit, cfg.use_pure_pursuit);
    }
}
