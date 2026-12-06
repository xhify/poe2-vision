use crate::config::ExecutionProviderChoice;
use crate::state::Point2f;
use crate::vision::{Detector, RawDetection};
use anyhow::{Context, Result, anyhow};
use ort::execution_providers::CPUExecutionProvider;
#[cfg(feature = "cuda")]
use ort::execution_providers::CUDAExecutionProvider;
#[cfg(feature = "directml")]
use ort::execution_providers::DirectMLExecutionProvider;
#[cfg(feature = "tensorrt")]
use ort::execution_providers::TensorRTExecutionProvider;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::TensorRef;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

static ORT_INIT: OnceLock<std::result::Result<(), String>> = OnceLock::new();

fn find_onnxruntime_dll() -> Option<PathBuf> {
    if let Ok(env_path) = std::env::var("ORT_DYLIB_PATH") {
        let p = PathBuf::from(env_path);
        if p.exists() {
            return Some(p);
        }
    }

    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for rel in ["onnxruntime.dll", "../onnxruntime.dll", "../../runtime/onnxruntime.dll"] {
                let p = dir.join(rel);
                if p.exists() {
                    return Some(p);
                }
            }
        }
    }

    for rel in [
        "runtime/onnxruntime.dll",
        "native/runtime/onnxruntime.dll",
        "onnxruntime.dll",
    ] {
        let p = PathBuf::from(rel);
        if p.exists() {
            return Some(p);
        }
    }
    None
}

pub fn ensure_ort_initialized() -> Result<()> {
    let res = ORT_INIT.get_or_init(|| {
        let dll = find_onnxruntime_dll().ok_or_else(|| {
            "未找到 onnxruntime.dll，请运行 native/scripts/fetch_ort_directml.ps1 或设置 ORT_DYLIB_PATH".to_string()
        })?;
        let _ = ort::init_from(dll.to_string_lossy().as_ref())
            .with_name("poe2-follower")
            .commit();
        Ok(())
    });
    match res {
        Ok(()) => Ok(()),
        Err(msg) => Err(anyhow!("{msg}")),
    }
}

#[derive(Debug, Clone, Copy)]
pub struct LetterboxInfo {
    pub scale: f32,
    pub pad_x: f32,
    pub pad_y: f32,
}

/// Build an ONNX Runtime session with hardware EP selection and automatic CPU fallback.
/// Returns `(session, active_backend_name, input_h, input_w, output_dims)`.
pub fn build_ort_session(
    model_path: &Path,
    ep_choice: ExecutionProviderChoice,
) -> Result<(Session, String, usize, usize, Vec<usize>)> {
    ensure_ort_initialized()?;
    if !model_path.exists() {
        return Err(anyhow!("模型文件不存在: {}", model_path.display()));
    }

    let (session, backend) = try_create_session(model_path, ep_choice)?;

    // Inspect input shape: expect [1, 3, H, W] (fallback 640x640 if dynamic)
    let (in_h, in_w) = session
        .inputs
        .first()
        .and_then(|inp| inp.input_type.tensor_shape())
        .map(|dims| {
            let h = dims.get(2).copied().unwrap_or(640);
            let w = dims.get(3).copied().unwrap_or(640);
            (
                if h > 0 { h as usize } else { 640 },
                if w > 0 { w as usize } else { 640 },
            )
        })
        .unwrap_or((640, 640));

    let out_dims = session
        .outputs
        .first()
        .and_then(|out| out.output_type.tensor_shape())
        .map(|dims| {
            dims.iter()
                .map(|&d| if d > 0 { d as usize } else { 0 })
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();

    Ok((session, backend, in_h, in_w, out_dims))
}

fn try_create_session(
    model_path: &Path,
    ep_choice: ExecutionProviderChoice,
) -> Result<(Session, String)> {
    // Try CUDA / TensorRT when requested & compiled in
    #[cfg(feature = "tensorrt")]
    if matches!(
        ep_choice,
        ExecutionProviderChoice::Auto | ExecutionProviderChoice::Cuda
    ) {
        if let Ok(builder) = Session::builder() {
            if let Ok(builder) = builder.with_optimization_level(GraphOptimizationLevel::Level3) {
                if let Ok(builder) = builder.with_execution_providers([
                    TensorRTExecutionProvider::default().with_fp16(true).build(),
                ]) {
                    if let Ok(sess) = builder.commit_from_file(model_path) {
                        return Ok((sess, "TensorRT-FP16".to_string()));
                    }
                }
            }
        }
    }

    #[cfg(feature = "cuda")]
    if matches!(
        ep_choice,
        ExecutionProviderChoice::Auto | ExecutionProviderChoice::Cuda
    ) {
        if let Ok(builder) = Session::builder() {
            if let Ok(builder) = builder.with_optimization_level(GraphOptimizationLevel::Level3) {
                if let Ok(builder) = builder
                    .with_execution_providers([CUDAExecutionProvider::default().build()])
                {
                    if let Ok(sess) = builder.commit_from_file(model_path) {
                        return Ok((sess, "CUDA".to_string()));
                    }
                }
            }
        }
    }

    // Try DirectML (Windows DX12 GPU — works on NVIDIA / AMD / Intel with zero CUDA DLL issues)
    #[cfg(feature = "directml")]
    if matches!(
        ep_choice,
        ExecutionProviderChoice::Auto | ExecutionProviderChoice::DirectMl
    ) {
        if let Ok(builder) = Session::builder() {
            if let Ok(builder) = builder
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .and_then(|b| b.with_memory_pattern(false))
                .and_then(|b| b.with_parallel_execution(false))
                .and_then(|b| {
                    b.with_execution_providers([DirectMLExecutionProvider::default()
                        .with_device_id(0)
                        .build()])
                })
            {
                if let Ok(sess) = builder.commit_from_file(model_path) {
                    return Ok((sess, "DirectML".to_string()));
                }
            }
        }
    }

    // CPU fallback (always available)
    let threads = std::thread::available_parallelism()
        .map(|n| n.get().clamp(2, 8))
        .unwrap_or(4);
    let sess = Session::builder()?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .with_intra_threads(threads)?
        .with_execution_providers([CPUExecutionProvider::default().build()])?
        .commit_from_file(model_path)
        .with_context(|| format!("加载 ONNX 模型失败: {}", model_path.display()))?;

    Ok((sess, format!("CPU({threads}T)")))
}

/// Fast zero-allocation RGBA8 -> planar RGB NCHW `[1, 3, dst_h, dst_w]` letterbox resize.
pub fn letterbox_rgba_to_nchw(
    rgba: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    out_nchw: &mut Vec<f32>,
) -> LetterboxInfo {
    let plane = dst_w * dst_h;
    let total = 3 * plane;
    if out_nchw.len() != total {
        out_nchw.resize(total, 114.0 / 255.0);
    } else {
        out_nchw.fill(114.0 / 255.0);
    }

    if src_w == 0 || src_h == 0 {
        return LetterboxInfo {
            scale: 1.0,
            pad_x: 0.0,
            pad_y: 0.0,
        };
    }

    let scale = (dst_w as f32 / src_w as f32).min(dst_h as f32 / src_h as f32);
    let new_w = ((src_w as f32 * scale).round() as usize).clamp(1, dst_w);
    let new_h = ((src_h as f32 * scale).round() as usize).clamp(1, dst_h);
    let pad_x = (dst_w - new_w) / 2;
    let pad_y = (dst_h - new_h) / 2;

    let inv_scale_x = src_w as f32 / new_w as f32;
    let inv_scale_y = src_h as f32 / new_h as f32;
    let inv_255 = 1.0f32 / 255.0;

    // Precompute source X coordinates and bilinear weights
    let mut sx0 = Vec::with_capacity(new_w);
    let mut sx1 = Vec::with_capacity(new_w);
    let mut wx = Vec::with_capacity(new_w);
    for dx in 0..new_w {
        let fx = ((dx as f32 + 0.5) * inv_scale_x - 0.5).clamp(0.0, (src_w - 1) as f32);
        let x0 = fx.floor() as usize;
        let x1 = (x0 + 1).min(src_w - 1);
        sx0.push(x0 * 4);
        sx1.push(x1 * 4);
        wx.push(fx - x0 as f32);
    }

    let (r_plane, gb_planes) = out_nchw.split_at_mut(plane);
    let (g_plane, b_plane) = gb_planes.split_at_mut(plane);

    for dy in 0..new_h {
        let fy = ((dy as f32 + 0.5) * inv_scale_y - 0.5).clamp(0.0, (src_h - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let wy = fy - y0 as f32;
        let wy0 = 1.0 - wy;

        let row0 = y0 * src_w * 4;
        let row1 = y1 * src_w * 4;
        let dst_row = (pad_y + dy) * dst_w + pad_x;

        for dx in 0..new_w {
            let x0 = sx0[dx];
            let x1 = sx1[dx];
            let wx1 = wx[dx];
            let wx0 = 1.0 - wx1;

            let i00 = row0 + x0;
            let i01 = row0 + x1;
            let i10 = row1 + x0;
            let i11 = row1 + x1;

            let w00 = wy0 * wx0;
            let w01 = wy0 * wx1;
            let w10 = wy * wx0;
            let w11 = wy * wx1;

            let r = rgba[i00] as f32 * w00
                + rgba[i01] as f32 * w01
                + rgba[i10] as f32 * w10
                + rgba[i11] as f32 * w11;
            let g = rgba[i00 + 1] as f32 * w00
                + rgba[i01 + 1] as f32 * w01
                + rgba[i10 + 1] as f32 * w10
                + rgba[i11 + 1] as f32 * w11;
            let b = rgba[i00 + 2] as f32 * w00
                + rgba[i01 + 2] as f32 * w01
                + rgba[i10 + 2] as f32 * w10
                + rgba[i11 + 2] as f32 * w11;

            let dst_idx = dst_row + dx;
            r_plane[dst_idx] = r * inv_255;
            g_plane[dst_idx] = g * inv_255;
            b_plane[dst_idx] = b * inv_255;
        }
    }

    LetterboxInfo {
        scale,
        pad_x: pad_x as f32,
        pad_y: pad_y as f32,
    }
}

#[derive(Debug, Clone, Copy)]
struct BoxCandidate {
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    conf: f32,
    cls_id: usize,
}

fn iou(a: &BoxCandidate, b: &BoxCandidate) -> f32 {
    let ix1 = a.x1.max(b.x1);
    let iy1 = a.y1.max(b.y1);
    let ix2 = a.x2.min(b.x2);
    let iy2 = a.y2.min(b.y2);
    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a.x2 - a.x1).max(0.0) * (a.y2 - a.y1).max(0.0);
    let area_b = (b.x2 - b.x1).max(0.0) * (b.y2 - b.y1).max(0.0);
    let union = area_a + area_b - inter;
    if union <= 1e-6 { 0.0 } else { inter / union }
}

/// Parse YOLO11 `[1, 4+nc, num_boxes]` output tensor into best P1 & P2 centers.
pub fn parse_yolo_output(
    data: &[f32],
    channels: usize,
    num_boxes: usize,
    lb: LetterboxInfo,
    img_w: f32,
    img_h: f32,
    conf_threshold: f32,
    iou_threshold: f32,
    top_exclude_ratio: f32,
) -> RawDetection {
    if channels < 6 || num_boxes == 0 || data.len() < channels * num_boxes {
        return RawDetection::default();
    }

    let num_classes = channels - 4;
    let mut candidates = Vec::with_capacity(32);

    let cx_slice = &data[0..num_boxes];
    let cy_slice = &data[num_boxes..2 * num_boxes];
    let w_slice = &data[2 * num_boxes..3 * num_boxes];
    let h_slice = &data[3 * num_boxes..4 * num_boxes];

    for i in 0..num_boxes {
        let mut best_cls = 0usize;
        let mut best_conf = f32::NEG_INFINITY;
        for c in 0..num_classes {
            let score = data[(4 + c) * num_boxes + i];
            if score > best_conf {
                best_conf = score;
                best_cls = c;
            }
        }
        if best_conf < conf_threshold || best_cls > 1 {
            continue;
        }

        let cx = cx_slice[i];
        let cy = cy_slice[i];
        let bw = w_slice[i];
        let bh = h_slice[i];

        let x1 = (((cx - bw * 0.5) - lb.pad_x) / lb.scale).clamp(0.0, img_w);
        let y1 = (((cy - bh * 0.5) - lb.pad_y) / lb.scale).clamp(0.0, img_h);
        let x2 = (((cx + bw * 0.5) - lb.pad_x) / lb.scale).clamp(0.0, img_w);
        let y2 = (((cy + bh * 0.5) - lb.pad_y) / lb.scale).clamp(0.0, img_h);

        candidates.push(BoxCandidate {
            x1,
            y1,
            x2,
            y2,
            conf: best_conf,
            cls_id: best_cls,
        });
    }

    if candidates.is_empty() {
        return RawDetection::default();
    }

    candidates.sort_by(|a, b| b.conf.total_cmp(&a.conf));

    let min_y = img_h * top_exclude_ratio;
    let mut kept: Vec<BoxCandidate> = Vec::with_capacity(candidates.len().min(16));
    for cand in candidates {
        let suppressed = kept
            .iter()
            .any(|k| k.cls_id == cand.cls_id && iou(k, &cand) > iou_threshold);
        if !suppressed {
            kept.push(cand);
        }
    }

    let mut result = RawDetection::default();
    for b in kept {
        let cx = (b.x1 + b.x2) * 0.5;
        let cy = (b.y1 + b.y2) * 0.5;
        if cy < min_y {
            continue;
        }
        if b.cls_id == 0 && result.p1.is_none() {
            result.p1 = Some((Point2f::new(cx, cy), b.conf));
        } else if b.cls_id == 1 && result.p2.is_none() {
            result.p2 = Some((Point2f::new(cx, cy), b.conf));
        }
        if result.p1.is_some() && result.p2.is_some() {
            break;
        }
    }

    result
}

/// ONNX Runtime YOLOv11 / YOLOv11-P2 detector.
pub struct YoloOnnxDetector {
    session: Session,
    name: String,
    backend: String,
    input_h: usize,
    input_w: usize,
    iou_threshold: f32,
    input_buf: Vec<f32>,
}

impl YoloOnnxDetector {
    pub fn load(
        model_path: &Path,
        ep_choice: ExecutionProviderChoice,
        iou_threshold: f32,
    ) -> Result<Self> {
        let (session, backend, input_h, input_w, _) = build_ort_session(model_path, ep_choice)?;
        Ok(Self::from_session(
            session,
            model_path,
            backend,
            input_h,
            input_w,
            iou_threshold,
        ))
    }

    pub fn from_session(
        session: Session,
        model_path: &Path,
        backend: String,
        input_h: usize,
        input_w: usize,
        iou_threshold: f32,
    ) -> Self {
        let display_name = model_path
            .parent()
            .and_then(|p| p.parent())
            .and_then(|p| p.file_name())
            .or_else(|| model_path.file_name())
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "yolo.onnx".to_string());

        Self {
            session,
            name: format!("YOLO ({display_name})"),
            backend,
            input_h,
            input_w,
            iou_threshold,
            input_buf: vec![0.0; 3 * input_h * input_w],
        }
    }
}

impl Detector for YoloOnnxDetector {
    fn name(&self) -> &str {
        &self.name
    }

    fn backend(&self) -> &str {
        &self.backend
    }

    fn detect(
        &mut self,
        rgba: &[u8],
        width: u32,
        height: u32,
        conf_threshold: f32,
        top_exclude_ratio: f32,
    ) -> Result<RawDetection> {
        let lb = letterbox_rgba_to_nchw(
            rgba,
            width as usize,
            height as usize,
            self.input_w,
            self.input_h,
            &mut self.input_buf,
        );

        let input_tensor = TensorRef::from_array_view((
            [1usize, 3, self.input_h, self.input_w],
            self.input_buf.as_slice(),
        ))?;

        let outputs = self.session.run(ort::inputs![input_tensor])?;
        let (shape, data) = outputs[0].try_extract_tensor::<f32>()?;
        let dims: &[i64] = shape;
        if dims.len() < 3 {
            return Err(anyhow!("YOLO 输出维度异常: {:?}", dims));
        }
        let channels = dims[1] as usize;
        let num_boxes = dims[2] as usize;

        Ok(parse_yolo_output(
            data,
            channels,
            num_boxes,
            lb,
            width as f32,
            height as f32,
            conf_threshold,
            self.iou_threshold,
            top_exclude_ratio,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_yolo_output_filters_top_hp_bar_and_nms() {
        // 3 boxes, 6 channels [cx, cy, w, h, p1, p2]
        // Box 0: P1 in top monster HP bar (y=30 on 640px -> excluded by 15% = 96px)
        // Box 1: True P1 at (300, 320), conf=0.88
        // Box 2: True P2 at (420, 360), conf=0.91
        let num_boxes = 3;
        let mut data = vec![0.0f32; 6 * num_boxes];
        // cx
        data[0] = 320.0;
        data[1] = 300.0;
        data[2] = 420.0;
        // cy
        data[num_boxes + 0] = 30.0;
        data[num_boxes + 1] = 320.0;
        data[num_boxes + 2] = 360.0;
        // w
        data[2 * num_boxes + 0] = 20.0;
        data[2 * num_boxes + 1] = 24.0;
        data[2 * num_boxes + 2] = 24.0;
        // h
        data[3 * num_boxes + 0] = 16.0;
        data[3 * num_boxes + 1] = 18.0;
        data[3 * num_boxes + 2] = 18.0;
        // p1 score
        data[4 * num_boxes + 0] = 0.99;
        data[4 * num_boxes + 1] = 0.88;
        data[4 * num_boxes + 2] = 0.05;
        // p2 score
        data[5 * num_boxes + 0] = 0.01;
        data[5 * num_boxes + 1] = 0.04;
        data[5 * num_boxes + 2] = 0.91;

        let lb = LetterboxInfo {
            scale: 1.0,
            pad_x: 0.0,
            pad_y: 0.0,
        };
        let det = parse_yolo_output(&data, 6, num_boxes, lb, 640.0, 640.0, 0.4, 0.45, 0.15);
        let (p1, c1) = det.p1.expect("p1");
        let (p2, c2) = det.p2.expect("p2");
        assert!((p1.x - 300.0).abs() < 1e-3 && (p1.y - 320.0).abs() < 1e-3);
        assert!((c1 - 0.88).abs() < 1e-3);
        assert!((p2.x - 420.0).abs() < 1e-3 && (p2.y - 360.0).abs() < 1e-3);
        assert!((c2 - 0.91).abs() < 1e-3);
    }
}
