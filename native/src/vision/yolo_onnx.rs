use crate::config::ExecutionProviderChoice;
use crate::state::Point2f;
use crate::vision::{Detector, HudExclusionBounds, RawDetection};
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

#[cfg(feature = "tensorrt")]
fn resolve_trt_cache_dir() -> String {
    let dir = if Path::new("native/runtime").exists() {
        PathBuf::from("native/runtime/trt_cache")
    } else if Path::new("runtime").exists() {
        PathBuf::from("runtime/trt_cache")
    } else {
        std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.join("trt_cache")))
            .unwrap_or_else(|| PathBuf::from("trt_cache"))
    };
    let _ = std::fs::create_dir_all(&dir);
    dir.to_string_lossy().to_string()
}

fn try_create_session(
    model_path: &Path,
    ep_choice: ExecutionProviderChoice,
) -> Result<(Session, String)> {
    // Try TensorRT FP16 (with persistent disk engine/timing cache + CUDA fallback inside graph)
    #[cfg(feature = "tensorrt")]
    if matches!(
        ep_choice,
        ExecutionProviderChoice::Auto | ExecutionProviderChoice::TensorRt
    ) {
        let cache_dir = resolve_trt_cache_dir();
        let trt_ep = TensorRTExecutionProvider::default()
            .with_device_id(0)
            .with_fp16(true)
            .with_max_workspace_size(1 << 30)
            .with_engine_cache(true)
            .with_engine_cache_path(&cache_dir)
            .with_timing_cache(true)
            .with_timing_cache_path(&cache_dir)
            .with_builder_optimization_level(2)
            .build();

        let eps = {
            #[cfg(feature = "cuda")]
            {
                vec![trt_ep, CUDAExecutionProvider::default().with_device_id(0).build()]
            }
            #[cfg(not(feature = "cuda"))]
            {
                vec![trt_ep]
            }
        };

        match Session::builder()
            .and_then(|b| b.with_optimization_level(GraphOptimizationLevel::Level3))
            .and_then(|b| b.with_execution_providers(eps))
            .and_then(|b| b.commit_from_file(model_path))
        {
            Ok(sess) => return Ok((sess, "TensorRT-FP16".to_string())),
            Err(e) => tracing::warn!("TensorRT EP unavailable, falling back: {e}"),
        }
    }

    #[cfg(feature = "cuda")]
    if matches!(
        ep_choice,
        ExecutionProviderChoice::Auto | ExecutionProviderChoice::Cuda
    ) {
        match Session::builder()
            .and_then(|b| b.with_optimization_level(GraphOptimizationLevel::Level3))
            .and_then(|b| {
                b.with_execution_providers([CUDAExecutionProvider::default()
                    .with_device_id(0)
                    .build()])
            })
            .and_then(|b| b.commit_from_file(model_path))
        {
            Ok(sess) => return Ok((sess, "CUDA".to_string())),
            Err(e) => tracing::warn!("CUDA EP unavailable, falling back: {e}"),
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
///
/// Uses exact box-area averaging (matching OpenCV `INTER_AREA`) when downscaling to preserve
/// thin 1-2 px overhead `P1`/`P2` text strokes without aliasing, and bilinear when upscaling.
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

    let (r_plane, gb_planes) = out_nchw.split_at_mut(plane);
    let (g_plane, b_plane) = gb_planes.split_at_mut(plane);

    if new_w < src_w || new_h < src_h {
        // Exact area-box averaging (OpenCV INTER_AREA equivalent) for downscaling
        struct AxisSpan {
            start: usize,
            end: usize,
            w_first: f32,
            w_last: f32,
            inv_sum: f32,
        }

        let build_spans = |dst_len: usize, src_len: usize, inv_sc: f32| -> Vec<AxisSpan> {
            let mut spans = Vec::with_capacity(dst_len);
            for d in 0..dst_len {
                let f0 = (d as f32 * inv_sc).clamp(0.0, src_len as f32);
                let f1 = ((d + 1) as f32 * inv_sc).clamp(f0 + 1e-5, src_len as f32);
                let start = (f0.floor() as usize).min(src_len - 1);
                let end = ((f1.ceil() as usize).saturating_sub(1)).clamp(start, src_len - 1);
                let (w_first, w_last) = if start == end {
                    (f1 - f0, f1 - f0)
                } else {
                    ((start + 1) as f32 - f0, f1 - end as f32)
                };
                let sum = (f1 - f0).max(1e-5);
                spans.push(AxisSpan {
                    start,
                    end,
                    w_first,
                    w_last,
                    inv_sum: 1.0 / sum,
                });
            }
            spans
        };

        let x_spans = build_spans(new_w, src_w, inv_scale_x);
        let y_spans = build_spans(new_h, src_h, inv_scale_y);

        let process_rows = |y_offset: usize,
                            y_slice: &[AxisSpan],
                            r_out: &mut [f32],
                            g_out: &mut [f32],
                            b_out: &mut [f32]| {
            for (local_dy, ys) in y_slice.iter().enumerate() {
                let dst_row = local_dy * dst_w + pad_x;
                let _ = y_offset;
                for (dx, xs) in x_spans.iter().enumerate() {
                    let mut r_acc = 0.0f32;
                    let mut g_acc = 0.0f32;
                    let mut b_acc = 0.0f32;

                    for sy in ys.start..=ys.end {
                        let wy = if ys.start == ys.end || sy == ys.start {
                            ys.w_first
                        } else if sy == ys.end {
                            ys.w_last
                        } else {
                            1.0
                        };
                        let row_base = sy * src_w * 4;
                        let mut rx = 0.0f32;
                        let mut gx = 0.0f32;
                        let mut bx = 0.0f32;
                        for sx in xs.start..=xs.end {
                            let wx = if xs.start == xs.end || sx == xs.start {
                                xs.w_first
                            } else if sx == xs.end {
                                xs.w_last
                            } else {
                                1.0
                            };
                            let idx = row_base + sx * 4;
                            rx += rgba[idx] as f32 * wx;
                            gx += rgba[idx + 1] as f32 * wx;
                            bx += rgba[idx + 2] as f32 * wx;
                        }
                        r_acc += rx * wy;
                        g_acc += gx * wy;
                        b_acc += bx * wy;
                    }

                    let norm = xs.inv_sum * ys.inv_sum * inv_255;
                    let dst_idx = dst_row + dx;
                    r_out[dst_idx] = r_acc * norm;
                    g_out[dst_idx] = g_acc * norm;
                    b_out[dst_idx] = b_acc * norm;
                }
            }
        };

        let start_elem = pad_y * dst_w;
        let active_elems = new_h * dst_w;
        let r_active = &mut r_plane[start_elem..start_elem + active_elems];
        let g_active = &mut g_plane[start_elem..start_elem + active_elems];
        let b_active = &mut b_plane[start_elem..start_elem + active_elems];

        let num_threads = if new_h >= 64 && src_w * src_h >= 250_000 {
            std::thread::available_parallelism()
                .map(|n| n.get().clamp(2, 6))
                .unwrap_or(4)
        } else {
            1
        };

        if num_threads <= 1 {
            process_rows(0, &y_spans, r_active, g_active, b_active);
        } else {
            let chunk_rows = new_h.div_ceil(num_threads);
            let chunk_elems = chunk_rows * dst_w;
            std::thread::scope(|s| {
                for (t_idx, (((ys, rc), gc), bc)) in y_spans
                    .chunks(chunk_rows)
                    .zip(r_active.chunks_mut(chunk_elems))
                    .zip(g_active.chunks_mut(chunk_elems))
                    .zip(b_active.chunks_mut(chunk_elems))
                    .enumerate()
                {
                    let proc_ref = &process_rows;
                    s.spawn(move || {
                        proc_ref(t_idx * chunk_rows, ys, rc, gc, bc);
                    });
                }
            });
        }
    } else {
        // Bilinear path for upscaling or 1:1 frames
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
    parse_yolo_output_with_min_y(
        data,
        channels,
        num_boxes,
        lb,
        img_w,
        img_h,
        conf_threshold,
        iou_threshold,
        img_h * top_exclude_ratio,
    )
}

/// Parse YOLO11 output tensor using an explicit `min_y` pixel exclusion line (supports
/// letterbox-aware active-viewport top filtering).
#[allow(clippy::too_many_arguments)]
pub fn parse_yolo_output_with_min_y(
    data: &[f32],
    channels: usize,
    num_boxes: usize,
    lb: LetterboxInfo,
    img_w: f32,
    img_h: f32,
    conf_threshold: f32,
    iou_threshold: f32,
    min_y: f32,
) -> RawDetection {
    parse_yolo_output_with_exclusion(
        data,
        channels,
        num_boxes,
        lb,
        img_w,
        img_h,
        conf_threshold,
        iou_threshold,
        HudExclusionBounds {
            top_min_y: min_y,
            top_min_x: 0.0,
            top_max_x: 0.0,
            minimap_min_x: 0.0,
            minimap_max_y: 0.0,
        },
    )
}

/// Parse YOLO11 output tensor using full HUD exclusion bounds (top-center monster HP + minimap).
#[allow(clippy::too_many_arguments)]
pub fn parse_yolo_output_with_exclusion(
    data: &[f32],
    channels: usize,
    num_boxes: usize,
    lb: LetterboxInfo,
    img_w: f32,
    img_h: f32,
    conf_threshold: f32,
    iou_threshold: f32,
    exclusion: HudExclusionBounds,
) -> RawDetection {
    parse_yolo_output_with_exclusion_and_hints(
        data,
        channels,
        num_boxes,
        lb,
        img_w,
        img_h,
        conf_threshold,
        iou_threshold,
        exclusion,
        crate::vision::TrackHints::default(),
    )
}

/// Parse YOLO11 output tensor with HUD exclusion + continuous-track pass-through hints.
#[allow(clippy::too_many_arguments)]
pub fn parse_yolo_output_with_exclusion_and_hints(
    data: &[f32],
    channels: usize,
    num_boxes: usize,
    lb: LetterboxInfo,
    img_w: f32,
    img_h: f32,
    conf_threshold: f32,
    iou_threshold: f32,
    exclusion: HudExclusionBounds,
    hints: crate::vision::TrackHints,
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
        let hint = if b.cls_id == 0 { hints.p1 } else { hints.p2 };
        if exclusion.is_excluded_with_hint(cx, cy, hint) {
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

/// Detect whether a rank-3 YOLO ONNX output tensor uses the end-to-end NMS-free
/// `[1, max_det, 6]` layout (`[x1, y1, x2, y2, conf, cls_id]`, e.g. YOLO26 / YOLOv10)
/// rather than the standard channel-first `[1, 4+nc, num_boxes]` layout (YOLO11 / YOLOv8).
#[inline]
pub fn is_yolo_e2e_output_shape(dims: &[i64]) -> bool {
    dims.len() >= 3 && dims[2] == 6 && dims[1] != 6 && dims[1] > 0
}

/// Parse end-to-end NMS-free YOLO26 / YOLOv10 `[1, max_det, 6]` output tensor
/// (`[x1, y1, x2, y2, conf, cls_id]` in letterboxed input pixel coordinates)
/// into the highest-confidence non-excluded P1 and P2 centers.
#[allow(clippy::too_many_arguments)]
pub fn parse_yolo_e2e_output_with_exclusion(
    data: &[f32],
    num_dets: usize,
    lb: LetterboxInfo,
    img_w: f32,
    img_h: f32,
    conf_threshold: f32,
    exclusion: HudExclusionBounds,
) -> RawDetection {
    parse_yolo_e2e_output_with_exclusion_and_hints(
        data,
        num_dets,
        lb,
        img_w,
        img_h,
        conf_threshold,
        exclusion,
        crate::vision::TrackHints::default(),
    )
}

/// Parse end-to-end YOLO26 / YOLOv10 output tensor with HUD exclusion + continuous-track hints.
#[allow(clippy::too_many_arguments)]
pub fn parse_yolo_e2e_output_with_exclusion_and_hints(
    data: &[f32],
    num_dets: usize,
    lb: LetterboxInfo,
    img_w: f32,
    img_h: f32,
    conf_threshold: f32,
    exclusion: HudExclusionBounds,
    hints: crate::vision::TrackHints,
) -> RawDetection {
    if num_dets == 0 || data.len() < num_dets * 6 || lb.scale <= 0.0 {
        return RawDetection::default();
    }

    let mut result = RawDetection::default();
    for i in 0..num_dets {
        let base = i * 6;
        let conf = data[base + 4];
        if !conf.is_finite() || conf < conf_threshold {
            continue;
        }
        let cls_raw = data[base + 5];
        if !cls_raw.is_finite() {
            continue;
        }
        let cls_id = cls_raw.round() as isize;
        if cls_id != 0 && cls_id != 1 {
            continue;
        }

        let x1 = ((data[base] - lb.pad_x) / lb.scale).clamp(0.0, img_w);
        let y1 = ((data[base + 1] - lb.pad_y) / lb.scale).clamp(0.0, img_h);
        let x2 = ((data[base + 2] - lb.pad_x) / lb.scale).clamp(0.0, img_w);
        let y2 = ((data[base + 3] - lb.pad_y) / lb.scale).clamp(0.0, img_h);
        if x2 <= x1 || y2 <= y1 {
            continue;
        }

        let cx = (x1 + x2) * 0.5;
        let cy = (y1 + y2) * 0.5;
        let hint = if cls_id == 0 { hints.p1 } else { hints.p2 };
        if exclusion.is_excluded_with_hint(cx, cy, hint) {
            continue;
        }

        if cls_id == 0 {
            if result.p1.is_none_or(|(_, best)| conf > best) {
                result.p1 = Some((Point2f::new(cx, cy), conf));
            }
        } else if result.p2.is_none_or(|(_, best)| conf > best) {
            result.p2 = Some((Point2f::new(cx, cy), conf));
        }
    }

    result
}

/// Dispatch YOLO ONNX output tensor parsing automatically between:
/// - `[1, max_det, 6]` end-to-end NMS-free models (YOLO26 / YOLOv10)
/// - `[1, 4+nc, num_boxes]` channel-first models (YOLO11 / YOLOv8)
#[allow(clippy::too_many_arguments)]
pub fn parse_yolo_tensor_with_exclusion(
    data: &[f32],
    dims: &[i64],
    lb: LetterboxInfo,
    img_w: f32,
    img_h: f32,
    conf_threshold: f32,
    iou_threshold: f32,
    exclusion: HudExclusionBounds,
) -> Result<RawDetection> {
    parse_yolo_tensor_with_exclusion_and_hints(
        data,
        dims,
        lb,
        img_w,
        img_h,
        conf_threshold,
        iou_threshold,
        exclusion,
        crate::vision::TrackHints::default(),
    )
}

/// Dispatch YOLO ONNX output tensor parsing with continuous-track hints.
#[allow(clippy::too_many_arguments)]
pub fn parse_yolo_tensor_with_exclusion_and_hints(
    data: &[f32],
    dims: &[i64],
    lb: LetterboxInfo,
    img_w: f32,
    img_h: f32,
    conf_threshold: f32,
    iou_threshold: f32,
    exclusion: HudExclusionBounds,
    hints: crate::vision::TrackHints,
) -> Result<RawDetection> {
    if dims.len() < 3 {
        return Err(anyhow!("YOLO 输出维度异常: {:?}", dims));
    }
    if is_yolo_e2e_output_shape(dims) {
        return Ok(parse_yolo_e2e_output_with_exclusion_and_hints(
            data,
            dims[1] as usize,
            lb,
            img_w,
            img_h,
            conf_threshold,
            exclusion,
            hints,
        ));
    }
    let channels = dims[1] as usize;
    let num_boxes = dims[2] as usize;
    Ok(parse_yolo_output_with_exclusion_and_hints(
        data,
        channels,
        num_boxes,
        lb,
        img_w,
        img_h,
        conf_threshold,
        iou_threshold,
        exclusion,
        hints,
    ))
}

/// ONNX Runtime YOLOv11 / YOLOv11-P2 / YOLO26 detector.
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
        self.detect_with_hints(
            rgba,
            width,
            height,
            conf_threshold,
            top_exclude_ratio,
            crate::vision::TrackHints::default(),
        )
    }

    fn detect_with_hints(
        &mut self,
        rgba: &[u8],
        width: u32,
        height: u32,
        conf_threshold: f32,
        top_exclude_ratio: f32,
        hints: crate::vision::TrackHints,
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

        let exclusion = hints.exclusion_override.unwrap_or_else(|| {
            crate::vision::active_hud_exclusion(rgba, width, height, top_exclude_ratio)
        });

        parse_yolo_tensor_with_exclusion_and_hints(
            data,
            dims,
            lb,
            width as f32,
            height as f32,
            conf_threshold,
            self.iou_threshold,
            exclusion,
            hints,
        )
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

    #[test]
    fn letterboxed_top_exclusion_filters_active_top_monster_hp_bar() {
        // Simulated 1926x1448 frame with 180px top/bottom black bars -> active height 1088px.
        // Active top 15% excludes y < 180 + 163.2 = 343.2px (raw 15% would only be 217.2px).
        let num_boxes = 2;
        let mut data = vec![0.0f32; 6 * num_boxes];
        // Box 0: Monster HP bar icon inside active top 7% (y=260, high conf=0.98)
        data[0] = 600.0;
        data[num_boxes + 0] = 260.0;
        data[2 * num_boxes + 0] = 24.0;
        data[3 * num_boxes + 0] = 20.0;
        data[4 * num_boxes + 0] = 0.98;
        // Box 1: True P1 player at y=600 (conf=0.62)
        data[1] = 950.0;
        data[num_boxes + 1] = 600.0;
        data[2 * num_boxes + 1] = 24.0;
        data[3 * num_boxes + 1] = 20.0;
        data[4 * num_boxes + 1] = 0.62;

        let lb = LetterboxInfo {
            scale: 1.0,
            pad_x: 0.0,
            pad_y: 0.0,
        };
        let min_y = 180.0 + 1088.0 * 0.15;
        let det = parse_yolo_output_with_min_y(&data, 6, num_boxes, lb, 1926.0, 1448.0, 0.25, 0.45, min_y);
        let (p1, c1) = det.p1.expect("true p1 kept");
        assert!((p1.x - 950.0).abs() < 1e-3 && (p1.y - 600.0).abs() < 1e-3);
        assert!((c1 - 0.62).abs() < 1e-3);
    }

    #[test]
    fn minimap_top_right_hud_dot_is_excluded() {
        let num_boxes = 2;
        let mut data = vec![0.0f32; 6 * num_boxes];
        // Box 0: Top-right minimap cyan P2 dot at (x=88%, active_y=19% -> y=387 on 1926x1448 w/ 180px bars)
        data[0] = 1695.0;
        data[num_boxes + 0] = 387.0;
        data[2 * num_boxes + 0] = 20.0;
        data[3 * num_boxes + 0] = 20.0;
        data[5 * num_boxes + 0] = 0.75;
        // Box 1: Real P2 player in playable center
        data[1] = 800.0;
        data[num_boxes + 1] = 620.0;
        data[2 * num_boxes + 1] = 24.0;
        data[3 * num_boxes + 1] = 20.0;
        data[5 * num_boxes + 1] = 0.48;

        let lb = LetterboxInfo {
            scale: 1.0,
            pad_x: 0.0,
            pad_y: 0.0,
        };
        let excl = HudExclusionBounds {
            top_min_y: 180.0 + 1088.0 * 0.15,
            top_min_x: 1926.0 * 0.28,
            top_max_x: 1926.0 * 0.72,
            minimap_min_x: 1926.0 * 0.80,
            minimap_max_y: 180.0 + 1088.0 * 0.32,
        };
        let det = parse_yolo_output_with_exclusion(&data, 6, num_boxes, lb, 1926.0, 1448.0, 0.25, 0.45, excl);
        let (p2, c2) = det.p2.expect("true p2 kept");
        assert!((p2.x - 800.0).abs() < 1e-3 && (p2.y - 620.0).abs() < 1e-3);
        assert!((c2 - 0.48).abs() < 1e-3);
    }

    #[test]
    fn letterbox_area_downscale_preserves_thin_1px_stroke() {
        // 30x30 black image with a single bright 1px horizontal line at y=13 (non-center of 3x3 cell)
        let (sw, sh) = (30usize, 30usize);
        let mut rgba = vec![0u8; sw * sh * 4];
        for x in 0..sw {
            let idx = (13 * sw + x) * 4;
            rgba[idx] = 255;
            rgba[idx + 1] = 255;
            rgba[idx + 2] = 255;
            rgba[idx + 3] = 255;
        }
        let mut nchw = Vec::new();
        letterbox_rgba_to_nchw(&rgba, sw, sh, 10, 10, &mut nchw);
        // Output row 4 covers source rows [12, 13, 14] -> average should be ~1/3 (~0.333), never 0!
        let r_val = nchw[4 * 10 + 5];
        assert!(
            (r_val - 1.0 / 3.0).abs() < 0.02,
            "expected area average ~0.333, got {r_val}"
        );
    }

    #[test]
    fn detects_e2e_shape_and_parses_yolo26_end2end_output() {
        assert!(is_yolo_e2e_output_shape(&[1, 300, 6]));
        assert!(!is_yolo_e2e_output_shape(&[1, 6, 8400]));
        assert!(!is_yolo_e2e_output_shape(&[1, 6, 33600]));
        assert!(!is_yolo_e2e_output_shape(&[1, 84, 8400]));

        // Simulate YOLO26 [1, 300, 6] output with 4 populated rows in 960x960 letterbox space
        // Original frame: 1920x1080 -> scale=0.5, pad_x=0, pad_y=210
        let num_dets = 300usize;
        let mut data = vec![0.0f32; num_dets * 6];
        let set_row = |buf: &mut [f32], idx: usize, row: [f32; 6]| {
            buf[idx * 6..(idx + 1) * 6].copy_from_slice(&row);
        };
        // Row 0: Excluded top monster HP bar P1 (orig cy=80 -> lb_y = 40 + 210 = 250)
        set_row(&mut data, 0, [470.0, 245.0, 490.0, 255.0, 0.99, 0.0]);
        // Row 1: Excluded top-right minimap P2 (orig cx=1720 -> lb_x=860, orig cy=220 -> lb_y=320)
        set_row(&mut data, 1, [854.0, 314.0, 866.0, 326.0, 0.92, 1.0]);
        // Row 2: Real P1 at orig (900, 540) -> lb (450, 480)
        set_row(&mut data, 2, [444.0, 475.0, 456.0, 485.0, 0.87, 0.0]);
        // Row 3: Real P2 at orig (1100, 660) -> lb (550, 540), plus lower-conf duplicate
        set_row(&mut data, 3, [544.0, 535.0, 556.0, 545.0, 0.81, 1.0]);
        set_row(&mut data, 4, [540.0, 530.0, 560.0, 550.0, 0.65, 1.0]);

        let lb = LetterboxInfo {
            scale: 0.5,
            pad_x: 0.0,
            pad_y: 210.0,
        };
        let excl = HudExclusionBounds {
            top_min_y: 1080.0 * 0.15,
            top_min_x: 1920.0 * 0.28,
            top_max_x: 1920.0 * 0.72,
            minimap_min_x: 1920.0 * 0.80,
            minimap_max_y: 1080.0 * 0.32,
        };

        let det = parse_yolo_tensor_with_exclusion(
            &data,
            &[1, num_dets as i64, 6],
            lb,
            1920.0,
            1080.0,
            0.25,
            0.45,
            excl,
        )
        .expect("parse yolo26 e2e");

        let (p1, c1) = det.p1.expect("p1");
        let (p2, c2) = det.p2.expect("p2");
        assert!((p1.x - 900.0).abs() < 1e-2 && (p1.y - 540.0).abs() < 1e-2);
        assert!((c1 - 0.87).abs() < 1e-3);
        assert!((p2.x - 1100.0).abs() < 1e-2 && (p2.y - 660.0).abs() < 1e-2);
        assert!((c2 - 0.81).abs() < 1e-3);

        // When P1 is continuously tracked right below the top-center zone (hint at y=160),
        // Row 0 at orig (960, 80) is allowed through instead of losing track on vertical movement!
        let det_tracked = parse_yolo_tensor_with_exclusion_and_hints(
            &data,
            &[1, num_dets as i64, 6],
            lb,
            1920.0,
            1080.0,
            0.25,
            0.45,
            excl,
            crate::vision::TrackHints {
                p1: Some(Point2f::new(960.0, 160.0)),
                p2: None,
                exclusion_override: None,
            },
        )
        .expect("parse yolo26 tracked");
        let (p1_top, _) = det_tracked.p1.expect("continuous top p1 allowed");
        assert!((p1_top.x - 960.0).abs() < 1e-2 && (p1_top.y - 80.0).abs() < 1e-2);
    }
}
