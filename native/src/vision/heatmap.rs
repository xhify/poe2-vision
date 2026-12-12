use crate::config::ExecutionProviderChoice;
use crate::state::Point2f;
use crate::vision::yolo_onnx::{LetterboxInfo, build_ort_session, letterbox_rgba_to_nchw};
use crate::vision::{Detector, RawDetection};
use anyhow::{Result, anyhow};
use ort::session::Session;
use ort::value::TensorRef;
use std::path::Path;

/// 2-Channel Keypoint Heatmap ONNX Detector (`[1, 2, hm_h, hm_w]`).
///
/// Designed as the drop-in next-generation replacement for box-based YOLO:
/// - Channel 0 = P1 spatial probability heatmap
/// - Channel 1 = P2 spatial probability heatmap
/// - No anchor decoding or NMS; extracts sub-pixel peak via 3x3 local soft-argmax.
pub struct HeatmapOnnxDetector {
    session: Session,
    name: String,
    backend: String,
    input_h: usize,
    input_w: usize,
    hm_h: usize,
    hm_w: usize,
    input_buf: Vec<f32>,
}

impl HeatmapOnnxDetector {
    pub fn load(model_path: &Path, ep_choice: ExecutionProviderChoice) -> Result<Self> {
        let (session, backend, input_h, input_w, out_dims) =
            build_ort_session(model_path, ep_choice)?;
        let hm_h = out_dims.get(2).copied().filter(|&v| v > 0).unwrap_or(input_h / 4);
        let hm_w = out_dims.get(3).copied().filter(|&v| v > 0).unwrap_or(input_w / 4);
        Ok(Self::from_session(
            session, model_path, backend, input_h, input_w, hm_h, hm_w,
        ))
    }

    pub fn from_session(
        session: Session,
        model_path: &Path,
        backend: String,
        input_h: usize,
        input_w: usize,
        hm_h: usize,
        hm_w: usize,
    ) -> Self {
        let fname = model_path
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "heatmap.onnx".to_string());
        Self {
            session,
            name: format!("Heatmap ({fname})"),
            backend,
            input_h,
            input_w,
            hm_h: hm_h.max(1),
            hm_w: hm_w.max(1),
            input_buf: vec![0.0; 3 * input_h * input_w],
        }
    }
}

/// Extract sub-pixel peak `(Point2f, confidence)` from a single 2D heatmap channel.
pub fn extract_heatmap_peak(
    channel: &[f32],
    hm_w: usize,
    hm_h: usize,
    input_w: usize,
    input_h: usize,
    lb: LetterboxInfo,
    img_w: f32,
    img_h: f32,
    conf_threshold: f32,
    top_exclude_ratio: f32,
) -> Option<(Point2f, f32)> {
    extract_heatmap_peak_with_min_y(
        channel,
        hm_w,
        hm_h,
        input_w,
        input_h,
        lb,
        img_w,
        img_h,
        conf_threshold,
        img_h * top_exclude_ratio,
    )
}

/// Extract sub-pixel peak using an explicit `min_orig_y` pixel exclusion line.
#[allow(clippy::too_many_arguments)]
pub fn extract_heatmap_peak_with_min_y(
    channel: &[f32],
    hm_w: usize,
    hm_h: usize,
    input_w: usize,
    input_h: usize,
    lb: LetterboxInfo,
    img_w: f32,
    img_h: f32,
    conf_threshold: f32,
    min_orig_y: f32,
) -> Option<(Point2f, f32)> {
    if hm_w == 0 || hm_h == 0 || channel.len() < hm_w * hm_h {
        return None;
    }

    // Detect if output is raw logits (contains values < -0.01 or > 1.01) -> apply sigmoid
    let needs_sigmoid = channel.iter().any(|&v| v < -0.05 || v > 1.05);
    let to_prob = |v: f32| -> f32 {
        if needs_sigmoid {
            1.0 / (1.0 + (-v).exp())
        } else {
            v
        }
    };

    // Map top exclusion line into heatmap Y coordinates
    let exclude_in_y = min_orig_y * lb.scale + lb.pad_y;
    let min_hm_y = ((exclude_in_y / input_h as f32) * hm_h as f32).ceil().max(0.0) as usize;

    let mut best_val = f32::NEG_INFINITY;
    let mut best_x = 0usize;
    let mut best_y = 0usize;

    for y in min_hm_y..hm_h {
        let row = y * hm_w;
        for x in 0..hm_w {
            let v = to_prob(channel[row + x]);
            if v > best_val {
                best_val = v;
                best_x = x;
                best_y = y;
            }
        }
    }

    if best_val < conf_threshold {
        return None;
    }

    // 3x3 local weighted centroid around peak for sub-pixel precision
    let mut w_sum = 0.0f32;
    let mut x_sum = 0.0f32;
    let mut y_sum = 0.0f32;
    let x0 = best_x.saturating_sub(1);
    let x1 = (best_x + 1).min(hm_w - 1);
    let y0 = best_y.saturating_sub(1).max(min_hm_y);
    let y1 = (best_y + 1).min(hm_h - 1);

    for y in y0..=y1 {
        let row = y * hm_w;
        for x in x0..=x1 {
            let p = to_prob(channel[row + x]).max(0.0);
            w_sum += p;
            x_sum += p * (x as f32 + 0.5);
            y_sum += p * (y as f32 + 0.5);
        }
    }

    let hm_cx = if w_sum > 1e-6 {
        x_sum / w_sum
    } else {
        best_x as f32 + 0.5
    };
    let hm_cy = if w_sum > 1e-6 {
        y_sum / w_sum
    } else {
        best_y as f32 + 0.5
    };

    let in_x = hm_cx * (input_w as f32 / hm_w as f32);
    let in_y = hm_cy * (input_h as f32 / hm_h as f32);
    let orig_x = ((in_x - lb.pad_x) / lb.scale).clamp(0.0, img_w);
    let orig_y = ((in_y - lb.pad_y) / lb.scale).clamp(0.0, img_h);

    Some((Point2f::new(orig_x, orig_y), best_val.clamp(0.0, 1.0)))
}

impl Detector for HeatmapOnnxDetector {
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
        if dims.len() != 4 || dims[1] < 2 {
            return Err(anyhow!("Heatmap 输出维度应为 [1, 2, H, W]，实际为 {:?}", dims));
        }

        let hm_h = dims[2] as usize;
        let hm_w = dims[3] as usize;
        self.hm_h = hm_h;
        self.hm_w = hm_w;

        let min_y = crate::vision::active_top_exclude_y(rgba, width, height, top_exclude_ratio);
        let stride = hm_h * hm_w;
        let p1 = extract_heatmap_peak_with_min_y(
            &data[0..stride],
            hm_w,
            hm_h,
            self.input_w,
            self.input_h,
            lb,
            width as f32,
            height as f32,
            conf_threshold,
            min_y,
        );
        let p2 = extract_heatmap_peak_with_min_y(
            &data[stride..2 * stride],
            hm_w,
            hm_h,
            self.input_w,
            self.input_h,
            lb,
            width as f32,
            height as f32,
            conf_threshold,
            min_y,
        );

        Ok(RawDetection { p1, p2 })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_subpixel_gaussian_peak() {
        let hm_w = 160;
        let hm_h = 160;
        let mut ch = vec![0.0f32; hm_w * hm_h];
        let true_x = 84.3f32;
        let true_y = 92.7f32;
        for y in 0..hm_h {
            for x in 0..hm_w {
                let dx = (x as f32 + 0.5) - true_x;
                let dy = (y as f32 + 0.5) - true_y;
                ch[y * hm_w + x] = (-(dx * dx + dy * dy) / (2.0 * 2.5 * 2.5)).exp();
            }
        }
        let lb = LetterboxInfo {
            scale: 1.0,
            pad_x: 0.0,
            pad_y: 0.0,
        };
        let (pt, conf) =
            extract_heatmap_peak(&ch, hm_w, hm_h, 640, 640, lb, 640.0, 640.0, 0.4, 0.15)
                .expect("peak");
        assert!(conf > 0.95);
        assert!((pt.x - true_x * 4.0).abs() < 2.0, "pt.x={}", pt.x);
        assert!((pt.y - true_y * 4.0).abs() < 2.0, "pt.y={}", pt.y);
    }
}
