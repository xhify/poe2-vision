use crate::state::Point2f;

/// Dynamic appearance patch ZNCC tracker for inter-frame player tracking.
///
/// Whenever the ONNX detector finds P1 or P2 with high confidence, we snapshot
/// a compact 24x24 appearance patch (Luma + R-B chroma contrast, which cleanly
/// separates golden P1 markers from cyan P2 markers). Between ONNX runs, this
/// tracks the target inside a 112x112 ROI around the predicted location in <0.5ms.
pub struct TemplatePatchTracker {
    patch_size: usize,
    search_radius: i32,
    /// Zero-mean normalized luma template
    tmpl_y: Vec<f32>,
    /// Zero-mean normalized (R - B) chroma template
    tmpl_rb: Vec<f32>,
    tmpl_y_norm: f32,
    tmpl_rb_norm: f32,
    valid: bool,
}

impl Default for TemplatePatchTracker {
    fn default() -> Self {
        Self::new(24, 52)
    }
}

impl TemplatePatchTracker {
    pub fn new(patch_size: usize, search_radius: i32) -> Self {
        let n = patch_size * patch_size;
        Self {
            patch_size,
            search_radius,
            tmpl_y: vec![0.0; n],
            tmpl_rb: vec![0.0; n],
            tmpl_y_norm: 0.0,
            tmpl_rb_norm: 0.0,
            valid: false,
        }
    }

    pub fn clear(&mut self) {
        self.valid = false;
    }

    pub fn is_valid(&self) -> bool {
        self.valid
    }

    /// Capture a fresh appearance template centered at `center`.
    pub fn update_template(&mut self, rgba: &[u8], width: u32, height: u32, center: Point2f) {
        let w = width as i32;
        let h = height as i32;
        let ps = self.patch_size as i32;
        let half = ps / 2;
        let x0 = center.x.round() as i32 - half;
        let y0 = center.y.round() as i32 - half;

        if x0 < 0 || y0 < 0 || x0 + ps > w || y0 + ps > h || rgba.len() < (w * h * 4) as usize {
            return;
        }

        let n = (ps * ps) as usize;
        let mut sum_y = 0.0f32;
        let mut sum_rb = 0.0f32;
        let mut idx = 0usize;

        for dy in 0..ps {
            let row = ((y0 + dy) * w) as usize;
            for dx in 0..ps {
                let off = (row + (x0 + dx) as usize) * 4;
                let r = rgba[off] as f32;
                let g = rgba[off + 1] as f32;
                let b = rgba[off + 2] as f32;
                let y = 0.299 * r + 0.587 * g + 0.114 * b;
                let rb = r - b;
                self.tmpl_y[idx] = y;
                self.tmpl_rb[idx] = rb;
                sum_y += y;
                sum_rb += rb;
                idx += 1;
            }
        }

        let mean_y = sum_y / n as f32;
        let mean_rb = sum_rb / n as f32;
        let mut norm_y = 0.0f32;
        let mut norm_rb = 0.0f32;

        for i in 0..n {
            let dy = self.tmpl_y[i] - mean_y;
            let drb = self.tmpl_rb[i] - mean_rb;
            self.tmpl_y[i] = dy;
            self.tmpl_rb[i] = drb;
            norm_y += dy * dy;
            norm_rb += drb * drb;
        }

        self.tmpl_y_norm = norm_y.sqrt();
        self.tmpl_rb_norm = norm_rb.sqrt();
        self.valid = self.tmpl_y_norm > 25.0;
    }

    /// Track the captured template inside a ROI around `predicted`.
    /// Returns `Some((pos, score))` if ZNCC score >= `min_score`.
    pub fn track(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
        predicted: Point2f,
        min_score: f32,
    ) -> Option<(Point2f, f32)> {
        if !self.valid {
            return None;
        }

        let w = width as i32;
        let h = height as i32;
        let ps = self.patch_size as i32;
        let half = ps / 2;
        let sr = self.search_radius;
        let px = predicted.x.round() as i32;
        let py = predicted.y.round() as i32;

        let min_x = (px - sr).max(half);
        let max_x = (px + sr).min(w - half - 1);
        let min_y = (py - sr).max(half);
        let max_y = (py + sr).min(h - half - 1);
        if min_x > max_x || min_y > max_y {
            return None;
        }

        // Precompute (Y, R-B) once for the entire ROI instead of converting RGB per candidate window.
        let roi_x0 = (min_x - half) as usize;
        let roi_y0 = (min_y - half) as usize;
        let roi_w = (max_x + half - (min_x - half) + 1) as usize;
        let roi_h = (max_y + half - (min_y - half) + 1) as usize;
        let mut roi_y = vec![0.0f32; roi_w * roi_h];
        let mut roi_rb = vec![0.0f32; roi_w * roi_h];
        let img_w = w as usize;
        for ry in 0..roi_h {
            let src_row = (roi_y0 + ry) * img_w + roi_x0;
            let dst_row = ry * roi_w;
            for rx in 0..roi_w {
                let off = (src_row + rx) * 4;
                let r = rgba[off] as f32;
                let g = rgba[off + 1] as f32;
                let b = rgba[off + 2] as f32;
                roi_y[dst_row + rx] = 0.299 * r + 0.587 * g + 0.114 * b;
                roi_rb[dst_row + rx] = r - b;
            }
        }

        // Stage 1: Coarse search (stride 2 in ROI, stride 2 in patch with exact ZNCC)
        let mut best_score = -1.0f32;
        let mut best_cx = px;
        let mut best_cy = py;

        let mut cy = min_y;
        while cy <= max_y {
            let ly = (cy - half) as usize - roi_y0;
            let mut cx = min_x;
            while cx <= max_x {
                let lx = (cx - half) as usize - roi_x0;
                let s = self.eval_zncc_roi(&roi_y, &roi_rb, roi_w, lx, ly, 2);
                if s > best_score {
                    best_score = s;
                    best_cx = cx;
                    best_cy = cy;
                }
                cx += 2;
            }
            cy += 2;
        }

        // Stage 2: Full-resolution refinement around coarse peak (±3 px)
        let c_cx = best_cx;
        let c_cy = best_cy;
        best_score = -1.0;
        for cy in (c_cy - 3).max(min_y)..=(c_cy + 3).min(max_y) {
            let ly = (cy - half) as usize - roi_y0;
            for cx in (c_cx - 3).max(min_x)..=(c_cx + 3).min(max_x) {
                let lx = (cx - half) as usize - roi_x0;
                let s = self.eval_zncc_roi(&roi_y, &roi_rb, roi_w, lx, ly, 1);
                if s > best_score {
                    best_score = s;
                    best_cx = cx;
                    best_cy = cy;
                }
            }
        }

        if best_score < min_score {
            return None;
        }

        // Sub-pixel quadratic interpolation
        let mut fx = best_cx as f32;
        let mut fy = best_cy as f32;
        let best_lx = (best_cx - half) as usize - roi_x0;
        let best_ly = (best_cy - half) as usize - roi_y0;
        if best_cx > min_x && best_cx < max_x {
            let l = self.eval_zncc_roi(&roi_y, &roi_rb, roi_w, best_lx - 1, best_ly, 1);
            let c = best_score;
            let r = self.eval_zncc_roi(&roi_y, &roi_rb, roi_w, best_lx + 1, best_ly, 1);
            let denom = 2.0 * (l - 2.0 * c + r);
            if denom.abs() > 1e-4 {
                fx += ((l - r) / denom).clamp(-0.5, 0.5);
            }
        }
        if best_cy > min_y && best_cy < max_y {
            let u = self.eval_zncc_roi(&roi_y, &roi_rb, roi_w, best_lx, best_ly - 1, 1);
            let c = best_score;
            let d = self.eval_zncc_roi(&roi_y, &roi_rb, roi_w, best_lx, best_ly + 1, 1);
            let denom = 2.0 * (u - 2.0 * c + d);
            if denom.abs() > 1e-4 {
                fy += ((u - d) / denom).clamp(-0.5, 0.5);
            }
        }

        Some((Point2f::new(fx, fy), best_score.clamp(0.0, 1.0)))
    }

    fn eval_zncc_roi(
        &self,
        roi_y: &[f32],
        roi_rb: &[f32],
        roi_w: usize,
        x0: usize,
        y0: usize,
        step: usize,
    ) -> f32 {
        let ps = self.patch_size;

        let mut sum_y = 0.0f32;
        let mut sum_y2 = 0.0f32;
        let mut sum_ty = 0.0f32;
        let mut sum_ty2 = 0.0f32;
        let mut dot_y = 0.0f32;

        let mut sum_rb = 0.0f32;
        let mut sum_rb2 = 0.0f32;
        let mut sum_trb = 0.0f32;
        let mut sum_trb2 = 0.0f32;
        let mut dot_rb = 0.0f32;

        let mut count = 0.0f32;
        let mut dy = 0;
        while dy < ps {
            let img_row = (y0 + dy) * roi_w + x0;
            let tmpl_row = dy * ps;
            let mut dx = 0;
            while dx < ps {
                let y = roi_y[img_row + dx];
                let rb = roi_rb[img_row + dx];
                let ty = self.tmpl_y[tmpl_row + dx];
                let trb = self.tmpl_rb[tmpl_row + dx];

                sum_y += y;
                sum_y2 += y * y;
                sum_ty += ty;
                sum_ty2 += ty * ty;
                dot_y += y * ty;

                sum_rb += rb;
                sum_rb2 += rb * rb;
                sum_trb += trb;
                sum_trb2 += trb * trb;
                dot_rb += rb * trb;

                count += 1.0;
                dx += step;
            }
            dy += step;
        }

        let inv_n = 1.0 / count;
        let var_y = (sum_y2 - sum_y * sum_y * inv_n).max(0.0);
        let var_ty = (sum_ty2 - sum_ty * sum_ty * inv_n).max(0.0);
        let denom_y = (var_y * var_ty).sqrt();
        if denom_y < 1e-3 {
            return -1.0;
        }
        let cov_y = dot_y - sum_y * sum_ty * inv_n;
        let ncc_y = cov_y / denom_y;

        if self.tmpl_rb_norm > 25.0 {
            let var_rb = (sum_rb2 - sum_rb * sum_rb * inv_n).max(0.0);
            let var_trb = (sum_trb2 - sum_trb * sum_trb * inv_n).max(0.0);
            let denom_rb = (var_rb * var_trb).sqrt();
            if denom_rb > 1e-3 {
                let cov_rb = dot_rb - sum_rb * sum_trb * inv_n;
                let ncc_rb = cov_rb / denom_rb;
                return 0.65 * ncc_y + 0.35 * ncc_rb;
            }
        }
        ncc_y
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn draw_marker_frame(w: usize, h: usize, cx: usize, cy: usize, color: [u8; 3]) -> Vec<u8> {
        let mut rgba = vec![24u8; w * h * 4];
        for i in (3..rgba.len()).step_by(4) {
            rgba[i] = 255;
        }
        // Draw dark outline + bright marker text-like glyph
        for dy in -6i32..=6 {
            for dx in -9i32..=9 {
                let x = (cx as i32 + dx).clamp(0, (w - 1) as i32) as usize;
                let y = (cy as i32 + dy).clamp(0, (h - 1) as i32) as usize;
                let off = (y * w + x) * 4;
                if dx.abs() <= 6 && dy.abs() <= 3 && ((dx + dy) % 2 == 0 || dy.abs() <= 1) {
                    rgba[off] = color[0];
                    rgba[off + 1] = color[1];
                    rgba[off + 2] = color[2];
                } else {
                    rgba[off] = 5;
                    rgba[off + 1] = 5;
                    rgba[off + 2] = 5;
                }
            }
        }
        rgba
    }

    #[test]
    fn tracks_moving_golden_marker_accurately() {
        let w = 320;
        let h = 240;
        let f0 = draw_marker_frame(w, h, 140, 120, [235, 200, 70]);
        let f1 = draw_marker_frame(w, h, 163, 108, [235, 200, 70]);

        let mut tracker = TemplatePatchTracker::default();
        tracker.update_template(&f0, w as u32, h as u32, Point2f::new(140.0, 120.0));
        assert!(tracker.is_valid());

        let (pos, score) = tracker
            .track(&f1, w as u32, h as u32, Point2f::new(145.0, 118.0), 0.55)
            .expect("should track");
        assert!(score > 0.90, "score={score}");
        assert!(
            pos.distance_to(Point2f::new(163.0, 108.0)) < 1.5,
            "pos={pos:?}"
        );
    }
}
