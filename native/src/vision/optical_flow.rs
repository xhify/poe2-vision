use crate::state::Point2f;

/// Fast downsampled multi-patch visual odometry for estimating PoE2 camera pan.
///
/// Computes the median background displacement `(dx, dy)` in full-resolution
/// pixels from frame `t-1` to frame `t`: if a static ground rock moves from
/// `(x, y)` to `(x + dx, y + dy)`, then `estimate()` returns `(dx, dy)`.
///
/// Why median over a 5x3 grid?
/// - Rejects moving monsters, spell effects, and players as outliers.
/// - Runs on 4x downsampled luma (~0.3–0.6 ms/frame in release builds).
pub struct OpticalFlowOdometry {
    prev_luma: Vec<u8>,
    prev_w: usize,
    prev_h: usize,
    curr_luma: Vec<u8>,
    downsample: usize,
    search_radius: i32,
    patch_half: i32,
}

impl Default for OpticalFlowOdometry {
    fn default() -> Self {
        Self::new()
    }
}

impl OpticalFlowOdometry {
    pub fn new() -> Self {
        Self {
            prev_luma: Vec::new(),
            prev_w: 0,
            prev_h: 0,
            curr_luma: Vec::new(),
            downsample: 4,
            search_radius: 14, // 14 * 4 = ±56 px/frame max camera shift
            patch_half: 6,     // 13x13 downsampled patch = 52x52 full-res block
        }
    }

    pub fn reset(&mut self) {
        self.prev_luma.clear();
        self.prev_w = 0;
        self.prev_h = 0;
    }

    /// Estimate background screen shift `(dx, dy)` in full-resolution pixels.
    /// `exclude_points` (e.g. P1/P2 positions) prevents foreground player motion
    /// from biasing the background grid.
    pub fn estimate(
        &mut self,
        rgba: &[u8],
        width: u32,
        height: u32,
        exclude_points: &[Point2f],
    ) -> Point2f {
        let w = width as usize;
        let h = height as usize;
        let ds = self.downsample;
        let dw = w / ds;
        let dh = h / ds;
        if dw < 48 || dh < 48 || rgba.len() < w * h * 4 {
            return Point2f::ZERO;
        }

        // Anti-aliased 2x2 box-averaged downsample -> smooths floor texture aliasing for
        // much lower sub-pixel parabolic refinement jitter during slow camera pans.
        self.curr_luma.resize(dw * dh, 0);
        for dy in 0..dh {
            let sy0 = dy * ds;
            let sy1 = (sy0 + 1).min(h - 1);
            let row0 = sy0 * w * 4;
            let row1 = sy1 * w * 4;
            let dst_row = dy * dw;
            for dx in 0..dw {
                let sx0 = dx * ds;
                let sx1 = (sx0 + 1).min(w - 1);
                let o00 = row0 + sx0 * 4;
                let o01 = row0 + sx1 * 4;
                let o10 = row1 + sx0 * 4;
                let o11 = row1 + sx1 * 4;
                let r = rgba[o00] as u32 + rgba[o01] as u32 + rgba[o10] as u32 + rgba[o11] as u32;
                let g = rgba[o00 + 1] as u32
                    + rgba[o01 + 1] as u32
                    + rgba[o10 + 1] as u32
                    + rgba[o11 + 1] as u32;
                let b = rgba[o00 + 2] as u32
                    + rgba[o01 + 2] as u32
                    + rgba[o10 + 2] as u32
                    + rgba[o11 + 2] as u32;
                self.curr_luma[dst_row + dx] = ((77 * r + 150 * g + 29 * b) >> 10) as u8;
            }
        }

        if self.prev_w != dw || self.prev_h != dh || self.prev_luma.len() != dw * dh {
            std::mem::swap(&mut self.prev_luma, &mut self.curr_luma);
            self.prev_w = dw;
            self.prev_h = dh;
            return Point2f::ZERO;
        }

        // Safe gameplay band (excludes monster HP bar at top, chat/skills/minimap at bottom)
        let cols = 5usize;
        let rows = 3usize;
        let margin = (self.search_radius + self.patch_half + 2) as usize;
        let x_start = ((dw as f32) * 0.16).max(margin as f32) as usize;
        let x_end = ((dw as f32) * 0.84).min((dw.saturating_sub(margin)) as f32) as usize;
        let y_start = ((dh as f32) * 0.18).max(margin as f32) as usize;
        let y_end = ((dh as f32) * 0.70).min((dh.saturating_sub(margin)) as f32) as usize;

        if x_end <= x_start + 4 || y_end <= y_start + 4 {
            std::mem::swap(&mut self.prev_luma, &mut self.curr_luma);
            return Point2f::ZERO;
        }

        let mut dxs = Vec::with_capacity(cols * rows);
        let mut dys = Vec::with_capacity(cols * rows);

        for r in 0..rows {
            let py = y_start + (y_end - y_start) * r / (rows - 1).max(1);
            for c in 0..cols {
                let px = x_start + (x_end - x_start) * c / (cols - 1).max(1);

                // Skip patches too close to P1/P2
                let full_p = Point2f::new((px * ds) as f32, (py * ds) as f32);
                if exclude_points.iter().any(|ep| ep.distance_to(full_p) < 110.0) {
                    continue;
                }

                // Skip textureless flat patches (low contrast)
                if !self.has_sufficient_texture(px as i32, py as i32, dw) {
                    continue;
                }

                if let Some((mdx, mdy)) = self.match_patch(px as i32, py as i32, dw) {
                    dxs.push(mdx);
                    dys.push(mdy);
                }
            }
        }

        std::mem::swap(&mut self.prev_luma, &mut self.curr_luma);

        if dxs.len() < 3 {
            return Point2f::ZERO;
        }

        dxs.sort_by(|a, b| a.total_cmp(b));
        dys.sort_by(|a, b| a.total_cmp(b));
        // Interquartile trimmed mean: keeps median outlier immunity against monsters/spells
        // while averaging inlier sub-pixel estimates to suppress quantization drift.
        let trimmed_mean = |vals: &[f32]| -> f32 {
            let n = vals.len();
            let lo = n / 4;
            let hi = n.saturating_sub(lo).max(lo + 1);
            let sum: f32 = vals[lo..hi].iter().sum();
            sum / (hi - lo) as f32
        };
        Point2f::new(
            trimmed_mean(&dxs) * ds as f32,
            trimmed_mean(&dys) * ds as f32,
        )
    }

    fn has_sufficient_texture(&self, cx: i32, cy: i32, dw: usize) -> bool {
        let mut min_v = 255u8;
        let mut max_v = 0u8;
        let r = self.patch_half;
        let mut y = cy - r;
        while y <= cy + r {
            let row = (y as usize) * dw;
            let mut x = cx - r;
            while x <= cx + r {
                let v = self.prev_luma[row + x as usize];
                min_v = min_v.min(v);
                max_v = max_v.max(v);
                x += 2;
            }
            y += 2;
        }
        (max_v - min_v) >= 18
    }

    fn match_patch(&self, cx: i32, cy: i32, dw: usize) -> Option<(f32, f32)> {
        let sr = self.search_radius;
        let mut best_sad = u32::MAX;
        let mut best_dx = 0i32;
        let mut best_dy = 0i32;

        // Coarse search (step 2)
        let mut dy = -sr;
        while dy <= sr {
            let mut dx = -sr;
            while dx <= sr {
                let sad = self.patch_sad(cx, cy, cx + dx, cy + dy, dw, 2);
                if sad < best_sad {
                    best_sad = sad;
                    best_dx = dx;
                    best_dy = dy;
                }
                dx += 2;
            }
            dy += 2;
        }

        // Fine search around coarse winner (step 1 in ±2)
        let c_dx = best_dx;
        let c_dy = best_dy;
        best_sad = u32::MAX;
        for dy in (c_dy - 2).max(-sr)..=(c_dy + 2).min(sr) {
            for dx in (c_dx - 2).max(-sr)..=(c_dx + 2).min(sr) {
                let sad = self.patch_sad(cx, cy, cx + dx, cy + dy, dw, 1);
                if sad < best_sad {
                    best_sad = sad;
                    best_dx = dx;
                    best_dy = dy;
                }
            }
        }

        // Reject poor matches (avg abs diff > 28/255)
        let side = (self.patch_half * 2 + 1) as u32;
        if best_sad > side * side * 28 {
            return None;
        }

        // Parabolic sub-pixel refinement in downsampled space
        let mut rx = best_dx as f32;
        let mut ry = best_dy as f32;
        if best_dx > -sr && best_dx < sr {
            let l = self.patch_sad(cx, cy, cx + best_dx - 1, cy + best_dy, dw, 1) as f32;
            let c = best_sad as f32;
            let r = self.patch_sad(cx, cy, cx + best_dx + 1, cy + best_dy, dw, 1) as f32;
            let denom = 2.0 * (l - 2.0 * c + r);
            if denom.abs() > 1e-3 {
                rx += ((l - r) / denom).clamp(-0.5, 0.5);
            }
        }
        if best_dy > -sr && best_dy < sr {
            let u = self.patch_sad(cx, cy, cx + best_dx, cy + best_dy - 1, dw, 1) as f32;
            let c = best_sad as f32;
            let d = self.patch_sad(cx, cy, cx + best_dx, cy + best_dy + 1, dw, 1) as f32;
            let denom = 2.0 * (u - 2.0 * c + d);
            if denom.abs() > 1e-3 {
                ry += ((u - d) / denom).clamp(-0.5, 0.5);
            }
        }

        Some((rx, ry))
    }

    #[inline]
    fn patch_sad(&self, x0: i32, y0: i32, x1: i32, y1: i32, dw: usize, step: i32) -> u32 {
        let r = self.patch_half;
        let mut sum = 0u32;
        let mut oy = -r;
        while oy <= r {
            let row0 = ((y0 + oy) as usize) * dw;
            let row1 = ((y1 + oy) as usize) * dw;
            let mut ox = -r;
            while ox <= r {
                let a = self.prev_luma[row0 + (x0 + ox) as usize];
                let b = self.curr_luma[row1 + (x1 + ox) as usize];
                sum += a.abs_diff(b) as u32;
                ox += step;
            }
            oy += step;
        }
        sum
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hash2d(gx: i32, gy: i32) -> f32 {
        let mut h = (gx.wrapping_mul(374761393)).wrapping_add(gy.wrapping_mul(668265263)) as u32;
        h = (h ^ (h >> 13)).wrapping_mul(1274126177);
        h ^= h >> 16;
        (h & 0xFF) as f32
    }

    fn value_noise(x: f32, y: f32, cell: f32) -> f32 {
        let fx = (x / cell).floor();
        let fy = (y / cell).floor();
        let tx = x / cell - fx;
        let ty = y / cell - fy;
        let gx = fx as i32;
        let gy = fy as i32;
        let v00 = hash2d(gx, gy);
        let v10 = hash2d(gx + 1, gy);
        let v01 = hash2d(gx, gy + 1);
        let v11 = hash2d(gx + 1, gy + 1);
        let top = v00 + (v10 - v00) * tx;
        let bot = v01 + (v11 - v01) * tx;
        top + (bot - top) * ty
    }

    fn synthetic_textured_rgba(w: usize, h: usize, shift_x: i32, shift_y: i32) -> Vec<u8> {
        let mut buf = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let wx = (x as i32 - shift_x) as f32;
                let wy = (y as i32 - shift_y) as f32;
                let v = (0.65 * value_noise(wx, wy, 20.0) + 0.35 * value_noise(wx, wy, 9.0))
                    .clamp(0.0, 255.0) as u8;
                let idx = (y * w + x) * 4;
                buf[idx] = v;
                buf[idx + 1] = v;
                buf[idx + 2] = v;
                buf[idx + 3] = 255;
            }
        }
        buf
    }

    #[test]
    fn recovers_synthetic_camera_pan() {
        let w = 640usize;
        let h = 480usize;
        let f0 = synthetic_textured_rgba(w, h, 0, 0);
        let f1 = synthetic_textured_rgba(w, h, 16, -12);

        let mut odom = OpticalFlowOdometry::new();
        let d0 = odom.estimate(&f0, w as u32, h as u32, &[]);
        assert_eq!(d0, Point2f::ZERO);

        let d1 = odom.estimate(&f1, w as u32, h as u32, &[]);
        assert!((d1.x - 16.0).abs() <= 2.5, "got dx={}", d1.x);
        assert!((d1.y - (-12.0)).abs() <= 2.5, "got dy={}", d1.y);
    }
}
