use crate::state::Point2f;

/// Variable-dt 4D constant-velocity Kalman Filter (`[px, py, vx, vy]`).
///
/// Unlike a fixed-frame-step Kalman filter, this updates `F(dt)` and `Q(dt)`
/// using real elapsed seconds `dt`, making predictions and velocity estimates
/// accurate even when detection intervals fluctuate (e.g. 16ms vs 60ms).
#[derive(Debug, Clone)]
pub struct KalmanTracker {
    /// State vector: [px, py, vx, vy] (px and px/sec)
    x: [f32; 4],
    /// Error covariance matrix 4x4 (row-major)
    p: [[f32; 4]; 4],
    /// Acceleration process noise spectral density (px^2 / s^4)
    accel_var: f32,
    /// Measurement variance (px^2)
    meas_var: f32,
    /// Maximum coast time without measurements (seconds)
    pub max_coast_sec: f32,
    /// Velocity magnitude clamp (px/sec) to prevent spikes on noisy detections
    pub max_speed: f32,
    /// Single-frame outlier rejection threshold (px); large jumps need confirmation
    pub jump_gate_px: f32,

    initialized: bool,
    time_without_meas: f32,
    pending_jump: Option<Point2f>,
}

impl Default for KalmanTracker {
    fn default() -> Self {
        Self::new(16_000.0, 25.0)
    }
}

impl KalmanTracker {
    pub fn new(accel_var: f32, meas_var: f32) -> Self {
        Self {
            x: [0.0; 4],
            p: Self::identity_scaled(100.0),
            accel_var,
            meas_var,
            max_coast_sec: 0.65,
            max_speed: 2400.0,
            jump_gate_px: 260.0,
            initialized: false,
            time_without_meas: 0.0,
            pending_jump: None,
        }
    }

    pub fn reset(&mut self) {
        self.initialized = false;
        self.time_without_meas = 0.0;
        self.pending_jump = None;
        self.x = [0.0; 4];
        self.p = Self::identity_scaled(100.0);
    }

    pub fn is_tracking(&self) -> bool {
        self.initialized && self.time_without_meas <= self.max_coast_sec
    }

    pub fn position(&self) -> Option<Point2f> {
        if self.is_tracking() {
            Some(Point2f::new(self.x[0], self.x[1]))
        } else {
            None
        }
    }

    pub fn velocity(&self) -> Point2f {
        if self.is_tracking() {
            Point2f::new(self.x[2], self.x[3])
        } else {
            Point2f::ZERO
        }
    }

    /// Shift tracked coordinates when camera pans by `cam_delta` (screen motion of background).
    /// Note: if world shifts by `(dx, dy)` in screen coordinates, stationary points move by `(dx, dy)`.
    pub fn compensate_camera(&mut self, world_screen_shift: Point2f) {
        if self.initialized {
            self.x[0] += world_screen_shift.x;
            self.x[1] += world_screen_shift.y;
        }
    }

    /// Predict forward by `dt_sec` without mutating internal state (used by 250Hz control thread).
    pub fn predict_at(&self, dt_sec: f32) -> Option<Point2f> {
        if !self.is_tracking() {
            return None;
        }
        let dt = dt_sec.clamp(0.0, 0.25);
        Some(Point2f::new(
            self.x[0] + self.x[2] * dt,
            self.x[1] + self.x[3] * dt,
        ))
    }

    /// Update tracker with an optional measurement after `dt_sec` elapsed since previous update.
    /// `measurement_scale`: 1.0 for high-confidence ONNX, >1.0 (e.g. 2.5) for lower-trust NCC track.
    pub fn update(
        &mut self,
        measurement: Option<Point2f>,
        dt_sec: f32,
        measurement_var_scale: f32,
    ) -> Option<Point2f> {
        let dt = dt_sec.clamp(0.001, 0.25);

        match measurement {
            Some(meas) => {
                if !self.initialized {
                    self.x = [meas.x, meas.y, 0.0, 0.0];
                    self.p = [
                        [self.meas_var, 0.0, 0.0, 0.0],
                        [0.0, self.meas_var, 0.0, 0.0],
                        [0.0, 0.0, 40_000.0, 0.0],
                        [0.0, 0.0, 0.0, 40_000.0],
                    ];
                    self.initialized = true;
                    self.time_without_meas = 0.0;
                    self.pending_jump = None;
                    return Some(meas);
                }

                // Step 1: Predict
                self.predict_step(dt);

                // Step 2: Outlier jump protection (requires 2 consecutive consistent detections for teleports)
                let pred = Point2f::new(self.x[0], self.x[1]);
                let jump = pred.distance_to(meas);
                if jump > self.jump_gate_px && self.time_without_meas < 0.15 {
                    if let Some(prev_jump) = self.pending_jump {
                        if prev_jump.distance_to(meas) < self.jump_gate_px * 0.6 {
                            // Confirmed teleport / re-acquisition
                            self.x = [meas.x, meas.y, 0.0, 0.0];
                            self.p = Self::identity_scaled(100.0);
                            self.time_without_meas = 0.0;
                            self.pending_jump = None;
                            return Some(meas);
                        }
                    }
                    // Hold first outlier, coast for 1 frame while waiting for confirmation
                    self.pending_jump = Some(meas);
                    self.time_without_meas += dt;
                    return self.position();
                }
                self.pending_jump = None;

                // Step 3: Correct (Kalman gain K = P * H^T * (H * P * H^T + R)^-1)
                let r = self.meas_var * measurement_var_scale.max(0.25);
                let s00 = self.p[0][0] + r;
                let s01 = self.p[0][1];
                let s10 = self.p[1][0];
                let s11 = self.p[1][1] + r;
                let det = s00 * s11 - s01 * s10;
                if det.abs() < 1e-6 {
                    self.x[0] = meas.x;
                    self.x[1] = meas.y;
                    self.time_without_meas = 0.0;
                    return Some(meas);
                }
                let inv_det = 1.0 / det;
                let si00 = s11 * inv_det;
                let si01 = -s01 * inv_det;
                let si10 = -s10 * inv_det;
                let si11 = s00 * inv_det;

                // K is 4x2
                let mut k = [[0.0f32; 2]; 4];
                for i in 0..4 {
                    k[i][0] = self.p[i][0] * si00 + self.p[i][1] * si10;
                    k[i][1] = self.p[i][0] * si01 + self.p[i][1] * si11;
                }

                let y0 = meas.x - self.x[0];
                let y1 = meas.y - self.x[1];
                for i in 0..4 {
                    self.x[i] += k[i][0] * y0 + k[i][1] * y1;
                }

                // Clamp velocity magnitude
                let speed = (self.x[2] * self.x[2] + self.x[3] * self.x[3]).sqrt();
                if speed > self.max_speed {
                    let s = self.max_speed / speed;
                    self.x[2] *= s;
                    self.x[3] *= s;
                }

                // P = (I - K*H) * P
                let old_p = self.p;
                for i in 0..4 {
                    for j in 0..4 {
                        self.p[i][j] = old_p[i][j] - (k[i][0] * old_p[0][j] + k[i][1] * old_p[1][j]);
                    }
                }

                self.time_without_meas = 0.0;
                Some(Point2f::new(self.x[0], self.x[1]))
            }
            None => {
                if !self.initialized {
                    return None;
                }
                self.time_without_meas += dt;
                if self.time_without_meas > self.max_coast_sec {
                    return None;
                }
                self.predict_step(dt);
                // Mild velocity damping while coasting so target doesn't fly off screen
                let damp = (-2.5 * dt).exp();
                self.x[2] *= damp;
                self.x[3] *= damp;
                Some(Point2f::new(self.x[0], self.x[1]))
            }
        }
    }

    fn predict_step(&mut self, dt: f32) {
        // x = F * x
        self.x[0] += self.x[2] * dt;
        self.x[1] += self.x[3] * dt;

        // F * P * F^T + Q(dt)
        let f = [
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let fp = mat4_mul(&f, &self.p);
        let ft = mat4_transpose(&f);
        let mut next_p = mat4_mul(&fp, &ft);

        let dt2 = dt * dt;
        let dt3 = dt2 * dt * 0.5;
        let dt4 = dt2 * dt2 * 0.25;
        let q = self.accel_var;

        next_p[0][0] += dt4 * q;
        next_p[0][2] += dt3 * q;
        next_p[2][0] += dt3 * q;
        next_p[2][2] += dt2 * q;

        next_p[1][1] += dt4 * q;
        next_p[1][3] += dt3 * q;
        next_p[3][1] += dt3 * q;
        next_p[3][3] += dt2 * q;

        self.p = next_p;
    }

    fn identity_scaled(scale: f32) -> [[f32; 4]; 4] {
        [
            [scale, 0.0, 0.0, 0.0],
            [0.0, scale, 0.0, 0.0],
            [0.0, 0.0, scale, 0.0],
            [0.0, 0.0, 0.0, scale],
        ]
    }
}

fn mat4_mul(a: &[[f32; 4]; 4], b: &[[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut c = [[0.0f32; 4]; 4];
    for i in 0..4 {
        for k in 0..4 {
            let aik = a[i][k];
            for j in 0..4 {
                c[i][j] += aik * b[k][j];
            }
        }
    }
    c
}

fn mat4_transpose(a: &[[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut t = [[0.0f32; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            t[j][i] = a[i][j];
        }
    }
    t
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracks_constant_velocity_across_variable_dt() {
        let mut kf = KalmanTracker::default();
        // Object moves at vx = +300 px/s, vy = -150 px/s
        let dts = [0.016, 0.033, 0.020, 0.050, 0.016, 0.025, 0.030, 0.020];
        let mut t = 0.0;
        let mut est = Point2f::ZERO;
        for dt in dts {
            t += dt;
            let meas = Point2f::new(500.0 + 300.0 * t, 400.0 - 150.0 * t);
            est = kf.update(Some(meas), dt, 1.0).unwrap();
        }
        let vel = kf.velocity();
        assert!((vel.x - 300.0).abs() < 45.0, "vx={}", vel.x);
        assert!((vel.y - (-150.0)).abs() < 35.0, "vy={}", vel.y);

        // Coast 100ms without measurement
        let coasted = kf.update(None, 0.1, 1.0).unwrap();
        assert!(coasted.x > est.x + 15.0);
        assert!(coasted.y < est.y - 7.0);
    }

    #[test]
    fn rejects_single_frame_spike_but_accepts_confirmed_teleport() {
        let mut kf = KalmanTracker::default();
        kf.update(Some(Point2f::new(500.0, 500.0)), 0.016, 1.0);
        kf.update(Some(Point2f::new(505.0, 500.0)), 0.016, 1.0);

        // Single outlier far away should NOT drag track immediately
        let after_spike = kf.update(Some(Point2f::new(1200.0, 100.0)), 0.016, 1.0).unwrap();
        assert!(after_spike.distance_to(Point2f::new(505.0, 500.0)) < 50.0);

        // Second consecutive observation near teleport accepts new location
        let after_confirm = kf.update(Some(Point2f::new(1210.0, 105.0)), 0.016, 1.0).unwrap();
        assert!(after_confirm.distance_to(Point2f::new(1210.0, 105.0)) < 10.0);
    }

    #[test]
    fn loses_target_after_max_coast_sec() {
        let mut kf = KalmanTracker::default();
        kf.max_coast_sec = 0.2;
        kf.update(Some(Point2f::new(100.0, 100.0)), 0.016, 1.0);
        assert!(kf.update(None, 0.1, 1.0).is_some());
        assert!(kf.update(None, 0.15, 1.0).is_none());
        assert!(!kf.is_tracking());
    }
}
