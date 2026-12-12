use crate::state::Point2f;
use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// PoE 2 isometric camera Y-axis foreshortening scale (~45-48 deg camera pitch).
/// `100 px` vertically on screen corresponds to ~`138 px` of ground travel.
pub const ISO_Y_SCALE: f32 = 1.38;

/// Ground-plane isometric distance between two screen-space points.
#[inline]
pub fn iso_distance(a: Point2f, b: Point2f) -> f32 {
    let dx = b.x - a.x;
    let dy = (b.y - a.y) * ISO_Y_SCALE;
    (dx * dx + dy * dy).sqrt()
}

#[derive(Debug, Clone, Copy)]
struct BreadcrumbNode {
    pos: Point2f,
    created: Instant,
}

/// Camera-compensated P1 Breadcrumb Trail + Pure Pursuit Path Follower.
///
/// Records P1's recent trajectory in screen space, shifts every stored node by sub-pixel
/// optical-flow camera displacement `(dx, dy)` each frame, and automatically snips out
/// dead-end hairpin loops whenever P1 doubles back over their own path.
pub struct BreadcrumbTrail {
    nodes: VecDeque<BreadcrumbNode>,
    max_nodes: usize,
    max_age: Duration,
}

impl Default for BreadcrumbTrail {
    fn default() -> Self {
        Self::new(48, Duration::from_millis(2800))
    }
}

impl BreadcrumbTrail {
    pub fn new(max_nodes: usize, max_age: Duration) -> Self {
        Self {
            nodes: VecDeque::with_capacity(max_nodes),
            max_nodes,
            max_age,
        }
    }

    pub fn clear(&mut self) {
        self.nodes.clear();
    }

    pub fn points(&self) -> Vec<Point2f> {
        self.nodes.iter().map(|n| n.pos).collect()
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Return the most recent breadcrumb position and timestamp (used to continue
    /// following smoothly when P1's overhead tag is briefly clipped at the screen edge).
    pub fn latest_node(&self) -> Option<(Point2f, Instant)> {
        self.nodes.back().map(|n| (n.pos, n.created))
    }

    /// Shift all waypoints by optical-flow background displacement so trail stays
    /// anchored to the game world as the camera pans.
    pub fn compensate_camera(&mut self, world_screen_shift: Point2f) {
        if world_screen_shift.norm() < 0.05 {
            return;
        }
        for node in &mut self.nodes {
            node.pos.x += world_screen_shift.x;
            node.pos.y += world_screen_shift.y;
        }
    }

    /// Record P1's latest position if P1 moved at least `min_spacing` px from the last breadcrumb,
    /// and snip out dead-end hairpin loops when P1 backtracks near an earlier breadcrumb.
    pub fn record_p1(&mut self, p1: Point2f, min_spacing: f32, now: Instant) {
        while let Some(front) = self.nodes.front() {
            if now.saturating_duration_since(front.created) > self.max_age {
                self.nodes.pop_front();
            } else {
                break;
            }
        }

        let spacing = min_spacing.max(10.0);

        if let Some(last) = self.nodes.back() {
            let d = last.pos.distance_to(p1);
            if d > 600.0 {
                // Portal / map transition jump -> reset trail
                self.nodes.clear();
            } else if d < spacing {
                return;
            }
        }

        // Hairpin / dead-end loop snipping: if P1 doubles back within ~1.9*spacing of an
        // earlier waypoint (at least 3 steps older so normal walking never triggers),
        // truncate the dead-end detour so P2 takes the shortcut instead of walking into the dead end.
        if self.nodes.len() >= 3 {
            let loop_radius = (spacing * 1.9).max(52.0);
            let search_end = self.nodes.len().saturating_sub(2);
            for i in 0..search_end {
                if self.nodes[i].pos.distance_to(p1) <= loop_radius {
                    self.nodes.truncate(i + 1);
                    break;
                }
            }
        }

        if self.nodes.len() >= self.max_nodes {
            self.nodes.pop_front();
        }
        self.nodes.push_back(BreadcrumbNode {
            pos: p1,
            created: now,
        });
    }

    /// Prune breadcrumbs that P2 has already reached, bypassed, or moved closer to P1 than.
    ///
    /// Monotonic progress pruning guarantees P2 NEVER turns backward to chase a missed/drifted
    /// crumb behind it (eliminating center-point orbiting completely).
    pub fn prune_reached(&mut self, p2: Point2f, p1: Point2f, reach_radius: f32) {
        if self.nodes.is_empty() {
            return;
        }
        let reach = reach_radius.max(72.0);
        let p2_to_p1 = p2.distance_to(p1);

        let mut closest_idx = 0usize;
        let mut closest_dist = f32::INFINITY;
        for (idx, node) in self.nodes.iter().enumerate() {
            let d = node.pos.distance_to(p2);
            if d < closest_dist {
                closest_dist = d;
                closest_idx = idx;
            }
        }
        if closest_dist < reach * 1.45 && closest_idx > 0 {
            for _ in 0..closest_idx {
                self.nodes.pop_front();
            }
        }

        // Discard front nodes that P2 is already close to, OR that are strictly farther from P1
        // than P2 already is (stale/drifted crumbs behind P2), OR behind P2's heading toward P1.
        let to_p1_x = p1.x - p2.x;
        let to_p1_y = p1.y - p2.y;
        while let Some(front) = self.nodes.front() {
            let d_p2 = front.pos.distance_to(p2);
            let d_front_p1 = front.pos.distance_to(p1);
            let behind_p2 = d_p2 < 160.0
                && p2_to_p1 > 40.0
                && ((front.pos.x - p2.x) * to_p1_x + (front.pos.y - p2.y) * to_p1_y) < 0.0;
            if d_p2 <= reach || d_front_p1 > p2_to_p1 + 28.0 || behind_p2 {
                self.nodes.pop_front();
            } else {
                break;
            }
        }
    }

    /// Compute the Pure Pursuit lookahead target along the trail — ONLY engaging when P1's path
    /// genuinely curves around a corner/doorway (`max perpendicular deviation >= 75 px`).
    ///
    /// On straight or gently curving open ground, bypasses breadcrumbs and returns `(p1, false)`
    /// so P2 sprints straight to P1 at maximum speed with zero meandering or orbiting.
    pub fn pure_pursuit_target(
        &self,
        p1: Point2f,
        p2: Point2f,
        lookahead: f32,
    ) -> (Point2f, bool) {
        let direct_dist = p2.distance_to(p1);
        if self.nodes.len() < 2 || direct_dist <= lookahead * 1.15 {
            return (p1, false);
        }

        // Open-ground straightaway shortcut: measure max perpendicular deviation of remaining
        // breadcrumbs from the straight chord `p2 -> p1`. If P1 did not turn sharply around a
        // wall/corner (<75 px bend), chasing straight to P1 is strictly faster and smoother!
        let chord_x = p1.x - p2.x;
        let chord_y = p1.y - p2.y;
        let chord_len = direct_dist.max(1e-3);
        let mut max_perp_dev = 0.0f32;
        for node in &self.nodes {
            let vx = node.pos.x - p2.x;
            let vy = node.pos.y - p2.y;
            let proj = (vx * chord_x + vy * chord_y) / chord_len;
            if proj > 0.0 && proj < chord_len {
                let perp = (vx * chord_y - vy * chord_x).abs() / chord_len;
                if perp > max_perp_dev {
                    max_perp_dev = perp;
                }
            }
        }
        if max_perp_dev < 75.0 {
            return (p1, false);
        }

        let r = lookahead.max(50.0);

        // Search from newest segment backwards for circle-segment intersection
        for i in (0..self.nodes.len() - 1).rev() {
            let a = self.nodes[i].pos;
            let b = self.nodes[i + 1].pos;
            if let Some(hit) = circle_segment_intersection(p2, r, a, b) {
                if hit.distance_to(p1) <= direct_dist + 20.0 {
                    return (hit, true);
                }
            }
        }

        if let Some(last) = self.nodes.back() {
            if let Some(hit) = circle_segment_intersection(p2, r, last.pos, p1) {
                if hit.distance_to(p1) <= direct_dist + 20.0 {
                    return (hit, true);
                }
            }
        }

        // Orbit-proof fallback: pick the furthest-along waypoint that still strictly approaches P1
        // (NEVER pull P2 backward to an old stale `nodes[0]` behind P2!).
        for node in self.nodes.iter().rev() {
            if node.pos.distance_to(p2) <= r * 1.85 && node.pos.distance_to(p1) < direct_dist {
                return (node.pos, true);
            }
        }
        (p1, false)
    }

    /// Determine which lateral side (`+1.0` or `-1.0`) relative to `(nx, ny)` P1's recent
    /// breadcrumb trail bends toward, so StuckRecovery sidesteps toward the real doorway side
    /// first instead of guessing blindly.
    pub fn preferred_sidestep_sign(&self, p2: Point2f, nx: f32, ny: f32) -> Option<f32> {
        let mut best_cross = 0.0f32;
        for node in self.nodes.iter().take(6) {
            let vx = node.pos.x - p2.x;
            let vy = node.pos.y - p2.y;
            let d = (vx * vx + vy * vy).sqrt();
            if d < 18.0 || d > 280.0 {
                continue;
            }
            let cross = nx * (vy / d) - ny * (vx / d);
            if cross.abs() > best_cross.abs() {
                best_cross = cross;
            }
        }
        if best_cross.abs() >= 0.14 {
            Some(best_cross.signum())
        } else {
            None
        }
    }
}

/// Return the intersection point closest to `b` between segment `a -> b` and circle `(center, radius)`.
fn circle_segment_intersection(
    center: Point2f,
    radius: f32,
    a: Point2f,
    b: Point2f,
) -> Option<Point2f> {
    let d = b.sub(a);
    let f = a.sub(center);
    let qa = d.x * d.x + d.y * d.y;
    if qa < 1e-6 {
        return None;
    }
    let qb = 2.0 * (f.x * d.x + f.y * d.y);
    let qc = f.x * f.x + f.y * f.y - radius * radius;
    let disc = qb * qb - 4.0 * qa * qc;
    if disc < 0.0 {
        return None;
    }
    let sqrt_d = disc.sqrt();
    let t2 = (-qb + sqrt_d) / (2.0 * qa);
    let t1 = (-qb - sqrt_d) / (2.0 * qa);

    if (0.0..=1.0).contains(&t2) {
        return Some(Point2f::new(a.x + d.x * t2, a.y + d.y * t2));
    }
    if (0.0..=1.0).contains(&t1) {
        return Some(Point2f::new(a.x + d.x * t1, a.y + d.y * t1));
    }
    None
}

#[derive(Debug, Clone, Copy)]
struct ObstacleSpot {
    pos: Point2f,
    ttl: f32,
    preferred_sign: f32,
}

/// Short-lived (4.0s) camera-compensated memory of recently bumped pillars/wall corners.
/// Applies a gentle tangential steering bias so P2 smoothly curves around an obstacle it just
/// bumped instead of repeatedly slamming straight back into the same corner.
#[derive(Debug, Clone, Default)]
pub struct ObstacleMemory {
    spots: Vec<ObstacleSpot>,
}

impl ObstacleMemory {
    const MAX_SPOTS: usize = 6;
    const DEFAULT_TTL_SEC: f32 = 4.0;
    const INFLUENCE_RADIUS_PX: f32 = 82.0;

    pub fn clear(&mut self) {
        self.spots.clear();
    }

    pub fn compensate_camera(&mut self, world_screen_shift: Point2f) {
        if world_screen_shift.norm() < 0.05 {
            return;
        }
        for s in &mut self.spots {
            s.pos.x += world_screen_shift.x;
            s.pos.y += world_screen_shift.y;
        }
    }

    pub fn decay(&mut self, dt: f32) {
        for s in &mut self.spots {
            s.ttl -= dt;
        }
        self.spots.retain(|s| s.ttl > 0.0);
    }

    pub fn record_bump(&mut self, pos: Point2f, preferred_sign: f32) {
        for s in &mut self.spots {
            if s.pos.distance_to(pos) < 55.0 {
                s.pos = pos;
                s.ttl = Self::DEFAULT_TTL_SEC;
                s.preferred_sign = preferred_sign;
                return;
            }
        }
        if self.spots.len() >= Self::MAX_SPOTS {
            self.spots.remove(0);
        }
        self.spots.push(ObstacleSpot {
            pos,
            ttl: Self::DEFAULT_TTL_SEC,
            preferred_sign,
        });
    }

    /// Gently deflect `(nx, ny)` tangentially around any recently bumped obstacle sitting directly
    /// ahead of P2 (never pushes straight backward, preventing back-and-forth oscillation).
    pub fn apply_tangential_bias(&self, p2: Point2f, nx: f32, ny: f32) -> (f32, f32) {
        if self.spots.is_empty() {
            return (nx, ny);
        }
        let mut bx = nx;
        let mut by = ny;
        for s in &self.spots {
            let ox = s.pos.x - p2.x;
            let oy = s.pos.y - p2.y;
            let d = (ox * ox + oy * oy).sqrt();
            if d < 1e-3 || d > Self::INFLUENCE_RADIUS_PX {
                continue;
            }
            let uox = ox / d;
            let uoy = oy / d;
            let ahead = nx * uox + ny * uoy;
            // Only deflect when heading into the remembered obstacle (within ~70 deg cone)
            if ahead <= 0.30 {
                continue;
            }
            let strength =
                ((1.0 - d / Self::INFLUENCE_RADIUS_PX) * ahead * (s.ttl / Self::DEFAULT_TTL_SEC))
                    .clamp(0.0, 0.75);
            // Tangential direction perpendicular to obstacle vector, aligned with the clear side
            let cross = nx * uoy - ny * uox;
            let side = if cross.abs() > 0.12 {
                -cross.signum()
            } else {
                s.preferred_sign
            };
            let tx = -uoy * side;
            let ty = uox * side;
            bx += tx * strength * 0.85;
            by += ty * strength * 0.85;
        }
        let norm = (bx * bx + by * by).sqrt().max(1e-4);
        (bx / norm, by / norm)
    }
}

/// Closed-loop terrain stuck detector & smart obstacle sidestep controller.
///
/// Measures **P2's true world-space displacement** (`(p2_now - p2_prev) - camera_delta`) instead
/// of raw `p1_p2_dist`, completely eliminating false-positive sidesteps in open areas when P1 and
/// P2 run at the same speed. When genuinely jammed against a pillar/doorway (`<22px` world progress
/// over `0.50s`), sidesteps toward P1's breadcrumb bend first, flips fast if the chosen side is
/// also blocked, records a 4s temporary obstacle marker, and exits early once clear.
pub struct StuckRecovery {
    prev_p2: Option<Point2f>,
    pending_world_dx: f32,
    pending_world_dy: f32,
    stalled_sec: f32,
    anchor_p1_dist: Option<f32>,
    forward_progress: f32,
    recover_remaining_sec: f32,
    recover_elapsed_sec: f32,
    recover_travel: f32,
    recover_angle_deg: f32,
    locked_dir: (f32, f32),
    sidestep_sign: f32,
    failed_attempts: u8,
    obstacles: ObstacleMemory,
}

impl Default for StuckRecovery {
    fn default() -> Self {
        Self {
            prev_p2: None,
            pending_world_dx: 0.0,
            pending_world_dy: 0.0,
            stalled_sec: 0.0,
            anchor_p1_dist: None,
            forward_progress: 0.0,
            recover_remaining_sec: 0.0,
            recover_elapsed_sec: 0.0,
            recover_travel: 0.0,
            recover_angle_deg: 68.0,
            locked_dir: (1.0, 0.0),
            sidestep_sign: 1.0,
            failed_attempts: 0,
            obstacles: ObstacleMemory::default(),
        }
    }
}

impl StuckRecovery {
    const STUCK_TRIGGER_SEC: f32 = 0.85;
    const MIN_DIST_MARGIN_FOR_STUCK_PX: f32 = 85.0;
    const PROGRESS_RESET_PX: f32 = 22.0;
    const DIST_IMPROVE_RESET_PX: f32 = 24.0;
    const RECOVER_DURATION_SEC: f32 = 0.65;
    const FAST_FLIP_CHECK_SEC: f32 = 0.30;
    const FAST_FLIP_MIN_TRAVEL_PX: f32 = 16.0;
    const EARLY_EXIT_MIN_SEC: f32 = 0.22;
    const EARLY_EXIT_TRAVEL_PX: f32 = 58.0;

    pub fn reset(&mut self) {
        self.prev_p2 = None;
        self.pending_world_dx = 0.0;
        self.pending_world_dy = 0.0;
        self.stalled_sec = 0.0;
        self.anchor_p1_dist = None;
        self.forward_progress = 0.0;
        self.recover_remaining_sec = 0.0;
        self.recover_elapsed_sec = 0.0;
        self.recover_travel = 0.0;
        self.recover_angle_deg = 68.0;
        self.failed_attempts = 0;
        self.obstacles.clear();
    }

    pub fn is_recovering(&self) -> bool {
        self.recover_remaining_sec > 0.0
    }

    /// Feed once per new vision frame so world-space displacement and obstacle memory stay locked
    /// to the real game ground regardless of camera panning.
    pub fn on_vision_frame(&mut self, p2_pos: Option<Point2f>, camera_delta: Point2f) {
        self.obstacles.compensate_camera(camera_delta);
        if let Some(curr) = p2_pos {
            if let Some(prev) = self.prev_p2 {
                // Static ground rock moves by `+camera_delta` on screen; P2 moving with ground
                // (stuck!) therefore has `(curr - prev) - camera_delta == (0, 0)`.
                let wdx = (curr.x - prev.x) - camera_delta.x;
                let wdy = (curr.y - prev.y) - camera_delta.y;
                // Guard against teleport/detector-jump outliers (>220px single frame)
                if wdx * wdx + wdy * wdy <= 220.0 * 220.0 {
                    self.pending_world_dx += wdx;
                    self.pending_world_dy += wdy;
                }
            }
            self.prev_p2 = Some(curr);
        } else {
            self.prev_p2 = None;
        }
    }

    /// Update stuck detection, obstacle avoidance bias, and closed-loop sidestep recovery.
    /// Returns `(adj_nx, adj_ny, is_recovering)`.
    #[allow(clippy::too_many_arguments)]
    pub fn apply(
        &mut self,
        p2_pos: Point2f,
        nx: f32,
        ny: f32,
        command_ratio: f32,
        p1_p2_dist: f32,
        follow_distance: f32,
        trail_hint_sign: Option<f32>,
        dt: f32,
        enabled: bool,
    ) -> (f32, f32, bool) {
        self.obstacles.decay(dt);

        // Consume accumulated world displacement from recent vision frames
        let wdx = self.pending_world_dx;
        let wdy = self.pending_world_dy;
        self.pending_world_dx = 0.0;
        self.pending_world_dy = 0.0;

        // Never run obstacle sidestepping when P2 is already close to P1 (prevents orbiting near P1!)
        if !enabled
            || p1_p2_dist <= follow_distance + Self::MIN_DIST_MARGIN_FOR_STUCK_PX
            || command_ratio < 0.45
        {
            self.stalled_sec = 0.0;
            self.anchor_p1_dist = None;
            self.forward_progress = 0.0;
            self.recover_remaining_sec = 0.0;
            return (nx, ny, false);
        }

        // 1. Active closed-loop sidestep recovery along a LOCKED straight escape heading
        //    (rotating relative to live radial `(nx, ny)` would trace a circle around P1!).
        if self.recover_remaining_sec > 0.0 {
            let (rx, ry) = self.locked_dir;

            let step_prog = (wdx * rx + wdy * ry).max(0.0);
            self.recover_travel += step_prog;
            self.recover_elapsed_sec += dt;
            self.recover_remaining_sec = (self.recover_remaining_sec - dt).max(0.0);

            // Early exit once we've cleanly slid past the obstacle!
            if self.recover_elapsed_sec >= Self::EARLY_EXIT_MIN_SEC
                && self.recover_travel >= Self::EARLY_EXIT_TRAVEL_PX
            {
                self.recover_remaining_sec = 0.0;
                self.recover_elapsed_sec = 0.0;
                self.recover_travel = 0.0;
                self.failed_attempts = 0;
                self.stalled_sec = 0.0;
                self.anchor_p1_dist = None;
                self.forward_progress = 0.0;
                return (nx, ny, false);
            }

            // Fast flip if our first chosen side is ALSO blocked by a wall
            if self.recover_elapsed_sec >= Self::FAST_FLIP_CHECK_SEC
                && self.recover_travel < Self::FAST_FLIP_MIN_TRAVEL_PX
                && self.failed_attempts < 3
            {
                self.sidestep_sign = -self.sidestep_sign;
                self.failed_attempts = self.failed_attempts.saturating_add(1);
                self.recover_angle_deg = if self.failed_attempts >= 2 { 108.0 } else { 74.0 };
                self.recover_elapsed_sec = 0.0;
                self.recover_travel = 0.0;
                self.recover_remaining_sec = Self::RECOVER_DURATION_SEC;

                let new_angle = self.sidestep_sign * self.recover_angle_deg.to_radians();
                let (ns, nc) = new_angle.sin_cos();
                self.locked_dir = (nx * nc - ny * ns, nx * ns + ny * nc);
                return (self.locked_dir.0, self.locked_dir.1, true);
            }

            return (rx, ry, true);
        }

        // 2. Normal movement: require BOTH low world displacement AND no distance closure toward P1
        //    (immune to low-texture floors where optical flow temporarily returns 0!).
        let proj = (wdx * nx + wdy * ny).max(0.0);
        let speed_mag = (wdx * wdx + wdy * wdy).sqrt();
        self.forward_progress += proj.max(speed_mag * 0.60);

        let anchor_d = *self.anchor_p1_dist.get_or_insert(p1_p2_dist);
        let dist_improved = p1_p2_dist <= anchor_d - Self::DIST_IMPROVE_RESET_PX;

        if self.forward_progress >= Self::PROGRESS_RESET_PX || dist_improved {
            self.forward_progress = 0.0;
            self.anchor_p1_dist = Some(p1_p2_dist);
            self.stalled_sec = 0.0;
            self.failed_attempts = 0;
        } else {
            self.stalled_sec += dt;
            if self.stalled_sec >= Self::STUCK_TRIGGER_SEC {
                self.stalled_sec = 0.0;
                self.anchor_p1_dist = None;
                self.forward_progress = 0.0;
                if self.failed_attempts == 0 {
                    if let Some(hint) = trail_hint_sign {
                        self.sidestep_sign = hint;
                    } else {
                        self.sidestep_sign = -self.sidestep_sign;
                    }
                } else {
                    self.sidestep_sign = -self.sidestep_sign;
                }
                self.recover_angle_deg = if self.failed_attempts >= 2 { 108.0 } else { 68.0 };
                self.recover_elapsed_sec = 0.0;
                self.recover_travel = 0.0;
                self.recover_remaining_sec = Self::RECOVER_DURATION_SEC;

                // Remember the obstacle bump point right ahead of P2 for 4 seconds
                let bump_pt = Point2f::new(p2_pos.x + nx * 32.0, p2_pos.y + ny * 32.0);
                self.obstacles.record_bump(bump_pt, self.sidestep_sign);

                let angle = self.sidestep_sign * self.recover_angle_deg.to_radians();
                let (sin_a, cos_a) = angle.sin_cos();
                self.locked_dir = (nx * cos_a - ny * sin_a, nx * sin_a + ny * cos_a);
                return (self.locked_dir.0, self.locked_dir.1, true);
            }
        }

        // Apply gentle tangential deflection around recently bumped pillars/corners (only when well away from P1)
        if p1_p2_dist > follow_distance + 130.0 {
            let (bx, by) = self.obstacles.apply_tangential_bias(p2_pos, nx, ny);
            (bx, by, false)
        } else {
            (nx, ny, false)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pure_pursuit_follows_l_shaped_corner_instead_of_cutting_wall() {
        let mut trail = BreadcrumbTrail::default();
        let now = Instant::now();
        for i in 0..=10 {
            trail.record_p1(Point2f::new(100.0 + i as f32 * 30.0, 100.0), 25.0, now);
        }
        for i in 1..=10 {
            trail.record_p1(Point2f::new(400.0, 100.0 + i as f32 * 30.0), 25.0, now);
        }

        let p2 = Point2f::new(130.0, 100.0);
        let p1 = Point2f::new(400.0, 400.0);
        trail.prune_reached(p2, p1, 40.0);

        let (target, used_trail) = trail.pure_pursuit_target(p1, p2, 120.0);
        assert!(used_trail);
        assert!(target.x > p2.x + 80.0, "target={target:?}");
        assert!((target.y - 100.0).abs() < 10.0, "target={target:?}");
    }

    #[test]
    fn direct_shortcut_bypasses_trail_on_gentle_open_path() {
        let mut trail = BreadcrumbTrail::default();
        let now = Instant::now();
        // P1 ran roughly straight East with slight ±25px dodge wiggle in open space
        for i in 0..=8 {
            let wiggle = if i % 2 == 0 { 25.0 } else { -20.0 };
            trail.record_p1(Point2f::new(100.0 + i as f32 * 45.0, 200.0 + wiggle), 36.0, now);
        }
        let p2 = Point2f::new(100.0, 200.0);
        let p1 = Point2f::new(460.0, 225.0);
        trail.prune_reached(p2, p1, 72.0);

        // Straightaway deviation < 75px -> MUST bypass breadcrumbs and sprint straight at P1!
        let (target, used_trail) = trail.pure_pursuit_target(p1, p2, 150.0);
        assert!(!used_trail, "open gentle path should chase P1 directly without detouring");
        assert_eq!(target, p1);
    }

    #[test]
    fn monotonic_pruning_prevents_orbiting_behind_p2() {
        let mut trail = BreadcrumbTrail::default();
        let now = Instant::now();
        // Stale drifted crumb sits at (200, 200) behind P2=(300, 200), while P1 is ahead at (600, 200)
        trail.record_p1(Point2f::new(200.0, 200.0), 36.0, now);
        trail.record_p1(Point2f::new(350.0, 200.0), 36.0, now);
        trail.record_p1(Point2f::new(500.0, 200.0), 36.0, now);

        let p2 = Point2f::new(300.0, 200.0);
        let p1 = Point2f::new(600.0, 200.0);
        trail.prune_reached(p2, p1, 72.0);

        // Stale node at (200, 200) MUST be pruned so P2 never turns backward to orbit it!
        assert!(
            trail.points().iter().all(|pt| pt.x >= p2.x),
            "stale node behind P2 was not pruned: {:?}",
            trail.points()
        );
    }

    #[test]
    fn snips_dead_end_hairpin_loop_when_p1_backtracks() {
        let mut trail = BreadcrumbTrail::default();
        let now = Instant::now();
        // P1 walks East from x=100 -> x=420 (into a dead end)
        for i in 0..=8 {
            trail.record_p1(Point2f::new(100.0 + i as f32 * 40.0, 200.0), 36.0, now);
        }
        assert_eq!(trail.len(), 9);

        // P1 backtracks straight back to x=190 (near node[2] at x=180)
        trail.record_p1(Point2f::new(340.0, 210.0), 36.0, now);
        trail.record_p1(Point2f::new(260.0, 210.0), 36.0, now);
        trail.record_p1(Point2f::new(185.0, 205.0), 36.0, now);

        // Dead-end tail (x=220..420) must be snipped out!
        let pts = trail.points();
        assert!(
            pts.iter().all(|p| p.x <= 225.0),
            "expected dead-end loop to be snipped, got {pts:?}"
        );
    }

    #[test]
    fn camera_compensation_shifts_entire_trail() {
        let mut trail = BreadcrumbTrail::default();
        let now = Instant::now();
        trail.record_p1(Point2f::new(200.0, 300.0), 20.0, now);
        trail.record_p1(Point2f::new(240.0, 300.0), 20.0, now);

        trail.compensate_camera(Point2f::new(-15.0, 10.0));
        let pts = trail.points();
        assert_eq!(pts[0], Point2f::new(185.0, 310.0));
        assert_eq!(pts[1], Point2f::new(225.0, 310.0));
    }

    #[test]
    fn does_not_false_trigger_when_p2_runs_at_full_speed_behind_p1() {
        let mut stuck = StuckRecovery::default();
        let p2_screen = Point2f::new(500.0, 500.0);
        // Simulate 3 full seconds where P1 & P2 run right at identical speed (300 px/s):
        // p1_p2_dist stays constant at 320px, P2 stays at (500,500) on screen, camera pans -10px/frame!
        for _ in 0..90 {
            stuck.on_vision_frame(Some(p2_screen), Point2f::new(-10.0, 0.0));
            let (_, _, rec) =
                stuck.apply(p2_screen, 1.0, 0.0, 1.0, 320.0, 140.0, None, 0.033, true);
            assert!(
                !rec,
                "must NEVER false-trigger StuckRecovery while P2 is moving freely in world space"
            );
        }
    }

    #[test]
    fn stuck_recovery_triggers_fast_on_real_wall_stall_and_flips_if_blocked() {
        let mut stuck = StuckRecovery::default();
        let mut p2_screen = Point2f::new(500.0, 500.0);
        let mut first_sign: Option<f32> = None;
        let mut flipped = false;

        // P2 jammed against wall while camera pans -6px/frame -> P2 drifts -6px/frame WITH ground!
        for _ in 0..100 {
            let cam = Point2f::new(-6.0, 0.0);
            p2_screen.x += cam.x;
            stuck.on_vision_frame(Some(p2_screen), cam);
            let (rx, ry, rec) = stuck.apply(
                p2_screen,
                1.0,
                0.0,
                1.0,
                300.0,
                120.0,
                Some(1.0), // trail hints +1 side first
                0.02,
                true,
            );
            if rec {
                let s = ry.signum();
                if first_sign.is_none() {
                    first_sign = Some(s);
                    assert!(s > 0.0, "should sidestep toward trail hint (+1) first, got rx={rx} ry={ry}");
                } else if Some(s) != first_sign {
                    flipped = true;
                    break;
                }
            }
        }
        assert!(first_sign.is_some(), "expected real wall stall to trigger within 0.5s");
        assert!(flipped, "if chosen side is also blocked, should flip sides quickly");
    }

    #[test]
    fn stuck_recovery_exits_early_once_p2_clears_obstacle() {
        let mut stuck = StuckRecovery::default();
        let mut p2 = Point2f::new(500.0, 500.0);
        // Stall for ~0.9s until recovery engages
        let mut engaged = false;
        let mut sidestep_dir = (0.0f32, 0.0f32);
        for _ in 0..60 {
            stuck.on_vision_frame(Some(p2), Point2f::ZERO);
            let (rx, ry, rec) = stuck.apply(p2, 1.0, 0.0, 1.0, 300.0, 120.0, Some(1.0), 0.02, true);
            if rec {
                engaged = true;
                sidestep_dir = (rx, ry);
                break;
            }
        }
        assert!(engaged);

        // Now P2 moves cleanly 90px along sidestep direction over 0.28s -> should exit early!
        let mut exited_early = false;
        for step in 0..18 {
            p2.x += sidestep_dir.0 * 6.0;
            p2.y += sidestep_dir.1 * 6.0;
            stuck.on_vision_frame(Some(p2), Point2f::ZERO);
            let (_, _, rec) = stuck.apply(p2, 1.0, 0.0, 1.0, 300.0, 120.0, Some(1.0), 0.02, true);
            if !rec && step < 16 {
                exited_early = true;
                break;
            }
        }
        assert!(exited_early, "recovery should exit early once P2 clearly slides past obstacle");
    }
}
