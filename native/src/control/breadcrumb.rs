use crate::state::Point2f;
use std::collections::VecDeque;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy)]
struct BreadcrumbNode {
    pos: Point2f,
    created: Instant,
}

/// Camera-compensated P1 Breadcrumb Trail + Pure Pursuit Path Follower.
///
/// Records P1's recent trajectory in screen space and shifts every stored node
/// by optical-flow camera displacement `(dx, dy)` each frame. Because P1 just
/// walked through doorways and around pillars, following the breadcrumb trail
/// via Pure Pursuit dramatically reduces P2 getting stuck on terrain corners.
pub struct BreadcrumbTrail {
    nodes: VecDeque<BreadcrumbNode>,
    max_nodes: usize,
    max_age: Duration,
}

impl Default for BreadcrumbTrail {
    fn default() -> Self {
        Self::new(64, Duration::from_secs(8))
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

    /// Shift all waypoints by optical-flow background displacement so trail stays
    /// anchored to the game world as the camera pans.
    pub fn compensate_camera(&mut self, world_screen_shift: Point2f) {
        if world_screen_shift.norm() < 0.1 {
            return;
        }
        for node in &mut self.nodes {
            node.pos.x += world_screen_shift.x;
            node.pos.y += world_screen_shift.y;
        }
    }

    /// Record P1's latest position if P1 moved at least `min_spacing` px from the last breadcrumb.
    pub fn record_p1(&mut self, p1: Point2f, min_spacing: f32, now: Instant) {
        // Expire old nodes
        while let Some(front) = self.nodes.front() {
            if now.saturating_duration_since(front.created) > self.max_age {
                self.nodes.pop_front();
            } else {
                break;
            }
        }

        let should_push = match self.nodes.back() {
            None => true,
            Some(last) => {
                let d = last.pos.distance_to(p1);
                // If P1 teleported across a portal/map transition (>600px), reset trail
                if d > 600.0 {
                    self.nodes.clear();
                    true
                } else {
                    d >= min_spacing.max(10.0)
                }
            }
        };

        if should_push {
            if self.nodes.len() >= self.max_nodes {
                self.nodes.pop_front();
            }
            self.nodes.push_back(BreadcrumbNode {
                pos: p1,
                created: now,
            });
        }
    }

    /// Prune breadcrumbs that P2 has already reached or bypassed.
    pub fn prune_reached(&mut self, p2: Point2f, reach_radius: f32) {
        if self.nodes.is_empty() {
            return;
        }
        // Find the furthest-along waypoint that is closest to P2 within shortcut radius,
        // and discard all earlier redundant breadcrumbs behind P2.
        let mut closest_idx = 0usize;
        let mut closest_dist = f32::INFINITY;
        for (idx, node) in self.nodes.iter().enumerate() {
            let d = node.pos.distance_to(p2);
            if d < closest_dist {
                closest_dist = d;
                closest_idx = idx;
            }
        }
        if closest_dist < reach_radius * 1.4 && closest_idx > 0 {
            for _ in 0..closest_idx {
                self.nodes.pop_front();
            }
        }

        while let Some(front) = self.nodes.front() {
            if front.pos.distance_to(p2) <= reach_radius {
                self.nodes.pop_front();
            } else {
                break;
            }
        }
    }

    /// Compute the Pure Pursuit lookahead target along the trail.
    /// Returns `(target_point, used_trail)`.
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

        let r = lookahead.max(30.0);

        // Search from newest segment backwards for circle-segment intersection
        // (guarantees forward progress along P1's recent path)
        for i in (0..self.nodes.len() - 1).rev() {
            let a = self.nodes[i].pos;
            let b = self.nodes[i + 1].pos;
            if let Some(hit) = circle_segment_intersection(p2, r, a, b) {
                return (hit, true);
            }
        }

        // Also check final segment from last breadcrumb to live P1
        if let Some(last) = self.nodes.back() {
            if let Some(hit) = circle_segment_intersection(p2, r, last.pos, p1) {
                return (hit, true);
            }
        }

        // Fallback: aim for the oldest unreached breadcrumb so P2 rejoins the trail
        if let Some(front) = self.nodes.front() {
            return (front.pos, true);
        }
        (p1, false)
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

    // Prefer t2 (further along a -> b) if inside [0, 1]
    if (0.0..=1.0).contains(&t2) {
        return Some(Point2f::new(a.x + d.x * t2, a.y + d.y * t2));
    }
    if (0.0..=1.0).contains(&t1) {
        return Some(Point2f::new(a.x + d.x * t1, a.y + d.y * t1));
    }
    None
}

/// Detects when P2 is stuck against a doorway/pillar and generates a temporary
/// perpendicular sidestep maneuver to slip around the obstacle.
pub struct StuckRecovery {
    stalled_sec: f32,
    anchor_dist: Option<f32>,
    recover_remaining_sec: f32,
    sidestep_sign: f32,
}

impl Default for StuckRecovery {
    fn default() -> Self {
        Self {
            stalled_sec: 0.0,
            anchor_dist: None,
            recover_remaining_sec: 0.0,
            sidestep_sign: 1.0,
        }
    }
}

impl StuckRecovery {
    pub fn reset(&mut self) {
        self.stalled_sec = 0.0;
        self.anchor_dist = None;
        self.recover_remaining_sec = 0.0;
    }

    pub fn is_recovering(&self) -> bool {
        self.recover_remaining_sec > 0.0
    }

    /// Update stuck detection and optionally rotate the desired normalized direction `(nx, ny)`.
    /// Returns `(nx, ny, is_recovering)`.
    pub fn apply(
        &mut self,
        nx: f32,
        ny: f32,
        command_ratio: f32,
        p1_p2_dist: f32,
        follow_distance: f32,
        dt: f32,
        enabled: bool,
    ) -> (f32, f32, bool) {
        if !enabled || p1_p2_dist <= follow_distance * 1.15 || command_ratio < 0.55 {
            self.stalled_sec = 0.0;
            self.anchor_dist = None;
            self.recover_remaining_sec = (self.recover_remaining_sec - dt).max(0.0);
            return (nx, ny, false);
        }

        if self.recover_remaining_sec > 0.0 {
            self.recover_remaining_sec = (self.recover_remaining_sec - dt).max(0.0);
            // Rotate vector by ±72 degrees to sidestep around corner/pillar
            let angle = self.sidestep_sign * 72.0_f32.to_radians();
            let (sin_a, cos_a) = angle.sin_cos();
            let rx = nx * cos_a - ny * sin_a;
            let ry = nx * sin_a + ny * cos_a;
            return (rx, ry, true);
        }

        match self.anchor_dist {
            None => {
                self.anchor_dist = Some(p1_p2_dist);
                self.stalled_sec = 0.0;
            }
            Some(prev_dist) => {
                if p1_p2_dist < prev_dist - 28.0 {
                    // Making meaningful progress toward P1
                    self.anchor_dist = Some(p1_p2_dist);
                    self.stalled_sec = 0.0;
                } else {
                    self.stalled_sec += dt;
                    if self.stalled_sec >= 1.25 {
                        self.stalled_sec = 0.0;
                        self.anchor_dist = None;
                        self.recover_remaining_sec = 0.65;
                        self.sidestep_sign = -self.sidestep_sign;
                        let angle = self.sidestep_sign * 72.0_f32.to_radians();
                        let (sin_a, cos_a) = angle.sin_cos();
                        return (nx * cos_a - ny * sin_a, nx * sin_a + ny * cos_a, true);
                    }
                }
            }
        }

        (nx, ny, false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pure_pursuit_follows_l_shaped_corner_instead_of_cutting_wall() {
        let mut trail = BreadcrumbTrail::default();
        let now = Instant::now();
        // P1 walked right from (100,100) -> (400,100), then turned down to (400,400)
        for i in 0..=10 {
            trail.record_p1(Point2f::new(100.0 + i as f32 * 30.0, 100.0), 25.0, now);
        }
        for i in 1..=10 {
            trail.record_p1(Point2f::new(400.0, 100.0 + i as f32 * 30.0), 25.0, now);
        }

        let p2 = Point2f::new(130.0, 100.0);
        let p1 = Point2f::new(400.0, 400.0);
        trail.prune_reached(p2, 40.0);

        let (target, used_trail) = trail.pure_pursuit_target(p1, p2, 120.0);
        assert!(used_trail);
        // Should steer right along y=100 corridor, NOT diagonally into the wall at y=250
        assert!(target.x > p2.x + 80.0, "target={target:?}");
        assert!((target.y - 100.0).abs() < 10.0, "target={target:?}");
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
    fn stuck_recovery_triggers_after_no_progress() {
        let mut stuck = StuckRecovery::default();
        let mut triggered = false;
        for _ in 0..160 {
            let (rx, ry, rec) = stuck.apply(1.0, 0.0, 1.0, 300.0, 120.0, 0.01, true);
            if rec {
                triggered = true;
                // Must deviate strongly from straight (1, 0)
                assert!(ry.abs() > 0.8, "rx={rx}, ry={ry}");
                break;
            }
        }
        assert!(triggered);
    }
}
