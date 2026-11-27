//! Streamlined, zero-allocation 2D/3D spatial primitives, sRGB/HSV [`Color`] palette,
//! [`Rect`] & [`Circle`] geometric queries, [`Camera2D`] views, [`ViewportRay`] 3D screen-ray
//! projection, and [`Ease`] curves.

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use crate::{Vec2, Vec3, Vec4};

// ============================================================================
// Linear / sRGB Color Value Type
// ============================================================================

/// Straight-alpha RGBA color in `[0.0, 1.0]` with `const` 8-bit constructors and HSV conversion.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Color {
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub a: f32,
}

impl Default for Color {
    fn default() -> Self {
        Self::WHITE
    }
}

impl Color {
    pub const WHITE: Self = Self::rgba8(255, 255, 255, 255);
    pub const RAYWHITE: Self = Self::rgba8(245, 245, 245, 255);
    pub const LIGHTGRAY: Self = Self::rgba8(200, 200, 200, 255);
    pub const GRAY: Self = Self::rgba8(130, 130, 130, 255);
    pub const DARKGRAY: Self = Self::rgba8(80, 80, 80, 255);
    pub const SLATE: Self = Self::rgba8(32, 40, 54, 255);
    pub const BLACK: Self = Self::rgba8(0, 0, 0, 255);
    pub const TRANSPARENT: Self = Self::rgba8(0, 0, 0, 0);

    pub const GOLD: Self = Self::rgba8(255, 203, 0, 255);
    pub const ORANGE: Self = Self::rgba8(255, 161, 0, 255);
    pub const PINK: Self = Self::rgba8(255, 109, 194, 255);
    pub const RED: Self = Self::rgba8(230, 41, 55, 255);
    pub const MAROON: Self = Self::rgba8(190, 33, 55, 255);
    pub const GREEN: Self = Self::rgba8(0, 228, 48, 255);
    pub const LIME: Self = Self::rgba8(0, 158, 47, 255);
    pub const DARKGREEN: Self = Self::rgba8(0, 117, 44, 255);
    pub const SKYBLUE: Self = Self::rgba8(102, 191, 255, 255);
    pub const CYAN: Self = Self::rgba8(38, 226, 245, 255);
    pub const BLUE: Self = Self::rgba8(0, 121, 241, 255);
    pub const DARKBLUE: Self = Self::rgba8(0, 82, 172, 255);
    pub const PURPLE: Self = Self::rgba8(200, 122, 255, 255);
    pub const VIOLET: Self = Self::rgba8(135, 60, 190, 255);
    pub const MAGENTA: Self = Self::rgba8(255, 0, 255, 255);
    pub const BEIGE: Self = Self::rgba8(211, 176, 131, 255);
    pub const BROWN: Self = Self::rgba8(127, 106, 79, 255);

    #[inline]
    #[must_use]
    pub const fn new(r: f32, g: f32, b: f32, a: f32) -> Self {
        Self { r, g, b, a }
    }

    #[inline]
    #[must_use]
    pub const fn rgb(r: f32, g: f32, b: f32) -> Self {
        Self { r, g, b, a: 1.0 }
    }

    #[inline]
    #[must_use]
    pub const fn rgba8(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self {
            r: (r as f32) / 255.0,
            g: (g as f32) / 255.0,
            b: (b as f32) / 255.0,
            a: (a as f32) / 255.0,
        }
    }

    /// Converts HSV (`hue_deg` in `0..360`, `saturation` in `0..=1`, `value` in `0..=1`) to RGBA.
    #[must_use]
    pub fn from_hsv(hue_deg: f32, saturation: f32, value: f32) -> Self {
        let s = saturation.clamp(0.0, 1.0);
        let v = value.clamp(0.0, 1.0);
        let k = |n: f32| -> f32 {
            let h = (n + hue_deg.rem_euclid(360.0) / 60.0) % 6.0;
            v - v * s * h.min(4.0 - h).clamp(0.0, 1.0)
        };
        Self::new(k(5.0), k(3.0), k(1.0), 1.0)
    }

    #[inline]
    #[must_use]
    pub const fn with_alpha(self, a: f32) -> Self {
        Self { a, ..self }
    }

    #[inline]
    #[must_use]
    pub fn lerp(self, rhs: Self, t: f32) -> Self {
        let u = t.clamp(0.0, 1.0);
        Self {
            r: self.r + (rhs.r - self.r) * u,
            g: self.g + (rhs.g - self.g) * u,
            b: self.b + (rhs.b - self.b) * u,
            a: self.a + (rhs.a - self.a) * u,
        }
    }

    #[inline]
    #[must_use]
    pub const fn to_array(self) -> [f32; 4] {
        [self.r, self.g, self.b, self.a]
    }

    #[inline]
    #[must_use]
    pub fn to_rgba8(self) -> [u8; 4] {
        [
            (self.r.clamp(0.0, 1.0) * 255.0).round() as u8,
            (self.g.clamp(0.0, 1.0) * 255.0).round() as u8,
            (self.b.clamp(0.0, 1.0) * 255.0).round() as u8,
            (self.a.clamp(0.0, 1.0) * 255.0).round() as u8,
        ]
    }

    #[inline]
    #[must_use]
    pub const fn to_vec3(self) -> Vec3 {
        Vec3::new(self.r, self.g, self.b)
    }

    #[inline]
    #[must_use]
    pub const fn to_vec4(self) -> Vec4 {
        Vec4::new(self.r, self.g, self.b, self.a)
    }
}

impl From<Color> for Vec4 {
    fn from(c: Color) -> Self {
        c.to_vec4()
    }
}

impl From<Color> for [f32; 4] {
    fn from(c: Color) -> Self {
        c.to_array()
    }
}

// ============================================================================
// 2D Geometric Primitives & Exact Overlap / Intersection Queries
// ============================================================================

/// Axis-aligned 2D rectangle (`(x, y)` top-left origin + `(width, height)` size).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

impl Rect {
    #[inline]
    #[must_use]
    pub const fn new(x: f32, y: f32, width: f32, height: f32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    #[inline]
    #[must_use]
    pub fn from_center_size(center: Vec2, size: Vec2) -> Self {
        Self {
            x: center.x - size.x * 0.5,
            y: center.y - size.y * 0.5,
            width: size.x,
            height: size.y,
        }
    }

    #[inline]
    #[must_use]
    pub const fn min(self) -> Vec2 {
        Vec2::new(self.x, self.y)
    }

    #[inline]
    #[must_use]
    pub fn max(self) -> Vec2 {
        Vec2::new(self.x + self.width, self.y + self.height)
    }

    #[inline]
    #[must_use]
    pub const fn size(self) -> Vec2 {
        Vec2::new(self.width, self.height)
    }

    #[inline]
    #[must_use]
    pub fn center(self) -> Vec2 {
        Vec2::new(self.x + self.width * 0.5, self.y + self.height * 0.5)
    }

    #[inline]
    #[must_use]
    pub fn inflated(self, pad: f32) -> Self {
        Self {
            x: self.x - pad,
            y: self.y - pad,
            width: (self.width + pad * 2.0).max(0.0),
            height: (self.height + pad * 2.0).max(0.0),
        }
    }

    #[inline]
    #[must_use]
    pub fn contains(self, pt: Vec2) -> bool {
        pt.x >= self.x
            && pt.x <= self.x + self.width
            && pt.y >= self.y
            && pt.y <= self.y + self.height
    }

    #[inline]
    #[must_use]
    pub fn overlaps(self, other: Self) -> bool {
        self.x < other.x + other.width
            && self.x + self.width > other.x
            && self.y < other.y + other.height
            && self.y + self.height > other.y
    }

    /// Returns the non-empty overlapping [`Rect`] between `self` and `other`, if any.
    #[must_use]
    pub fn intersection(self, other: Self) -> Option<Self> {
        let x0 = self.x.max(other.x);
        let y0 = self.y.max(other.y);
        let x1 = (self.x + self.width).min(other.x + other.width);
        let y1 = (self.y + self.height).min(other.y + other.height);
        if x1 > x0 && y1 > y0 {
            Some(Self::new(x0, y0, x1 - x0, y1 - y0))
        } else {
            None
        }
    }
}

/// 2D circle (`center` + `radius`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Circle {
    pub center: Vec2,
    pub radius: f32,
}

impl Circle {
    #[inline]
    #[must_use]
    pub const fn new(center: Vec2, radius: f32) -> Self {
        Self { center, radius }
    }

    #[inline]
    #[must_use]
    pub fn contains(self, pt: Vec2) -> bool {
        (pt - self.center).length_sq() <= self.radius * self.radius
    }

    #[inline]
    #[must_use]
    pub fn overlaps_circle(self, other: Self) -> bool {
        let r = self.radius + other.radius;
        (other.center - self.center).length_sq() <= r * r
    }

    #[inline]
    #[must_use]
    pub fn overlaps_rect(self, rect: Rect) -> bool {
        let closest = Vec2::new(
            self.center.x.clamp(rect.x, rect.x + rect.width),
            self.center.y.clamp(rect.y, rect.y + rect.height),
        );
        (self.center - closest).length_sq() <= self.radius * self.radius
    }
}

/// Computes the exact intersection point of two finite 2D line segments `[a0, a1]` and `[b0, b1]`.
#[must_use]
pub fn segment_intersection_2d(a0: Vec2, a1: Vec2, b0: Vec2, b1: Vec2) -> Option<Vec2> {
    let r = a1 - a0;
    let s = b1 - b0;
    let denom = r.x * s.y - r.y * s.x;
    if denom.abs() < 1e-6 {
        return None;
    }
    let qp = b0 - a0;
    let t = (qp.x * s.y - qp.y * s.x) / denom;
    let u = (qp.x * r.y - qp.y * r.x) / denom;
    if (0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&u) {
        Some(a0 + r * t)
    } else {
        None
    }
}

/// Tests whether 2D point `pt` lies inside triangle `(v0, v1, v2)`.
#[must_use]
pub fn point_in_triangle_2d(pt: Vec2, v0: Vec2, v1: Vec2, v2: Vec2) -> bool {
    let sign = |p1: Vec2, p2: Vec2, p3: Vec2| -> f32 {
        (p1.x - p3.x) * (p2.y - p3.y) - (p2.x - p3.x) * (p1.y - p3.y)
    };
    let d1 = sign(pt, v0, v1);
    let d2 = sign(pt, v1, v2);
    let d3 = sign(pt, v2, v0);
    let has_neg = (d1 < 0.0) || (d2 < 0.0) || (d3 < 0.0);
    let has_pos = (d1 > 0.0) || (d2 > 0.0) || (d3 > 0.0);
    !(has_neg && has_pos)
}

// ============================================================================
// 2D Camera & 3D Screen-Space Ray / Projection Utilities
// ============================================================================

/// 2D orthographic camera supporting smooth target follow, screen-center offset, zoom, and rotation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera2D {
    pub target: Vec2,
    pub offset: Vec2,
    pub rotation_rad: f32,
    pub zoom: f32,
}

impl Default for Camera2D {
    fn default() -> Self {
        Self {
            target: Vec2::ZERO,
            offset: Vec2::ZERO,
            rotation_rad: 0.0,
            zoom: 1.0,
        }
    }
}

impl Camera2D {
    #[must_use]
    pub const fn new(target: Vec2, offset: Vec2, zoom: f32) -> Self {
        Self {
            target,
            offset,
            rotation_rad: 0.0,
            zoom,
        }
    }

    /// Transforms a 2D world-space coordinate into screen-space pixel coordinates.
    #[inline]
    #[must_use]
    pub fn world_to_screen(&self, world_pt: Vec2) -> Vec2 {
        let rel = (world_pt - self.target) * self.zoom.max(1e-4);
        if self.rotation_rad.abs() < 1e-6 {
            self.offset + rel
        } else {
            let (s, c) = self.rotation_rad.sin_cos();
            self.offset + Vec2::new(rel.x * c - rel.y * s, rel.x * s + rel.y * c)
        }
    }

    /// Unprojects a screen-space pixel coordinate back into 2D world space.
    #[inline]
    #[must_use]
    pub fn screen_to_world(&self, screen_pt: Vec2) -> Vec2 {
        let rel = screen_pt - self.offset;
        let unrot = if self.rotation_rad.abs() < 1e-6 {
            rel
        } else {
            let (s, c) = (-self.rotation_rad).sin_cos();
            Vec2::new(rel.x * c - rel.y * s, rel.x * s + rel.y * c)
        };
        self.target + unrot / self.zoom.max(1e-4)
    }

    /// Transforms an axis-aligned world-space [`Rect`] under translation and zoom.
    #[inline]
    #[must_use]
    pub fn world_rect_to_screen(&self, rect: Rect) -> Rect {
        let z = self.zoom.max(1e-4);
        let top_left = self.world_to_screen(rect.min());
        Rect::new(top_left.x, top_left.y, rect.width * z, rect.height * z)
    }

    /// Exponentially damps `self.target` toward `goal` cleanly across variable frame rates.
    pub fn smooth_follow(&mut self, goal: Vec2, stiffness: f32, dt_sec: f32) {
        let alpha = 1.0 - (-stiffness.max(0.0) * dt_sec.max(0.0)).exp();
        self.target += (goal - self.target) * alpha;
    }
}

/// 3D world-space ray `(origin, unit_direction)` for mouse picking and spatial queries.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViewportRay {
    pub origin: Vec3,
    pub direction: Vec3,
}

impl ViewportRay {
    /// Builds a 3D perspective ray from `screen_px` within `viewport_size` (`(width, height)`).
    #[must_use]
    pub fn from_screen_px(
        screen_px: Vec2,
        viewport_size: Vec2,
        camera_eye: Vec3,
        camera_target: Vec3,
        fov_y_deg: f32,
    ) -> Self {
        let w = viewport_size.x.max(1.0);
        let h = viewport_size.y.max(1.0);
        let aspect = w / h;
        let tan_half = (fov_y_deg.clamp(15.0, 150.0).to_radians() * 0.5).tan();

        let fwd = {
            let f = (camera_target - camera_eye).normalize_or_zero();
            if f == Vec3::ZERO {
                Vec3::NEG_Z
            } else {
                f
            }
        };
        let right = {
            let r = fwd.cross(Vec3::Y).normalize_or_zero();
            if r == Vec3::ZERO {
                Vec3::X
            } else {
                r
            }
        };
        let up = right.cross(fwd).normalize_or_zero();

        let ndc_x = (2.0 * (screen_px.x / w) - 1.0) * aspect;
        let ndc_y = 1.0 - 2.0 * (screen_px.y / h);
        let dir = (fwd + right * (ndc_x * tan_half) + up * (ndc_y * tan_half)).normalize_or_zero();
        Self {
            origin: camera_eye,
            direction: dir,
        }
    }

    /// Analytical ray-sphere intersection returning closest positive hit distance `t`, if any.
    #[must_use]
    pub fn intersect_sphere(self, center: Vec3, radius: f32) -> Option<f32> {
        let oc = self.origin - center;
        let b = oc.dot(self.direction);
        let c = oc.length_sq() - radius * radius;
        let disc = b * b - c;
        if disc < 0.0 {
            return None;
        }
        let s = disc.sqrt();
        let t0 = -b - s;
        if t0 >= 0.0 {
            Some(t0)
        } else {
            let t1 = -b + s;
            (t1 >= 0.0).then_some(t1)
        }
    }

    /// Analytical slab ray-AABB intersection returning closest positive hit distance `t`, if any.
    #[must_use]
    pub fn intersect_aabb(self, min: Vec3, max: Vec3) -> Option<f32> {
        let mut t_min = 0.0_f32;
        let mut t_max = f32::INFINITY;
        for (o, d, b0, b1) in [
            (self.origin.x, self.direction.x, min.x, max.x),
            (self.origin.y, self.direction.y, min.y, max.y),
            (self.origin.z, self.direction.z, min.z, max.z),
        ] {
            if d.abs() < 1e-7 {
                if o < b0 || o > b1 {
                    return None;
                }
            } else {
                let inv = 1.0 / d;
                let mut t1 = (b0 - o) * inv;
                let mut t2 = (b1 - o) * inv;
                if t1 > t2 {
                    std::mem::swap(&mut t1, &mut t2);
                }
                t_min = t_min.max(t1);
                t_max = t_max.min(t2);
                if t_min > t_max {
                    return None;
                }
            }
        }
        Some(t_min)
    }

    /// Intersects the horizontal plane `y = plane_y`, returning the 3D world hit point.
    #[must_use]
    pub fn intersect_horizontal_plane(self, plane_y: f32) -> Option<Vec3> {
        if self.direction.y.abs() < 1e-5 {
            return None;
        }
        let t = (plane_y - self.origin.y) / self.direction.y;
        (t >= 0.0).then(|| self.origin + self.direction * t)
    }
}

/// Projects a 3D world point onto 2D viewport pixel coordinates (`None` if behind the camera).
#[must_use]
pub fn world_to_screen_px(
    world_pos: Vec3,
    viewport_size: Vec2,
    camera_eye: Vec3,
    camera_target: Vec3,
    fov_y_deg: f32,
) -> Option<Vec2> {
    let w = viewport_size.x.max(1.0);
    let h = viewport_size.y.max(1.0);
    let aspect = w / h;
    let tan_half = (fov_y_deg.clamp(15.0, 150.0).to_radians() * 0.5).tan();

    let fwd = (camera_target - camera_eye).normalize_or_zero();
    if fwd == Vec3::ZERO {
        return None;
    }
    let right = {
        let r = fwd.cross(Vec3::Y).normalize_or_zero();
        if r == Vec3::ZERO {
            Vec3::X
        } else {
            r
        }
    };
    let up = right.cross(fwd).normalize_or_zero();

    let rel = world_pos - camera_eye;
    let z = rel.dot(fwd);
    if z <= 0.05 {
        return None;
    }
    let ndc_x = rel.dot(right) / (z * tan_half * aspect);
    let ndc_y = rel.dot(up) / (z * tan_half);
    Some(Vec2::new((ndc_x * 0.5 + 0.5) * w, (0.5 - ndc_y * 0.5) * h))
}

// ============================================================================
// Standard Easing Curves (`Ease`)
// ============================================================================

/// Composable normalized `[0.0, 1.0]` easing curves for UI, camera, and gameplay tweening.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Ease {
    #[default]
    Linear,
    SineInOut,
    QuadOut,
    CubicInOut,
    BackOut,
    ElasticOut,
    BounceOut,
}

impl Ease {
    /// Evaluates the easing curve at normalized progress `t` (clamped to `[0.0, 1.0]`).
    #[must_use]
    pub fn sample(self, t: f32) -> f32 {
        let x = t.clamp(0.0, 1.0);
        match self {
            Self::Linear => x,
            Self::SineInOut => -((PI * x).cos() - 1.0) * 0.5,
            Self::QuadOut => 1.0 - (1.0 - x) * (1.0 - x),
            Self::CubicInOut => {
                if x < 0.5 {
                    4.0 * x * x * x
                } else {
                    1.0 - (-2.0 * x + 2.0).powi(3) * 0.5
                }
            }
            Self::BackOut => {
                let c1 = 1.701_58_f32;
                let c3 = c1 + 1.0;
                let xm1 = x - 1.0;
                1.0 + c3 * xm1 * xm1 * xm1 + c1 * xm1 * xm1
            }
            Self::ElasticOut => {
                if x <= 0.0 || x >= 1.0 {
                    x
                } else {
                    2.0_f32.powf(-10.0 * x) * ((x * 10.0 - 0.75) * (TAU / 3.0)).sin() + 1.0
                }
            }
            Self::BounceOut => bounce_out_scalar(x),
        }
    }

    /// Interpolates between `start` and `end` along `self` at normalized progress `t`.
    #[inline]
    #[must_use]
    pub fn tween(self, start: f32, end: f32, t: f32) -> f32 {
        let _ = FRAC_PI_2;
        start + (end - start) * self.sample(t)
    }
}

fn bounce_out_scalar(mut x: f32) -> f32 {
    let n1 = 7.5625_f32;
    let d1 = 2.75_f32;
    if x < 1.0 / d1 {
        n1 * x * x
    } else if x < 2.0 / d1 {
        x -= 1.5 / d1;
        n1 * x * x + 0.75
    } else if x < 2.5 / d1 {
        x -= 2.25 / d1;
        n1 * x * x + 0.9375
    } else {
        x -= 2.625 / d1;
        n1 * x * x + 0.984_375
    }
}

// ============================================================================
// 8. Reusable 3D Camera Rig (`Orbit`, `FreeFly`, `FirstPerson`, `ThirdPerson`, `RtsPanZoom`)
// ============================================================================

/// Canonical 3D camera control archetype shared across FPS, RPG, 3rd-person action, RTS, and orbital viewers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CameraRigMode3D {
    #[default]
    Orbit,
    FreeFly,
    FirstPerson,
    ThirdPerson,
    RtsPanZoom,
}

impl CameraRigMode3D {
    pub const ALL: [Self; 5] = [
        Self::Orbit,
        Self::FreeFly,
        Self::FirstPerson,
        Self::ThirdPerson,
        Self::RtsPanZoom,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Orbit => "ORBITAL",
            Self::FreeFly => "FREE FLY",
            Self::FirstPerson => "FIRST PERSON",
            Self::ThirdPerson => "THIRD PERSON",
            Self::RtsPanZoom => "RTS PAN/ZOOM",
        }
    }

    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::Orbit => Self::FreeFly,
            Self::FreeFly => Self::FirstPerson,
            Self::FirstPerson => Self::ThirdPerson,
            Self::ThirdPerson => Self::RtsPanZoom,
            Self::RtsPanZoom => Self::Orbit,
        }
    }
}

/// Zero-allocation 3D camera controller unifying yaw/pitch mouselook, scroll zoom, orbital turntables,
/// 6-DOF/WASD free-fly, FPS/TPS character follow, and RTS ground pan/zoom.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraRig3D {
    pub mode: CameraRigMode3D,
    pub focus: Vec3,
    pub eye: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub move_speed: f32,
    pub look_sensitivity: f32,
    pub zoom_speed: f32,
    pub eye_height: f32,
}

impl Default for CameraRig3D {
    fn default() -> Self {
        Self::orbit(Vec3::ZERO, 8.5, 0.4, -0.28)
    }
}

impl CameraRig3D {
    #[must_use]
    pub fn orbit(focus: Vec3, distance: f32, yaw: f32, pitch: f32) -> Self {
        let mut rig = Self {
            mode: CameraRigMode3D::Orbit,
            focus,
            eye: focus,
            yaw,
            pitch: pitch.clamp(-1.45, 1.45),
            distance: distance.max(0.25),
            move_speed: 6.5,
            look_sensitivity: 0.0035,
            zoom_speed: 0.75,
            eye_height: 1.15,
        };
        let (eye, _) = rig.eye_and_target();
        rig.eye = eye;
        rig
    }

    #[must_use]
    pub fn free_fly(eye: Vec3, yaw: f32, pitch: f32) -> Self {
        Self {
            mode: CameraRigMode3D::FreeFly,
            focus: eye,
            eye,
            yaw,
            pitch: pitch.clamp(-1.45, 1.45),
            distance: 6.0,
            move_speed: 7.5,
            look_sensitivity: 0.0035,
            zoom_speed: 0.75,
            eye_height: 1.15,
        }
    }

    #[must_use]
    pub fn rts_pan_zoom(focus: Vec3, distance: f32, pitch: f32) -> Self {
        let mut rig = Self::orbit(focus, distance, 0.0, pitch.clamp(-1.45, -0.25));
        rig.mode = CameraRigMode3D::RtsPanZoom;
        rig.move_speed = 14.0;
        rig
    }

    /// 3D view forward unit vector derived from `(yaw, pitch)` (`0` yaw looks along `-Z`).
    #[must_use]
    pub fn forward(&self) -> Vec3 {
        let (sp, cp) = self.pitch.sin_cos();
        let (sy, cy) = self.yaw.sin_cos();
        Vec3::new(sy * cp, sp, -cy * cp).normalize_or_zero()
    }

    /// Horizontal XZ forward unit vector (`y = 0`) for FPS/TPS/RTS ground movement.
    #[must_use]
    pub fn flat_forward(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        Vec3::new(sy, 0.0, -cy).normalize_or_zero()
    }

    /// Horizontal XZ right unit vector (`+X` when `yaw == 0`).
    #[must_use]
    pub fn right(&self) -> Vec3 {
        self.flat_forward().cross(Vec3::Y).normalize_or_zero()
    }

    /// Applies raw `(dx, dy)` pixel mouse motion to `(yaw, pitch)` with pitch clamping.
    pub fn rotate_mouse(&mut self, delta_px: (f32, f32)) {
        self.yaw += delta_px.0 * self.look_sensitivity;
        let min_p = if self.mode == CameraRigMode3D::RtsPanZoom {
            -1.48
        } else {
            -1.42
        };
        let max_p = if self.mode == CameraRigMode3D::RtsPanZoom {
            -0.22
        } else {
            1.42
        };
        self.pitch = (self.pitch - delta_px.1 * self.look_sensitivity).clamp(min_p, max_p);
    }

    /// Adjusts `distance` from vertical scroll wheel input within `[min_dist, max_dist]`.
    pub fn zoom_wheel(&mut self, wheel_delta: f32, min_dist: f32, max_dist: f32) {
        if wheel_delta.abs() > 1e-4 {
            self.distance =
                (self.distance - wheel_delta * self.zoom_speed).clamp(min_dist.max(0.1), max_dist);
        }
    }

    /// Integrates directional input (`move_xz` where `x` = right, `y` = `-Z`/`+Z` from `wasd_or_arrows_2d`,
    /// plus optional `vertical` lift for `FreeFly` `Q`/`E`) over `dt` seconds.
    pub fn step(&mut self, move_xz: Vec2, vertical: f32, dt: f32) {
        if dt <= 0.0 {
            return;
        }
        let right = self.right();
        match self.mode {
            CameraRigMode3D::FreeFly => {
                let fwd = self.forward();
                let wish = right * move_xz.x + fwd * (-move_xz.y) + Vec3::Y * vertical;
                if wish.length_sq() > 0.0 {
                    self.eye += wish.normalize_or_zero() * (self.move_speed * dt);
                }
            }
            CameraRigMode3D::FirstPerson
            | CameraRigMode3D::ThirdPerson
            | CameraRigMode3D::RtsPanZoom
            | CameraRigMode3D::Orbit => {
                let flat_fwd = self.flat_forward();
                let wish = right * move_xz.x + flat_fwd * (-move_xz.y);
                if wish.length_sq() > 0.0 {
                    let zoom_scale = if self.mode == CameraRigMode3D::RtsPanZoom {
                        (self.distance * 0.12).clamp(0.5, 4.0)
                    } else {
                        1.0
                    };
                    self.focus += wish.normalize_or_zero() * (self.move_speed * zoom_scale * dt);
                }
            }
        }
    }

    /// Evaluates `(camera_eye, camera_target)` for `SceneEnvironment`.
    #[must_use]
    pub fn eye_and_target(&self) -> (Vec3, Vec3) {
        let fwd = self.forward();
        match self.mode {
            CameraRigMode3D::Orbit | CameraRigMode3D::RtsPanZoom => {
                let target = self.focus;
                let eye = target - fwd * self.distance;
                (eye, target)
            }
            CameraRigMode3D::FreeFly => (self.eye, self.eye + fwd * 6.0),
            CameraRigMode3D::FirstPerson => {
                let eye = self.focus + Vec3::Y * self.eye_height;
                (eye, eye + fwd * 6.0)
            }
            CameraRigMode3D::ThirdPerson => {
                let target = self.focus + Vec3::Y * (self.eye_height * 0.72);
                let eye = target - fwd * self.distance + Vec3::Y * 0.45;
                (eye, target)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rect_circle_segment_camera2d_viewport_ray_and_ease_roundtrip() {
        let a = Rect::new(10.0, 20.0, 100.0, 80.0);
        let b = Rect::new(60.0, 50.0, 90.0, 70.0);
        let ov = a.intersection(b).expect("overlapping rects");
        assert_eq!(ov, Rect::new(60.0, 50.0, 50.0, 50.0));
        assert!(Circle::new(Vec2::new(5.0, 25.0), 8.0).overlaps_rect(a));

        let cross = segment_intersection_2d(
            Vec2::new(0.0, 0.0),
            Vec2::new(10.0, 10.0),
            Vec2::new(0.0, 10.0),
            Vec2::new(10.0, 0.0),
        )
        .unwrap();
        assert!((cross - Vec2::new(5.0, 5.0)).length() < 1e-4);

        let cam = Camera2D::new(Vec2::new(100.0, 50.0), Vec2::new(640.0, 360.0), 2.0);
        let p_world = Vec2::new(130.0, 35.0);
        let p_screen = cam.world_to_screen(p_world);
        assert!((cam.screen_to_world(p_screen) - p_world).length() < 1e-4);

        let vp = Vec2::new(1280.0, 720.0);
        let eye = Vec3::new(0.0, 2.0, 6.0);
        let target = Vec3::ZERO;
        let sphere_pos = Vec3::new(1.5, 0.5, -2.0);
        let px = world_to_screen_px(sphere_pos, vp, eye, target, 60.0).unwrap();
        let ray = ViewportRay::from_screen_px(px, vp, eye, target, 60.0);
        assert!(ray.intersect_sphere(sphere_pos, 0.5).is_some());

        for curve in [
            Ease::Linear,
            Ease::SineInOut,
            Ease::QuadOut,
            Ease::CubicInOut,
            Ease::BackOut,
            Ease::ElasticOut,
            Ease::BounceOut,
        ] {
            assert!((curve.sample(0.0)).abs() < 1e-4);
            assert!((curve.sample(1.0) - 1.0).abs() < 1e-4);
        }
        let c = Color::from_hsv(120.0, 1.0, 1.0);
        assert!(c.g > 0.95 && c.r < 0.05 && c.b < 0.05);

        let mut rig = CameraRig3D::orbit(Vec3::ZERO, 10.0, 0.0, -0.4);
        rig.zoom_wheel(2.0, 2.0, 20.0);
        assert!(rig.distance < 10.0);
        for mode in CameraRigMode3D::ALL {
            rig.mode = mode;
            rig.step(Vec2::new(1.0, -1.0), 0.5, 1.0 / 60.0);
            let (eye3, tgt3) = rig.eye_and_target();
            assert!((tgt3 - eye3).length() > 0.1);
        }
    }
}
