//! Minimal zero-dependency 3D math and critically damped spring kinematics.

#[derive(Clone, Copy, Debug, Default)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub const ZERO: Vec3 = Vec3 { x: 0.0, y: 0.0, z: 0.0 };
    pub const X: Vec3 = Vec3 { x: 1.0, y: 0.0, z: 0.0 };
    pub const Y: Vec3 = Vec3 { x: 0.0, y: 1.0, z: 0.0 };
    pub const Z: Vec3 = Vec3 { x: 0.0, y: 0.0, z: 1.0 };

    #[inline]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }
    #[inline]
    pub fn add(self, b: Self) -> Self {
        Self::new(self.x + b.x, self.y + b.y, self.z + b.z)
    }
    #[inline]
    pub fn sub(self, b: Self) -> Self {
        Self::new(self.x - b.x, self.y - b.y, self.z - b.z)
    }
    #[inline]
    pub fn scale(self, s: f32) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }
    #[inline]
    pub fn dot(self, b: Self) -> f32 {
        self.x * b.x + self.y * b.y + self.z * b.z
    }
    #[inline]
    pub fn cross(self, b: Self) -> Self {
        Self::new(
            self.y * b.z - self.z * b.y,
            self.z * b.x - self.x * b.z,
            self.x * b.y - self.y * b.x,
        )
    }
    #[inline]
    pub fn len_sq(self) -> f32 {
        self.dot(self)
    }
    #[inline]
    pub fn len(self) -> f32 {
        self.len_sq().sqrt()
    }
    #[inline]
    pub fn norm(self) -> Self {
        let l = self.len();
        if l > 1e-6 { self.scale(1.0 / l) } else { Self::Y }
    }
    #[inline]
    pub fn lerp(self, b: Self, t: f32) -> Self {
        Self::new(
            self.x + (b.x - self.x) * t,
            self.y + (b.y - self.y) * t,
            self.z + (b.z - self.z) * t,
        )
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Mat4 {
    /// Column-major 4x4 matrix compatible with WebGL2 uniforms.
    pub m: [f32; 16],
}

impl Mat4 {
    pub const IDENTITY: Self = Self {
        m: [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ],
    };

    #[inline]
    pub fn translate(v: Vec3) -> Self {
        let mut r = Self::IDENTITY;
        r.m[12] = v.x;
        r.m[13] = v.y;
        r.m[14] = v.z;
        r
    }

    #[inline]
    pub fn scale(v: Vec3) -> Self {
        let mut r = Self::IDENTITY;
        r.m[0] = v.x;
        r.m[5] = v.y;
        r.m[10] = v.z;
        r
    }

    #[inline]
    pub fn rot_x(a: f32) -> Self {
        let (s, c) = (a.sin(), a.cos());
        let mut r = Self::IDENTITY;
        r.m[5] = c;
        r.m[6] = s;
        r.m[9] = -s;
        r.m[10] = c;
        r
    }

    #[inline]
    pub fn rot_y(a: f32) -> Self {
        let (s, c) = (a.sin(), a.cos());
        let mut r = Self::IDENTITY;
        r.m[0] = c;
        r.m[2] = -s;
        r.m[8] = s;
        r.m[10] = c;
        r
    }

    #[inline]
    pub fn rot_z(a: f32) -> Self {
        let (s, c) = (a.sin(), a.cos());
        let mut r = Self::IDENTITY;
        r.m[0] = c;
        r.m[1] = s;
        r.m[4] = -s;
        r.m[5] = c;
        r
    }

    #[inline]
    pub fn euler_yxz(yaw: f32, pitch: f32, roll: f32) -> Self {
        Self::rot_y(yaw).mul(Self::rot_x(pitch)).mul(Self::rot_z(roll))
    }

    #[inline]
    pub fn mul(self, b: Self) -> Self {
        let mut o = [0.0f32; 16];
        for c in 0..4 {
            for r in 0..4 {
                o[c * 4 + r] = self.m[r] * b.m[c * 4]
                    + self.m[4 + r] * b.m[c * 4 + 1]
                    + self.m[8 + r] * b.m[c * 4 + 2]
                    + self.m[12 + r] * b.m[c * 4 + 3];
            }
        }
        Self { m: o }
    }

    #[inline]
    pub fn transform_point(self, p: Vec3) -> Vec3 {
        Vec3::new(
            self.m[0] * p.x + self.m[4] * p.y + self.m[8] * p.z + self.m[12],
            self.m[1] * p.x + self.m[5] * p.y + self.m[9] * p.z + self.m[13],
            self.m[2] * p.x + self.m[6] * p.y + self.m[10] * p.z + self.m[14],
        )
    }

    /// Turns toward the rotation of `to` by the share `t`, and moves the origin along.
    pub fn blend(self, to: Self, t: f32) -> Self {
        let axis = |m: &Self, i: usize| Vec3::new(m.m[i], m.m[i + 1], m.m[i + 2]);
        let (mut spin, mut trace) = (Vec3::ZERO, 0.0);
        for i in [0, 4, 8] {
            spin = spin.add(axis(&self, i).cross(axis(&to, i)));
            trace += axis(&self, i).dot(axis(&to, i));
        }
        let (k, a) = (spin.norm(), t * (0.5 * spin.len()).atan2(0.5 * (trace - 1.0)));
        let turn = |v: Vec3| v.scale(a.cos()).add(k.cross(v).scale(a.sin())).add(k.scale(k.dot(v) * (1.0 - a.cos())));
        Self::from_basis(axis(&self, 12).lerp(axis(&to, 12), t), turn(axis(&self, 0)), turn(axis(&self, 4)), turn(axis(&self, 8)))
    }

    /// Inverse of a rigid matrix.
    pub fn inverse(self) -> Self {
        let m = self.m;
        let row = |i: usize| Vec3::new(m[i], m[i + 4], m[i + 8]);
        let back = |i: usize| -(m[i] * m[12] + m[i + 1] * m[13] + m[i + 2] * m[14]);
        Self::from_basis(Vec3::new(back(0), back(4), back(8)), row(0), row(1), row(2))
    }

    pub fn from_basis(pos: Vec3, right: Vec3, up: Vec3, fwd: Vec3) -> Self {
        Self {
            m: [
                right.x, right.y, right.z, 0.0,
                up.x, up.y, up.z, 0.0,
                fwd.x, fwd.y, fwd.z, 0.0,
                pos.x, pos.y, pos.z, 1.0,
            ],
        }
    }
}

/// Second-order spring-damper for weighty, silky, interruptible motion.
#[derive(Clone, Copy, Debug, Default)]
pub struct Spring {
    pub value: f32,
    pub vel: f32,
    pub omega: f32,
    pub zeta: f32,
}

impl Spring {
    pub const fn new(value: f32, omega: f32, zeta: f32) -> Self {
        Self { value, vel: 0.0, omega, zeta }
    }

    #[inline]
    pub fn step(&mut self, target: f32, dt: f32) -> f32 {
        let sub = if dt > 0.012 { 3 } else { 1 };
        let h = dt / sub as f32;
        for _ in 0..sub {
            let f = -self.omega * self.omega * (self.value - target)
                - 2.0 * self.zeta * self.omega * self.vel;
            self.vel += f * h;
            self.value += self.vel * h;
        }
        self.value
    }
}

#[inline]
pub fn clamp(x: f32, lo: f32, hi: f32) -> f32 {
    if x < lo { lo } else if x > hi { hi } else { x }
}

/// Smoothstep supporting both ascending (`e0 < e1`) and descending (`e0 > e1`) edge pairs.
#[inline]
pub fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let d = e1 - e0;
    let t = if d.abs() < 1e-6 {
        if x < e0 { 0.0 } else { 1.0 }
    } else {
        clamp((x - e0) / d, 0.0, 1.0)
    };
    t * t * (3.0 - 2.0 * t)
}

#[inline]
pub fn gauss(x: f32, center: f32, width: f32) -> f32 {
    let d = (x - center) / width;
    (-d * d).exp()
}

/// Analytical two-bone inverse kinematics returning bend joint position.
pub fn two_bone_ik(root: Vec3, target: Vec3, l1: f32, l2: f32, pole: Vec3) -> (Vec3, Vec3) {
    let to_t = target.sub(root);
    let raw_d = to_t.len();
    let max_d = (l1 + l2) * 0.996;
    let min_d = (l1 - l2).abs() + 0.005;
    let d = clamp(raw_d, min_d, max_d);
    let dir = if raw_d > 1e-5 { to_t.scale(1.0 / raw_d) } else { Vec3::new(0.0, -1.0, 0.0) };
    let clamped_target = root.add(dir.scale(d));

    let cos_a = clamp((l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d), -1.0, 1.0);
    let sin_a = (1.0 - cos_a * cos_a).max(0.0).sqrt();

    let proj = pole.sub(dir.scale(pole.dot(dir)));
    let bend_dir = if proj.len_sq() > 1e-6 { proj.norm() } else { Vec3::Z };

    let mid = root.add(dir.scale(cos_a * l1)).add(bend_dir.scale(sin_a * l1));
    (mid, clamped_target)
}
