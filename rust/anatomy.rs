//! Procedural high-detail humanoid mesh builder modeled directly after the porcelain
//! lab-robot reference studies. Every plate is built in its own bone-local coordinate
//! frame (origin = joint pivot) with smooth continuous normals, crisp ceramic seams,
//! recessed dark orbital sockets with beveled almond eyelids, conformal ear-hub collars,
//! athletic tapered torso/waist/pelvis geometry, and machined rotary joints.

use crate::math::{bezier3, clamp, gauss, gauss2, smoothstep, Vec3};
use crate::mesh::*;
use std::f32::consts::{FRAC_PI_2, PI, TAU};

// --- Bone palette indices (MAX_BONES = 76, uploaded as one std140 uniform block) ---
pub const MAX_BONES: usize = 76;

pub const B_WORLD: u32 = 0;
pub const B_PELVIS: u32 = 1;
pub const B_AB_LOWER: u32 = 2;
pub const B_AB_MID: u32 = 3;
pub const B_THORAX: u32 = 4;
pub const B_NECK_LOW: u32 = 5;
pub const B_NECK_UP: u32 = 6;
pub const B_HEAD: u32 = 7;
pub const B_JAW: u32 = 8;
pub const B_EYE_L: u32 = 9;
pub const B_EYE_R: u32 = 10;
pub const B_LID_UP_L: u32 = 11;
pub const B_LID_LO_L: u32 = 12;
pub const B_LID_UP_R: u32 = 13;
pub const B_LID_LO_R: u32 = 14;
pub const B_EAR_OUT_L: u32 = 15;
pub const B_EAR_IN_L: u32 = 16;
pub const B_EAR_OUT_R: u32 = 17;
pub const B_EAR_IN_R: u32 = 18;
pub const B_CLAV_L: u32 = 19;
pub const B_CLAV_R: u32 = 20;
pub const B_UPPER_ARM_L: u32 = 21;
pub const B_FOREARM_L: u32 = 22;
pub const B_HAND_L: u32 = 23;
pub const B_UPPER_ARM_R: u32 = 24;
pub const B_FOREARM_R: u32 = 25;
pub const B_HAND_R: u32 = 26;
pub const B_THIGH_L: u32 = 27;
pub const B_SHIN_L: u32 = 28;
pub const B_FOOT_L: u32 = 29;
pub const B_THIGH_R: u32 = 30;
pub const B_SHIN_R: u32 = 31;
pub const B_FOOT_R: u32 = 32;

// 5 fingers x 3 phalanx bones each, thumb first: finger f, phalanx k = B_FINGERS_* + 3 f + k.
pub const B_FINGERS_L: u32 = 33; // 33..47
pub const B_FINGERS_R: u32 = 48; // 48..62

pub const B_NECK_PISTON_0: u32 = 63;
pub const B_NECK_PISTON_1: u32 = 64;
pub const B_NECK_PISTON_2: u32 = 65;
pub const B_NECK_PISTON_3: u32 = 66;
pub const B_WAIST_STRUT_L0: u32 = 67;
pub const B_WAIST_STRUT_L1: u32 = 68;
pub const B_WAIST_STRUT_R0: u32 = 69;
pub const B_WAIST_STRUT_R1: u32 = 70;
pub const B_NECK_TENDON_L: u32 = 71;
pub const B_NECK_TENDON_R: u32 = 72;
pub const B_SPINE_CORE: u32 = 73;
pub const B_TOE_L: u32 = 74;
pub const B_TOE_R: u32 = 75;

// --- Anatomical canonical dimensions (meters, feet on Y=0, facing +Z) ---
pub const PELVIS_Y: f32 = 0.938;
pub const HIP_X: f32 = 0.086;
pub const HIP_Y_OFF: f32 = -0.022;
pub const THIGH_LEN: f32 = 0.426;
pub const SHIN_LEN: f32 = 0.420;
pub const ANKLE_Y: f32 = 0.072;

pub const AB_LOW_OFF: Vec3 = Vec3::new(0.0, 0.076, 0.0);
pub const AB_MID_OFF: Vec3 = Vec3::new(0.0, 0.084, 0.0);
pub const THORAX_OFF: Vec3 = Vec3::new(0.0, 0.088, 0.0);
pub const NECK_LOW_OFF: Vec3 = Vec3::new(0.0, 0.232, -0.008);
pub const NECK_UP_OFF: Vec3 = Vec3::new(0.0, 0.038, 0.003);
pub const HEAD_OFF: Vec3 = Vec3::new(0.0, 0.040, 0.006);

pub const EYE_LOCAL_X: f32 = 0.0282;
pub const EYE_LOCAL_Y: f32 = 0.104;
pub const EYE_LOCAL_Z: f32 = 0.0655;
pub const EYE_RADIUS: f32 = 0.0142;

// Elliptical eye-orbit region in the face plane (|x|, y): the eyelid mesh covers rho <= 1.
const ORBIT_CX: f32 = EYE_LOCAL_X + 0.0010;
const ORBIT_CY: f32 = EYE_LOCAL_Y;
const ORBIT_AX: f32 = 0.0215;
const ORBIT_AUP: f32 = 0.0132;
const ORBIT_ADN: f32 = 0.0104;
// Head shell sinks under the eyelid mesh from ORBIT_RECESS to ORBIT_SUNK (ORBIT_DEPTH); outside
// ORBIT_RECESS only a <= 0.5 mm sink remains under the face rings. Full depth is reached before
// the lid region starts, which dips up to ~13 mm.
const ORBIT_RECESS: f32 = 0.84;
const ORBIT_SUNK: f32 = 0.74;
const ORBIT_DEPTH: f32 = 0.020;
// Eyelid mesh lies exactly on the face surface from ORBIT_FACE out to rho = 1.
const ORBIT_FACE: f32 = 0.72;
// Almond aperture lateral half-angle on the eyeball (rad).
const LID_LON: f32 = 0.95;
// Radii around the eye centre: eyeball < lower blink lid < upper blink lid < mask margin < lid clearance.
const R_LID_LO: f32 = EYE_RADIUS + 0.00025;
const R_LID_UP: f32 = EYE_RADIUS + 0.0005;
const R_MARGIN: f32 = EYE_RADIUS + 0.0009;
const R_CLEAR: f32 = EYE_RADIUS + 0.0016;

pub const EAR_LOCAL_X: f32 = 0.0615;
pub const EAR_LOCAL_Y: f32 = 0.098;
pub const EAR_LOCAL_Z: f32 = -0.014;

pub const CLAV_X: f32 = 0.044;
pub const CLAV_Y: f32 = 0.212;
pub const CLAV_Z: f32 = 0.004;
pub const SHOULDER_FROM_CLAV_X: f32 = 0.130;
pub const SHOULDER_FROM_CLAV_Y: f32 = -0.022;
pub const SHOULDER_FROM_CLAV_Z: f32 = -0.008;
pub const UPPER_ARM_LEN: f32 = 0.285;

/// Brushed satin radius of the upper arm at a bone-local height.
/// The lathe, the deltoid hem, and the bicep cuff all sit on this profile.
pub fn upper_arm_satin_r(y: f32) -> f32 {
    let t = clamp((-0.018 - y) / (UPPER_ARM_LEN - 0.028), 0.0, 1.0);
    0.034 - 0.006 * t + 0.004 * (t * PI).sin()
}
pub const FOREARM_LEN: f32 = 0.258;

/// Toe-cap hinge across the ball of the foot, in foot-bone space (floor at y = -ANKLE_Y).
/// The toe cap bone sits here; a heel lift pivots the rest of the foot about this axis.
pub const TOE_HINGE: Vec3 = Vec3::new(0.0, 0.012 - ANKLE_Y, 0.096);

/// One finger chain in hand-bone space (palm faces -side x, thumb side is +z, fingers run -y).
pub struct Finger {
    /// MCP knuckle (thumb: CMC base); x is mirrored by the side sign.
    pub anchor: Vec3,
    /// Phalanx radius at the knuckle.
    pub r: f32,
    /// Bone lengths: P1, P2, P3 (thumb: metacarpal, proximal, distal).
    pub len: [f32; 3],
}

/// Thumb first, then index..pinky. MCP knuckles follow `knuckle_y`'s arc.
pub const FINGERS: [Finger; 5] = [
    Finger { anchor: Vec3::new(-0.008, -0.024, 0.024), r: 0.0090, len: [0.040, 0.030, 0.025] },
    Finger { anchor: Vec3::new(0.0, -0.0830, 0.0255), r: 0.0080, len: [0.038, 0.024, 0.019] },
    Finger { anchor: Vec3::new(0.0, -0.0870, 0.0085), r: 0.0083, len: [0.042, 0.027, 0.020] },
    Finger { anchor: Vec3::new(0.0, -0.0851, -0.0085), r: 0.0078, len: [0.039, 0.025, 0.019] },
    Finger { anchor: Vec3::new(0.0, -0.0780, -0.0245), r: 0.0066, len: [0.031, 0.019, 0.017] },
];

/// Knuckle-line arc in hand space: y of the MCP joints as a function of z (middle finger lowest).
fn knuckle_y(z: f32) -> f32 {
    -0.0868 - 0.110 * z + 10.2 * z * z
}

pub fn build_humanoid_mesh() -> Mesh {
    let mut m = Mesh::with_capacity(96_000, 180_000);

    build_lab_floor(&mut m);
    build_head(&mut m);
    build_eyes_and_lids(&mut m);
    build_ear_hubs(&mut m);
    build_neck(&mut m);
    build_thorax(&mut m);
    build_abdomen_and_pelvis(&mut m);
    build_arms(&mut m);
    build_legs(&mut m);
    build_dynamic_struts(&mut m);

    m
}

/// Infinite alabaster lab floor with etched radial calibration geometry.
fn build_lab_floor(m: &mut Mesh) {
    let r_max = 18.0;
    let rings = 32;
    let segs = 96;
    let base = m.vertex_count();
    let cols = segs + 1;
    for j in 0..=rings {
        let t = j as f32 / rings as f32;
        let r = r_max * t * t;
        for i in 0..cols {
            let u = i as f32 / segs as f32;
            let a = u * TAU;
            m.push_vert(
                Vec3::new(r * a.cos(), 0.0, r * a.sin()),
                Vec3::Y,
                u,
                r,
                MAT_FLOOR_CYC,
                1.0,
                B_WORLD,
                0.0,
            );
        }
    }
    for j in 0..rings {
        for i in 0..segs {
            let a = base + (j * cols + i) as u32;
            m.quad(a, a + 1, a + cols as u32 + 1, a + cols as u32);
        }
    }
}

/// Classic serene profile depth contribution along the midline for realistic Greco-Roman
/// nose, brow, lips, philtrum, and gracefully tapered oval chin (matching image-1.png).
#[inline]
fn profile_relief(ax: f32, y: f32, front: f32) -> (f32, f32, f32) {
    let forehead = gauss2(ax, y, 0.0, 0.156, 0.050, 0.034) * front;
    let brow = gauss2(ax, y, 0.027, 0.124, 0.024, 0.009) * front;
    let glabella = gauss2(ax, y, 0.0, 0.120, 0.012, 0.007) * front;
    let nasion_dip = gauss2(ax, y, 0.0, 0.111, 0.014, 0.008) * front;

    // Refined straight classic nose (nasion 0.111 -> tip 0.069 -> subnasale 0.057)
    let nose_t = smoothstep(0.112, 0.069, y);
    let nose_w = 0.0054 + 0.0040 * nose_t;
    let nose_env = smoothstep(0.116, 0.105, y) * smoothstep(0.056, 0.068, y);
    let nose_ridge = (-((ax / nose_w).powi(2))).exp() * nose_env * front;
    let nose_proj = (0.0020 + 0.0122 * nose_t) * nose_ridge;
    let nose_tip = gauss2(ax, y, 0.0, 0.068, 0.0062, 0.0064) * front;
    let alar = gauss2(ax, y, 0.0082, 0.063, 0.0042, 0.0040) * front;
    let nostril = gauss2(ax, y, 0.0050, 0.0585, 0.0026, 0.0019) * front;
    let subnasale = gauss2(ax, y, 0.0, 0.0560, 0.0095, 0.0036) * front;

    // Calm closed porcelain lips: soft volumes only. The parting line itself (y ~ 0.0430) is drawn
    // per pixel in PBR_FS, because a 1 mm crease is finer than the head grid can carry cleanly.
    let philtrum = gauss2(ax, y, 0.0, 0.0515, 0.0026, 0.0045) * front;
    let lip_w = smoothstep(0.025, 0.004, ax) * front;
    let cupid_dip = 1.0 - 0.14 * gauss(ax, 0.0, 0.0038);
    let upper_lip = gauss(y, 0.0478, 0.0040) * lip_w * cupid_dip;
    let lower_lip = gauss(y, 0.0372, 0.0050) * smoothstep(0.022, 0.003, ax) * front;
    let lip_corner = gauss2(ax, y, 0.023, 0.0420, 0.0040, 0.0036) * front;

    // Soft mentolabial hollow (0.028) + poised oval chin sitting cleanly below lower lip (0.017)
    let mento = gauss2(ax, y, 0.0, 0.0280, 0.015, 0.0046) * front;
    let chin_dome = gauss2(ax, y, 0.0, 0.0165, 0.0155, 0.0110) * front;

    let dz = 0.0042 * forehead
        + 0.0038 * brow
        + 0.0010 * glabella
        - 0.0046 * nasion_dip
        + nose_proj
        + 0.0046 * nose_tip
        + 0.0022 * alar
        - 0.0026 * nostril
        - 0.0024 * subnasale
        - 0.0016 * philtrum
        + 0.0058 * upper_lip
        + 0.0060 * lower_lip
        - 0.0022 * lip_corner
        - 0.0036 * mento
        + 0.0102 * chin_dome;

    let dx_alar = 0.0010 * alar;
    let dark = clamp(0.30 * nostril + 0.16 * lip_corner + 0.10 * nasion_dip, 0.0, 0.60);
    (dz, dx_alar, dark)
}

/// One sample of the porcelain cranium/face shell (before the eye-orbit recess).
struct HeadPt {
    p: Vec3,
    ao: f32,
    /// Buried inside the ear-hub gasket: no shell triangles here.
    skip: bool,
}

/// Sculpted head shell at grid parameters `u` (0..1 around, 0.5 = +Z front) and `v` (0 = crown,
/// 1 = sub-mandibular pole). Shared by the shell grid and the eyelid mesh so both lie on one surface.
fn head_point(u: f32, v: f32) -> HeadPt {
    let phi = v * PI;
    let sp = phi.sin();
    let cp = phi.cos();
    let th = (u - 0.5) * TAU; // 0 = +Z front, +-PI = -Z occiput
    let sx = th.sin();
    let cz = th.cos();

    let x0 = sp * sx;
    let y0 = cp;
    let z0 = sp * cz;

    // Classic balanced cranium proportions
    let mut rx = 0.0730;
    let mut rz = 0.0945;

    // Gentle parietal width & occipital fullness (matches image-1.png side silhouette)
    let parietal = gauss(y0, 0.28, 0.42) * (1.0 - smoothstep(0.20, 0.85, z0));
    rx += 0.0044 * parietal;
    let occ = gauss(y0, 0.14, 0.44) * smoothstep(0.05, -0.85, z0);
    rz += 0.0095 * occ;

    // Graceful oval mandibular taper (eliminates wide boxy chin shelf in front view)
    let lower_t = smoothstep(0.14, -0.90, y0);
    let jaw_narrow = 1.0 - 0.40 * lower_t.powf(1.22) * smoothstep(-0.28, 0.72, z0);
    rx *= jaw_narrow;

    // Proper facial height so nose, cupid's-bow lips, and oval chin sit cleanly on front face
    let pole_tuck = smoothstep(-0.68, -1.0, y0);
    let front_keep = smoothstep(-0.14, 0.78, cz);

    let mut x = x0 * rx;
    let chin_y_drop = 0.012 * gauss(y0, -0.80, 0.26) * front_keep * (1.0 - smoothstep(0.0, 0.70, x0.abs()));
    let mut y = 0.106 + y0 * 0.104 - chin_y_drop + 0.014 * pole_tuck;
    // Forward lower-face profile aligning lips & chin vertically under nose (image-1.png)
    let z_chin_shift = 0.036 * smoothstep(0.02, -0.86, y0) * (1.0 - 0.68 * pole_tuck) * front_keep;
    let mut z = -0.005 + z0 * rz + z_chin_shift - 0.010 * pole_tuck;

    // Delicate mandibular angle curving smoothly upward toward ear bezel
    let jaw_corner = gauss2(x.abs(), y, 0.043, 0.048, 0.016, 0.022) * smoothstep(-0.35, 0.35, cz);
    x += x.signum() * 0.0022 * jaw_corner;
    let sub_mand = smoothstep(0.056, 0.008, y) * smoothstep(0.22, -0.58, z0);
    y += 0.028 * sub_mand;
    z += 0.012 * sub_mand;

    let ax = x.abs();
    let front = smoothstep(0.12, 0.70, cz) * (1.0 - smoothstep(-0.90, -0.995, y0));

    // Refined cheekbone plane (image-1.png)
    let cheek = gauss2(ax, y, 0.036, 0.074, 0.020, 0.020) * smoothstep(0.05, 0.85, z0);
    z += 0.0046 * cheek;
    x += x.signum() * 0.0020 * cheek;
    let temple_flat = gauss2(ax, y, 0.056, 0.128, 0.018, 0.024) * smoothstep(-0.1, 0.65, z0);
    x -= x.signum() * 0.0030 * temple_flat;

    // Nose, lips, brow, philtrum, chin relief
    let (dz_prof, dx_alar, dark_prof) = profile_relief(ax, y, front);
    z += dz_prof;
    x += x.signum() * dx_alar;

    // Flat-machined cheek seat behind compact circular ear bezel (360-deg flush fit)
    let ear_dy = y - EAR_LOCAL_Y;
    let ear_dz = z - EAR_LOCAL_Z;
    let ear_r = (ear_dy * ear_dy + ear_dz * ear_dz).sqrt();
    let on_side = x0.abs() > 0.34;
    let mut skip = false;
    if on_side {
        let ear_seat = smoothstep(0.052, 0.036, ear_r);
        let target_x = x.signum() * (EAR_LOCAL_X - 0.004);
        x += (target_x - x) * ear_seat * 0.90;
        // Only skip vertices buried well inside the solid dark gasket cylinder (r_in = 0.030)
        skip = ear_r < 0.0290;
    }

    // Panel seams and the mouth line are evaluated per pixel in PBR_FS via vLocalPos (no stipple).
    let ao = clamp(1.0 - dark_prof - 0.22 * pole_tuck, 0.08, 1.0);
    HeadPt { p: Vec3::new(x, y, z), ao, skip }
}

/// Outward unit normal of the head shell at `(u, v)` by central differences.
fn head_normal(u: f32, v: f32) -> Vec3 {
    let h = 2e-4;
    // Normalise the tangents first: their raw cross product (~1e-8) is under norm()'s zero cutoff.
    let du = head_point(u + h, v).p.sub(head_point(u - h, v).p).norm();
    let dv = head_point(u, v + h).p.sub(head_point(u, v - h).p).norm();
    let n = du.cross(dv).norm();
    let out = head_point(u, v).p.sub(Vec3::new(0.0, 0.104, -0.005));
    if n.dot(out) < 0.0 { n.scale(-1.0) } else { n }
}

/// Front-face `(u, v)` whose shell point projects to `(tx, ty)`: Newton steps on the xy map.
fn head_uv_at(tx: f32, ty: f32) -> (f32, f32) {
    let mut u = 0.5 + clamp(tx / 0.072, -0.95, 0.95).asin() / TAU;
    let mut v = clamp((ty - 0.106) / 0.104, -0.99, 0.99).acos() / PI;
    let h = 1e-4;
    for _ in 0..8 {
        let p = head_point(u, v).p;
        let (ex, ey) = (p.x - tx, p.y - ty);
        if ex.abs() + ey.abs() < 1e-7 {
            break;
        }
        let pu = head_point(u + h, v).p;
        let pv = head_point(u, v + h).p;
        let (a, b) = ((pu.x - p.x) / h, (pv.x - p.x) / h);
        let (c, d) = ((pu.y - p.y) / h, (pv.y - p.y) / h);
        let det = a * d - b * c;
        if det.abs() < 1e-12 {
            break;
        }
        u -= (d * ex - b * ey) / det;
        v -= (a * ey - c * ex) / det;
    }
    (u, v)
}

/// Elliptical radius of face-plane point `(|x|, y)` inside the eye-orbit region (1 = outer edge).
fn orbit_rho(ax: f32, y: f32) -> f32 {
    let dx = (ax - ORBIT_CX) / ORBIT_AX;
    let dy = y - ORBIT_CY;
    let dy = dy / if dy > 0.0 { ORBIT_AUP } else { ORBIT_ADN };
    (dx * dx + dy * dy).sqrt()
}

/// Almond lid-margin latitude (rad) on the eyeball at `s` (-1 inner corner .. +1 outer corner).
fn margin_lat(s: f32, upper: bool) -> f32 {
    let s = clamp(s, -1.0, 1.0);
    let arch = (1.0 - s * s).max(0.0).sqrt();
    // Outer canthus sits higher than the inner one for a calm, lifted almond.
    let corner = 0.015 + 0.035 * s;
    if upper {
        corner + 0.36 * arch.powf(0.8) * (1.0 - 0.12 * s)
    } else {
        corner - 0.30 * arch.powf(0.85) * (1.0 + 0.10 * s)
    }
}

/// Unit direction from the eye centre at lid longitude `lon` / latitude `lat` (outer corner = `side` x).
#[inline]
fn eye_dir(side: f32, lon: f32, lat: f32) -> Vec3 {
    Vec3::new(side * lon.sin() * lat.cos(), lat.sin(), lon.cos() * lat.cos())
}

#[inline]
fn smax(a: f32, b: f32, k: f32) -> f32 {
    0.5 * (a + b + ((a - b) * (a - b) + k * k).sqrt())
}

/// Sculpted serene human porcelain head with non-pinching jaw/chin pole, flush almond eyes set
/// into dedicated eyelid meshes, crisp conformal circular ear bezel, and laser-thin panel seam
/// grooves modeled closely on image-1.png and image-4.png.
fn build_head(m: &mut Mesh) {
    // 1. Solid dark anodized titanium inner cranium core (tucked cleanly inside jaw & skull)
    m.add_ellipsoid(
        Vec3::new(0.0, 0.114, -0.012),
        Vec3::new(0.056, 0.078, 0.074),
        40,
        28,
        MAT_TITANIUM_DARK,
        0.48,
        B_HEAD,
        0.10,
    );

    // 2. High-res sculpted porcelain cranium & face shell. 256x192 keeps chord sag in the concave
    //    brow/nose hollows (~0.04 mm) under the eyelid mesh's 0.12 mm lift, so the shell never pokes through.
    let v_start = m.vertex_count();
    let i_start = m.indices.len();
    let nu = 256usize;
    let nv = 192usize;
    let cols = nu + 1;
    let mut skip_vert = vec![false; (nu + 1) * (nv + 1)];
    let mut in_orbit = vec![false; (nu + 1) * (nv + 1)];
    let mut sink = vec![0.0f32; (nu + 1) * (nv + 1)];

    for j in 0..=nv {
        let v = j as f32 / nv as f32;
        for i in 0..=nu {
            let u = i as f32 / nu as f32;
            let hp = head_point(u, v);
            // Sink the shell under the eyelid mesh so the two never z-fight: deep inside the lid
            // region, plus 0.5 mm under the face rings so chord sag can't poke through them.
            let rho = if hp.p.z > 0.02 { orbit_rho(hp.p.x.abs(), hp.p.y) } else { 9.0 };
            let k = j * cols + i;
            if rho < 1.0 {
                sink[k] = ORBIT_DEPTH * smoothstep(ORBIT_RECESS, ORBIT_SUNK, rho) + 0.0005 * smoothstep(1.0, 0.88, rho);
            }
            skip_vert[k] = hp.skip;
            in_orbit[k] = rho < ORBIT_SUNK + 0.02;
            m.push_vert(hp.p, Vec3::Y, u, v, MAT_PORCELAIN, hp.ao, B_HEAD, 0.0);
        }
    }

    for j in 0..nv {
        for i in 0..nu {
            let k00 = j * cols + i;
            let ks = [k00, k00 + 1, k00 + cols + 1, k00 + cols];
            if ks.iter().any(|&k| skip_vert[k]) || ks.iter().all(|&k| in_orbit[k]) {
                continue;
            }
            let a = v_start + k00 as u32;
            m.quad(a, a + 1, a + cols as u32 + 1, a + cols as u32);
        }
    }
    m.recompute_wrapped_normals(v_start, i_start, cols);
    m.ensure_radial_outward(v_start, i_start, Vec3::new(0.0, 0.104, -0.005));
    // Sink only after the normals: rim vertices keep the face shading, not the sink slope's.
    for (k, s) in sink.iter().enumerate() {
        m.verts[(v_start as usize + k) * STRIDE_F32 + 2] -= s;
    }

    build_eye_orbits(m);

    // 3. Compact flush circular porcelain ear-hub bevel collar (zero overhang past jaw)
    for side in [-1.0f32, 1.0] {
        let ear_c = Vec3::new(side * (EAR_LOCAL_X - 0.003), EAR_LOCAL_Y, EAR_LOCAL_Z);
        let ax = Vec3::new(side, 0.0, 0.0);

        // Sleek chamfered ceramic bezel seated snugly into flattened temple/mastoid housing
        m.add_ring_axis(
            ear_c.add(Vec3::new(-side * 0.004, 0.0, 0.0)),
            ax,
            0.0322,
            0.0430,
            0.015,
            72,
            MAT_PORCELAIN,
            0.96,
            B_HEAD,
            0.12,
        );
        // Inner dark chamfered lip & deep anodized stator barrel extending well inside cranium
        m.add_ring_axis(
            ear_c.add(Vec3::new(side * 0.0002, 0.0, 0.0)),
            ax,
            0.0312,
            0.0338,
            0.020,
            72,
            MAT_TITANIUM_DARK,
            0.46,
            B_HEAD,
            0.45,
        );
        // Outer face 1 mm behind the spinning stator ring's face (coplanar faces z-fought in blocks).
        m.add_ring_axis(
            ear_c.add(Vec3::new(-side * 0.0045, 0.0, 0.0)),
            ax,
            0.0282,
            0.0326,
            0.029,
            72,
            MAT_GRAPHITE_MATTE,
            0.22,
            B_HEAD,
            0.55,
        );
        // 8 micro-hex bolts. A porcelain lip stands proud of the bezel, a graphite bore
        // sits inside it, and a 6-facet head is set behind the lip. A disc on the face
        // read as a solid dot once the near cap was no longer culled.
        for k in 0..8 {
            let a = (k as f32 / 8.0) * TAU + 0.39;
            let y = EAR_LOCAL_Y + a.sin() * 0.0382;
            let z = EAR_LOCAL_Z + a.cos() * 0.0382;
            let at = |x: f32| Vec3::new(side * x, y, z);
            m.add_ring_axis(at(0.06315), ax, 0.00145, 0.00235, 0.0016, 18, MAT_PORCELAIN, 0.94, B_HEAD, 0.06);
            m.add_ring_axis(at(0.06285), ax, 0.00105, 0.00140, 0.0012, 16, MAT_GRAPHITE_MATTE, 0.26, B_HEAD, 0.12);
            m.add_disc_axis(at(0.06245), ax, 0.00090, 0.00050, 0.00010, 6, MAT_TITANIUM_DARK, 0.70, B_HEAD, 0.04);
        }
        // Subtle monochrome white temple optical pin indicators (image-1.png micro lights)
        for &(dy, dz, r_dot) in &[
            (0.014f32, 0.044f32, 0.0012f32),
            (-0.012, 0.043, 0.0011),
            (-0.032, 0.032, 0.0010),
            (0.039, 0.016, 0.0010),
        ] {
            let p = Vec3::new(side * 0.054, EAR_LOCAL_Y + dy, EAR_LOCAL_Z + dz);
            m.add_disc_axis(p, Vec3::new(side * 0.85, 0.0, 0.52).norm(), r_dot, 0.002, 0.0003, 10, MAT_MICRO_LIGHT, 1.0, B_HEAD, 0.0);
        }
        // Forehead twin micro sensor pin dots (subtle nod to image-4.png)
        m.add_disc_axis(
            Vec3::new(side * 0.017, 0.158, 0.066),
            Vec3::new(side * 0.25, 0.35, 0.90).norm(),
            0.0013,
            0.0018,
            0.0003,
            10,
            MAT_TITANIUM_DARK,
            0.35,
            B_HEAD,
            0.55,
        );
        // Curved rear braided carbon hydraulic cable tucked cleanly from ear housing into upper neck rear
        let c0 = Vec3::new(side * 0.048, EAR_LOCAL_Y - 0.028, EAR_LOCAL_Z - 0.022);
        let c1 = Vec3::new(side * 0.043, EAR_LOCAL_Y - 0.046, EAR_LOCAL_Z - 0.040);
        let c2 = Vec3::new(side * 0.032, 0.028, -0.044);
        let c3 = Vec3::new(side * 0.022, 0.010, -0.034);
        m.add_bezier_tube(c0, c1, c2, c3, 0.0038, 0.14, 18.0, 22, 12, MAT_CARBON_RIB, 0.65, B_HEAD);
    }

    // 4. Low-profile sculpted occipital stabilizer housing behind skull (image-1.png!)
    m.add_ellipsoid(
        Vec3::new(0.0, 0.102, -0.078),
        Vec3::new(0.044, 0.034, 0.032),
        28,
        18,
        MAT_PORCELAIN,
        0.92,
        B_HEAD,
        0.12,
    );
    for side in [-1.0f32, 1.0] {
        for k in 0..3 {
            let z_off = -0.074 - k as f32 * 0.006;
            let y_off = 0.098 + k as f32 * 0.003;
            m.add_capsule(
                Vec3::new(side * 0.037, y_off - 0.006, z_off),
                Vec3::new(side * 0.037, y_off + 0.006, z_off - 0.002),
                0.0014,
                0.0014,
                8,
                4,
                MAT_GRAPHITE_MATTE,
                0.28,
                B_HEAD,
                0.8,
            );
        }
    }

    // 5. Recessed mandibular chin mount hidden neatly under chin back
    m.add_ellipsoid(
        Vec3::new(0.0, 0.012, -0.004),
        Vec3::new(0.028, 0.010, 0.024),
        24,
        12,
        MAT_TITANIUM_DARK,
        0.46,
        B_JAW,
        0.22,
    );
}

/// Flush almond eye surrounds. Per eye, a polar eyelid mesh runs from the lid margin hugging the
/// eyeball, over a soft lid crease, onto the exact face surface (the head shell below is sunk),
/// so the eyes sit in the face like image-2.png instead of bulging out of round sockets.
fn build_eye_orbits(m: &mut Mesh) {
    const N_A: usize = 120;
    // Lid region: 0 = margin .. 1 = face point at ORBIT_FACE (that point is FACE_RHO[0]).
    const LID_T: [f32; 12] = [0.0, 0.035, 0.09, 0.16, 0.25, 0.35, 0.46, 0.57, 0.68, 0.78, 0.87, 0.94];
    const FACE_RHO: [f32; 5] = [ORBIT_FACE, 0.79, 0.86, 0.93, 1.0];
    let rings = LID_T.len() + FACE_RHO.len();

    for side in [-1.0f32, 1.0] {
        let e = Vec3::new(side * EYE_LOCAL_X, EYE_LOCAL_Y, EYE_LOCAL_Z);
        let base = m.vertex_count();
        let i_start = m.indices.len();
        let mut face_normals = Vec::with_capacity(N_A * FACE_RHO.len());

        for ia in 0..N_A {
            let al = ia as f32 / N_A as f32 * TAU;
            let (ca, sa) = (al.cos(), al.sin());
            let upper = sa >= 0.0;
            let mp = e.add(eye_dir(side, LID_LON * ca, margin_lat(ca, upper)).scale(R_MARGIN));
            let ay = if upper { ORBIT_AUP } else { ORBIT_ADN };
            let face = |rho: f32| -> (Vec3, Vec3, f32) {
                let (u, v) = head_uv_at(side * (ORBIT_CX + ORBIT_AX * rho * ca), ORBIT_CY + ay * rho * sa);
                let n = head_normal(u, v);
                let hp = head_point(u, v);
                // 0.12 mm proud of the shell: wins the depth test without a visible step.
                (hp.p.add(n.scale(0.00012)), n, hp.ao)
            };
            let (f0, ..) = face(ORBIT_FACE);
            let (f1, ..) = face(FACE_RHO[1]);
            // Lid meets the face at the face's own radial slope (Hermite end tangent): no crease edge.
            let run = |a: Vec3, b: Vec3| ((b.x - a.x).powi(2) + (b.y - a.y).powi(2)).sqrt();
            let m1 = (f1.z - f0.z) / run(f0, f1) * run(mp, f0);

            for (k, &t) in LID_T.iter().enumerate() {
                let p = if k == 0 {
                    mp
                } else {
                    let x = mp.x + (f0.x - mp.x) * t;
                    let y = mp.y + (f0.y - mp.y) * t;
                    // Lid hugs a clearance sphere over the eyeball, then eases into the face.
                    let (t2, t3) = (t * t, t * t * t);
                    let z_lid = mp.z + (f0.z - mp.z) * (3.0 * t2 - 2.0 * t3) + m1 * (t3 - t2);
                    let q = R_CLEAR * R_CLEAR - (x - e.x) * (x - e.x) - (y - e.y) * (y - e.y);
                    let z_clear = if q > 0.0 { e.z + q.sqrt() } else { e.z - 1.0 };
                    Vec3::new(x, y, smax(z_lid, z_clear, 0.0006))
                };
                let ao = 0.30 + 0.66 * smoothstep(0.0, 0.5, t);
                // Dark lash line on the margin rim.
                let seam = if k == 0 { 0.95 } else if k == 1 { 0.30 } else { 0.0 };
                m.push_vert(p, Vec3::Y, al / TAU, t * ORBIT_FACE, MAT_PORCELAIN, ao, B_HEAD, seam);
            }
            for &rho in FACE_RHO.iter() {
                let (p, n, ao) = face(rho);
                face_normals.push(n);
                m.push_vert(p, n, al / TAU, rho, MAT_PORCELAIN, ao, B_HEAD, 0.0);
            }
        }
        for ia in 0..N_A {
            let ib = (ia + 1) % N_A;
            for k in 0..rings - 1 {
                let a = base + (ia * rings + k) as u32;
                let b = base + (ib * rings + k) as u32;
                m.quad(a, a + 1, b + 1, b);
            }
        }
        m.recompute_normals_range(base, i_start);
        m.ensure_radial_outward(base, i_start, e.sub(Vec3::new(0.0, 0.0, 0.04)));
        // Face rings take the analytic face normal so they melt into the shell shading.
        for (i, n) in face_normals.iter().enumerate() {
            let (ia, k) = (i / FACE_RHO.len(), LID_T.len() + i % FACE_RHO.len());
            let o = (base as usize + ia * rings + k) * STRIDE_F32;
            m.verts[o + 3] = n.x;
            m.verts[o + 4] = n.y;
            m.verts[o + 5] = n.z;
        }
    }
}

/// Unified high-resolution optical glass eyeball spheres (entire iris, limbal ring, radial
/// collagen fibers & live-dilating pupil are shaded procedurally in PBR_FS for razor-sharp
/// optical clarity with ZERO triangle stepping!) + clamshell porcelain blink lids.
fn build_eyes_and_lids(m: &mut Mesh) {
    let configs = [
        (-1.0f32, B_EYE_L, B_LID_UP_L, B_LID_LO_L),
        (1.0f32, B_EYE_R, B_LID_UP_R, B_LID_LO_R),
    ];

    for (side, eye_bone, lid_up, lid_lo) in configs {
        let r = EYE_RADIUS;
        let base = m.vertex_count();
        let segs = 64;
        let cols = segs + 1;
        let rows = 40;
        for j in 0..=rows {
            let v = j as f32 / rows as f32; // 0 = front optical axis (+Z), 1 = back (-Z)
            let phi = v * PI;
            let sp = phi.sin();
            let cp = phi.cos();
            for i in 0..cols {
                let u = i as f32 / segs as f32;
                let th = u * TAU;
                let nx = sp * th.cos();
                let ny = sp * th.sin();
                let nz = cp;
                // Uniform MAT_GLASS_EYE -> PBR_FS computes exact analytical pupil/iris/limbus from (u, v)!
                m.push_vert(
                    Vec3::new(nx * r, ny * r, nz * r),
                    Vec3::new(nx, ny, nz),
                    u,
                    v,
                    MAT_GLASS_EYE,
                    0.95,
                    eye_bone,
                    0.0,
                );
            }
        }
        for j in 0..rows {
            for i in 0..segs {
                let a = base + (j * cols + i) as u32;
                m.quad(a, a + cols as u32, a + cols as u32 + 1, a + 1);
            }
        }
        m.ensure_radial_outward(base, m.indices.len() - rows * segs * 6, Vec3::ZERO);

        // Clamshell blink lids: thin spherical porcelain shells sliding between the eyeball and
        // the mask margin. At rest the edge hides just behind the margin; the rig rotates them
        // about the eye centre (rot_x) to blink and to follow the gaze, so they never intersect.
        let build_lid = |m: &mut Mesh, bone: u32, upper: bool| {
            let l_base = m.vertex_count();
            let l_i = m.indices.len();
            let seg_u = 40usize;
            let seg_v = 14usize;
            let l_cols = seg_u + 1;
            let radius = if upper { R_LID_UP } else { R_LID_LO };
            let far = if upper { 1.35f32 } else { -1.25f32 };
            for j in 0..=seg_v {
                let v = j as f32 / seg_v as f32; // 0 = lid edge .. 1 = hidden far end
                for i in 0..=seg_u {
                    let s = (i as f32 / seg_u as f32 - 0.5) * 2.3; // runs past both corners
                    let edge = if upper { margin_lat(s, true) + 0.03 } else { margin_lat(s, false) - 0.03 };
                    let lat = edge + (far - edge) * v.powf(1.5);
                    let d = eye_dir(side, LID_LON * s, lat);
                    // Rolled edge: the rim row tucks 0.2 mm toward the eyeball; soft AO, no second lash line.
                    let rr = if j == 0 { radius - 0.0002 } else { radius };
                    let ao = if j == 0 { 0.50 } else if j == 1 { 0.74 } else { 0.92 };
                    m.push_vert(d.scale(rr), d, i as f32 / seg_u as f32, v, MAT_PORCELAIN, ao, bone, 0.0);
                }
            }
            for j in 0..seg_v {
                for i in 0..seg_u {
                    let a = l_base + (j * l_cols + i) as u32;
                    m.quad(a, a + 1, a + l_cols as u32 + 1, a + l_cols as u32);
                }
            }
            m.ensure_radial_outward(l_base, l_i, Vec3::ZERO);
        };
        build_lid(m, lid_up, true);
        build_lid(m, lid_lo, false);
    }
}

/// Signature concentric rotary ear actuator hubs (image-1.png!).
fn build_ear_hubs(m: &mut Mesh) {
    for (outer_b, inner_b, side) in [
        (B_EAR_OUT_L, B_EAR_IN_L, -1.0f32),
        (B_EAR_OUT_R, B_EAR_IN_R, 1.0f32),
    ] {
        let axis = Vec3::new(side, 0.0, 0.0);

        // Deep recessed matte acoustic backplate (prevents seeing straight through skull)
        m.add_disc_axis(
            Vec3::new(-side * 0.007, 0.0, 0.0),
            axis,
            0.0328,
            0.008,
            0.001,
            48,
            MAT_GRAPHITE_MATTE,
            0.16,
            outer_b,
            0.4,
        );

        // Outer rotating anodized stator ring with 24 machined radial fins
        m.add_ring_axis(
            Vec3::new(side * 0.0005, 0.0, 0.0),
            axis,
            0.0252,
            0.0318,
            0.015,
            64,
            MAT_TITANIUM_DARK,
            0.58,
            outer_b,
            0.35,
        );
        // Axial faces: stator 0.0080, groove 0.0077, turbine 0.0097, porcelain cap 0.01035. Every
        // detail below sits 0.3..0.9 mm proud of the face it rides on (buried ones never show).
        m.add_ring_axis(
            Vec3::new(side * 0.0040, 0.0, 0.0),
            axis,
            0.0224,
            0.0274,
            0.0074,
            64,
            MAT_GRAPHITE_MATTE,
            0.32,
            outer_b,
            0.58,
        );
        for k in 0..24 {
            let a = (k as f32 / 24.0) * TAU;
            let p0 = Vec3::new(side * 0.0080, a.sin() * 0.0240, a.cos() * 0.0240);
            let p1 = Vec3::new(side * 0.0080, a.sin() * 0.0312, a.cos() * 0.0312);
            let mat = if k % 4 == 0 { MAT_CHROME_SATIN } else { MAT_TITANIUM_DARK };
            m.add_capsule(p0, p1, 0.0009, 0.0009, 8, 4, mat, 0.85, outer_b, 0.12);
        }
        // 4 subtle optical synchronization index pips on outer rotary drum
        for k in 0..4 {
            let a = (k as f32 / 4.0) * TAU + 0.39;
            let p = Vec3::new(side * 0.0086, a.sin() * 0.0288, a.cos() * 0.0288);
            m.add_disc_axis(p, axis, 0.0009, 0.0013, 0.0002, 8, MAT_MICRO_LIGHT, 1.0, outer_b, 0.0);
        }

        // Inner counter-rotating brushed aluminum turned turbine hub + porcelain center ring
        m.add_disc_axis(
            Vec3::new(side * 0.0032, 0.0, 0.0),
            axis,
            0.0226,
            0.013,
            0.0020,
            64,
            MAT_CHROME_SATIN,
            0.92,
            inner_b,
            0.08,
        );
        m.add_ring_axis(
            Vec3::new(side * 0.0087, 0.0, 0.0),
            axis,
            0.0174,
            0.0190,
            0.0028,
            56,
            MAT_TITANIUM_DARK,
            0.44,
            inner_b,
            0.65,
        );
        m.add_disc_axis(
            Vec3::new(side * 0.0076, 0.0, 0.0),
            axis,
            0.0158,
            0.0055,
            0.0015,
            56,
            MAT_PORCELAIN,
            0.96,
            inner_b,
            0.06,
        );
        m.add_ring_axis(
            Vec3::new(side * 0.0095, 0.0, 0.0),
            axis,
            0.0130,
            0.0142,
            0.0024,
            56,
            MAT_TITANIUM_DARK,
            0.46,
            inner_b,
            0.65,
        );
        for k in 0..3 {
            let a = (k as f32 / 3.0) * TAU;
            let p = Vec3::new(side * 0.0100, a.sin() * 0.0092, a.cos() * 0.0092);
            m.add_disc_axis(p, axis, 0.0014, 0.0018, 0.0003, 6, MAT_CHROME_SATIN, 0.88, inner_b, 0.25);
        }
        m.add_disc_axis(
            Vec3::new(side * 0.0098, 0.0, 0.0),
            axis,
            0.0036,
            0.0028,
            0.0006,
            24,
            MAT_GRAPHITE_MATTE,
            0.35,
            inner_b,
            0.4,
        );
    }
}

/// Graceful anatomically tapered cervical column: finely ribbed carbon rear sleeve,
/// sculpted sleek ceramic sternocleidomastoid side cowlings, stacked titanium trachea rings.
fn build_neck(m: &mut Mesh) {
    // Sleek tapered lower carbon-ribbed cervical sleeve flaring gently into trapezius collar
    m.add_lathe(Vec3::new(0.0, 0.0, -0.012), 40, 32, B_NECK_LOW, MAT_CARBON_RIB, |t| {
        let rib = (t * 15.0 * TAU).sin();
        let flare = 0.011 * (1.0 - t).powi(2);
        let r = 0.039 - 0.005 * t + flare + 0.0012 * rib;
        let ao = 0.68 + 0.14 * rib;
        (r, -0.018 + t * 0.074, ao, (0.5 - 0.5 * rib).powf(2.0) * 0.55)
    });

    // Snug sculpted porcelain SCM side fairings hugging the neck core smoothly
    for side in [-1.0f32, 1.0] {
        m.add_lofted_shell(20, 16, B_NECK_LOW, MAT_PORCELAIN, true, true, |th, v| {
            let y = -0.012 + v * 0.064;
            let cx = side * (0.041 - 0.010 * v);
            let cz = -0.014 + 0.005 * v;
            let rx = 0.0095 - 0.003 * v;
            let rz = 0.017 - 0.004 * v;
            let seam = if v < 0.08 || v > 0.92 { 0.45 } else { gauss(th.cos(), 0.0, 0.16) * 0.34 };
            (Vec3::new(cx + th.sin() * rx, y, cz + th.cos() * rz), 0.92 - 0.16 * seam, seam)
        });
    }

    // Upper neck finely stacked anodized trachea vertebrae + satin rings
    for k in 0..5 {
        let y = -0.003 + k as f32 * 0.0108;
        let r = 0.0218 - k as f32 * 0.0009;
        m.add_disc_axis(Vec3::new(0.0, y, 0.002), Vec3::Y, r, 0.0068, 0.0016, 32, MAT_TITANIUM_DARK, 0.66, B_NECK_UP, 0.22);
        m.add_ring_axis(Vec3::new(0.0, y + 0.0035, 0.002), Vec3::Y, r * 0.78, r * 0.99, 0.0030, 32, MAT_CHROME_SATIN, 0.88, B_NECK_UP, 0.14);
    }
    m.add_lathe(Vec3::new(0.0, 0.0, -0.016), 36, 24, B_NECK_UP, MAT_CARBON_RIB, |t| {
        let rib = (t * 11.0 * TAU).sin();
        let r = 0.034 - 0.003 * t + 0.0010 * rib;
        (r, -0.008 + t * 0.062, 0.64 + 0.14 * rib, (0.5 - 0.5 * rib).powf(2.0) * 0.55)
    });
}

/// Sculpted athletic V-tapered porcelain torso modeled closely after image-2.png & image-3.png:
/// sloped trapezius shoulders rising seamlessly into neck collar (NO flat box lid!),
/// graceful rounded pectoral forms, curved back scapulae, hairline machined seams.
fn build_thorax(m: &mut Mesh) {
    // 1. Recessed dark anodized inner ribcage core (tucked strictly inside porcelain cuirass!)
    m.add_lofted_shell(44, 24, B_THORAX, MAT_TITANIUM_DARK, true, true, |th, v| {
        // Top at y 0.219, under the collar plate: at 0.246 its dark cap rose above the cuirass
        // rim (0.222 at the sternal notch) and read as a chunky black ring around the neck.
        let y = 0.014 + v * 0.205;
        let taper = smoothstep(0.0, 0.72, v);
        let neck_in = smoothstep(0.76, 1.0, v);
        // Narrows along the trapezius slope from v = 0.66 so it stays >= 6 mm inside the cuirass
        // (it used to poke out up to 12 mm beside the clavicle plates as jagged dark patches).
        let w = 0.092 + 0.056 * taper - 0.098 * smoothstep(0.66, 1.0, v);
        let d = 0.060 + 0.024 * taper - 0.034 * neck_in;
        (Vec3::new(th.sin() * w, y, th.cos() * d + 0.004), 0.46 + 0.16 * v, 0.20)
    });

    // 2. Sculpted porcelain chest & back cuirass with sloped trapezius shoulders
    let c_start = m.vertex_count();
    let c_i = m.indices.len();
    let nu = 84usize;
    let nv = 48usize;
    for j in 0..=nv {
        let v = j as f32 / nv as f32;
        for i in 0..=nu {
            let u = i as f32 / nu as f32;
            let th = (u - 0.5) * TAU;
            let sx = th.sin();
            let cz = th.cos();
            let ax = sx.abs();

            // Natural V-taper from narrow waist ribs (v=0) up to athletic shoulder line (v=0.72),
            // sloping gracefully inward across trapezius up to neck collar (v=1.0).
            let rib_swell = smoothstep(0.0, 0.70, v);
            let trap_in = smoothstep(0.72, 1.0, v);
            let width = 0.104 + 0.064 * rib_swell - 0.108 * trap_in.powf(1.22);
            let depth = 0.074 + 0.032 * rib_swell - 0.044 * trap_in.powf(1.22);

            // Broad epigastric arch: the plate's lower edge rises over the abdomen like image-2.
            let bottom_arch = 0.034 * smoothstep(0.0, 0.75, cz) * (1.0 - smoothstep(0.0, 0.85, ax)).powf(0.8) * (1.0 - v);
            let y_base = 0.002 + v * 0.242 + bottom_arch;
            // Slight sternal notch dip at front neck collar
            let y_adj = y_base - 0.022 * smoothstep(0.84, 1.0, v) * smoothstep(0.10, 0.90, cz);

            let mut x = sx * width;
            let mut z = cz * depth + 0.008 * smoothstep(0.05, 0.62, v);

            // Smooth sculptural pectoral contour (plain & dignified like image-2.png)
            let pec = gauss2(ax, v, 0.42, 0.56, 0.36, 0.22) * smoothstep(0.05, 0.85, cz);
            z += 0.021 * pec;
            let stern = gauss(ax, 0.0, 0.10) * gauss(v, 0.55, 0.22) * smoothstep(0.20, 0.92, cz);
            z -= 0.004 * stern;

            // Subtle clavicle ridge across upper chest
            let clav_ridge = gauss(v, 0.80 - 0.07 * (1.0 - ax), 0.042) * smoothstep(0.15, 0.90, cz);
            z += 0.005 * clav_ridge;

            // Back scapula & graceful thoracic spine hollow
            let scap = gauss2(ax, v, 0.38, 0.62, 0.28, 0.22) * smoothstep(-0.08, -0.85, cz);
            z -= 0.015 * scap;
            let spine = gauss(ax, 0.0, 0.09) * smoothstep(-0.18, -0.92, cz);
            z += 0.008 * spine;

            // Sculpted rounded armhole tuck so deltoid seats tightly into chest
            let arm_d = ((v - 0.64) / 0.22).powi(2) + (cz / 0.48).powi(2);
            let arm_tuck = smoothstep(1.05, 0.50, arm_d) * smoothstep(0.66, 0.96, ax);
            x -= x.signum() * 0.018 * arm_tuck;

            // Curved panel seams are evaluated per-pixel in PBR_FS via vLocalPos (zero stipple).
            let seam = 0.0f32;
            let ao = clamp(
                1.0 - 0.34 * arm_tuck - 0.12 * stern - 0.10 * spine,
                0.28,
                1.0,
            );
            m.push_vert(
                Vec3::new(x, y_adj, z),
                Vec3::Y,
                u,
                v,
                MAT_PORCELAIN,
                ao,
                B_THORAX,
                clamp(seam, 0.0, 1.0),
            );
        }
    }
    for j in 0..nv {
        for i in 0..nu {
            let a = c_start + (j * (nu + 1) + i) as u32;
            m.quad(a, a + 1, a + (nu + 1) as u32 + 1, a + (nu + 1) as u32);
        }
    }
    m.recompute_wrapped_normals(c_start, c_i, nu + 1);
    m.ensure_radial_outward(c_start, c_i, Vec3::new(0.0, 0.128, 0.0));

    // 3. Porcelain collar plate filling the cuirass neck opening (centre z ~0.010, ~0.058 wide)
    // and a dark machined ring seated on it around the neck (lathe axis at z = -0.020). Tilted
    // 8 deg so the plate tucks under the trapezius/back rim (y 0.244) yet meets the sternal notch
    // (y 0.222); the old flat ring sat 20 mm behind the opening and left dark gaps at the front.
    let collar_n = Vec3::new(0.0, 0.990, 0.145);
    m.add_disc_axis(Vec3::new(0.0, 0.2255, 0.010), collar_n, 0.057, 0.012, 0.003, 64, MAT_PORCELAIN, 0.92, B_THORAX, 0.14);
    m.add_ring_axis(Vec3::new(0.0, 0.2349, -0.020), collar_n, 0.040, 0.047, 0.008, 48, MAT_TITANIUM_DARK, 0.48, B_THORAX, 0.40);

    // 4. Whisper-thin vertical sternum telemetry slit (monochrome cool white)
    m.add_capsule(
        Vec3::new(0.0, 0.120, 0.112),
        Vec3::new(0.0, 0.168, 0.115),
        0.0012,
        0.0012,
        8,
        8,
        MAT_MICRO_LIGHT,
        1.0,
        B_THORAX,
        0.0,
    );

    // 5. Sculpted trapezius/clavicle shoulder fairing & anodized shoulder ball. (A static
    // thorax-space gimbal ring used to sit here: above y ~0.205 it cleared the trapezius slope
    // and showed as jagged dark flaps beside the clavicle plate, and it ignored the shrug.)
    for side in [-1.0f32, 1.0] {
        let clav_b = if side < 0.0 { B_CLAV_L } else { B_CLAV_R };
        // Acromion plate. Kept short of a lateral fin: stretching it over the joint
        // turned the tip into a blade. The deltoid crown covers the ball instead.
        m.add_lofted_shell(24, 16, clav_b, MAT_PORCELAIN, true, true, |th, v| {
            let sx = th.sin();
            let cz = th.cos();
            let span = (v - 0.10) * side * 0.132;
            let arch_y = 0.018 * (1.0 - v * v) - 0.012 * v;
            let taper = 1.0 - 0.25 * (v - 0.45).abs();
            let ry = 0.012 * taper * (0.35 + 0.65 * (v * PI).sin().max(0.0).powf(0.45));
            let rz = 0.040 * taper * (0.45 + 0.55 * (v * PI).sin().max(0.0).powf(0.45));
            let z_off = 0.006 * (1.0 - v) - 0.008 * v;
            let seam = if v < 0.08 || v > 0.92 { 0.45 } else { gauss(cz.abs(), 0.22, 0.08) * 0.28 };
            (Vec3::new(span, arch_y + sx * ry, z_off + cz * rz), 0.95 - 0.14 * seam, seam)
        });
        // Joint ball, small enough to sit under the plate and the deltoid crown.
        m.add_ellipsoid(
            Vec3::new(side * SHOULDER_FROM_CLAV_X, SHOULDER_FROM_CLAV_Y, SHOULDER_FROM_CLAV_Z),
            Vec3::new(0.022, 0.020, 0.020),
            28,
            20,
            MAT_TITANIUM_DARK,
            0.46,
            clav_b,
            0.28,
        );
    }
}

/// Sleek hourglass articulated abdomen (3 closely nested chevron plates over sculpted carbon
/// obliques — zero black gap bands!) + athletic V-cut pelvis wrapping smoothly around hip gimbals.
fn build_abdomen_and_pelvis(m: &mut Mesh) {
    // Recessed elliptical carbon core (strictly INSIDE porcelain plates so obliques show on sides only!)
    for &(bone, rx_b, rz_b, y_lo, h) in &[
        (B_AB_LOWER, 0.072f32, 0.058f32, -0.022f32, 0.118f32),
        (B_AB_MID, 0.076f32, 0.062f32, -0.018f32, 0.120f32),
    ] {
        m.add_lofted_shell(36, 18, bone, MAT_CARBON_RIB, true, true, |th, v| {
            let rib = (v * 9.0 * TAU).sin();
            let scale = 1.0 + 0.024 * rib;
            let x = th.sin() * (rx_b + 0.006 * v) * scale;
            let z = th.cos() * (rz_b + 0.006 * v) * scale;
            (Vec3::new(x, y_lo + v * h, z), 0.48 + 0.14 * rib, 0.42)
        });
    }

    // Sleek arched porcelain abdominal chevron plates overlapping smoothly into thorax (zero gap!)
    for &(bone, y_lo, y_hi, w_bot, w_top, d_bot, d_top) in &[
        // Narrow waist (image-2/3); the upper plate tucks inside the chest plate's arched edge.
        (B_AB_LOWER, -0.018f32, 0.094f32, 0.090f32, 0.086f32, 0.075f32, 0.076f32),
        (B_AB_MID, -0.014f32, 0.120f32, 0.086f32, 0.094f32, 0.076f32, 0.072f32),
    ] {
        m.add_lofted_shell(56, 22, bone, MAT_PORCELAIN, true, true, |th, v| {
            let sx = th.sin();
            let cz = th.cos();
            let ax = sx.abs();
            // Gentle downward chevron curve matching image-2/3 while keeping top tucked inside thorax
            let arch = -0.010 * smoothstep(0.15, 0.90, cz) * (1.0 - smoothstep(0.0, 0.72, ax)) * (1.0 - v * 0.85);
            let y = y_lo + v * (y_hi - y_lo) + arch;
            let curve = (v * PI).sin();
            let rx = (w_bot + (w_top - w_bot) * v) * (0.96 + 0.04 * curve);
            let rz = (d_bot + (d_top - d_bot) * v) * (0.95 + 0.05 * curve);
            let obliq_tuck = smoothstep(0.76, 0.98, ax) * smoothstep(0.45, 0.0, cz.abs());
            let x = sx * (rx - 0.014 * obliq_tuck);
            let z = cz * rz;
            let seam = if v < 0.04 || v > 0.96 { 0.65 } else { 0.0 };
            (Vec3::new(x, y, z), clamp(0.95 - 0.24 * obliq_tuck - 0.12 * seam, 0.36, 1.0), seam)
        });
    }

    // Athletic V-cut porcelain pelvis with sleek tucked iliac crest (zero flaring hip horns!)
    let p_start = m.vertex_count();
    let p_i = m.indices.len();
    let nu = 64usize;
    let nv = 32usize;
    for j in 0..=nv {
        let v = j as f32 / nv as f32;
        for i in 0..=nu {
            let u = i as f32 / nu as f32;
            let th = (u - 0.5) * TAU;
            let sx = th.sin();
            let cz = th.cos();
            let ax = sx.abs();

            // High-cut diagonal groin arch around hip sockets + subtle iliac rise matching waist
            let side_lift = smoothstep(0.28, 0.94, ax) * (1.0 - smoothstep(0.48, 0.95, cz.abs()));
            let groin_lift = 0.064 * side_lift * (1.0 - v).powf(1.35);
            let iliac_rise = 0.014 * side_lift * v;
            let y = -0.094 + v * 0.172 + groin_lift + iliac_rise;

            // Sleek athletic width matching waist (0.100 top -> 0.114 hip -> 0.042 inner groin)
            let w = 0.042 + 0.072 * smoothstep(0.0, 0.66, v) - 0.014 * smoothstep(0.84, 1.0, v);
            let d = 0.056 + 0.032 * smoothstep(0.0, 0.60, v) - 0.010 * smoothstep(0.84, 1.0, v);
            let mut x = sx * w;
            let mut z = cz * d;

            // Graceful sculpted gluteal contour on rear
            let glute = gauss2(ax, v, 0.42, 0.46, 0.34, 0.28) * smoothstep(-0.08, -0.88, cz);
            z -= 0.020 * glute;

            // Subtle inward socket tuck flanking each hip gimbal
            let hip_d = ((v - 0.34) / 0.28).powi(2) + (cz / 0.56).powi(2);
            let hip_tuck = smoothstep(1.0, 0.55, hip_d) * smoothstep(0.62, 0.94, ax);
            x -= x.signum() * 0.016 * hip_tuck;

            let seam = 0.0f32;
            let ao = clamp(1.0 - 0.32 * hip_tuck, 0.32, 1.0);
            m.push_vert(Vec3::new(x, y, z), Vec3::Y, u, v, MAT_PORCELAIN, ao, B_PELVIS, seam);
        }
    }
    for j in 0..nv {
        for i in 0..nu {
            let a = p_start + (j * (nu + 1) + i) as u32;
            m.quad(a, a + 1, a + (nu + 1) as u32 + 1, a + (nu + 1) as u32);
        }
    }
    m.recompute_wrapped_normals(p_start, p_i, nu + 1);
    m.ensure_radial_outward(p_start, p_i, Vec3::new(0.0, -0.010, 0.0));

    // Inner dark titanium hip-bridge core + recessed spherical hip gimbals. The gimbal stays inside
    // the thigh dome and shows only as the dark groin crease of image-2.
    m.add_ellipsoid(
        Vec3::new(0.0, -0.028, 0.0),
        Vec3::new(0.074, 0.052, 0.054),
        28,
        18,
        MAT_TITANIUM_DARK,
        0.42,
        B_PELVIS,
        0.25,
    );
    for side in [-1.0f32, 1.0] {
        m.add_ellipsoid(
            Vec3::new(side * HIP_X, HIP_Y_OFF, 0.0),
            Vec3::new(0.026, 0.026, 0.026),
            26,
            18,
            MAT_TITANIUM_DARK,
            0.48,
            B_PELVIS,
            0.30,
        );
    }
}

/// Sculpted deltoid that fairs onto the satin upper arm. The inner hem ends high so the
/// medial arm stays metal; the front and outer skin continues to the elbow drum.
/// Machined elbow rotary yoke, tapered forearm gauntlet, and articulated 5-finger hands.
fn build_arms(m: &mut Mesh) {
    for (side, b_up, b_fo, b_ha, b_fg) in [
        (-1.0f32, B_UPPER_ARM_L, B_FOREARM_L, B_HAND_L, B_FINGERS_L),
        (1.0f32, B_UPPER_ARM_R, B_FOREARM_R, B_HAND_R, B_FINGERS_R),
    ] {
        // Brushed satin-aluminum inner upper arm cylinder (signature image-3.png look!)
        m.add_lathe(Vec3::ZERO, 36, 20, b_up, MAT_CHROME_SATIN, |t| {
            let y = -0.018 - t * (UPPER_ARM_LEN - 0.028);
            (upper_arm_satin_r(y), y, 0.88, 0.08)
        });

        // Deltoid crown wraps the shoulder ball, then fairs onto the satin cylinder.
        // The crown stops a few millimetres short of a point: collapsing every meridian
        // onto an offset pole made a spike. The hem used to pinch to an 8 mm ring inside
        // the metal and close with a cap, and a separate cuff then started under that lip.
        // The inner hem now ends high, on the satin. Front and outer porcelain continues
        // as one skin down to the elbow drum, so the mid-arm has no second edge.
        m.add_lofted_shell(44, 40, b_up, MAT_PORCELAIN, true, false, |th, v| {
            let sx = th.sin();
            let cz = th.cos();
            let medial = (-sx * side).max(0.0);
            const CAP: f32 = 0.30;
            if v < CAP {
                let ang = (1.0 - v / CAP) * 1.45;
                let k = ang.cos();
                let y = 0.008 + 0.034 * ang.sin();
                let rx = 0.058 * k;
                let rz = 0.053 * k;
                let x = sx * rx + side * 0.006 * k;
                return (Vec3::new(x, y, cz * rz), 0.96, 0.0);
            }
            let vb = (v - CAP) / (1.0 - CAP);
            // medial^2 is flat at the front and back, so the hem height does not crease there.
            // Inner hem ends under the armpit. Front and outer skin runs to the elbow drum.
            let y_bot = -0.250 + 0.180 * medial * medial;
            let y = 0.008 + vb * (y_bot - 0.008);
            // Bulge follows the old short drape, so the shoulder hub at y=-0.018 stays
            // proud of the porcelain. Past that, the surface is the satin skin.
            let vb_shape = clamp((0.008 - y) / 0.136, 0.0, 1.0);
            let section = (1.0 - vb_shape).powf(0.72);
            let rx_s = 0.008 + 0.050 * section;
            let rz_s = 0.007 + 0.046 * section;
            let land = upper_arm_satin_r(y) + 0.0016;
            let fair = smoothstep(-0.022, -0.062, y);
            let rx = (rx_s + (land - rx_s) * fair).max(land);
            let rz = (rz_s + (land - rz_s) * fair).max(land);
            let x = sx * rx + side * 0.006 * section * (1.0 - fair);
            let seam = if fair > 0.85 {
                0.0
            } else {
                (gauss(vb, 0.40, 0.035) * 0.42).max(gauss(cz.abs(), 0.0, 0.045) * 0.22 * (1.0 - fair))
            };
            (Vec3::new(x, y, cz * rz), clamp(0.96 - 0.14 * seam, 0.55, 1.0), seam)
        });

        // Outer circular machined shoulder bearing hub flush on deltoid
        m.add_ring_axis(
            Vec3::new(side * 0.054, -0.018, 0.0),
            Vec3::new(side, 0.0, 0.0),
            0.014,
            0.022,
            0.010,
            32,
            MAT_TITANIUM_DARK,
            0.55,
            b_up,
            0.35,
        );
        m.add_disc_axis(
            Vec3::new(side * 0.058, -0.018, 0.0),
            Vec3::new(side, 0.0, 0.0),
            0.013,
            0.005,
            0.001,
            28,
            MAT_CHROME_SATIN,
            0.90,
            b_up,
            0.12,
        );
        m.add_ring_axis(
            Vec3::new(side * 0.060, -0.018, 0.0),
            Vec3::new(side, 0.0, 0.0),
            0.008,
            0.0105,
            0.003,
            24,
            MAT_MICRO_LIGHT,
            1.0,
            b_up,
            0.0,
        );

        // Exposed machined elbow rotary drum + dual concentric satin bearing caps
        let elbow_y = -UPPER_ARM_LEN;
        m.add_disc_axis(Vec3::new(0.0, elbow_y, 0.0), Vec3::X, 0.030, 0.062, 0.005, 36, MAT_TITANIUM_DARK, 0.56, b_up, 0.28);
        for s2 in [-1.0f32, 1.0] {
            m.add_ring_axis(
                Vec3::new(s2 * 0.031, elbow_y, 0.0),
                Vec3::new(s2, 0.0, 0.0),
                0.016,
                0.026,
                0.007,
                32,
                MAT_CHROME_SATIN,
                0.90,
                b_up,
                0.18,
            );
        }

        // Forearm inner core + sleek tapered sculpted porcelain gauntlet
        m.add_lathe(Vec3::ZERO, 32, 16, b_fo, MAT_TITANIUM_DARK, |t| {
            (0.030 - 0.008 * t, -0.012 - t * (FOREARM_LEN - 0.008), 0.62, 0.20)
        });
        m.add_lofted_shell(40, 24, b_fo, MAT_PORCELAIN, true, true, |th, v| {
            let y = -0.016 - v * (FOREARM_LEN - 0.024);
            let swell = 0.006 * (v * PI).sin().max(0.0).powf(0.8);
            let rx = 0.041 - 0.017 * v + swell;
            let rz = 0.039 - 0.016 * v + swell * 0.85;
            let seam = (gauss(th.cos().abs(), 0.0, 0.036) * 0.62)
                .max(gauss(v, 0.14, 0.018) * 0.55);
            (Vec3::new(th.sin() * rx, y, th.cos() * rz), 0.94 - 0.16 * seam, seam)
        });
        m.add_capsule(
            Vec3::new(side * 0.035, -0.095, 0.008),
            Vec3::new(side * 0.028, -0.175, 0.007),
            0.0011,
            0.0011,
            6,
            6,
            MAT_MICRO_LIGHT,
            1.0,
            b_fo,
            0.0,
        );
        m.add_ellipsoid(
            Vec3::new(0.0, -FOREARM_LEN, 0.0),
            Vec3::new(0.021, 0.021, 0.020),
            24,
            14,
            MAT_TITANIUM_DARK,
            0.52,
            b_fo,
            0.30,
        );

        build_hand(m, side, b_ha, b_fg);
    }
}

/// Superellipse coordinate `sign(t) |t|^(2/n)`: n = 2 is round, larger n squares the section off.
#[inline]
fn sexp(t: f32, n: f32) -> f32 {
    t.signum() * t.abs().powf(2.0 / n)
}

/// Rounded-square porcelain phalanx shell running down local -y from `y0` to `y1` with domed
/// ends (`tip` fully rounds the far end), tapering from radius `r0` to `r1`. The palm face
/// (-side x) is flatter than the back of the finger.
fn add_phalanx(m: &mut Mesh, bone: u32, side: f32, y0: f32, y1: f32, r0: f32, r1: f32, tip: bool) {
    let len = y0 - y1;
    // Shallow end domes keep each segment a machined tube rather than a pill.
    let cap0 = 0.38 * r0;
    let cap1 = if tip { (0.95 * r1).min(0.4 * len) } else { 0.38 * r1 };
    m.add_lofted_shell(20, 16, bone, MAT_PORCELAIN, false, false, |th, v| {
        // v: 0..0.25 knuckle-end dome, 0.25..0.75 straight run, 0.75..1 far-end dome.
        let (y, k) = if v < 0.25 {
            let a = v * 4.0 * FRAC_PI_2;
            (y0 - cap0 * (1.0 - a.cos()), a.sin())
        } else if v > 0.75 {
            let a = (1.0 - v) * 4.0 * FRAC_PI_2;
            (y1 + cap1 * (1.0 - a.cos()), a.sin())
        } else {
            (y0 - cap0 + (y1 + cap1 - y0 + cap0) * (v - 0.25) * 2.0, 1.0)
        };
        let r = (r0 + (r1 - r0) * clamp((y0 - y) / len, 0.0, 1.0)) * k;
        let (s, c) = th.sin_cos();
        let x = r * sexp(s, 3.0) * if s >= 0.0 { 1.0 } else { 0.84 };
        (Vec3::new(side * x, y, r * sexp(c, 3.0)), 0.78 + 0.16 * k, 0.0)
    });
}

/// Articulated porcelain hand after image-2/3: a dark metacarpal frame sandwiched between a
/// domed back-of-hand plate and a palm plate, a thenar pad on the thumb, and 15 rounded-square
/// phalanx shells hinged on dark knuckle barrels (bones from `FINGERS`, 3 per finger).
fn build_hand(m: &mut Mesh, side: f32, b_ha: u32, b_fg: u32) {
    // Metacarpal section at height v (0 wrist .. 1 knuckles). th = 0 is the thumb edge (+z),
    // PI/2 the back of the hand, PI the little-finger edge, 3PI/2 the palm. `grow` offsets it.
    let palm = |th: f32, v: f32, grow: f32| -> Vec3 {
        let (s, c) = th.sin_cos();
        let half_w = 0.0245 + 0.0125 * smoothstep(0.0, 0.55, v) + grow;
        let half_t = (if s >= 0.0 { 0.0125 - 0.0020 * v } else { 0.0108 - 0.0010 * v }) + grow;
        let z = half_w * sexp(c, 2.8);
        let y = -0.008 + v * (knuckle_y(z) + 0.012);
        Vec3::new(side * half_t * sexp(s, 2.8), y, z)
    };
    // Matte frame: metallic titanium mirrors the white studio and reads as chrome at this size.
    m.add_lofted_shell(32, 18, b_ha, MAT_GRAPHITE_MATTE, true, true, |th, v| (palm(th, v, -0.0012), 0.52, 0.25));
    // Plates float 1.6 mm proud of the frame; their bevel skirts leave crisp dark joinery along
    // both edges of the hand. Mirroring x reverses the patch winding, so flip u on the right hand.
    let flip = |u: f32| if side > 0.0 { 1.0 - u } else { u };
    m.add_beveled_shell_patch(16, 14, 0.0028, b_ha, MAT_PORCELAIN, |u, v| {
        (palm(PI * (0.07 + 0.86 * flip(u)), 0.03 + 0.92 * v, 0.0016), 0.95, 0.0)
    });
    m.add_beveled_shell_patch(16, 12, 0.0026, b_ha, MAT_PORCELAIN, |u, v| {
        (palm(PI * (1.08 + 0.84 * flip(u)), 0.08 + 0.82 * v, 0.0016), 0.88, 0.0)
    });

    for (fi, f) in FINGERS.iter().enumerate() {
        let b0 = b_fg + 3 * fi as u32;
        // Joint radii: knuckle, PIP, DIP, fingertip.
        let r = [f.r, f.r * 0.92, f.r * 0.85, f.r * 0.76];
        for k in 0..3 {
            let bone = b0 + k as u32;
            // Matte black hinge barrel on the flexion axis (local z): the dark joint line between shells.
            m.add_disc_axis(Vec3::ZERO, Vec3::Z, r[k] * 0.84, r[k] * 1.9, r[k] * 0.2, 18, MAT_GRAPHITE_MATTE, 0.40, bone, 0.0);
            let y1 = if k == 2 { -f.len[k] } else { -(f.len[k] - r[k + 1] * 0.24) };
            add_phalanx(m, bone, side, -r[k] * 0.24, y1, r[k], r[k + 1], k == 2);
        }
        if fi == 0 {
            // Thenar pad: porcelain volume over the thumb metacarpal, biased toward the palm.
            m.add_ellipsoid(Vec3::new(-side * 0.003, -0.016, 0.0), Vec3::new(0.0108, 0.019, 0.0112), 22, 14, MAT_PORCELAIN, 0.92, b0, 0.0);
        }
    }
}

/// Sculpted athletic legs. The front of the thigh is the patella: it fairs onto
/// the knee drum and ends inside the shin's cradle. The sides stay short so the bearing
/// rings show. A separate ellipsoid used to sit in the gap and read as a ball.
fn build_legs(m: &mut Mesh) {
    for (side, b_th, b_sh, b_ft) in [
        (-1.0f32, B_THIGH_L, B_SHIN_L, B_FOOT_L),
        (1.0f32, B_THIGH_R, B_SHIN_R, B_FOOT_R),
    ] {
        // Dark titanium thigh inner core, starting below the narrow hip dome so its rim never pokes out.
        m.add_lathe(Vec3::ZERO, 36, 18, b_th, MAT_TITANIUM_DARK, |t| {
            (0.051 - 0.016 * t, -0.060 - t * (THIGH_LEN - 0.060), 0.58, 0.22)
        });

        // Porcelain thigh. The hip end is a quarter-ellipse to one crown a few millimetres
        // outside the joint, so the top is closed when seen from above the pelvis. The old
        // flat cap across the scalloped rim was a knife-edge opening. The crown sits outside
        // the joint; the medial wall stays lower, and the gap between the two domes is the groin V.
        m.add_lofted_shell(56, 56, b_th, MAT_PORCELAIN, false, false, |th, v| {
            let sx = th.sin();
            let cz = th.cos();
            let outer = (sx * side).max(0.0);
            let inner = (-sx * side).max(0.0);
            let y_rim = 0.010
                + 0.014 * outer.sqrt() * (1.0 - smoothstep(0.72, 1.0, cz.abs()))
                - 0.020 * inner.sqrt();
            // Front runs down the drum face far enough to stay under the shin's rim at
            // full bend. Sides stop above the bearing rings. front^2 is flat at the
            // sides, so the hem height does not crease there.
            let front = smoothstep(0.12, 0.62, cz);
            let knee_y = -THIGH_LEN;
            let y_bot = knee_y + 0.022 - 0.063 * front * front;
            const DOME: f32 = 0.18;
            const HEM: f32 = 54.0 / 56.0;
            let (vb, ang) = if v < DOME {
                (0.0, (1.0 - v / DOME) * FRAC_PI_2)
            } else {
                // Rows close up toward the knee, where the plate curves the most.
                (1.0 - (1.0 - (v - DOME) / (HEM - DOME)).max(0.0).powf(1.4), 0.0)
            };
            let y_body = y_rim + vb * (y_bot - y_rim);
            let knee_tuck = 1.0 - 0.12 * smoothstep(0.86, 1.0, vb) * (1.0 - front);
            let taper = 1.0 - 0.36 * vb;
            let quad_swell = 0.016 * gauss(vb, 0.38, 0.28) * smoothstep(-0.1, 0.90, cz);
            let ham_swell = 0.011 * gauss(vb, 0.42, 0.28) * smoothstep(0.0, -0.90, cz);
            let rx = (0.068 * taper + 0.010 * (vb * PI).sin()) * knee_tuck;
            let rz = (0.072 * taper + quad_swell + ham_swell) * knee_tuck;
            let z_off = 0.006 * smoothstep(0.0, 0.55, vb) - 0.003;
            let x_off = side * 0.004 * (1.0 - vb);
            let equator = Vec3::new(sx * rx + x_off, y_rim, cz * rz + z_off);
            let mut p = if v < DOME {
                let pole = Vec3::new(side * 0.006, 0.034, 0.004);
                let delta = pole.sub(equator);
                let horiz = Vec3::new(delta.x, 0.0, delta.z);
                // Outer meridians rise on a quarter ellipse. Medial ones tuck inward
                // first and rise late, so the groin wall stays below the crown.
                // inner^2 is C1 across the front and back, so the blend does not crease.
                let tuck = 1.0 - ang.cos();
                let w = inner * inner;
                let rise_t = ang.sin() * (1.0 - w) + tuck * tuck * w;
                equator.add(horiz.scale(tuck)).add(Vec3::new(0.0, delta.y * rise_t, 0.0))
            } else {
                Vec3::new(sx * rx + x_off, y_body, cz * rz + z_off)
            };
            // Settle the front onto the drum. The swell is the kneecap; it is gone
            // at the hem, so the edge lies on the metal and its normal is not a lid.
            let mut ao = clamp(0.96 - 0.22 * inner * (1.0 - vb), 0.62, 1.0);
            if v >= DOME {
                let settle = smoothstep(knee_y + 0.050, knee_y + 0.002, p.y) * front;
                if settle > 0.0 {
                    let drum_r = 0.044 + 0.0016;
                    let dy = clamp(p.y - knee_y, -drum_r + 0.0004, drum_r - 0.0004);
                    let z_drum = (drum_r * drum_r - dy * dy).sqrt();
                    let swell = 0.014 * (1.0 - settle);
                    let z_target = z_drum + swell;
                    p.z += (z_target - p.z) * settle;
                }
                // Contact occlusion where the plate dips into the shin's cradle.
                ao -= 0.40 * front * smoothstep(knee_y - 0.006, knee_y - 0.030, p.y);
            }
            // Past the hem the side edges turn in to the drum: left floating, they show the
            // background through the hollow plate. The centre ends inside the cradle, so it
            // only runs on along the drum.
            if v > HEM {
                let (t, dy) = ((v - HEM) / (1.0 - HEM), p.y - knee_y);
                let turn = smoothstep(0.012, 0.022, p.x.abs());
                let metal = 0.0434 - (p.x.abs() - 0.037).max(0.0);
                let r = dy.hypot(p.z);
                let r_in = r - (r - metal).max(0.0) * t * turn;
                let a = dy.atan2(p.z.abs()) - 0.03 * t * (1.0 - turn);
                p = Vec3::new(p.x, knee_y + r_in * a.sin(), p.z.signum() * r_in * a.cos());
            }
            (p, ao, 0.0)
        });
        m.add_capsule(
            Vec3::new(side * 0.076, -0.14, 0.016),
            Vec3::new(side * 0.062, -0.29, 0.010),
            0.0012,
            0.0012,
            6,
            6,
            MAT_MICRO_LIGHT,
            1.0,
            b_th,
            0.0,
        );

        // Sleek recessed rotary knee drum + satin bearings + sculpted beveled patella shield
        let knee_y = -THIGH_LEN;
        m.add_disc_axis(Vec3::new(0.0, knee_y, 0.0), Vec3::X, 0.044, 0.090, 0.008, 40, MAT_TITANIUM_DARK, 0.52, b_th, 0.30);
        for s2 in [-1.0f32, 1.0] {
            m.add_ring_axis(
                Vec3::new(s2 * 0.047, knee_y, 0.0),
                Vec3::new(s2, 0.0, 0.0),
                0.023,
                0.039,
                0.009,
                36,
                MAT_CHROME_SATIN,
                0.90,
                b_th,
                0.18,
            );
        }
        // Dark core. Only its lower end shows, between the shin and the ankle drum.
        m.add_lathe(Vec3::ZERO, 32, 18, b_sh, MAT_TITANIUM_DARK, |t| {
            (0.034 - 0.008 * t, -0.110 - t * (SHIN_LEN - 0.110), 0.56, 0.22)
        });

        // Sculpted shin & athletic calf. The top closes in a seat concentric with the knee axis,
        // so the drum and the patella turn inside it at every flexion (10..38 degrees) with the
        // same clearance: 2 mm outside the patella plate, stepping in under the bearing rings.
        // renderer.js draws the dark joint line on the inner half of the rim at the same radius.
        let seat = |x: f32, z: f32| {
            let r = 0.0478 - 0.0063 * smoothstep(0.034, 0.048, x.abs());
            Vec3::new(x, -(r * r - z * z).sqrt(), z)
        };
        const SEAT: f32 = 8.0 / 48.0;
        const RIM: f32 = 13.0 / 48.0;
        m.add_lofted_shell(64, 48, b_sh, MAT_PORCELAIN, false, true, |th, v| {
            let (sx, cz) = th.sin_cos();
            // The rim follows a squarish ellipse, so in front it arches over the patella hem.
            let (ex, ez) = (0.0492 * sexp(sx, 2.5), 0.0440 * sexp(cz, 2.5));
            // The shader's line fades where the rim turns edge-on, which left white specks along
            // its crown. The seam channel does not depend on the view, so it holds the line there.
            let seam = smoothstep(0.044, 0.036, ex.abs());
            if v < SEAT {
                let s = v / SEAT;
                return (seat(ex * s, ez * s), 0.30, seam);
            }
            let edge = seat(ex, ez);
            let out = Vec3::new(ex / 0.0492f32.powi(2), 0.0, ez / 0.0440f32.powi(2)).norm();
            let lip = edge.add(out.scale(0.0024)).sub(Vec3::Y.scale(0.0012));
            if v < RIM {
                let t = (v - SEAT) / (RIM - SEAT);
                let rise = edge.sub(seat(ex * 0.96, ez * 0.96)).norm();
                let fall = out.scale(0.45).sub(Vec3::Y).norm();
                let p = bezier3(edge, edge.add(rise.scale(0.0016)), lip.sub(fall.scale(0.0016)), lip, t);
                return (p, 0.30 + 0.65 * t, seam * smoothstep(1.0, 0.6, t));
            }
            let u = (v - RIM) / (1.0 - RIM);
            let y = lip.y - (SHIN_LEN - 0.020 + lip.y) * u.powf(1.7);
            let h = (-0.014 - y) / (SHIN_LEN - 0.034);
            let calf = gauss(h, 0.28, 0.23) * smoothstep(0.05, -0.88, cz);
            let shin_crest = gauss(sx, 0.0, 0.26) * smoothstep(0.15, 0.90, cz);
            let rx = 0.053 - 0.018 * h + 0.012 * calf;
            let rz = 0.053 - 0.018 * h + 0.026 * calf + 0.005 * shin_crest;
            let wall = Vec3::new(sx * rx, y, cz * rz - 0.016 * calf + 0.006 * (1.0 - h));
            // The rim flares into the full section over the first 55 mm.
            let k = 1.0 - clamp((lip.y - y) / 0.055, 0.0, 1.0);
            (wall.lerp(Vec3::new(lip.x, y, lip.z), k * k), 0.95, 0.0)
        });

        // Refined ankle rotary gimbal + flush brushed aluminum bearing caps (inside the foot width)
        let ankle_y = -SHIN_LEN;
        m.add_disc_axis(Vec3::new(0.0, ankle_y, 0.0), Vec3::X, 0.029, 0.064, 0.006, 32, MAT_TITANIUM_DARK, 0.54, b_sh, 0.30);
        for s2 in [-1.0f32, 1.0] {
            m.add_ring_axis(
                Vec3::new(s2 * 0.0335, ankle_y, 0.0),
                Vec3::new(s2, 0.0, 0.0),
                0.010,
                0.0175,
                0.004,
                28,
                MAT_CHROME_SATIN,
                0.90,
                b_sh,
                0.18,
            );
        }

        build_foot(m, b_ft, if side < 0.0 { B_TOE_L } else { B_TOE_R });
    }
}

/// Closed shell swept along +z through D-shaped sections (flatter underside, rounded crown).
/// `sec(z)` gives (half_width, base_y, crown_y). Both ends close in quarter-round domes
/// `end0` / `end1` long. Points are emitted relative to `origin` (the bone pivot).
fn add_sweep_z(
    m: &mut Mesh,
    bone: u32,
    mat: f32,
    ao: f32,
    origin: Vec3,
    (z0, z1): (f32, f32),
    (end0, end1): (f32, f32),
    sec: impl Fn(f32) -> (f32, f32, f32),
) {
    m.add_lofted_shell(40, 36, bone, mat, false, false, |th, v| {
        // v: 0..0.2 back dome, 0.2..0.8 body, 0.8..1 front dome.
        let (z, k) = if v < 0.2 {
            let a = v * 5.0 * FRAC_PI_2;
            (z0 + end0 * (1.0 - a.cos()), a.sin())
        } else if v > 0.8 {
            let a = (1.0 - v) * 5.0 * FRAC_PI_2;
            (z1 - end1 * (1.0 - a.cos()), a.sin())
        } else {
            (z0 + end0 + (z1 - end1 - z0 - end0) * (v - 0.2) / 0.6, 1.0)
        };
        let (w, yb, yt) = sec(clamp(z, z0 + end0, z1 - end1));
        // Domes close onto a point low on the section: heel and toe read as rounded, grounded ends.
        let yp = yb + 0.35 * (yt - yb);
        let (yb, yt) = (yp + (yb - yp) * k.sqrt(), yp + (yt - yp) * k);
        let (s, c) = th.sin_cos();
        let n = if c < 0.0 { 3.4 } else { 2.3 };
        let y = 0.5 * (yb + yt) + 0.5 * (yt - yb) * sexp(c, n);
        (Vec3::new(w * k * sexp(s, n), y, z).sub(origin), ao, 0.0)
    });
}

/// Porcelain sabaton after image-2/3: heel-and-instep shell on the foot bone, a separate toe cap
/// on the toe bone (hinged at `TOE_HINGE`), dark soles with a slight welt under both, and a dark
/// hinge barrel with satin bearing caps in the split between them.
fn build_foot(m: &mut Mesh, b_ft: u32, b_toe: u32) {
    let floor = -ANKLE_Y;
    let rear_w = |z: f32| 0.031 + 0.0115 * smoothstep(-0.040, 0.085, z);
    // Crown: heel counter, rising over the ankle, then sloping down the instep to the split.
    let rear_top = |z: f32| -0.022 - 0.006 * smoothstep(0.0, 0.09, z) + 0.018 * gauss(z, -0.002, 0.032);
    let toe_w = |z: f32| 0.042 - 0.004 * smoothstep(0.10, 0.17, z);
    // Toe spring: the tip of the cap and its sole curl 4 mm up off the floor.
    let toe_lift = |z: f32| 0.004 * smoothstep(0.13, 0.19, z);
    let toe_top = |z: f32| -0.0285 - 0.012 * smoothstep(0.11, 0.18, z);

    add_sweep_z(m, b_ft, MAT_PORCELAIN, 0.94, Vec3::ZERO, (-0.072, 0.0935), (0.034, 0.004), |z| {
        (rear_w(z), floor + 0.005, rear_top(z))
    });
    add_sweep_z(m, b_toe, MAT_PORCELAIN, 0.94, TOE_HINGE, (0.0985, 0.194), (0.004, 0.042), |z| {
        (toe_w(z), floor + 0.005 + toe_lift(z), toe_top(z))
    });
    add_sweep_z(m, b_ft, MAT_GRAPHITE_MATTE, 0.60, Vec3::ZERO, (-0.0735, 0.0925), (0.035, 0.004), |z| {
        (rear_w(z) + 0.0012, floor + 0.0005, floor + 0.0075)
    });
    add_sweep_z(m, b_toe, MAT_GRAPHITE_MATTE, 0.60, TOE_HINGE, (0.0995, 0.1955), (0.004, 0.043), |z| {
        (toe_w(z) + 0.0012, floor + 0.0005 + toe_lift(z), floor + 0.0075 + toe_lift(z))
    });
    m.add_disc_axis(TOE_HINGE, Vec3::X, 0.0068, 0.082, 0.0012, 24, MAT_TITANIUM_DARK, 0.50, b_ft, 0.30);
    for s2 in [-1.0f32, 1.0] {
        let cap = TOE_HINGE.add(Vec3::new(s2 * 0.0415, 0.0, 0.0));
        m.add_disc_axis(cap, Vec3::X, 0.0050, 0.0020, 0.0005, 16, MAT_CHROME_SATIN, 0.90, b_ft, 0.10);
    }
}

fn build_dynamic_struts(m: &mut Mesh) {
    m.add_unit_rod(16, MAT_TITANIUM_DARK, 0.68, B_NECK_PISTON_0, true);
    m.add_unit_rod(16, MAT_CHROME_SATIN, 0.94, B_NECK_PISTON_1, false);
    m.add_unit_rod(16, MAT_TITANIUM_DARK, 0.68, B_NECK_PISTON_2, true);
    m.add_unit_rod(16, MAT_CHROME_SATIN, 0.94, B_NECK_PISTON_3, false);

    m.add_unit_rod(12, MAT_TITANIUM_DARK, 0.66, B_WAIST_STRUT_L0, true);
    m.add_unit_rod(12, MAT_CHROME_SATIN, 0.92, B_WAIST_STRUT_L1, false);
    m.add_unit_rod(12, MAT_TITANIUM_DARK, 0.66, B_WAIST_STRUT_R0, true);
    m.add_unit_rod(12, MAT_CHROME_SATIN, 0.92, B_WAIST_STRUT_R1, false);

    m.add_unit_rod(12, MAT_CARBON_RIB, 0.72, B_NECK_TENDON_L, true);
    m.add_unit_rod(12, MAT_CARBON_RIB, 0.72, B_NECK_TENDON_R, true);
    m.add_unit_rod(12, MAT_CHROME_SATIN, 0.85, B_SPINE_CORE, false);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eye_orbit_face_points_solve_onto_the_shell() {
        for side in [-1.0f32, 1.0] {
            for ia in 0..48 {
                let al = ia as f32 / 48.0 * TAU;
                let ay = if al.sin() >= 0.0 { ORBIT_AUP } else { ORBIT_ADN };
                for rho in [ORBIT_FACE, 0.86, 1.0] {
                    let tx = side * (ORBIT_CX + ORBIT_AX * rho * al.cos());
                    let ty = ORBIT_CY + ay * rho * al.sin();
                    let (u, v) = head_uv_at(tx, ty);
                    let p = head_point(u, v).p;
                    let err = ((p.x - tx).powi(2) + (p.y - ty).powi(2)).sqrt();
                    assert!(err < 2e-5, "Newton miss {err} at side {side} alpha {al} rho {rho}");
                    assert!(p.z > 0.05, "solved onto the wrong side of the head: z {}", p.z);
                    let n = head_normal(u, v);
                    assert!(n.z > 0.3 && (n.len() - 1.0).abs() < 1e-3, "face normal not outward: {n:?}");
                }
            }
        }
    }
}

