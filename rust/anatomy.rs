//! Procedural humanoid mesh builder: full, rounded white shells over a black frame. Every plate is
//! built in its own bone-local frame (origin = joint pivot) and ends in a rolled or cut edge over a
//! dark core, so the panel gaps are real geometry. Only the neck and waist sleeves flex: they blend
//! along a chain of bones (`B_NECK_SKIN`, `B_WAIST_SKIN`).

use crate::math::{clamp, gauss, smoothstep, Mat4, Vec3};
use crate::mesh::*;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::f32::consts::{FRAC_PI_2, PI, TAU};

// --- Bone palette indices (uploaded as one std140 uniform block) ---
pub const MAX_BONES: usize = 66;

pub const B_WORLD: u32 = 0;
pub const B_PELVIS: u32 = 1;
pub const B_AB_LOWER: u32 = 2;
pub const B_AB_MID: u32 = 3;
pub const B_THORAX: u32 = 4;
pub const B_NECK_LOW: u32 = 5;
pub const B_NECK_UP: u32 = 6;
pub const B_HEAD: u32 = 7;
pub const B_EYE_L: u32 = 8;
pub const B_EYE_R: u32 = 9;
pub const B_CLAV_L: u32 = 10;
pub const B_CLAV_R: u32 = 11;
pub const B_UPPER_ARM_L: u32 = 12;
pub const B_FOREARM_L: u32 = 13;
pub const B_HAND_L: u32 = 14;
pub const B_UPPER_ARM_R: u32 = 15;
pub const B_FOREARM_R: u32 = 16;
pub const B_HAND_R: u32 = 17;
pub const B_THIGH_L: u32 = 18;
pub const B_KNEE_L: u32 = 19;
pub const B_SHIN_L: u32 = 20;
pub const B_FOOT_L: u32 = 21;
pub const B_TOE_L: u32 = 22;
pub const B_THIGH_R: u32 = 23;
pub const B_KNEE_R: u32 = 24;
pub const B_SHIN_R: u32 = 25;
pub const B_FOOT_R: u32 = 26;
pub const B_TOE_R: u32 = 27;

// 5 fingers x 3 phalanx bones each, thumb first: finger f, phalanx k = B_FINGERS_* + 3 f + k.
pub const B_FINGERS_L: u32 = 28; // 28..42
pub const B_FINGERS_R: u32 = 43; // 43..57

// Sleeve chains. All four bones of a chain take rest positions in the frame of its first bone, so a
// vertex between bone b and b + 1 stores b plus the blend fraction (PBR_VS mixes the two matrices).
pub const B_NECK_SKIN: u32 = 58; // thorax, lower neck, upper neck, head
pub const B_WAIST_SKIN: u32 = 62; // pelvis, lower abdomen, middle abdomen, thorax

// --- Canonical dimensions (meters, feet on Y=0, facing +Z) ---
pub const PELVIS_Y: f32 = 0.938;
pub const HIP_X: f32 = 0.098;
pub const HIP_Y_OFF: f32 = -0.022;
pub const THIGH_LEN: f32 = 0.426;
pub const SHIN_LEN: f32 = 0.420;
pub const ANKLE_Y: f32 = 0.072;

pub const AB_LOW_OFF: Vec3 = Vec3::new(0.0, 0.076, 0.0);
pub const AB_MID_OFF: Vec3 = Vec3::new(0.0, 0.084, 0.0);
pub const THORAX_OFF: Vec3 = Vec3::new(0.0, 0.088, 0.0);
pub const NECK_LOW_OFF: Vec3 = Vec3::new(0.0, 0.218, -0.012);
pub const NECK_UP_OFF: Vec3 = Vec3::new(0.0, 0.026, 0.002);
pub const HEAD_OFF: Vec3 = Vec3::new(0.0, 0.024, 0.006);

/// Centre of the helmet in head space.
const HEAD_C: Vec3 = Vec3::new(0.0, 0.098, 0.014);
/// Pivots of the gaze behind the visor. Their turn leads the lines of light in the edge of the glass, and their
/// scale wakes them.
pub const EYE_LOCAL_X: f32 = 0.0295;
pub const EYE_LOCAL_Y: f32 = 0.112;
pub const EYE_LOCAL_Z: f32 = 0.078;
/// Front of the visor at the height of the pivots, where the gaze leaves the head.
pub const VISOR_Z: f32 = 0.129;

pub const CLAV_X: f32 = 0.044;
pub const CLAV_Y: f32 = 0.196;
pub const CLAV_Z: f32 = 0.004;
pub const SHOULDER_FROM_CLAV_X: f32 = 0.165;
pub const SHOULDER_FROM_CLAV_Y: f32 = -0.064;
pub const SHOULDER_FROM_CLAV_Z: f32 = -0.006;
pub const UPPER_ARM_LEN: f32 = 0.275;
pub const FOREARM_LEN: f32 = 0.250;

/// Toe-cap hinge across the ball of the foot, in foot-bone space (floor at y = -ANKLE_Y).
/// The toe cap bone sits here; a heel lift pivots the rest of the foot about this axis.
pub const TOE_HINGE: Vec3 = Vec3::new(0.0, 0.013 - ANKLE_Y, 0.104);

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
    Finger { anchor: Vec3::new(-0.009, -0.0280, 0.0300), r: 0.0120, len: [0.044, 0.034, 0.028] },
    Finger { anchor: Vec3::new(0.0016, -0.0919, 0.0318), r: 0.0100, len: [0.041, 0.028, 0.022] },
    Finger { anchor: Vec3::new(0.0040, -0.0975, 0.0106), r: 0.0104, len: [0.045, 0.031, 0.023] },
    Finger { anchor: Vec3::new(0.0036, -0.0952, -0.0106), r: 0.0099, len: [0.042, 0.029, 0.022] },
    Finger { anchor: Vec3::new(0.0008, -0.0858, -0.0310), r: 0.0088, len: [0.035, 0.023, 0.020] },
];

/// Knuckle-line arc in hand space: y of the MCP joints as a function of z (middle finger lowest).
fn knuckle_y(z: f32) -> f32 {
    -0.0972 - 0.110 * z + 8.50 * z * z
}

/// Body part a bone belongs to, named by the part's first bone. A part never shades itself.
fn part_of(bone: u32) -> u32 {
    match bone {
        B_EYE_L | B_EYE_R => B_HEAD,
        B_NECK_LOW | B_NECK_UP => B_NECK_SKIN,
        B_KNEE_L | B_SHIN_L => B_SHIN_L,
        B_KNEE_R | B_SHIN_R => B_SHIN_R,
        B_TOE_L => B_FOOT_L,
        B_TOE_R => B_FOOT_R,
        _ if (B_FINGERS_L..B_FINGERS_R).contains(&bone) => B_HAND_L,
        _ if (B_FINGERS_R..B_NECK_SKIN).contains(&bone) => B_HAND_R,
        _ if (B_NECK_SKIN..B_WAIST_SKIN).contains(&bone) => B_NECK_SKIN,
        _ if bone >= B_WAIST_SKIN => B_WAIST_SKIN,
        _ => bone,
    }
}

/// Soft shade between the body parts: arms on the ribs, chin on the collar, thigh on thigh.
fn blockers() -> Vec<Blocker> {
    let cap = |bone, a: (f32, f32, f32), b: (f32, f32, f32), r| Blocker {
        bone,
        a: Vec3::new(a.0, a.1, a.2),
        b: Vec3::new(b.0, b.1, b.2),
        r,
    };
    let mut k = vec![
        cap(B_HEAD, (0.0, 0.070, 0.020), (0.0, 0.115, 0.014), 0.094),
        cap(B_NECK_SKIN, (0.0, 0.225, -0.016), (0.0, 0.270, -0.018), 0.060),
        cap(B_THORAX, (-0.070, -0.030, 0.006), (-0.070, 0.110, 0.006), 0.112),
        cap(B_THORAX, (0.070, -0.030, 0.006), (0.070, 0.110, 0.006), 0.112),
        cap(B_THORAX, (-0.045, -0.090, 0.0), (0.045, -0.090, 0.0), 0.085),
        cap(B_PELVIS, (-0.060, 0.008, 0.0), (0.060, 0.008, 0.0), 0.095),
    ];
    for (up, fo, ha, th, sh, ft) in [
        (B_UPPER_ARM_L, B_FOREARM_L, B_HAND_L, B_THIGH_L, B_SHIN_L, B_FOOT_L),
        (B_UPPER_ARM_R, B_FOREARM_R, B_HAND_R, B_THIGH_R, B_SHIN_R, B_FOOT_R),
    ] {
        k.push(cap(up, (0.0, 0.0, 0.0), (0.0, -0.230, 0.0), 0.064));
        k.push(cap(fo, (0.0, -0.030, 0.0), (0.0, -0.200, 0.0), 0.048));
        k.push(cap(ha, (0.0, -0.030, 0.0), (0.0, -0.140, 0.0), 0.028));
        k.push(cap(th, (0.0, -0.040, 0.0), (0.0, -0.380, 0.0), 0.080));
        k.push(cap(sh, (0.0, -0.030, 0.0), (0.0, -0.350, 0.0), 0.060));
        k.push(cap(ft, (0.0, -0.040, -0.030), (0.0, -0.040, 0.140), 0.036));
    }
    k
}

/// `rest` is the bone palette of the rest pose, for the shade between body parts.
pub fn build_humanoid_mesh(rest: &[Mat4; MAX_BONES]) -> Mesh {
    let mut m = Mesh::with_capacity(203_000, 340_000);

    build_lab_floor(&mut m);
    build_head(&mut m);
    build_neck(&mut m);
    build_torso(&mut m);
    build_waist_and_hips(&mut m);
    build_arms(&mut m);
    build_legs(&mut m);
    m.occlude(rest, &blockers(), part_of);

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

/// Uniform cubic B-spline over control values, meeting the first and last exactly. C2, so
/// reflections run over the profile without a kink.
fn spline(c: &[f32], t: f32) -> f32 {
    let n = c.len() - 1;
    let x = clamp(t, 0.0, 1.0) * n as f32;
    let i = (x as usize).min(n - 1);
    let f = x - i as f32;
    let a = if i == 0 { 2.0 * c[0] - c[1] } else { c[i - 1] };
    let d = if i + 2 > n { 2.0 * c[n] - c[n - 1] } else { c[i + 2] };
    let g = 1.0 - f;
    (g * g * g * a
        + (3.0 * f * f * f - 6.0 * f * f + 4.0) * c[i]
        + (3.0 * g * g * g - 6.0 * g * g + 4.0) * c[i + 1]
        + f * f * f * d)
        / 6.0
}

/// `spline` through 3D control points.
fn spline3<const N: usize>(c: &[Vec3; N], t: f32) -> Vec3 {
    Vec3::new(spline(&c.map(|p| p.x), t), spline(&c.map(|p| p.y), t), spline(&c.map(|p| p.z), t))
}

/// Unit normal of the surface `f(a, b)` by central differences. The sign follows the parameters.
fn normal_at(f: impl Fn(f32, f32) -> Vec3, a: f32, b: f32) -> Vec3 {
    const H: f32 = 1e-3;
    let da = f(a + H, b).sub(f(a - H, b)).norm();
    let db = f(a, b + H).sub(f(a, b - H)).norm();
    da.cross(db).norm()
}

/// Radius of a superellipse with half-axes `a`, `b` toward the unit direction `(ca, sb)`.
fn superellipse(ca: f32, sb: f32, a: f32, b: f32, n: f32) -> f32 {
    ((ca / a).abs().powf(n) + (sb / b).abs().powf(n)).powf(-1.0 / n)
}

#[inline]
fn smax(a: f32, b: f32, k: f32) -> f32 {
    0.5 * (a + b + ((a - b) * (a - b) + k * k).sqrt())
}

/// Rolled edge used by every white plate: radius and skirt depth.
const ROLL: f32 = 0.0016;
const SKIRT: f32 = 0.0055;

/// Unit vectors that span the plane across `axis`.
fn across(axis: Vec3) -> (Vec3, Vec3) {
    let side = axis.cross(if axis.y.abs() < 0.9 { Vec3::Y } else { Vec3::Z }).norm();
    (side, side.cross(axis).norm())
}

/// Solid of revolution about `axis` through `(radius, height)` control points.
fn add_turned(m: &mut Mesh, center: Vec3, axis: Vec3, bone: u32, mat: f32, segs: (usize, usize), prof: &[(f32, f32)]) {
    let (side, fwd) = across(axis);
    let (r, h): (Vec<f32>, Vec<f32>) = prof.iter().copied().unzip();
    let top = h.iter().copied().fold(f32::MIN, f32::max);
    let at = |t: f32| (spline(&r, t), spline(&h, t));
    m.add_skin(segs.0, segs.1, bone, mat, center.sub(axis.scale(0.02)), |u, v| {
        let (s, c) = (u * TAU).sin_cos();
        let out = side.scale(c).add(fwd.scale(s));
        let (p, a, b) = (at(v), at(v - 2e-3), at(v + 2e-3));
        let (dr, dh) = (b.0 - a.0, b.1 - a.1);
        Skin {
            p: center.add(out.scale(p.0)).add(axis.scale(p.1)),
            n: out.scale(dh).sub(axis.scale(dr)).scale(1e3).norm(),
            // A groove in the face is as dark as it is deep.
            ao: clamp(1.0 - 160.0 * (top - p.1) * smoothstep(0.004, 0.0016, top - p.1), 0.25, 1.0),
            seam: 0.0,
        }
    });
}

/// Steel ring of flat bands about `axis` through `(radius, height)` folds.
fn add_ring(m: &mut Mesh, center: Vec3, axis: Vec3, bone: u32, folds: &[(f32, f32)]) {
    let segs = if folds[0].0 < 0.015 { 36 } else { 72 }; // a finger is small on the page
    let (side, fwd) = across(axis);
    let edge: Vec<_> = (0..=segs)
        .map(|i| {
            let (s, c) = (i as f32 / segs as f32 * TAU).sin_cos();
            (center, side.scale(c).add(fwd.scale(s)), axis)
        })
        .collect();
    m.add_facets(&edge, bone, &folds.iter().map(|&(r, h)| (h, -r)).collect::<Vec<_>>());
}

/// Fluted steel ring about `axis`, like the bezel of a watch: `COUNT` ridges with flat flanks, from the height
/// `h0` to `h1`. A plain bevel cuts both ends: one that the flutes broke up would glitter.
fn add_bezel<const COUNT: usize>(m: &mut Mesh, center: Vec3, axis: Vec3, bone: u32, (valley, ridge): (f32, f32), h0: f32, h1: f32) {
    const CUT: f32 = 0.0016;
    let (side, fwd) = across(axis);
    let toward = |k: usize| {
        let (s, c) = (k as f32 * PI / COUNT as f32).sin_cos();
        side.scale(c).add(fwd.scale(s))
    };
    let skin = |d: Vec3, r: f32, h: f32, n: Vec3, ao: f32| Skin { p: center.add(d.scale(r)).add(axis.scale(h)), n, ao, seam: 0.0 };
    for k in 0..2 * COUNT {
        let (d0, d1) = (toward(k), toward(k + 1));
        // The valleys are dark: their flanks face each other.
        let (from, to) = if k % 2 == 0 { ((ridge, 1.0), (valley, 0.35)) } else { ((valley, 0.35), (ridge, 1.0)) };
        let n = axis.cross(d1.scale(to.0).sub(d0.scale(from.0))).norm();
        let n = n.scale(n.dot(d0).signum());
        let flank = [h0 + CUT, h1 - CUT].map(|h| [skin(d0, from.0, h, n, from.1), skin(d1, to.0, h, n, to.1)]);
        m.push_grid(2, bone, MAT_STEEL, &flank.into_iter().flatten().collect::<Vec<_>>());
        for (h, end, lean) in [(h0, h0 + CUT, -1.0), (h1, h1 - CUT, 1.0)] {
            let bevel = |d: Vec3, r: f32, h: f32| skin(d, r, h, d.add(axis.scale(lean)).norm(), 0.8);
            let foot = valley - 0.0008;
            m.push_grid(2, bone, MAT_STEEL, &[bevel(d0, foot, h), bevel(d1, foot, h), bevel(d0, from.0, end), bevel(d1, to.0, end)]);
        }
    }
}

/// White joint cover: a disc with a rounded shoulder and a sunk middle, on a black base.
fn add_puck(m: &mut Mesh, bone: u32, center: Vec3, axis: Vec3, r: f32) {
    m.add_disc_axis(center.sub(axis.scale(0.004)), axis, r * 0.96, 0.010, 0.002, 48, MAT_GRAPHITE_MATTE, 0.35, bone, 0.0);
    let prof: Vec<(f32, f32)> = [
        (0.0, -0.0020), (0.22, -0.0020), (0.42, -0.0020), (0.55, -0.0020), (0.600, -0.0021), (0.625, -0.0019),
        (0.645, -0.0005), (0.670, 0.0), (0.74, 0.0), (0.82, 0.0), (0.90, -0.0001), (0.960, -0.0008), (1.0, -0.0036),
        (1.0, -0.0070), (1.0, -0.0110),
    ]
    .iter()
    .map(|&(k, h)| (k * r, h + 0.006))
    .collect();
    add_turned(m, center, axis, bone, MAT_PORCELAIN, (64, 28), &prof);
}

// --- Head -----------------------------------------------------------------------------------

/// Helmet surface along the unit direction `d` from its centre: a full egg, a little squarer than
/// an ellipsoid, narrower toward the chin, with the chin carried forward.
fn head_at(d: Vec3) -> Vec3 {
    let low = smoothstep(0.10, -1.0, d.y);
    let w = 0.0875 * (1.0 - 0.27 * low);
    let l = 0.1180 * (1.0 - 0.13 * low);
    let h = if d.y > 0.0 { 0.126 } else { 0.122 };
    let full = (d.x.abs().powf(2.25) + d.y.abs().powf(2.25) + d.z.abs().powf(2.25)).powf(-1.0 / 2.25);
    HEAD_C.add(Vec3::new(d.x * w, d.y * h, d.z * l).scale(full)).add(Vec3::Z.scale(0.012 * low))
}

fn head_normal(d: Vec3) -> Vec3 {
    let s = d.cross(if d.y.abs() < 0.9 { Vec3::Y } else { Vec3::Z }).norm();
    let t = d.cross(s);
    let step = |k: Vec3, h: f32| head_at(d.add(k.scale(h)).norm());
    let n = step(s, 2e-3).sub(step(s, -2e-3)).norm().cross(step(t, 2e-3).sub(step(t, -2e-3)).norm()).norm();
    if n.dot(d) < 0.0 { n.scale(-1.0) } else { n }
}

/// Half the 1.6 mm gap around the visor plus the rolled edge, as an angle on a 0.11 m radius.
const GAP: f32 = (ROLL + 0.0008) / 0.11;

/// Direction to the visor outline at `psi` (0 = forehead, PI = chin, PI/2 = +x), `grow` radians
/// outside it: a flat top with round corners, straight sides, and a chin that wraps under. `k`
/// shrinks the outline toward the middle of the face.
fn visor_dir(psi: f32, k: f32, grow: f32) -> Vec3 {
    // Drawn on the plane that touches the front of the face: 52 degrees up, 58 to the sides, 76 down.
    // A curve that is convex there bends one way on the helmet too, so no view shows a wave.
    let (x, y) = psi.sin_cos();
    let r = if y > 0.0 { superellipse(x, y, 1.60, 1.28, 5.0) } else { superellipse(x, y, 1.60, 4.01, 2.0) };
    let (s, z) = ((r.atan() + grow) * k).sin_cos();
    Vec3::new(s * x, s * y, z)
}

/// `psi` where the white side plates run out in a point, short of the chin.
const TIP: f32 = 2.76;

/// Middle of the opening the neck fills, seen from the centre of the helmet.
const NAPE: Vec3 = Vec3::new(0.0, -0.7373, -0.6756);

/// Direction to the rear hem of the white helmet at `psi` (0 = back of the skull): a round cut from
/// mid-skull toward the chin that closes on the visor outline at `TIP`. `past` radians beyond it
/// lies the black neck.
fn hem_dir(psi: f32, past: f32) -> Vec3 {
    const UP: Vec3 = Vec3::new(0.0, 0.6756, -0.7373);
    let (s, c) = 56.5f32.to_radians().sin_cos();
    let cut = NAPE.scale(c).add(UP.scale(s * psi.cos())).add(Vec3::X.scale(s * psi.sin()));
    let open = clamp((TIP - psi.min(TAU - psi)) / 0.95, 0.0, 1.0);
    let d = slerp(visor_dir(psi, 1.0, GAP), cut, 1.0 - (1.0 - open) * (1.0 - open));
    slerp(d, NAPE, past)
}

fn slerp(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    let w = clamp(a.dot(b), -1.0, 1.0).acos();
    if w < 1e-3 {
        return a.lerp(b, t).norm();
    }
    a.scale(((1.0 - t) * w).sin()).add(b.scale((t * w).sin())).scale(1.0 / w.sin()).norm()
}

/// For the lines of light in the edge of the glass: uv.y of the visor becomes the metres in from that edge.
fn measure_edge(verts: &mut [f32], cols: usize) {
    const N: usize = 512;
    let edge: Vec<Vec3> = (0..N).map(|i| head_at(visor_dir(i as f32 / N as f32 * TAU, 1.0, -GAP))).collect();
    let way_in = |v: &[f32]| {
        let p = Vec3::new(v[0], v[1], v[2]);
        edge.iter().map(|e| p.sub(*e).len()).fold(f32::MAX, f32::min)
    };
    let mut off: Vec<f32> = verts.chunks_exact(STRIDE_F32).map(way_in).collect();
    // Far in, a line would turn sharply at the corners of the glass. The first and the last column are one place.
    for row in off.chunks_exact_mut(cols) {
        for _ in 0..10 {
            let was = row.to_vec();
            for i in 0..cols {
                row[i] = 0.5 * was[i] + 0.25 * (was[(i + cols - 2) % (cols - 1)] + was[(i + 1) % (cols - 1)]);
            }
        }
    }
    for (v, off) in verts.chunks_exact_mut(STRIDE_F32).zip(off) {
        v[7] = off;
    }
}

/// Helmet: a white shell around a black glass visor, both on one egg surface.
fn build_head(m: &mut Mesh) {
    let on = |d: Vec3, sink: f32, ao: f32| {
        let n = head_normal(d);
        Skin { p: head_at(d).sub(n.scale(sink)), n, ao, seam: 0.0 }
    };
    // Dark liner under both plates, seen only through the gap between them. It clears the neck.
    m.add_skin(48, 24, B_HEAD, MAT_FABRIC, HEAD_C, |u, v| {
        let ((s, c), (sp, cp)) = ((u * TAU).sin_cos(), (v * PI).sin_cos());
        let d = Vec3::new(sp * s, cp, sp * c);
        on(d, 0.0055 + 0.016 * smoothstep(0.50, 0.66, d.dot(NAPE)), 0.3)
    });

    let glass = m.verts.len();
    let (_, rim) = m.add_skin(128, 20, B_HEAD, MAT_VISOR, HEAD_C, |u, v| on(visor_dir(u * TAU, v, -GAP), 0.0, 1.0));
    measure_edge(&mut m.verts[glass..], 129);
    m.add_rim(&rim, B_HEAD, MAT_GRAPHITE_MATTE, ROLL, SKIRT);

    let band = |u: f32| -TIP + 2.0 * TIP * u;
    let wrap = |psi: f32| if psi < 0.0 { psi + TAU } else { psi };
    let (mut face, mut hem) = m.add_skin(144, 30, B_HEAD, MAT_PORCELAIN, HEAD_C, |u, v| {
        let psi = wrap(band(u));
        on(slerp(visor_dir(psi, 1.0, GAP), hem_dir(psi, 0.0), v), 0.0, 1.0)
    });
    // The rolled edges narrow with the plate, so the tips stay sharp.
    for (f, h) in face.iter_mut().zip(&mut hem) {
        let k = clamp(f.0.sub(h.0).len() / 0.008, 0.02, 1.0);
        f.2 = f.2.scale(k);
        h.2 = h.2.scale(k);
    }
    m.add_rim(&face, B_HEAD, MAT_PORCELAIN, ROLL, SKIRT);
    m.add_rim(&hem, B_HEAD, MAT_PORCELAIN, ROLL, SKIRT);
}

/// Black sleeve from under the helmet hem, down the neck, to the collar of the torso shell.
fn build_neck(m: &mut Mesh) {
    let head = NECK_LOW_OFF.add(NECK_UP_OFF).add(HEAD_OFF);
    let ring = |a: f32, y: f32, z: f32, rx: f32, rz: f32| Vec3::new(rx * a.sin(), y, z + rz * a.cos());
    let ctrl = |psi: f32| {
        // Flush with the skull under the hem; below the chin it starts inside the helmet.
        let deep = 0.014 * smoothstep(1.5, 2.5, psi.min(TAU - psi));
        let under = |past: f32, sink: f32| {
            let d = hem_dir(psi, past);
            head.add(head_at(d)).sub(head_normal(d).scale(sink + deep))
        };
        let a = PI - psi; // 0 = front, like the torso
        let collar = |back: f32, sink: f32| {
            let t = collar_t(a) - back;
            torso_at(a, t).sub(torso_normal(a, t).scale(sink))
        };
        let (base, edge) = (ring(a, 0.232, -0.018, 0.0620, 0.0720), collar(0.0, 0.0045));
        [
            under(-0.12, 0.0070),
            under(0.00, 0.0036),
            under(0.14, 0.0026),
            under(0.30, 0.0040),
            under(0.30, 0.0040).lerp(ring(a, 0.254, -0.022, 0.0585, 0.0700), 0.62),
            ring(a, 0.247, -0.021, 0.0580, 0.0692),
            base,
            base.lerp(edge, 0.62),
            edge,
            collar(0.05, 0.0060),
        ]
    };
    // The control points depend on the angle alone, and every point and its normal ask for them again.
    let memo = RefCell::new(BTreeMap::new());
    let at = |u: f32, v: f32| spline3(memo.borrow_mut().entry(u.to_bits()).or_insert_with(|| ctrl(u * TAU)), v);
    let start = m.vertex_count() as usize;
    m.add_skin(80, 40, B_NECK_SKIN, MAT_FABRIC, Vec3::new(0.0, 0.25, -0.018), |u, v| {
        // Shade under the helmet and at the root of the neck.
        let ao = 0.55 + 0.45 * smoothstep(0.12, 0.34, v) * smoothstep(1.05, 0.80, v);
        Skin { p: at(u, v), n: normal_at(&at, u, v), ao, seam: 0.0 }
    });
    for v in m.verts[start * STRIDE_F32..].chunks_exact_mut(STRIDE_F32) {
        v[10] = B_NECK_SKIN as f32 + 3.0 * smoothstep(0.86, 0.20, v[7]);
    }
}

// --- Torso ----------------------------------------------------------------------------------

/// Torso surface: `a` = angle from the front (+ toward +x), `t` = 0 at the belly hem .. 1 at the neck.
fn torso_at(a: f32, t: f32) -> Vec3 {
    const Y: [f32; 11] = [-0.126, -0.096, -0.058, -0.016, 0.028, 0.072, 0.114, 0.153, 0.187, 0.213, 0.230];
    const W: [f32; 11] = [0.1400, 0.1510, 0.1580, 0.1625, 0.1685, 0.1775, 0.1840, 0.1820, 0.1660, 0.1350, 0.0960];
    const F: [f32; 11] = [0.1100, 0.1225, 0.1300, 0.1345, 0.1380, 0.1405, 0.1390, 0.1310, 0.1145, 0.0930, 0.0690];
    const B: [f32; 11] = [0.098, 0.107, 0.112, 0.115, 0.119, 0.123, 0.125, 0.123, 0.115, 0.101, 0.084];
    let (s, c) = a.sin_cos();
    let (f, b) = (spline(&F, t), spline(&B, t));
    let r = superellipse(s, c, spline(&W, t), 0.5 * (f + b) + 0.5 * (f - b) * c, 2.3);
    Vec3::new(r * s, spline(&Y, t), r * c)
}

fn torso_normal(a: f32, t: f32) -> Vec3 {
    let n = normal_at(torso_at, a, t);
    if n.dot(torso_at(a, t).sub(Vec3::new(0.0, 0.10, 0.0))) < 0.0 { n.scale(-1.0) } else { n }
}

/// Neck opening of the torso shell: a scoop that drops at the front.
fn collar_t(a: f32) -> f32 {
    1.0 - 0.21 * (0.5 + 0.5 * a.cos()).powi(3)
}

// Arm opening on the torso surface, as an oval around (side, ARM_T). Angles count as arc length on
// a 0.145 m radius and `t` on a 0.42 m profile, so the oval is measured in metres.
const ARM_T: f32 = 0.608;
const ARM_ARC: f32 = 0.145;
const ARM_RISE: f32 = 0.42;

fn arm_hole(psi: f32, grow: f32) -> (f32, f32) {
    let (s, c) = psi.sin_cos();
    let r = superellipse(c, s, 0.092, 0.116, 2.3) + grow;
    (FRAC_PI_2 + r * c / ARM_ARC, ARM_T + r * s / ARM_RISE)
}

/// One-piece white shell from collar to belly with a large oval arm opening on each side, black
/// dishes behind the openings, and a black bowl that closes the belly.
fn build_torso(m: &mut Mesh) {
    let inside = Vec3::new(0.0, 0.08, 0.0);
    for side in [-1.0f32, 1.0] {
        let mirror = |p: Vec3| Vec3::new(side * p.x, p.y, p.z);
        // Outer loop of this half, by corners: collar, back, hem, front.
        const SIDES: [usize; 4] = [44, 36, 44, 36];
        let nu: usize = SIDES.iter().sum();
        let outer = |u: f32| -> (f32, f32) {
            let mut k = u * nu as f32;
            let mut s = 0;
            while s < 3 && k > SIDES[s] as f32 {
                k -= SIDES[s] as f32;
                s += 1;
            }
            let k = k / SIDES[s] as f32;
            match s {
                0 => (k * PI, collar_t(k * PI)),
                1 => (PI, collar_t(PI) * (1.0 - k)),
                2 => (PI * (1.0 - k), 0.0),
                _ => (0.0, collar_t(0.0) * k),
            }
        };
        let (hole, rest) = m.add_skin(nu, 22, B_THORAX, MAT_PORCELAIN, inside, |u, v| {
            let (oa, ot) = outer(u);
            let psi = ((ot - ARM_T) * ARM_RISE).atan2((oa - FRAC_PI_2) * ARM_ARC);
            let (ia, it) = arm_hole(psi, 0.0);
            let (a, t) = (ia + (oa - ia) * v, it + (ot - it) * v);
            Skin { p: mirror(torso_at(a, t)), n: mirror(torso_normal(a, t)), ao: 1.0, seam: 0.0 }
        });
        m.add_rim(&hole, B_THORAX, MAT_PORCELAIN, 0.0070, 0.006);
        // Steel piping where the shell ends.
        let lip: Vec<_> = hole.iter().map(|&(p, n, o)| (p.add(o.scale(0.0070)).sub(n.scale(0.0076)), o, n.scale(-1.0))).collect();
        m.add_facets(&lip, B_THORAX, &[(0.0, 0.0), (0.0006, -0.0012), (0.0024, -0.0012), (0.0030, 0.0)]);
        m.add_rim(&rest[..=SIDES[0]], B_THORAX, MAT_PORCELAIN, 0.0020, 0.006);
        let hem = SIDES[0] + SIDES[1];
        m.add_rim(&rest[hem..=hem + SIDES[2]], B_THORAX, MAT_PORCELAIN, 0.0020, 0.008);

        // Dish behind the opening: down the wall, then in to the shoulder drive.
        let dish = |u: f32, v: f32| {
            // It starts close behind the rolled edge: a wider gap would show the open shell.
            let (a, t) = arm_hole(u * TAU, -0.0065);
            let e = torso_at(a, t).sub(torso_normal(a, t).scale(0.0080));
            let c = Vec3::new(0.104, SHOULDER_FROM_CLAV_Y + CLAV_Y, -0.002);
            let floor = |k: f32| Vec3::new(c.x + (e.x - 0.016 - c.x) * k, c.y + (e.y - c.y) * k, c.z + (e.z - c.z) * k);
            mirror(spline3(&[e, e.sub(Vec3::X.scale(0.010)), floor(0.90), floor(0.66), floor(0.33), floor(0.02)], v))
        };
        m.add_skin(72, 12, B_THORAX, MAT_GRAPHITE_MATTE, inside, |u, v| {
            Skin { p: dish(u, v), n: normal_at(&dish, u, v), ao: 0.55 - 0.25 * v, seam: 0.0 }
        });
    }

    // Belly bowl: follows the hem a little inside it, then turns in to the waist sleeve.
    let bowl = |u: f32, v: f32| {
        let p = torso_at(u * TAU, 0.0);
        let k = spline(&[0.955, 0.965, 0.970, 0.962, 0.930, 0.840, 0.68], v);
        Vec3::new(p.x * k, spline(&[-0.112, -0.126, -0.144, -0.162, -0.174, -0.177, -0.177], v), p.z * k)
    };
    m.add_skin(72, 14, B_THORAX, MAT_FABRIC, Vec3::new(0.0, -0.13, 0.0), |u, v| {
        Skin { p: bowl(u, v), n: normal_at(&bowl, u, v), ao: 0.55 + 0.45 * smoothstep(0.2, 0.5, v), seam: 0.0 }
    });
}

/// Pleated black waist sleeve and the gloss black hip block.
fn build_waist_and_hips(m: &mut Mesh) {
    // Rest frame of the pelvis; the thorax sits 0.248 m above it.
    let sleeve = |u: f32, v: f32| {
        let (s, c) = (u * TAU).sin_cos();
        let y = 0.030 + 0.110 * v;
        let pleat = 0.0022 * (v * 9.0 * TAU).cos();
        let r = superellipse(s, c, 0.104 + pleat, 0.082 + pleat, 2.3);
        Vec3::new(r * s, y, r * c)
    };
    let start = m.vertex_count() as usize;
    m.add_skin(64, 54, B_WAIST_SKIN, MAT_FABRIC, Vec3::new(0.0, 0.08, 0.0), |u, v| {
        let ao = 0.62 + 0.30 * (v * 9.0 * TAU).cos();
        Skin { p: sleeve(u, v), n: normal_at(&sleeve, u, v), ao, seam: 0.0 }
    });
    for v in m.verts[start * STRIDE_F32..].chunks_exact_mut(STRIDE_F32) {
        v[10] = B_WAIST_SKIN as f32 + 3.0 * smoothstep(0.15, 0.95, v[7]);
    }

    let block = |u: f32, v: f32| {
        let (s, c) = (u * TAU).sin_cos();
        let y = spline(&[-0.034, -0.034, -0.030, -0.018, 0.004, 0.026, 0.043, 0.050, 0.050], v);
        let w = spline(&[0.020, 0.100, 0.138, 0.153, 0.157, 0.155, 0.146, 0.124, 0.080], v);
        let f = spline(&[0.015, 0.072, 0.098, 0.110, 0.114, 0.113, 0.106, 0.090, 0.060], v);
        let b = spline(&[0.015, 0.078, 0.106, 0.118, 0.121, 0.119, 0.111, 0.094, 0.060], v);
        let r = superellipse(s, c, w, 0.5 * (f + b) + 0.5 * (f - b) * c, 2.8);
        Vec3::new(r * s, y, r * c)
    };
    m.add_skin(128, 48, B_PELVIS, MAT_GLOSS_BLACK, Vec3::new(0.0, -0.01, 0.0), |u, v| {
        Skin { p: block(u, v), n: normal_at(&block, u, v), ao: 0.55 + 0.45 * smoothstep(0.15, 0.55, v), seam: 0.0 }
    });
    // Matte keel between the thighs.
    let keel = |u: f32, v: f32| {
        let (s, c) = (u * TAU).sin_cos();
        let y = spline(&[-0.092, -0.092, -0.078, -0.052, -0.026, -0.010], v);
        let w = spline(&[0.001, 0.022, 0.034, 0.042, 0.052, 0.062], v);
        let d = spline(&[0.001, 0.034, 0.056, 0.072, 0.086, 0.094], v);
        let r = superellipse(s, c, w, d, 2.6);
        Vec3::new(r * s, y, r * c)
    };
    m.add_skin(48, 16, B_PELVIS, MAT_FABRIC, Vec3::new(0.0, -0.04, 0.0), |u, v| {
        Skin { p: keel(u, v), n: normal_at(&keel, u, v), ao: 0.75, seam: 0.0 }
    });
}

// --- Limbs ----------------------------------------------------------------------------------

/// Rounded limb section along a bone: half-widths from spline tables over heights `y0..y1`.
struct Limb<const N: usize> {
    y0: f32,
    y1: f32,
    side: [f32; N],
    front: [f32; N],
    back: [f32; N],
}

impl<const N: usize> Limb<N> {
    /// Surface point at angle `a` from the front (+ toward +x), grown by `grow`.
    fn at(&self, a: f32, y: f32, grow: f32) -> Vec3 {
        let t = (y - self.y0) / (self.y1 - self.y0);
        let (s, c) = a.sin_cos();
        let (f, b) = (spline(&self.front, t) + grow, spline(&self.back, t) + grow);
        Vec3::new((spline(&self.side, t) + grow) * s, y, (0.5 * (f + b) + 0.5 * (f - b) * c) * c)
    }

    /// White tube between the hem curves `top(a)` and `bottom(a)`, both edges rolled.
    fn plate(&self, m: &mut Mesh, bone: u32, segs: (usize, usize), top: impl Fn(f32) -> f32, bottom: impl Fn(f32) -> f32) {
        let at = |u: f32, v: f32| {
            let a = u * TAU;
            let (y0, y1) = (top(a), bottom(a));
            self.at(a, y0 + (y1 - y0) * v, 0.0)
        };
        let mid = Vec3::new(0.0, 0.5 * (top(0.0) + bottom(0.0)), 0.0);
        let (e0, e1) = m.add_skin(segs.0, segs.1, bone, MAT_PORCELAIN, mid, |u, v| {
            Skin { p: at(u, v), n: normal_at(&at, u, v), ao: 1.0, seam: 0.0 }
        });
        m.add_rim(&e0, bone, MAT_PORCELAIN, ROLL, SKIRT);
        m.add_rim(&e1, bone, MAT_PORCELAIN, ROLL, SKIRT);
    }

    /// Dark core just inside the plates: what the panel gaps and the hinges show.
    fn core(&self, m: &mut Mesh, bone: u32, top: impl Fn(f32) -> f32, bottom: impl Fn(f32) -> f32) {
        let at = |u: f32, v: f32| {
            let a = u * TAU;
            let (y0, y1) = (top(a), bottom(a));
            self.at(a, y0 + (y1 - y0) * v, -0.0055)
        };
        let mid = Vec3::new(0.0, 0.5 * (top(0.0) + bottom(0.0)), 0.0);
        let (e0, e1) = m.add_skin(64, 6, bone, MAT_GRAPHITE_MATTE, mid, |u, v| {
            Skin { p: at(u, v), n: normal_at(&at, u, v), ao: 0.45, seam: 0.0 }
        });
        m.add_rim(&e0, bone, MAT_GRAPHITE_MATTE, 0.0020, 0.0200);
        m.add_rim(&e1, bone, MAT_GRAPHITE_MATTE, 0.0020, 0.0200);
    }
}

/// Rounded cap over a ball joint: a dome that runs into a tube, cut open on the side that faces
/// the body. Points of the unit disc map onto it: centre = top, rim = lower hem, +x = outward.
struct Cap {
    r: [f32; 9],
    y: [f32; 9],
    /// Front-to-back scale.
    depth: f32,
    /// Opening in the disc: centre on the body side, half-size along and across.
    hole: (f32, f32, f32),
}

impl Cap {
    const COLS: usize = 128;

    fn at(&self, side: f32, x: f32, z: f32) -> Vec3 {
        let rho = x.hypot(z);
        let k = if rho > 1e-4 { spline(&self.r, rho) / rho } else { self.r[1] * 8.0 };
        Vec3::new(side * x * k, spline(&self.y, rho), z * k * self.depth)
    }

    /// The bare shell. Returns the edge of the opening and the lower hem.
    fn shell(&self, m: &mut Mesh, side: f32, bone: u32, mat: f32) -> (Edge, Edge) {
        let (hx, ha, hb) = self.hole;
        let at = |x: f32, z: f32| self.at(side, x, z);
        m.add_skin(Self::COLS, 32, bone, mat, Vec3::new(0.0, self.y[5], 0.0), |u, v| {
            let (s, c) = (u * TAU).sin_cos();
            let (x0, z0) = (hx + ha * c, hb * s);
            let (x, z) = (x0 + (c - x0) * v, z0 + (s - z0) * v);
            Skin { p: at(x, z), n: normal_at(&at, x, z), ao: 1.0, seam: 0.0 }
        })
    }

    /// With rolled edges.
    fn plain(&self, m: &mut Mesh, side: f32, bone: u32) {
        let (hole, hem) = self.shell(m, side, bone, MAT_PORCELAIN);
        m.add_rim(&hole, bone, MAT_PORCELAIN, 0.0020, 0.013);
        m.add_rim(&hem, bone, MAT_PORCELAIN, ROLL, SKIRT);
    }

    /// With four engraved lines, a steel bevel around the opening and a steel band along the hem.
    fn engraved(&self, m: &mut Mesh, side: f32, bone: u32) {
        let first = m.vertex_count() as usize;
        let (hole, hem) = self.shell(m, side, bone, MAT_CAP);
        // The lines follow uv.y: the metres from the opening, down each column of the grid.
        let g = &mut m.verts[first * STRIDE_F32..];
        for k in 0..g.len() / STRIDE_F32 {
            let at = |k: usize| Vec3::new(g[k * STRIDE_F32], g[k * STRIDE_F32 + 1], g[k * STRIDE_F32 + 2]);
            let up = k.checked_sub(Self::COLS + 1);
            g[k * STRIDE_F32 + 7] = up.map_or(0.0, |up| g[up * STRIDE_F32 + 7] + at(k).sub(at(up)).len());
        }
        m.add_facets(&hole, bone, &[(0.0, 0.0), (0.0004, -0.0006), (0.0030, 0.0012), (0.0034, 0.0130)]);
        m.add_facets(&hem, bone, &[(0.0, 0.0), (0.0008, 0.0012), (0.0018, -0.0003), (0.0032, -0.0003), (0.0042, 0.0010), (0.0042, 0.0080)]);
    }
}

/// Hem height above (or below) a hinge: concentric with it at the sides, so the round joint cover
/// turns in an even gap, and never closer than `flat` in front and behind, where the limb folds.
fn hinge_hem(limb: Vec3, r: f32, flat: f32) -> f32 {
    smax((r * r - limb.z * limb.z).max(0.0).sqrt(), flat, 0.012)
}

/// Shoulder drive, two-piece upper arm, hinged elbow with round covers, two-piece forearm.
fn build_arms(m: &mut Mesh) {
    const UPPER: Limb<5> = Limb {
        y0: -0.120,
        y1: -0.250,
        side: [0.0628, 0.0618, 0.0602, 0.0586, 0.0576],
        front: [0.0604, 0.0594, 0.0580, 0.0566, 0.0558],
        back: [0.0604, 0.0602, 0.0592, 0.0576, 0.0564],
    };
    const FORE: Limb<7> = Limb {
        y0: -0.020,
        y1: -0.230,
        side: [0.0565, 0.0578, 0.0562, 0.0512, 0.0446, 0.0384, 0.0338],
        front: [0.0540, 0.0558, 0.0540, 0.0488, 0.0426, 0.0370, 0.0330],
        back: [0.0555, 0.0574, 0.0554, 0.0496, 0.0426, 0.0370, 0.0330],
    };
    const SHOULDER: Cap = Cap {
        r: [0.0, 0.0225, 0.0436, 0.0604, 0.0704, 0.0744, 0.0732, 0.0685, 0.0630],
        y: [0.0735, 0.0735, 0.0628, 0.0438, 0.0176, -0.0150, -0.0515, -0.0870, -0.1215],
        depth: 0.96,
        hole: (-0.42, 0.28, 0.46),
    };
    const ELBOW_R: f32 = 0.0505;
    const FORK_R: f32 = 0.0485;

    for (side, b_cl, b_up, b_fo) in [
        (-1.0f32, B_CLAV_L, B_UPPER_ARM_L, B_FOREARM_L),
        (1.0f32, B_CLAV_R, B_UPPER_ARM_R, B_FOREARM_R),
    ] {
        let out = Vec3::new(side, 0.0, 0.0);

        // Shoulder drive: a black rotor out of the torso dish, against the ball under the cap. It carries a fluted
        // steel bezel between two fine rings.
        let joint = Vec3::new(side * SHOULDER_FROM_CLAV_X, SHOULDER_FROM_CLAV_Y, SHOULDER_FROM_CLAV_Z);
        let inward = out.scale(-1.0);
        add_turned(m, joint, inward, b_cl, MAT_GLOSS_BLACK, (64, 14), &[
            (0.0400, 0.036), (0.0500, 0.037), (0.0530, 0.040), (0.0535, 0.050), (0.0535, 0.066), (0.0535, 0.083), (0.0535, 0.100),
        ]);
        add_bezel::<90>(m, joint, inward, b_cl, (0.0558, 0.0577), 0.0580, 0.0710);
        for h in [0.0510, 0.0800] {
            add_ring(m, joint, inward, b_cl, &[(0.0533, h), (0.0549, h + 0.0008), (0.0549, h + 0.0022), (0.0533, h + 0.0030)]);
        }
        m.add_ellipsoid(Vec3::ZERO, Vec3::new(0.0660, 0.0665, 0.0645), 48, 28, MAT_GLOSS_BLACK, 0.85, b_up, 0.0);

        // Upper arm.
        SHOULDER.engraved(m, side, b_up);
        let elbow = -UPPER_ARM_LEN;
        UPPER.plate(m, b_up, (80, 12), |_| -0.1294, |a| elbow + hinge_hem(UPPER.at(a, elbow + 0.040, 0.0), ELBOW_R, 0.030));
        UPPER.core(m, b_up, |_| -0.080, |a| elbow + hinge_hem(UPPER.at(a, elbow + 0.040, 0.0), FORK_R, 0.021));

        // Elbow: a black drum across the joint with a white cover on each end.
        m.add_disc_axis(Vec3::new(0.0, elbow, 0.0), Vec3::X, 0.0495, 0.098, 0.003, 72, MAT_GLOSS_BLACK, 0.80, b_up, 0.0);
        for s2 in [-1.0f32, 1.0] {
            add_puck(m, b_fo, Vec3::new(s2 * 0.0535, 0.0, 0.0), Vec3::X.scale(s2), 0.0465);
        }

        // Forearm, split by a slanted seam.
        let seam = |a: f32| -0.108 + 0.14 * FORE.at(a, -0.108, 0.0).z;
        FORE.plate(m, b_fo, (80, 10), |a| -hinge_hem(FORE.at(a, -0.040, 0.0), ELBOW_R, 0.032), |a| seam(a) + 0.0026);
        FORE.plate(m, b_fo, (80, 10), |a| seam(a) - 0.0026, |_| -0.2200);
        FORE.core(m, b_fo, |a| -hinge_hem(FORE.at(a, -0.040, 0.0), FORK_R, 0.022), |_| -0.2220);

        // Wrist: the socket of the hand, with the same bezel as the shoulder.
        let (wrist, down) = (Vec3::new(0.0, -FOREARM_LEN, 0.0), Vec3::Y.scale(-1.0));
        add_turned(m, wrist, down, b_fo, MAT_GLOSS_BLACK, (48, 24), &[
            (0.0296, -0.036), (0.0296, -0.030), (0.0296, -0.022), (0.0296, -0.014), (0.0296, -0.0095), (0.0288, -0.0070), (0.0268, -0.0056),
            (0.0254, -0.0054), (0.0248, -0.0062), (0.0246, -0.0100), (0.0220, -0.0160), (0.0120, -0.0240), (0.0, -0.0250),
        ]);
        add_bezel::<48>(m, wrist, down, b_fo, (0.0300, 0.0313), -0.0238, -0.0138);
        for h in [-0.0285, -0.0122] {
            add_ring(m, wrist, down, b_fo, &[(0.0294, h), (0.0308, h + 0.0008), (0.0308, h + 0.0022), (0.0294, h + 0.0030)]);
        }
    }

    let (v0, i0) = (m.vertex_count(), m.indices.len());
    build_hand(m, B_HAND_R, B_FINGERS_R);
    m.mirror(v0, i0, |b| if b == B_HAND_R { B_HAND_L } else { b - B_FINGERS_R + B_FINGERS_L });
}

/// Superellipse coordinate `sign(t) |t|^(2/n)`: n = 2 is round, larger n squares the section off.
#[inline]
fn sexp(t: f32, n: f32) -> f32 {
    t.signum() * t.abs().powf(2.0 / n)
}

/// One link of a finger down local -y, from one hinge to the next. +x is its back, the hinges run along z.
struct Link {
    len: f32,
    /// Half its height and half its width, at the first hinge and at the second.
    r: (f32, f32),
    w: (f32, f32),
    /// The first link of the thumb turns on a ball, and is fuller.
    base: bool,
    tip: bool,
}

impl Link {
    /// Length of the rounded fingertip.
    fn round(&self) -> f32 {
        if self.tip { 1.45 * self.r.1 } else { 0.0 }
    }

    /// Surface at the angle `a` from the back and `s` metres from the first hinge. Before it (s < 0) the link closes
    /// round the hinge, and turns in the socket of the link before.
    fn at(&self, a: f32, s: f32, grow: f32) -> Vec3 {
        let (sin, cos) = a.sin_cos();
        let (round, base) = (self.round(), self.base as u32 as f32);
        let t = clamp(s / (self.len - round), 0.0, 1.0);
        let (to, full) = (smoothstep(0.0, 1.0, t), if self.tip { 0.0 } else { (t * PI).sin().powi(2) });
        let size = |(a, b): (f32, f32)| a + (b - a) * to;
        // Flat cheeks at the hinges, rounder in between and at the tip.
        let n = if self.base { 2.0 + 1.4 * to } else if self.tip { 3.4 - 1.0 * to } else { 3.4 - 0.8 * full };
        let swell = if cos > 0.0 { -0.05 * full } else { (0.03 + 0.20 * base) * full };
        let k = superellipse(cos, sin, size(self.r) * (1.0 + swell), size(self.w) * (1.0 + (0.10 * base - 0.06) * full), n) + grow;
        let (x, z) = (k * cos, k * sin);
        if s < 0.0 {
            let (sb, cb) = (-s / self.r.0).sin_cos();
            return if self.base { Vec3::new(x * cb, k * sb, z * cb) } else { Vec3::new(x * cb, x.abs() * sb, z) };
        }
        if !self.tip { return Vec3::new(x, -s, z); }
        // The back slopes down to the fingertip.
        let body = self.len - round;
        let (sg, cg) = clamp((s - body) / round, 0.0, FRAC_PI_2).sin_cos();
        Vec3::new(x * cg - 0.16 * self.r.1 * to * to - 0.10 * self.r.1 * sg, -s.min(body) - round * sg, z * cg)
    }

    fn end(&self) -> f32 {
        self.len + self.round() * (FRAC_PI_2 - 1.0)
    }

    fn skin(&self, a: f32, s: f32, grow: f32) -> Skin {
        let n = normal_at(|a, t| self.at(a, t * self.len, 0.0), a, clamp(s / self.len, 2e-3, self.end() / self.len - 6e-3));
        let (sb, cb) = (-s / self.r.0).max(0.0).sin_cos();
        if s > 0.98 * self.end() && self.tip { return Skin { p: self.at(a, s, grow), n: Vec3::new(-0.1, -1.0, 0.0).norm(), ao: 1.0, seam: 0.0 }; }
        let n = if self.base { Vec3::new(n.x * cb, n.y + sb, n.z * cb) } else { Vec3::new(n.x * cb, n.y + n.x * a.cos().signum() * sb, n.z) };
        Skin { p: self.at(a, s, grow), n: n.norm(), ao: 1.0, seam: 0.0 }
    }

    /// Hem around the next hinge: an even gap, seen from the side. The palm side leaves room to bend.
    fn hem(&self, a: f32) -> f32 {
        let (x, r) = (self.at(a, self.len, 0.0).x, self.r.1);
        let flat = 0.0026 + (0.55 * r - 0.0026) * smoothstep(0.1, 0.8, -x / r);
        self.len - smax(((r + 0.0010).powi(2) - x * x).max(0.0).sqrt(), flat, 0.0016)
    }

    fn build(&self, m: &mut Mesh, bone: u32) {
        let inside = Vec3::new(0.0, -0.4 * self.len, 0.0);
        let rows = if self.tip { 15 } else { 12 };
        let (_, hem) = m.add_skin(40, rows, bone, MAT_PORCELAIN, inside, |u, v| {
            let a = (u - 0.5) * TAU;
            if v < 1.0 / 3.0 {
                // Deep in the socket it is dark.
                let skin = self.skin(a, (3.0 * v - 1.0) * FRAC_PI_2 * self.r.0, 0.0);
                return Skin { ao: 1.0 - 0.70 * smoothstep(0.60, 1.0, skin.p.y / self.r.0), ..skin };
            }
            self.skin(a, if self.tip { self.end() } else { self.hem(a) } * (1.5 * v - 0.5), 0.0)
        });
        if !self.tip {
            // A fine steel lip, and the black inside of the socket.
            m.add_facets(&hem, bone, &[(0.0, 0.0), (0.0002, 0.0003), (0.0009, 0.0002), (0.0011, 0.0030)]);
            m.add_skin(24, 3, bone, MAT_GRAPHITE_MATTE, Vec3::ZERO, |u, v| {
                let edge = self.at(u * TAU, self.len, -0.0012);
                let (x, r) = (edge.x * v, self.r.1 + 0.0020);
                let n = Vec3::new(-x, -(r * r - x * x).sqrt(), 0.0).norm();
                Skin { p: Vec3::new(x, -self.len - n.y * r, edge.z * v), n, ao: 0.3, seam: 0.0 }
            });
        }
        // Soft black pad on the palm side.
        let (s0, s1) = if self.tip { (0.24 * self.len, self.end() - 0.55 * self.r.1) } else { (0.22 * self.len, self.hem(PI) - 0.0016) };
        add_pad(m, bone, 32, |p, q| self.skin(PI + 0.86 * p, s0 + (s1 - s0) * (0.5 + 0.5 * q), 0.0));
    }
}

/// Soft black pad on a shell: a rounded rectangle, a little proud of it. `skin(p, q)`: the shell under the square -1..1.
fn add_pad(m: &mut Mesh, bone: u32, segs: usize, skin: impl Fn(f32, f32) -> Skin) {
    let mid = skin(0.0, 0.0);
    let (_, edge) = m.add_skin(segs, 4, bone, MAT_GRAPHITE_MATTE, mid.p.sub(mid.n.scale(0.02)), |u, v| {
        let (q, p) = (u * TAU).sin_cos();
        let k = superellipse(p, q, 1.0, 1.0, 3.2) * v;
        let at = skin(p * k, q * k);
        Skin { p: at.p.add(at.n.scale(0.0006 + 0.0004 * (1.0 - v * v))), ao: 0.9, ..at }
    });
    m.add_rim(&edge, bone, MAT_GRAPHITE_MATTE, 0.0006, 0.0014);
}

/// Radius of the ball of the hand in the socket of the wrist.
const WRIST_R: f32 = 0.0225;

/// Section of the hand at the height `y`, at the angle `a` from the middle of its back (+ toward the thumb). At the
/// wrist it is a ball.
fn hand_at(a: f32, y: f32) -> Vec3 {
    const HALF: [f32; 7] = [0.0160, 0.0200, 0.0262, 0.0332, 0.0385, 0.0414, 0.0424];
    const BACK: [f32; 7] = [0.0130, 0.0165, 0.0180, 0.0186, 0.0184, 0.0172, 0.0154];
    const PALM: [f32; 7] = [0.0130, 0.0165, 0.0178, 0.0188, 0.0180, 0.0155, 0.0120];
    let (s, c) = a.sin_cos();
    let t = y / -0.096;
    let r = superellipse(c, s, spline(if c > 0.0 { &BACK } else { &PALM }, t), spline(&HALF, t), 2.6);
    let r = smax(r, (WRIST_R * WRIST_R - y * y).max(0.0).sqrt(), 0.006);
    Vec3::new(r * c, y, r * s)
}

/// Articulated hand: a white shell with a ball at the wrist, five fingers of three links (bones from `FINGERS`, 3 per
/// finger), and soft black pads on the palm side. +x is its back.
fn build_hand(m: &mut Mesh, b_ha: u32, b_fg: u32) {
    let inside = Vec3::new(0.0, -0.05, 0.0);
    let skin = |a: f32, y: f32| Skin { p: hand_at(a, y), n: normal_at(|a, t| hand_at(a, -0.1 * t), a, y / -0.1), ao: 1.0, seam: 0.0 };
    // The hem runs round the knuckles at an even gap.
    let knuckle = |p: Vec3| {
        let f = &FINGERS[if p.z > 0.0 { 1 } else { 4 }];
        (knuckle_y(clamp(p.z, FINGERS[4].anchor.z, FINGERS[1].anchor.z)), p.x - f.anchor.x, f.r)
    };
    let hem = |a: f32| {
        let (y, x, r) = knuckle(hand_at(a, -0.088));
        y + smax(((r + 0.0012).powi(2) - x * x).max(0.0).sqrt(), 0.0034 + 0.0036 * smoothstep(0.0, 0.010, -x), 0.0030)
    };
    let (_, edge) = m.add_skin(80, 26, b_ha, MAT_PORCELAIN, inside, |u, v| {
        let a = u * TAU;
        let at = skin(a, 0.014 + (hem(a) - 0.014) * v);
        Skin { ao: 1.0 - 0.8 * smoothstep(0.0, 0.010, at.p.y), ..at }
    });
    m.add_facets(&edge, b_ha, &[(0.0, 0.0), (0.0003, 0.0005), (0.0015, 0.0003), (0.0018, 0.0060)]);
    m.add_skin(48, 6, b_ha, MAT_GRAPHITE_MATTE, Vec3::ZERO, |u, v| {
        let p = hand_at(u * TAU, -0.088);
        let p = Vec3::new(p.x * 0.94 * v, 0.0, p.z * 0.97 * v);
        let (y, x, r) = knuckle(p);
        let up = ((r + 0.0026).powi(2) - x * x).max(0.0030f32.powi(2)).sqrt();
        Skin { p: Vec3::new(p.x, y + up, p.z), n: Vec3::new(-x, -up, 0.0).norm(), ao: 0.3, seam: 0.0 }
    });
    add_pad(m, b_ha, 40, |p, q| skin(PI + 0.95 * p, -0.056 - 0.024 * q));

    // The thumb comes out of a black collar.
    let thumb = FINGERS[0].anchor;
    m.add_ellipsoid(thumb.sub(Vec3::new(-0.001, 0.0, 0.007)), Vec3::new(0.0136, 0.0146, 0.0136), 32, 18, MAT_GRAPHITE_MATTE, 0.6, b_ha, 0.0);
    for (fi, f) in FINGERS.iter().enumerate() {
        let (r, thumb) = ([1.0, 0.88, 0.78, 0.68].map(|k| f.r * k), fi == 0);
        let w = [if thumb { 1.0 } else { 0.94 }, 0.96, 0.98, 1.0];
        for k in 0..3 {
            let link = Link { len: f.len[k], r: (r[k], r[k + 1]), w: (r[k] * w[k], r[k + 1] * w[k + 1]), base: thumb && k == 0, tip: k == 2 };
            link.build(m, b_fg + (3 * fi + k) as u32);
        }
    }
}

/// Hip cap, full thigh, hinged knee with round covers and a floating kneecap, calf, and foot.
fn build_legs(m: &mut Mesh) {
    const THIGH: Limb<8> = Limb {
        y0: -0.125,
        y1: -0.395,
        side: [0.0858, 0.0850, 0.0828, 0.0794, 0.0752, 0.0710, 0.0680, 0.0664],
        front: [0.0880, 0.0890, 0.0880, 0.0848, 0.0800, 0.0748, 0.0704, 0.0680],
        back: [0.0880, 0.0888, 0.0872, 0.0830, 0.0772, 0.0714, 0.0672, 0.0650],
    };
    const SHIN: Limb<9> = Limb {
        y0: -0.025,
        y1: -0.384,
        side: [0.0630, 0.0662, 0.0684, 0.0676, 0.0630, 0.0566, 0.0508, 0.0468, 0.0452],
        front: [0.0620, 0.0622, 0.0606, 0.0580, 0.0552, 0.0520, 0.0490, 0.0466, 0.0456],
        back: [0.0600, 0.0726, 0.0830, 0.0856, 0.0800, 0.0694, 0.0588, 0.0512, 0.0480],
    };
    const HIP: Cap = Cap {
        r: [0.0, 0.0270, 0.0522, 0.0718, 0.0836, 0.0890, 0.0896, 0.0882, 0.0860],
        y: [0.0460, 0.0460, 0.0380, 0.0228, 0.0010, -0.0275, -0.0605, -0.0945, -0.1290],
        depth: 1.02,
        hole: (-0.36, 0.36, 0.52),
    };
    const KNEE_R: f32 = 0.0595;
    const FORK_R: f32 = 0.0570;

    for (side, b_th, b_kn, b_sh, b_ft, b_toe) in [
        (-1.0f32, B_THIGH_L, B_KNEE_L, B_SHIN_L, B_FOOT_L, B_TOE_L),
        (1.0f32, B_THIGH_R, B_KNEE_R, B_SHIN_R, B_FOOT_R, B_TOE_R),
    ] {
        // Hip ball and thigh.
        m.add_ellipsoid(Vec3::new(0.0, -0.036, 0.0), Vec3::new(0.0815, 0.0750, 0.0830), 40, 24, MAT_GLOSS_BLACK, 0.70, b_th, 0.0);
        HIP.plain(m, side, b_th);
        let knee = -THIGH_LEN;
        THIGH.plate(m, b_th, (96, 18), |_| -0.1344, |a| knee + hinge_hem(THIGH.at(a, knee + 0.050, 0.0), KNEE_R, 0.044));
        THIGH.core(m, b_th, |_| -0.080, |a| knee + hinge_hem(THIGH.at(a, knee + 0.050, 0.0), FORK_R, 0.033));

        // Knee: drum, covers, and a kneecap that turns by half the flexion.
        m.add_disc_axis(Vec3::new(0.0, knee, 0.0), Vec3::X, 0.0580, 0.112, 0.003, 80, MAT_GLOSS_BLACK, 0.80, b_th, 0.0);
        for s2 in [-1.0f32, 1.0] {
            add_puck(m, b_sh, Vec3::new(s2 * 0.0605, 0.0, 0.0), Vec3::X.scale(s2), 0.0545);
        }
        let cap = |x: f32, a: f32| {
            let r = 0.0668 - 5.0 * x * x;
            Vec3::new(x, r * a.sin(), r * a.cos())
        };
        let (_, rim) = m.add_skin(72, 16, b_kn, MAT_PORCELAIN, Vec3::ZERO, |u, v| {
            let (s, c) = (u * TAU).sin_cos();
            let r = superellipse(c, s, 1.0, 1.0, 2.7) * v;
            let (x, a) = (0.0400 * r * c, 0.03 + 0.62 * r * s);
            Skin { p: cap(x, a), n: normal_at(cap, x, a), ao: 1.0, seam: 0.0 }
        });
        m.add_rim(&rim, b_kn, MAT_PORCELAIN, 0.0022, 0.0070);

        // Calf and shin.
        SHIN.plate(m, b_sh, (96, 22), |a| -hinge_hem(SHIN.at(a, -0.045, 0.0), KNEE_R, 0.040), |_| -0.3760);
        SHIN.core(m, b_sh, |a| -hinge_hem(SHIN.at(a, -0.045, 0.0), FORK_R, 0.030), |_| -0.3780);

        // Ankle: matte sleeve into a ball.
        m.add_lathe(Vec3::ZERO, 40, 16, b_sh, MAT_FABRIC, |t| (0.0410 - 0.0030 * t, -0.350 - 0.066 * t, 0.70, 0.0));
        m.add_ellipsoid(Vec3::new(0.0, -SHIN_LEN, 0.0), Vec3::new(0.0400, 0.0360, 0.0410), 32, 20, MAT_GRAPHITE_MATTE, 0.65, b_sh, 0.0);

        build_foot(m, b_ft, b_toe);
    }
}

/// Closed shell swept along +z through D-shaped sections (flatter underside, rounded crown).
/// `sec(z)` gives (half_width, base_y, crown_y). Both ends close in quarter-round domes
/// `end0` / `end1` long; `close` holds the powers that drop base and crown toward the tip (near 0
/// keeps an upright wall). Points are emitted relative to `origin` (the bone pivot).
fn add_sweep_z(
    m: &mut Mesh,
    bone: u32,
    mat: f32,
    ao: f32,
    origin: Vec3,
    (z0, z1): (f32, f32),
    (end0, end1): (f32, f32),
    close: (f32, f32),
    sec: impl Fn(f32) -> (f32, f32, f32),
) {
    m.add_lofted_shell(40, 40, bone, mat, |th, v| {
        // v: 0..0.3 back dome, 0.3..0.7 body, 0.7..1 front dome.
        let (z, k) = if v < 0.3 {
            let a = v / 0.3 * FRAC_PI_2;
            (z0 + end0 * (1.0 - a.cos()), a.sin())
        } else if v > 0.7 {
            let a = (1.0 - v) / 0.3 * FRAC_PI_2;
            (z1 - end1 * (1.0 - a.cos()), a.sin())
        } else {
            (z0 + end0 + (z1 - end1 - z0 - end0) * (v - 0.3) / 0.4, 1.0)
        };
        let (w, yb, yt) = sec(clamp(z, z0 + end0, z1 - end1));
        // Domes close onto a point low on the section: heel and toe read as rounded, grounded ends.
        let yp = yb + 0.35 * (yt - yb);
        let (yb, yt) = (yp + (yb - yp) * k.powf(close.0), yp + (yt - yp) * k.powf(close.1));
        let (s, c) = th.sin_cos();
        let n = if c < 0.0 { 3.4 } else { 2.3 };
        let y = 0.5 * (yb + yt) + 0.5 * (yt - yb) * sexp(c, n);
        (Vec3::new(w * k * sexp(s, n), y, z).sub(origin), ao, 0.0)
    });
}

/// Full, rounded foot: a white heel-and-instep shell on the foot bone, a separate toe cap on the toe
/// bone (hinged at `TOE_HINGE`), a black sole with a slight welt under both, and a black hinge barrel in
/// the split between them.
fn build_foot(m: &mut Mesh, b_ft: u32, b_toe: u32) {
    let floor = -ANKLE_Y;
    let rear_w = |z: f32| 0.0370 + 0.0110 * smoothstep(-0.040, 0.090, z);
    // Crown: heel counter, rising around the ankle, then sloping down the instep to the split.
    let rear_top = |z: f32| -0.0080 - 0.0170 * smoothstep(0.0, 0.100, z) + 0.0120 * gauss(z, -0.004, 0.036);
    let toe_w = |z: f32| 0.0480 - 0.0045 * smoothstep(0.11, 0.185, z);
    // Toe spring: the tip of the cap and its sole curl 4 mm up off the floor.
    let toe_lift = |z: f32| 0.004 * smoothstep(0.14, 0.205, z);
    let toe_top = |z: f32| -0.0255 - 0.012 * smoothstep(0.12, 0.195, z);

    let (dome, wall) = ((0.2, 1.0), (0.2, 0.2));
    add_sweep_z(m, b_ft, MAT_PORCELAIN, 0.96, Vec3::ZERO, (-0.0800, 0.1015), (0.040, 0.004), dome, |z| {
        (rear_w(z), floor + 0.0080, rear_top(z))
    });
    add_sweep_z(m, b_toe, MAT_PORCELAIN, 0.96, TOE_HINGE, (0.1065, 0.2100), (0.004, 0.048), dome, |z| {
        (toe_w(z), floor + 0.0080 + toe_lift(z), toe_top(z))
    });
    add_sweep_z(m, b_ft, MAT_GRAPHITE_MATTE, 0.60, Vec3::ZERO, (-0.0820, 0.1005), (0.041, 0.004), wall, |z| {
        (rear_w(z) + 0.0018, floor + 0.0005, floor + 0.0175)
    });
    add_sweep_z(m, b_toe, MAT_GRAPHITE_MATTE, 0.60, TOE_HINGE, (0.1075, 0.2120), (0.004, 0.049), wall, |z| {
        (toe_w(z) + 0.0018, floor + 0.0005 + toe_lift(z), floor + 0.0175 + toe_lift(z))
    });
    m.add_disc_axis(TOE_HINGE, Vec3::X, 0.0076, 0.094, 0.0012, 24, MAT_GRAPHITE_MATTE, 0.50, b_ft, 0.0);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rig::{test_place, Rig, LEAVE, TAKE, TEST_LOOKS, TEST_PLATES};

    /// Runs `check` at rest and on every menu item, on the way there and once settled.
    fn in_every_pose(mut check: impl FnMut(&Rig, i32)) {
        let mut rig = Rig::new();
        for (looks, target) in TEST_LOOKS.iter().flat_map(|l| (-1..6).chain([-1]).map(move |t| (l, t))) {
            rig.set_hover(target);
            rig.set_look(if target < 0 { Vec3::new(0.0, 1.62, 2.2) } else { looks[target as usize] });
            for step in 1..=240 {
                rig.step(1.0 / 60.0);
                if [12, 30, 60, 240].contains(&step) {
                    check(&rig, target);
                }
            }
        }
    }

    /// Inverse of a rigid matrix applied to a point.
    fn to_local(m: &Mat4, p: Vec3) -> Vec3 {
        let d = p.sub(Vec3::new(m.m[12], m.m[13], m.m[14]));
        let axis = |i: usize| Vec3::new(m.m[i], m.m[i + 1], m.m[i + 2]);
        Vec3::new(d.dot(axis(0)), d.dot(axis(4)), d.dot(axis(8)))
    }

    /// How deep `p` (thorax frame) lies under the white torso shell, or None where the shell is open.
    fn torso_depth(rows: &[f32], p: Vec3) -> Option<f32> {
        let k = rows.partition_point(|&y| y < p.y);
        if k == 0 || k == rows.len() {
            return None;
        }
        let (a, last) = (p.x.atan2(p.z), (rows.len() - 1) as f32);
        let t = (k as f32 - (rows[k] - p.y) / (rows[k] - rows[k - 1])) / last;
        let (x, y) = ((a.abs() - FRAC_PI_2) * ARM_ARC, (t - ARM_T) * ARM_RISE);
        let r = x.hypot(y).max(1e-6);
        // Distance past the edge of the arm opening, toward its middle. The edge rolls in by 7 mm.
        let past = superellipse(x / r, y / r, 0.092, 0.116, 2.3) - r;
        if t > collar_t(a) || past > 0.007 {
            return None;
        }
        let roll = 0.007 - (0.007f32.powi(2) - past.max(0.0).powi(2)).sqrt();
        let q = torso_at(a, t);
        Some(q.x.hypot(q.z) - p.x.hypot(p.z) - roll)
    }

    /// Returns a check that notes every part of the arms and the helmet that is inside the torso, and of the arms that
    /// is inside the helmet, with its depth in metres. `name` tells the poses apart. `every`: 1 = look at each vertex,
    /// 2 = at each second one.
    fn torso_check<K: Ord + Copy>(every: usize) -> impl FnMut(&Rig, K) -> std::collections::BTreeMap<(u32, K), f32> {
        let m = build_humanoid_mesh(&Rig::new().bones);
        let rows: Vec<f32> = (0..=400).map(|i| torso_at(0.0, i as f32 / 400.0).y).collect();
        let movers: Vec<(u32, Vec3)> = m
            .verts
            .chunks_exact(STRIDE_F32)
            .map(|v| (v[10] as u32, v[8], Vec3::new(v[0], v[1], v[2])))
            .filter(|&(b, mat, _)| match part_of(b) {
                B_HEAD | B_FOREARM_L | B_FOREARM_R | B_HAND_L | B_HAND_R => true,
                B_UPPER_ARM_L | B_UPPER_ARM_R => [MAT_PORCELAIN, MAT_STEEL, MAT_CAP].contains(&mat),
                _ => false,
            })
            .map(|(b, _, p)| (b, p))
            .step_by(every)
            .collect();
        assert!(movers.len() > 30_000 / every, "sample too small: {}", movers.len());
        let mut hits = std::collections::BTreeMap::new();
        move |rig, name| {
            for &(b, p) in &movers {
                let p = rig.bones[b as usize].transform_point(p);
                let head = to_local(&rig.bones[B_HEAD as usize], p).sub(HEAD_C);
                let in_head = if b == B_HEAD || head.len() > 0.15 { 0.0 } else { head_at(head.norm()).sub(HEAD_C).len() - head.len() };
                let d = torso_depth(&rows, to_local(&rig.bones[B_THORAX as usize], p)).unwrap_or(0.0).max(in_head);
                if d > 0.0 {
                    let w = hits.entry((part_of(b), name)).or_insert(d);
                    *w = d.max(*w);
                }
            }
            hits.clone()
        }
    }

    #[test]
    fn arms_and_helmet_clear_the_torso_in_every_pose() {
        let (mut check, mut hits) = (torso_check(1), Default::default());
        in_every_pose(|rig, target| hits = check(rig, target));
        assert!(hits.is_empty(), "(part, item) and depth in metres: {hits:?}");
    }

    /// A hand takes the plate at each place on the other side, holds it beside the text, wide or close to the chest, and
    /// hangs it back, seen from the middle and from both ends of the orbit.
    #[test]
    fn a_hand_holds_its_plate_by_the_edges_and_clears_the_torso() {
        let m = build_humanoid_mesh(&Rig::new().bones);
        let (mut on_the_way, mut at_rest) = (torso_check(11), torso_check(11));
        let (mut grazes, mut hits) = (Default::default(), Default::default());
        for (hand, tips) in [(0, [B_FINGERS_L + 2, B_FINGERS_L + 5]), (1, [B_FINGERS_R + 2, B_FINGERS_R + 5])] {
            let side = 1.0 - hand as f32 * 2.0;
            let skin = tips.map(|b| m.verts.chunks_exact(STRIDE_F32).filter(|v| v[10] as u32 == b).map(|v| Vec3::new(v[0], v[1], v[2])).collect::<Vec<_>>());
            for (i, (right, up)) in TEST_PLATES.into_iter().enumerate() {
                for (k, yaw) in [0.07, 0.30, 0.53].map(|yaw| -side * yaw).into_iter().enumerate() {
                    let wall = (test_place(yaw, side * right, up, 0.25), yaw - side * 0.6);
                    let held = [0.21, 0.10].map(|out| (test_place(yaw, side * out, -0.12, 0.30), yaw - side * 0.25));
                    let mut rig = Rig::new();
                    rig.set_hover(4 - hand as i32 * 3);
                    rig.set_look(wall.0);
                    for (task, (at, face)) in [(TAKE, wall), (TAKE, held[0]), (TAKE, held[1]), (LEAVE, wall)] {
                        let high = [0.030, 0.034, 0.044][i % 3];
                        rig.set_grip(hand, task, at, face, high);
                        for frame in 0..100 {
                            rig.step(1.0 / 60.0);
                            if frame % 4 == 3 { grazes = on_the_way(&rig, (hand, i, k)); }
                        }
                        hits = at_rest(&rig, (hand, i, k));
                        if task == LEAVE { continue; }
                        let [x, y, z, yaw, closed] = rig.grip(hand);
                        let off = Vec3::new(x, y, z).sub(at).len();
                        assert!(off < if right > 0.5 { 0.09 } else { 0.004 } && (yaw - face).abs() < 0.01 && closed > 0.99, "plate {i} of hand {hand}: {off} m off, closed {closed}");
                        // The thumb ends under the plate and the index finger on it, at the middle of its edge.
                        let front = Vec3::new(face.sin(), 0.0, face.cos());
                        for (skin, (bone, way)) in skin.iter().zip(tips.into_iter().zip([-1.0, 1.0])) {
                            let near = skin.iter().map(|&p| rig.bones[bone as usize].transform_point(p).sub(Vec3::new(x, y, z)));
                            let touch = near.min_by(|a, b| (way * a.y).total_cmp(&(way * b.y))).unwrap();
                            let (gap, deep) = (way * touch.y - 0.5 * high, touch.dot(front).abs());
                            assert!((-0.002..0.0).contains(&gap) && deep < 0.003, "bone {bone} is {gap} m from its edge and {deep} m from the middle of it");
                        }
                    }
                }
            }
        }
        // In a very wide window the arm is stretched out, and its white cap comes close to the chest.
        let most = |&(_, (_, plate, _)): &(u32, (usize, usize, usize))| if plate == 5 { 0.013 } else { 0.004 };
        assert!(hits.iter().chain(&grazes).all(|(name, &d)| d < most(name)), "(part, (hand, plate, view)) and depth in metres: {hits:?}, on the way {grazes:?}");
    }

    /// Balls that fill the upper arm, forearm and hand of each arm: middle and radius.
    fn limbs(rig: &Rig) -> [[[(Vec3, f32); 6]; 3]; 2] {
        [[B_UPPER_ARM_L, B_FOREARM_L, B_HAND_L], [B_UPPER_ARM_R, B_FOREARM_R, B_HAND_R]].map(|bones| {
            let at = |k: usize, y: f32| rig.bones[bones[k] as usize].transform_point(Vec3::new(0.0, y, 0.0));
            [(at(0, 0.0), at(1, 0.0), 0.060), (at(1, 0.0), at(2, 0.0), 0.048), (at(2, 0.0), at(2, -0.14), 0.040)]
                .map(|(a, b, r)| [0.0, 0.2, 0.4, 0.6, 0.8, 1.0].map(|t| (a.lerp(b, t), r)))
        })
    }

    /// The arm crosses in front of the body, but the viewer keeps seeing the face, also when the robot has just looked at a
    /// plate on the other side.
    #[test]
    fn a_hand_on_its_way_to_a_plate_does_not_hide_the_face() {
        let m = build_humanoid_mesh(&Rig::new().bones);
        let glass: Vec<Vec3> = m.verts.chunks_exact(STRIDE_F32).filter(|v| v[8] == MAT_VISOR).step_by(23).map(|v| Vec3::new(v[0], v[1], v[2])).collect();
        for (hand, side) in [(0, 1.0), (1, -1.0)] {
            let yaw = -side * 0.10;
            let eye = test_place(yaw, 0.0, 0.03, 1.10);
            // Not in a square window: there the upper plates hang so close to the face that the hand hides some of it.
            for (i, (out, up)) in TEST_PLATES[..3].iter().enumerate() {
                let plate = |side: f32| test_place(yaw, side * out, *up, 0.25);
                for before in [side, -side] {
                    let mut rig = Rig::new();
                    for frame in 0..130 {
                        let now = if frame < 45 { before } else { side };
                        rig.set_hover(if now > 0.0 { 4 } else { 1 });
                        rig.set_look(plate(now));
                        if frame >= 45 { rig.set_grip(hand, TAKE, plate(side), yaw - side * 0.6, 0.034); }
                        rig.step(1.0 / 60.0);
                        let arm = limbs(&rig)[hand];
                        let hidden = glass.iter().filter(|&&g| {
                            let way = rig.bones[B_HEAD as usize].transform_point(g).sub(eye);
                            // without the last balls, which are wider than the fingers
                            arm.iter().flatten().take(16).any(|&(c, r)| c.sub(eye).sub(way.scale(c.sub(eye).dot(way) / way.len_sq())).len() < r)
                        });
                        assert_eq!(hidden.count(), 0, "hand {hand} passes in front of the face on its way to plate {i}, frame {frame}");
                    }
                    assert!(rig.grip(hand)[4] > 0.99, "hand {hand} took plate {i}");
                }
            }
        }
    }

    /// Both arms cross in front of the chest, so the second hand waits until the first has left.
    #[test]
    fn the_arms_never_meet_when_the_next_plate_is_on_the_other_side() {
        let (mut least, mut taken) = ((1.0f32, 0, 0, 0), 0);
        for (i, (out, up)) in TEST_PLATES.into_iter().enumerate() {
            for (j, (out2, up2)) in TEST_PLATES.into_iter().enumerate() {
                for pause in [1, 15, 30, 45] {
                    let mut rig = Rig::new();
                    let plates = [(1, test_place(0.10, -out, up, 0.25), 0.7), (0, test_place(-0.10, out2, up2, 0.25), -0.7)];
                    for frame in 0..400 {
                        // The first hand takes its plate, holds it in front of the chest, and has to hang it back.
                        let now = if frame < 130 { 0 } else { 1 };
                        rig.set_hover(now as i32 * 3 + 1);
                        rig.set_look(plates[now].1);
                        for (k, (hand, wall, yaw)) in plates.into_iter().enumerate() {
                            let on = if k == 0 { frame < 130 } else { frame >= 130 + pause };
                            let at = if k == 0 && (70..130).contains(&frame) { test_place(0.10, -0.12, -0.12, 0.30) } else { wall };
                            rig.set_grip(hand, if on { TAKE } else { LEAVE }, at, yaw, 0.034);
                        }
                        rig.step(1.0 / 60.0);
                        let [l, r] = limbs(&rig);
                        for &(a, ra) in l.iter().flatten() {
                            for &(b, rb) in r.iter().flatten() {
                                let gap = a.sub(b).len() - ra - rb;
                                if gap < least.0 { least = (gap, i * 10 + j, pause, frame); }
                            }
                        }
                    }
                    taken += (rig.grip(0)[4] > 0.99) as i32;
                }
            }
        }
        assert!(least.0 > 0.0, "the arms are {} m apart, plates {} , {} frames between them, frame {}", least.0, least.1, least.2, least.3);
        assert_eq!(taken, 4 * 36, "a hand that waited still takes its plate");
    }

    /// The lines of light follow the way in from the edge of the glass. A jump in it would tear them.
    #[test]
    fn the_visor_knows_the_way_to_its_edge() {
        let m = build_humanoid_mesh(&Rig::new().bones);
        let glass: Vec<&[f32]> = m.verts.chunks_exact(STRIDE_F32).filter(|v| v[8] == MAT_VISOR).collect();
        assert!(glass[..129].iter().all(|v| v[7] > 0.06), "the middle lies at the edge");
        assert!(glass[glass.len() - 129..].iter().all(|v| v[7] < 1e-3), "the edge lies inside");
        for (a, b) in glass.iter().zip(&glass[1..]).chain(glass.iter().zip(&glass[129..])) {
            let way = Vec3::new(a[0] - b[0], a[1] - b[1], a[2] - b[2]).len();
            assert!((a[7] - b[7]).abs() < 1.05 * way + 1e-4, "{} m and {} m in, but {way} m apart", a[7], b[7]);
        }
    }

    /// The lines in the shoulder caps follow the way from the opening for the arm joint.
    #[test]
    fn the_shoulder_caps_know_the_way_from_their_opening() {
        let m = build_humanoid_mesh(&Rig::new().bones);
        let caps: Vec<&[f32]> = m.verts.chunks_exact(STRIDE_F32).filter(|v| v[8] == MAT_CAP).collect();
        const ROW: usize = Cap::COLS + 1;
        assert_eq!(caps.len(), 2 * 33 * ROW, "one cap on each side");
        let way = |a: &[f32], b: &[f32]| Vec3::new(a[0] - b[0], a[1] - b[1], a[2] - b[2]).len();
        for cap in caps.chunks_exact(33 * ROW) {
            assert!(cap[..ROW].iter().all(|v| v[7] == 0.0), "the way starts past the opening");
            for (k, v) in cap.iter().enumerate().skip(ROW) {
                let up = cap[k - ROW];
                assert!((v[7] - up[7] - way(v, up)).abs() < 1e-5, "vertex {k}: {} m after {} m", v[7], up[7]);
                // Around the opening, where the lines run, the way changes slowly.
                let side = cap[k - 1];
                assert!(k % ROW == 0 || v[7] > 0.036 || (v[7] - side[7]).abs() < 0.5 * way(v, side) + 1e-5, "vertex {k} tears a line");
            }
        }
    }

    /// Neighbours in a sleeve chain must carry the joint between them to one place, or the sleeve tears.
    #[test]
    fn sleeve_chains_stay_joined() {
        in_every_pose(|rig, target| {
            for (first, offs) in [
                (B_NECK_SKIN, [NECK_LOW_OFF, NECK_UP_OFF, HEAD_OFF]),
                (B_WAIST_SKIN, [AB_LOW_OFF, AB_MID_OFF, THORAX_OFF]),
            ] {
                let mut joint = Vec3::ZERO;
                for (k, off) in offs.into_iter().enumerate() {
                    joint = joint.add(off);
                    let at = |i: usize| rig.bones[first as usize + i].transform_point(joint);
                    let tear = at(k).sub(at(k + 1)).len();
                    assert!(tear < 1e-5, "chain {first} tears by {tear} m at joint {k} on {target}");
                }
            }
        });
    }

    /// Back faces are culled, so a plate that is wound or folded the wrong way leaves a hole.
    #[test]
    fn every_surface_faces_out() {
        let m = build_humanoid_mesh(&Rig::new().bones);
        let at = |i: u32, k: usize| {
            let o = i as usize * STRIDE_F32 + k;
            Vec3::new(m.verts[o], m.verts[o + 1], m.verts[o + 2])
        };
        let mut bad = std::collections::BTreeMap::new();
        for t in m.indices.chunks_exact(3) {
            let face = at(t[1], 0).sub(at(t[0], 0)).cross(at(t[2], 0).sub(at(t[0], 0)));
            let n = at(t[0], 3).add(at(t[1], 3)).add(at(t[2], 3));
            let long = (0..3).map(|k| at(t[k], 0).sub(at(t[(k + 1) % 3], 0)).len()).fold(0.0f32, f32::max);
            // Edge-on is fine at a rolled rim, and slivers under 0.15 mm, where a plate runs out in a
            // point, may lean any way.
            if face.len() > 1.5e-4 * long && face.dot(n) < -0.05 * face.len() * n.len() {
                let o = t[0] as usize * STRIDE_F32;
                *bad.entry((m.verts[o + 10] as u32, m.verts[o + 8] as u32)).or_insert(0) += 1;
            }
        }
        assert!(bad.is_empty(), "(bone, material) and count of inverted triangles: {bad:?}");
    }
}
