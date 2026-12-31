//! Procedural high-detail humanoid mesh builder modeled directly after the porcelain
//! lab-robot reference studies. Every plate is built in its own bone-local coordinate
//! frame (origin = joint pivot) with smooth continuous normals, crisp ceramic seams,
//! zero jagged material switches, and machined bevels.

use crate::math::{clamp, gauss, gauss2, smoothstep, Vec3};
use crate::mesh::*;
use std::f32::consts::{PI, TAU};

// --- Bone palette indices (MAX_BONES = 64) ---
pub const MAX_BONES: usize = 64;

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

pub const B_FINGERS_L: u32 = 33; // 33..42
pub const B_FINGERS_R: u32 = 43; // 43..52

pub const B_NECK_PISTON_0: u32 = 53;
pub const B_NECK_PISTON_1: u32 = 54;
pub const B_NECK_PISTON_2: u32 = 55;
pub const B_NECK_PISTON_3: u32 = 56;
pub const B_WAIST_STRUT_L0: u32 = 57;
pub const B_WAIST_STRUT_L1: u32 = 58;
pub const B_WAIST_STRUT_R0: u32 = 59;
pub const B_WAIST_STRUT_R1: u32 = 60;
pub const B_NECK_TENDON_L: u32 = 61;
pub const B_NECK_TENDON_R: u32 = 62;
pub const B_SPINE_CORE: u32 = 63;

// --- Anatomical canonical dimensions (meters, feet on Y=0, facing +Z) ---
pub const PELVIS_Y: f32 = 0.935;
pub const HIP_X: f32 = 0.092;
pub const HIP_Y_OFF: f32 = -0.025;
pub const THIGH_LEN: f32 = 0.422;
pub const SHIN_LEN: f32 = 0.416;
pub const ANKLE_Y: f32 = 0.072;

pub const AB_LOW_OFF: Vec3 = Vec3::new(0.0, 0.078, 0.0);
pub const AB_MID_OFF: Vec3 = Vec3::new(0.0, 0.088, 0.0);
pub const THORAX_OFF: Vec3 = Vec3::new(0.0, 0.096, 0.0);
pub const NECK_LOW_OFF: Vec3 = Vec3::new(0.0, 0.244, -0.008);
pub const NECK_UP_OFF: Vec3 = Vec3::new(0.0, 0.045, 0.004);
pub const HEAD_OFF: Vec3 = Vec3::new(0.0, 0.044, 0.007);

pub const EYE_LOCAL_X: f32 = 0.0315;
pub const EYE_LOCAL_Y: f32 = 0.083;
pub const EYE_LOCAL_Z: f32 = 0.0652;
pub const EYE_RADIUS: f32 = 0.0120;

pub const EAR_LOCAL_X: f32 = 0.066;
pub const EAR_LOCAL_Y: f32 = 0.076;
pub const EAR_LOCAL_Z: f32 = -0.010;

pub const CLAV_X: f32 = 0.052;
pub const CLAV_Y: f32 = 0.214;
pub const CLAV_Z: f32 = 0.006;
pub const SHOULDER_FROM_CLAV_X: f32 = 0.146;
pub const SHOULDER_FROM_CLAV_Y: f32 = -0.016;
pub const SHOULDER_FROM_CLAV_Z: f32 = -0.008;
pub const UPPER_ARM_LEN: f32 = 0.285;
pub const FOREARM_LEN: f32 = 0.255;

pub fn build_humanoid_mesh() -> Mesh {
    let mut m = Mesh::with_capacity(72_000, 136_000);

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

/// Infinite alabaster lab floor with faint concentric calibration rings.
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
            m.push_vert(Vec3::new(r * a.cos(), 0.0, r * a.sin()), Vec3::Y, u, r, MAT_FLOOR_CYC, 1.0, B_WORLD, 0.0);
        }
    }
    for j in 0..rings {
        for i in 0..segs {
            let a = base + (j * cols + i) as u32;
            m.quad(a, a + 1, a + cols as u32 + 1, a + cols as u32);
        }
    }
}

/// Sculpted serene human porcelain head with outward-verified normals, recessed orbital eye
/// sockets, razor-clean circular side cutaway around the rotary ear actuator hub, subtle
/// occipital crest, and fine panel seams modeled on image-1..4.
fn build_head(m: &mut Mesh) {
    // 1. Dark inner anodized titanium skull core (revealed cleanly inside ear drum cutaway)
    m.add_ellipsoid(
        Vec3::new(0.0, 0.090, -0.008),
        Vec3::new(0.068, 0.094, 0.086),
        44,
        30,
        MAT_TITANIUM_DARK,
        0.55,
        B_HEAD,
        0.12,
    );

    // 2. Outer porcelain cranium & sculpted human face shell (pure MAT_PORCELAIN — zero jagged switches!)
    let v_start = m.vertex_count();
    let i_start = m.indices.len();
    let nu = 112usize;
    let nv = 76usize;
    let cols = nu + 1;
    let mut skip_vert = vec![false; (nu + 1) * (nv + 1)];

    for j in 0..=nv {
        let v = j as f32 / nv as f32; // 0 = crown (+Y), 1 = chin (-Y)
        let phi = v * PI;
        let sp = phi.sin();
        let cp = phi.cos();

        for i in 0..cols {
            let u = i as f32 / nu as f32;
            let th = (u - 0.5) * TAU; // 0 = front (+Z), +-PI/2 = sides, +-PI = back (-Z)
            let sx = th.sin();
            let cz = th.cos();

            let x0 = sp * sx;
            let y0 = cp;
            let z0 = sp * cz;

            // Serene human skull proportions (balanced temples, refined jawline)
            let mut rx = 0.0785;
            let ry = 0.1060;
            let mut rz = 0.0955;

            let lower_t = smoothstep(0.04, -0.92, y0);
            let jaw_narrow = 1.0 - 0.27 * lower_t.powf(1.25) * smoothstep(-0.30, 0.65, z0);
            rx *= jaw_narrow;
            let parietal = gauss(y0, 0.26, 0.44) * (1.0 - smoothstep(0.25, 0.90, z0));
            rx += 0.005 * parietal;
            let occ = gauss(y0, 0.12, 0.46) * smoothstep(0.0, -0.85, z0);
            rz += 0.009 * occ;

            let mut x = x0 * rx;
            let mut y = 0.092 + y0 * ry;
            let mut z = -0.004 + z0 * rz;

            let front = smoothstep(0.18, 0.72, z0);
            let ax = x.abs();

            // Gentle natural human face plane
            if z0 > 0.22 {
                let face_plane = gauss2(ax, y - 0.068, 0.0, 0.0, 0.058, 0.090);
                z -= 0.0055 * face_plane * smoothstep(0.35, 0.95, z0);
            }

            // Smooth forehead & subtle brow ridge
            let forehead = gauss2(ax, y, 0.0, 0.136, 0.050, 0.036) * front;
            z += 0.0048 * forehead;
            let brow = gauss2(ax, y, 0.029, 0.103, 0.025, 0.011) * front;
            z += 0.0044 * brow;
            let glabella = gauss2(ax, y, 0.0, 0.100, 0.011, 0.009) * front;
            z += 0.0020 * glabella;

            // Sculpted cheekbones
            let cheek = gauss2(ax, y, 0.038, 0.056, 0.022, 0.021) * smoothstep(0.12, 0.85, z0);
            z += 0.0058 * cheek;
            x += x.signum() * 0.0028 * cheek;

            // Calm recessed orbital sockets
            let orb_d = ((ax - EYE_LOCAL_X) / 0.0178).powi(2) + ((y - EYE_LOCAL_Y) / 0.0124).powi(2);
            let orbit = (-orb_d * 1.75).exp() * smoothstep(0.45, 0.9, z0);
            z -= 0.0155 * orbit;
            let orb_rim = (-(orb_d.sqrt() - 0.98).powi(2) / 0.08).exp() * smoothstep(0.55, 0.92, z0);
            z += 0.0022 * orb_rim;

            // Refined straight classic human nose (matching image-1.png serene profile!)
            let nose_w = 0.0068 + 0.0054 * smoothstep(0.094, 0.048, y);
            let nose_v = smoothstep(0.102, 0.088, y) * smoothstep(0.032, 0.048, y);
            let nose_ridge = (-((ax / nose_w).powi(2))).exp() * nose_v * front;
            let nose_slope = 0.0042 + 0.0085 * smoothstep(0.092, 0.046, y);
            z += nose_slope * nose_ridge;

            let nose_tip = gauss2(ax, y, 0.0, 0.048, 0.0088, 0.0078) * front;
            z += 0.0062 * nose_tip;
            let alar = gauss2(ax, y, 0.0108, 0.042, 0.0058, 0.0048) * front;
            z += 0.0036 * alar;
            x += x.signum() * 0.0016 * alar;
            let nostril_dip = gauss2(ax, y, 0.0062, 0.038, 0.0038, 0.0026) * front;
            z -= 0.0038 * nostril_dip;

            // Subtle philtrum
            let philtrum = gauss2(ax, y, 0.0, 0.029, 0.0034, 0.0072) * front;
            z -= 0.0020 * philtrum;

            // Balanced serene lips (classic profile alignment above chin!)
            let lip_env = smoothstep(0.024, 0.002, ax) * front;
            let upper_lip = gauss(y, 0.0215, 0.0048) * lip_env;
            let lower_lip = gauss(y, 0.0122, 0.0054) * lip_env;
            let lip_seam = gauss(y, 0.0168, 0.0015) * smoothstep(0.022, 0.001, ax) * front;
            let lip_corner = gauss2(ax, y, 0.021, 0.0170, 0.0045, 0.0040) * front;
            z += 0.0068 * upper_lip + 0.0062 * lower_lip - 0.0042 * lip_seam - 0.0022 * lip_corner;

            // Confident classic chin alignment (image-1.png!)
            let chin_dip = gauss2(ax, y, 0.0, 0.001, 0.022, 0.0062) * front;
            z -= 0.0028 * chin_dip;
            let chin = gauss2(ax, y, 0.0, -0.011, 0.021, 0.0135) * front;
            z += 0.0130 * chin;

            // Clean mandibular tuck into neck rear
            let jaw_line = smoothstep(0.05, -0.02, y) * smoothstep(0.05, -0.45, z0);
            y += 0.024 * jaw_line;
            z += 0.008 * jaw_line;

            // Circular ear cutaway slightly tighter than ceramic bevel ring -> zero sawtooth gap
            let ear_dy = y - EAR_LOCAL_Y;
            let ear_dz = z - EAR_LOCAL_Z;
            let ear_r = (ear_dy * ear_dy + ear_dz * ear_dz).sqrt();
            let on_side = x0.abs() > 0.36;
            if on_side && ear_r < 0.0392 {
                skip_vert[j * cols + i] = true;
            }
            // Tightly open front eye aperture cleanly framed by sculpted eyelids
            if z0 > 0.65 && orb_d < 0.25 {
                skip_vert[j * cols + i] = true;
            }

            // Ultra-delicate porcelain panel seams (smooth ceramic continuity, zero stippling)
            let mut seam = 0.0f32;
            if y > 0.130 && z0 > -0.85 {
                seam = seam.max(gauss(ax, 0.0, 0.0028) * smoothstep(0.130, 0.150, y) * 0.42);
            }
            seam = seam.max(gauss(y, 0.150 - 0.024 * ax / 0.068, 0.0030) * smoothstep(-0.2, 0.8, z0) * 0.40);
            let jaw_seam_y = 0.056 - (z - 0.032) * 0.78;
            if ax > 0.022 && z > -0.015 && z < 0.075 {
                seam = seam.max(gauss(y, jaw_seam_y, 0.0032) * smoothstep(0.024, 0.044, ax) * 0.48);
            }
            if y > 0.018 && y < 0.070 && z > 0.048 {
                seam = seam.max(gauss(ax, 0.037, 0.0028) * 0.38);
            }
            if z < -0.012 {
                seam = seam.max(gauss(y, 0.114 + z * 0.42, 0.0030) * 0.44);
                seam = seam.max(gauss(ax, 0.031, 0.0028) * smoothstep(0.04, 0.14, y) * 0.36);
            }
            seam = seam.max(gauss(orb_d.sqrt(), 1.04, 0.085) * smoothstep(0.6, 0.92, z0) * 0.36);
            seam = seam.max(lip_seam * 1.05);

            if seam > 0.03 {
                let d_in = 0.00075 * seam;
                x -= x0 * d_in;
                y -= y0 * d_in;
                z -= z0 * d_in;
            }

            let ao = clamp(
                1.0 - 0.48 * orbit
                    - 0.28 * nostril_dip
                    - 0.30 * lip_seam
                    - 0.26 * seam
                    - 0.22 * smoothstep(0.015, -0.024, y) * smoothstep(0.0, -0.8, z0),
                0.20,
                1.0,
            );
            m.push_vert(Vec3::new(x, y, z), Vec3::Y, u, v, MAT_PORCELAIN, ao, B_HEAD, clamp(seam, 0.0, 1.0));
        }
    }

    for j in 0..nv {
        for i in 0..nu {
            let k00 = j * cols + i;
            let k10 = k00 + 1;
            let k11 = k00 + cols + 1;
            let k01 = k00 + cols;
            if skip_vert[k00] || skip_vert[k10] || skip_vert[k11] || skip_vert[k01] {
                continue;
            }
            let a = v_start + k00 as u32;
            m.quad(a, a + 1, a + cols as u32 + 1, a + cols as u32);
        }
    }
    m.recompute_normals_range(v_start, i_start);
    m.ensure_radial_outward(v_start, i_start, Vec3::new(0.0, 0.092, -0.004));

    // 3. Machined circular porcelain ear-hub bevel arches framing the cutaway cleanly (image-1!)
    for side in [-1.0f32, 1.0] {
        let ear_c = Vec3::new(side * (EAR_LOCAL_X - 0.004), EAR_LOCAL_Y, EAR_LOCAL_Z);
        let ax = Vec3::new(side, 0.0, 0.0);
        // Sleek chamfered ceramic collar + thicker dark anodized gasket -> razor-perfect circle!
        m.add_ring_axis(
            ear_c.add(Vec3::new(side * 0.001, 0.0, 0.0)),
            ax,
            0.0410,
            0.0558,
            0.022,
            64,
            MAT_PORCELAIN,
            0.96,
            B_HEAD,
            0.12,
        );
        // Inner stepped dark titanium stator gasket ring fully covers curved skull edge
        m.add_ring_axis(
            ear_c.add(Vec3::new(side * 0.0022, 0.0, 0.0)),
            ax,
            0.0386,
            0.0452,
            0.032,
            64,
            MAT_GRAPHITE_MATTE,
            0.38,
            B_HEAD,
            0.55,
        );
        // 8 recessed hex bolts around ceramic collar
        for k in 0..8 {
            let a = (k as f32 / 8.0) * TAU + 0.39;
            let fp = Vec3::new(
                side * (EAR_LOCAL_X + 0.0055),
                EAR_LOCAL_Y + a.sin() * 0.0492,
                EAR_LOCAL_Z + a.cos() * 0.0492,
            );
            m.add_disc_axis(fp, ax, 0.0018, 0.003, 0.0005, 8, MAT_TITANIUM_DARK, 0.58, B_HEAD, 0.45);
        }
        // Subtle monochrome white temple telemetry ticks
        for &(dy, dz, len) in &[
            (0.012f32, 0.054f32, 0.008f32),
            (-0.020, 0.052, 0.0065),
            (-0.044, 0.044, 0.0055),
        ] {
            let p = Vec3::new(side * 0.058, EAR_LOCAL_Y + dy, dz);
            m.add_capsule(
                p.add(Vec3::new(0.0, 0.0, -len * 0.5)),
                p.add(Vec3::new(0.0, 0.0, len * 0.5)),
                0.0010,
                0.0010,
                8,
                6,
                MAT_MICRO_LIGHT,
                1.0,
                B_HEAD,
                0.0,
            );
        }
        // Curved rear braided hydraulic cable hugging behind the ear housing (image-1!)
        let c0 = Vec3::new(side * 0.058, EAR_LOCAL_Y - 0.036, EAR_LOCAL_Z - 0.016);
        let c1 = Vec3::new(side * 0.054, EAR_LOCAL_Y - 0.056, EAR_LOCAL_Z - 0.040);
        let c2 = Vec3::new(side * 0.042, EAR_LOCAL_Y - 0.068, EAR_LOCAL_Z - 0.054);
        let c3 = Vec3::new(side * 0.026, 0.006, -0.050);
        m.add_bezier_tube(c0, c1, c2, c3, 0.0046, 0.14, 18.0, 22, 12, MAT_CARBON_RIB, 0.72, B_HEAD);
    }

    // 4. Sleek low-profile rear occipital stabilizer cowling (hugs skull like image-1, NO mohawk!)
    m.add_ellipsoid(
        Vec3::new(0.0, 0.098, -0.072),
        Vec3::new(0.048, 0.036, 0.036),
        28,
        18,
        MAT_PORCELAIN,
        0.92,
        B_HEAD,
        0.16,
    );
    // Crisp dark machined trim seam & 3 micro acoustic louvers on each side
    for side in [-1.0f32, 1.0] {
        for k in 0..3 {
            let z_off = -0.068 - k as f32 * 0.007;
            let y_off = 0.096 + k as f32 * 0.004;
            m.add_capsule(
                Vec3::new(side * 0.040, y_off - 0.007, z_off),
                Vec3::new(side * 0.040, y_off + 0.007, z_off - 0.002),
                0.0016,
                0.0016,
                8,
                4,
                MAT_GRAPHITE_MATTE,
                0.3,
                B_HEAD,
                0.8,
            );
        }
    }

    // 5. Tucked mandibular jaw hinge recessed cleanly behind chin
    m.add_ellipsoid(
        Vec3::new(0.0, -0.006, -0.008),
        Vec3::new(0.026, 0.009, 0.024),
        24,
        12,
        MAT_TITANIUM_DARK,
        0.50,
        B_JAW,
        0.25,
    );
}

/// Recessed optical eyes (glossy sclera, dark limbal bezel, luminous monochrome iris ring,
/// deep black pupil) + crisp sculpted upper/lower eyelids with dark lash-rim edges.
fn build_eyes_and_lids(m: &mut Mesh) {
    let configs = [
        (B_EYE_L, B_LID_UP_L, B_LID_LO_L),
        (B_EYE_R, B_LID_UP_R, B_LID_LO_R),
    ];

    for (eye_bone, lid_up, lid_lo) in configs {
        let r = EYE_RADIUS;
        let base = m.vertex_count();
        let cols = 41;
        let rows = 28;
        for j in 0..=rows {
            let v = j as f32 / rows as f32;
            let phi = v * PI;
            let sp = phi.sin();
            let cp = phi.cos();
            for i in 0..cols {
                let u = i as f32 / 40.0;
                let th = u * TAU;
                let nx = sp * th.cos();
                let ny = sp * th.sin();
                let nz = cp;
                let p = Vec3::new(nx * r, ny * r, nz * r);
                let (mat, ao, seam) = if phi < 0.25 {
                    (MAT_GRAPHITE_MATTE, 0.04, 0.0)
                } else if phi < 0.56 {
                    let ring = if phi > 0.33 && phi < 0.48 { 1.0 } else { 0.65 };
                    (MAT_IRIS_GLOW, ring, (phi - 0.40).abs() * 1.8)
                } else if phi < 0.66 {
                    (MAT_TITANIUM_DARK, 0.28, 0.50)
                } else {
                    (MAT_GLASS_EYE, 0.90, 0.0)
                };
                m.push_vert(p, Vec3::new(nx, ny, nz), u, v, mat, ao, eye_bone, seam);
            }
        }
        for j in 0..rows {
            for i in 0..40 {
                let a = base + (j * cols + i) as u32;
                m.quad(a, a + cols as u32, a + cols as u32 + 1, a + 1);
            }
        }
        m.ensure_radial_outward(base, m.indices.len() - rows * 40 * 6, Vec3::ZERO);

        let build_lid = |m: &mut Mesh, bone: u32, is_upper: bool| {
            let l_base = m.vertex_count();
            let l_i = m.indices.len();
            let lr = r + 0.0020;
            for j in 0..=10 {
                let v = j as f32 / 10.0;
                let lat = if is_upper { 0.14 + v * 0.72 } else { -0.15 - v * 0.58 };
                for i in 0..=24 {
                    let u = i as f32 / 24.0;
                    let lon = (u - 0.5) * 1.65;
                    let nx = lat.cos() * lon.sin();
                    let ny = lat.sin();
                    let nz = lat.cos() * lon.cos();
                    let is_edge = j == 0;
                    let mat = if is_edge { MAT_GRAPHITE_MATTE } else { MAT_PORCELAIN };
                    let ao = if is_edge { 0.26 } else { 0.90 };
                    m.push_vert(
                        Vec3::new(nx * lr, ny * lr, nz * lr),
                        Vec3::new(nx, ny, nz),
                        u,
                        v,
                        mat,
                        ao,
                        bone,
                        if is_edge { 0.8 } else { 0.0 },
                    );
                }
            }
            for j in 0..10 {
                for i in 0..24 {
                    let a = l_base + (j * 25 + i) as u32;
                    m.quad(a, a + 1, a + 26, a + 25);
                }
            }
            m.recompute_normals_range(l_base, l_i);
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

        // Outer rotating anodized damper ring
        m.add_ring_axis(Vec3::ZERO, axis, 0.032, 0.041, 0.015, 56, MAT_TITANIUM_DARK, 0.62, outer_b, 0.35);
        m.add_ring_axis(
            Vec3::new(side * 0.004, 0.0, 0.0),
            axis,
            0.0285,
            0.0345,
            0.011,
            56,
            MAT_GRAPHITE_MATTE,
            0.38,
            outer_b,
            0.60,
        );
        for k in 0..18 {
            let a = (k as f32 / 18.0) * TAU;
            let p0 = Vec3::new(side * 0.006, a.sin() * 0.031, a.cos() * 0.031);
            let p1 = Vec3::new(side * 0.006, a.sin() * 0.0398, a.cos() * 0.0398);
            let mat = if k % 3 == 0 { MAT_CHROME_SATIN } else { MAT_TITANIUM_DARK };
            m.add_capsule(p0, p1, 0.0014, 0.0014, 8, 4, mat, 0.85, outer_b, 0.15);
        }
        for k in 0..4 {
            let a = (k as f32 / 4.0) * TAU + 0.39;
            let p = Vec3::new(side * 0.0085, a.sin() * 0.0365, a.cos() * 0.0365);
            m.add_disc_axis(p, axis, 0.0013, 0.0015, 0.0002, 8, MAT_MICRO_LIGHT, 1.0, outer_b, 0.0);
        }

        // Inner counter-rotating brushed aluminum + ceramic cap
        m.add_disc_axis(Vec3::new(side * 0.003, 0.0, 0.0), axis, 0.0285, 0.014, 0.0025, 56, MAT_CHROME_SATIN, 0.92, inner_b, 0.12);
        m.add_disc_axis(Vec3::new(side * 0.0078, 0.0, 0.0), axis, 0.0205, 0.006, 0.002, 48, MAT_PORCELAIN, 0.96, inner_b, 0.08);
        m.add_ring_axis(Vec3::new(side * 0.0088, 0.0, 0.0), axis, 0.0172, 0.0190, 0.003, 48, MAT_TITANIUM_DARK, 0.48, inner_b, 0.62);
        for k in 0..3 {
            let a = (k as f32 / 3.0) * TAU;
            let p = Vec3::new(side * 0.0098, a.sin() * 0.0112, a.cos() * 0.0112);
            m.add_disc_axis(p, axis, 0.0018, 0.002, 0.0004, 6, MAT_CHROME_SATIN, 0.85, inner_b, 0.25);
        }
        m.add_disc_axis(Vec3::new(side * 0.0102, 0.0, 0.0), axis, 0.0044, 0.003, 0.0008, 24, MAT_GRAPHITE_MATTE, 0.42, inner_b, 0.4);
    }
}

/// Multi-segment articulated cervical column: ribbed carbon rear sleeve + stacked titanium trachea.
fn build_neck(m: &mut Mesh) {
    // Rear ribbed carbon sleeve
    m.add_lathe(Vec3::new(0.0, 0.0, -0.016), 36, 28, B_NECK_LOW, MAT_CARBON_RIB, |t| {
        let rib = (t * 14.0 * TAU).sin();
        let r = 0.043 - 0.007 * t + 0.0018 * rib;
        let ao = 0.72 + 0.14 * rib;
        (r, -0.012 + t * 0.072, ao, (0.5 - 0.5 * rib).powf(2.0) * 0.55)
    });

    // Clean sculpted porcelain side cervical tendons (closed capsules — crisp at every angle!)
    for side in [-1.0f32, 1.0] {
        m.add_capsule(
            Vec3::new(side * 0.048, -0.008, -0.014),
            Vec3::new(side * 0.036, 0.056, -0.010),
            0.015,
            0.011,
            16,
            10,
            MAT_PORCELAIN,
            0.94,
            B_NECK_LOW,
            0.14,
        );
    }

    // Upper neck stacked machined titanium trachea vertebrae rings
    for k in 0..5 {
        let y = -0.004 + k as f32 * 0.0132;
        let r = 0.0235 - k as f32 * 0.0012;
        m.add_disc_axis(Vec3::new(0.0, y, 0.008), Vec3::Y, r, 0.0085, 0.002, 28, MAT_TITANIUM_DARK, 0.72, B_NECK_UP, 0.25);
        m.add_ring_axis(Vec3::new(0.0, y + 0.0045, 0.008), Vec3::Y, r * 0.75, r * 0.99, 0.004, 28, MAT_CHROME_SATIN, 0.88, B_NECK_UP, 0.15);
    }
    m.add_lathe(Vec3::new(0.0, 0.0, -0.020), 32, 22, B_NECK_UP, MAT_CARBON_RIB, |t| {
        let rib = (t * 10.0 * TAU).sin();
        let r = 0.035 - 0.003 * t + 0.0015 * rib;
        (r, -0.008 + t * 0.068, 0.68 + 0.12 * rib, (0.5 - 0.5 * rib).powf(2.0) * 0.55)
    });
}

/// Sculpted plain-porcelain athletic torso modeled closely after image-2/3/4:
/// FULL clean white porcelain chest, clavicle cowling, twin pectoral plates, back scapula shells,
/// crisp dark hairline panel seams — zero ugly black blotches!
fn build_thorax(m: &mut Mesh) {
    // 1. Dark inner ribcage core slightly recessed inside outer porcelain armor
    m.add_lofted_shell(44, 24, B_THORAX, MAT_TITANIUM_DARK, true, true, |th, v| {
        let y = -0.015 + v * 0.255;
        let w = 0.106 + 0.052 * smoothstep(0.0, 0.72, v) - 0.038 * smoothstep(0.84, 1.0, v);
        let d = 0.068 + 0.026 * smoothstep(0.0, 0.68, v) - 0.020 * smoothstep(0.86, 1.0, v);
        (Vec3::new(th.sin() * w, y, th.cos() * d + 0.006), 0.52 + 0.15 * v, 0.22)
    });

    // 2. Full sculpted porcelain chest & back cuirass (pure clean MAT_PORCELAIN!)
    let c_start = m.vertex_count();
    let c_i = m.indices.len();
    let nu = 72usize;
    let nv = 40usize;
    for j in 0..=nv {
        let v = j as f32 / nv as f32;
        let y = 0.008 + v * 0.238;
        let width = 0.118 + 0.056 * smoothstep(0.0, 0.74, v) - 0.054 * smoothstep(0.86, 1.0, v);
        let depth = 0.080 + 0.032 * smoothstep(0.0, 0.66, v) - 0.028 * smoothstep(0.86, 1.0, v);
        for i in 0..=nu {
            let u = i as f32 / nu as f32;
            let th = (u - 0.5) * TAU;
            let sx = th.sin();
            let cz = th.cos();
            let ax = sx.abs();

            let mut x = sx * width;
            let mut z = cz * depth + 0.008 * smoothstep(0.1, 0.65, v);

            // Smooth dignified pectoral curve (image-2/3!)
            let pec = gauss2(ax, v, 0.42, 0.56, 0.36, 0.24) * smoothstep(0.08, 0.85, cz);
            z += 0.024 * pec;
            let stern = gauss(ax, 0.0, 0.13) * gauss(v, 0.55, 0.24) * smoothstep(0.25, 0.9, cz);
            z -= 0.007 * stern;

            // Back scapula contour
            let scap = gauss2(ax, v, 0.40, 0.64, 0.30, 0.22) * smoothstep(-0.08, -0.85, cz);
            z -= 0.016 * scap;
            let spine = gauss(ax, 0.0, 0.11) * smoothstep(-0.2, -0.9, cz);
            z += 0.009 * spine;

            // Subtle lateral armhole tuck (NO harsh material switch — clean machined bevels!)
            let arm_d = ((v - 0.72) / 0.25).powi(2) + (cz / 0.46).powi(2);
            let arm_tuck = smoothstep(1.05, 0.55, arm_d) * smoothstep(0.72, 0.96, ax);
            x -= x.signum() * 0.022 * arm_tuck;

            // Slight neck scoop
            let y_adj = y - 0.018 * smoothstep(0.84, 1.0, v) * smoothstep(0.0, 0.85, cz);

            // Delicate museum-grade hairline ceramic panel seams (image-3!)
            let mut seam = 0.0f32;
            let pec_seam_v = 0.34 + 0.08 * ax;
            if cz > 0.05 {
                seam = seam.max(gauss(v, pec_seam_v, 0.015) * 0.56);
            }
            seam = seam.max(gauss(ax, 0.0, 0.014) * smoothstep(0.22, 0.9, cz) * 0.50);
            let clav_seam_v = 0.81 - 0.12 * (1.0 - ax).max(0.0);
            if cz > -0.15 {
                seam = seam.max(gauss(v, clav_seam_v, 0.015) * 0.52);
            }
            seam = seam.max(gauss(ax, 0.0, 0.015) * smoothstep(-0.2, -0.9, cz) * 0.52);
            seam = seam.max(gauss(cz.abs(), 0.12, 0.020) * 0.46);
            seam = seam.max(gauss(v, 0.22 + 0.16 * (1.0 - cz.abs()), 0.015) * smoothstep(0.45, 0.92, ax) * 0.48);

            if seam > 0.05 {
                x -= sx * 0.0014 * seam;
                z -= cz * 0.0014 * seam;
            }
            let ao = clamp(1.0 - 0.35 * arm_tuck - 0.25 * seam - 0.18 * stern, 0.30, 1.0);
            m.push_vert(Vec3::new(x, y_adj, z), Vec3::Y, u, v, MAT_PORCELAIN, ao, B_THORAX, clamp(seam, 0.0, 1.0));
        }
    }
    for j in 0..nv {
        for i in 0..nu {
            let a = c_start + (j * (nu + 1) + i) as u32;
            m.quad(a, a + 1, a + (nu + 1) as u32 + 1, a + (nu + 1) as u32);
        }
    }
    m.recompute_normals_range(c_start, c_i);
    m.ensure_radial_outward(c_start, c_i, Vec3::new(0.0, 0.125, 0.0));

    // 3. Machined neck collar bezel ring
    m.add_ring_axis(Vec3::new(0.0, 0.236, -0.006), Vec3::Y, 0.052, 0.072, 0.022, 48, MAT_PORCELAIN, 0.92, B_THORAX, 0.16);
    m.add_ring_axis(Vec3::new(0.0, 0.244, -0.006), Vec3::Y, 0.044, 0.054, 0.016, 48, MAT_TITANIUM_DARK, 0.55, B_THORAX, 0.42);

    // 4. Crisp subtle sternum white telemetry slit
    m.add_capsule(Vec3::new(0.0, 0.118, 0.118), Vec3::new(0.0, 0.174, 0.121), 0.0017, 0.0017, 8, 8, MAT_MICRO_LIGHT, 1.0, B_THORAX, 0.0);

    // 5. Recessed anodized shoulder socket bearings + sculpted clavicles
    for side in [-1.0f32, 1.0] {
        m.add_ring_axis(
            Vec3::new(side * 0.156, 0.194, -0.002),
            Vec3::new(side, 0.0, 0.0),
            0.044,
            0.056,
            0.024,
            40,
            MAT_TITANIUM_DARK,
            0.55,
            B_THORAX,
            0.38,
        );
        let clav_b = if side < 0.0 { B_CLAV_L } else { B_CLAV_R };
        // Sculpted porcelain collarbone / trapezius cowling
        m.add_capsule(
            Vec3::new(0.0, 0.010, 0.022),
            Vec3::new(side * 0.126, 0.012, 0.002),
            0.017,
            0.026,
            20,
            12,
            MAT_PORCELAIN,
            0.94,
            clav_b,
            0.12,
        );
        m.add_ellipsoid(
            Vec3::new(side * SHOULDER_FROM_CLAV_X, SHOULDER_FROM_CLAV_Y, SHOULDER_FROM_CLAV_Z),
            Vec3::new(0.046, 0.046, 0.046),
            28,
            20,
            MAT_TITANIUM_DARK,
            0.60,
            clav_b,
            0.30,
        );
    }
}

/// Layered 3-tier articulated abdomen + full sleek sculpted porcelain pelvis (zero jagged cutaways!).
fn build_abdomen_and_pelvis(m: &mut Mesh) {
    // Dark inner ribbed endoskeleton waist column
    m.add_lathe(Vec3::ZERO, 28, 16, B_AB_LOWER, MAT_CARBON_RIB, |t| {
        let rib = (t * 8.0 * TAU).sin();
        (0.062 + 0.008 * t + 0.0022 * rib, -0.02 + t * 0.115, 0.52 + 0.14 * rib, 0.42)
    });
    m.add_lathe(Vec3::ZERO, 28, 16, B_AB_MID, MAT_CARBON_RIB, |t| {
        let rib = (t * 8.0 * TAU).sin();
        (0.068 + 0.010 * t + 0.0022 * rib, -0.015 + t * 0.118, 0.54 + 0.14 * rib, 0.42)
    });

    // Clean full-wrap sculpted porcelain abdominal plates (front & back wrap seamlessly like image-2/3!)
    for &(bone, y_lo, y_hi, w_half, d_half) in &[
        (B_AB_LOWER, -0.010f32, 0.080f32, 0.101f32, 0.082f32),
        (B_AB_MID, -0.008f32, 0.092f32, 0.111f32, 0.088f32),
    ] {
        m.add_lofted_shell(48, 16, bone, MAT_PORCELAIN, true, true, |th, v| {
            let y = y_lo + v * (y_hi - y_lo);
            let curve = (v * PI).sin();
            let rx = w_half * (0.93 + 0.07 * curve);
            let rz = d_half * (0.93 + 0.07 * curve);
            let seam = gauss(th.cos().abs(), 0.0, 0.05)
                .max(gauss(th.sin().abs(), 0.0, 0.04) * 0.55)
                .max(if v < 0.08 || v > 0.92 { 0.55 } else { 0.0 });
            let p = Vec3::new(th.sin() * rx, y, th.cos() * rz);
            (p, 0.94 - 0.18 * seam, seam)
        });
    }

    // Full clean sculpted porcelain pelvis (matches image-2/3!)
    m.add_lofted_shell(56, 28, B_PELVIS, MAT_PORCELAIN, true, true, |th, v| {
        let sx = th.sin();
        let cz = th.cos();
        let y = -0.095 + v * 0.176;
        let w = 0.056 + 0.104 * smoothstep(0.0, 0.58, v) - 0.026 * smoothstep(0.84, 1.0, v);
        let d = 0.058 + 0.044 * smoothstep(0.0, 0.58, v) - 0.014 * smoothstep(0.86, 1.0, v);
        let mut x = sx * w;
        let mut z = cz * d;
        // Graceful gluteal back curve
        let glute = gauss2(sx.abs(), v, 0.42, 0.44, 0.34, 0.28) * smoothstep(-0.1, -0.85, cz);
        z -= 0.022 * glute;
        let hip_d = ((v - 0.35) / 0.28).powi(2) + (cz / 0.52).powi(2);
        let hip_tuck = smoothstep(1.0, 0.58, hip_d) * smoothstep(0.66, 0.94, sx.abs());
        x -= x.signum() * 0.026 * hip_tuck;
        let seam = (gauss(v, 0.72, 0.018) * 0.48)
            .max(gauss(sx.abs(), 0.0, 0.014) * 0.45)
            .max(gauss(cz.abs(), 0.08, 0.022) * 0.45);
        (Vec3::new(x, y, z), clamp(1.0 - 0.32 * hip_tuck - 0.22 * seam, 0.30, 1.0), seam)
    });

    for side in [-1.0f32, 1.0] {
        m.add_capsule(
            Vec3::new(side * 0.132, 0.032, 0.034),
            Vec3::new(side * 0.116, 0.014, 0.068),
            0.0014,
            0.0014,
            8,
            6,
            MAT_MICRO_LIGHT,
            1.0,
            B_PELVIS,
            0.0,
        );
        // Anodized hip ball joint tucked seamlessly under iliac crest
        m.add_ellipsoid(
            Vec3::new(side * HIP_X, HIP_Y_OFF, 0.0),
            Vec3::new(0.048, 0.048, 0.048),
            24,
            18,
            MAT_TITANIUM_DARK,
            0.55,
            B_PELVIS,
            0.35,
        );
    }
}

/// Sculpted closed porcelain deltoid caps, brushed satin inner arms (image-3!), machined
/// shoulder emblems, elbow rotary drums, tapered porcelain forearms, and articulated hands.
fn build_arms(m: &mut Mesh) {
    for (side, b_up, b_fo, b_ha, b_fg) in [
        (-1.0f32, B_UPPER_ARM_L, B_FOREARM_L, B_HAND_L, B_FINGERS_L),
        (1.0f32, B_UPPER_ARM_R, B_FOREARM_R, B_HAND_R, B_FINGERS_R),
    ] {
        // Brushed satin silver inner upper arm shaft (cleanly recessed so outer armor wraps with zero clipping!)
        m.add_lathe(Vec3::ZERO, 32, 18, b_up, MAT_CHROME_SATIN, |t| {
            let y = -0.02 - t * (UPPER_ARM_LEN - 0.03);
            let r = 0.033 - 0.006 * t + 0.004 * (t * PI).sin();
            (r, y, 0.86, 0.08)
        });

        // Closed sculpted porcelain deltoid cap hugging the shoulder cleanly (zero inside-out patch!)
        m.add_ellipsoid(
            Vec3::new(side * 0.012, -0.018, 0.0),
            Vec3::new(0.052, 0.068, 0.054),
            28,
            20,
            MAT_PORCELAIN,
            0.96,
            b_up,
            0.12,
        );
        // Sculpted outer shoulder circular bearing emblem flush on deltoid cap
        m.add_ring_axis(
            Vec3::new(side * 0.056, -0.016, 0.0),
            Vec3::new(side, 0.0, 0.0),
            0.014,
            0.021,
            0.010,
            28,
            MAT_TITANIUM_DARK,
            0.65,
            b_up,
            0.35,
        );
        m.add_disc_axis(
            Vec3::new(side * 0.060, -0.016, 0.0),
            Vec3::new(side, 0.0, 0.0),
            0.013,
            0.005,
            0.001,
            24,
            MAT_CHROME_SATIN,
            0.90,
            b_up,
            0.15,
        );
        // Sleek sculpted porcelain upper-arm sleeve wrapping cleanly around outer brushed metal
        m.add_ellipsoid(
            Vec3::new(side * 0.016, -0.145, 0.0),
            Vec3::new(0.027, 0.082, 0.035),
            24,
            16,
            MAT_PORCELAIN,
            0.94,
            b_up,
            0.12,
        );

        // Exposed elbow rotary drum
        let elbow_y = -UPPER_ARM_LEN;
        m.add_disc_axis(Vec3::new(0.0, elbow_y, 0.0), Vec3::X, 0.032, 0.060, 0.005, 32, MAT_TITANIUM_DARK, 0.62, b_up, 0.30);
        m.add_ring_axis(Vec3::new(side * 0.029, elbow_y, 0.0), Vec3::new(side, 0.0, 0.0), 0.017, 0.028, 0.008, 28, MAT_CHROME_SATIN, 0.88, b_up, 0.20);

        // Forearm inner core + tapered porcelain shell
        m.add_lathe(Vec3::ZERO, 28, 14, b_fo, MAT_TITANIUM_DARK, |t| {
            (0.030 - 0.008 * t, -0.015 - t * (FOREARM_LEN - 0.01), 0.65, 0.22)
        });
        m.add_lofted_shell(36, 22, b_fo, MAT_PORCELAIN, true, true, |th, v| {
            let y = -0.020 - v * (FOREARM_LEN - 0.030);
            let rx = 0.042 - 0.016 * v + 0.005 * (v * PI).sin();
            let rz = 0.040 - 0.016 * v + 0.004 * (v * PI).sin();
            let seam = gauss(th.cos().abs(), 0.0, 0.05) * 0.68;
            (Vec3::new(th.sin() * rx, y, th.cos() * rz), 0.94 - 0.16 * seam, seam)
        });
        m.add_capsule(Vec3::new(side * 0.034, -0.095, 0.008), Vec3::new(side * 0.028, -0.175, 0.007), 0.0012, 0.0012, 6, 6, MAT_MICRO_LIGHT, 1.0, b_fo, 0.0);
        m.add_ellipsoid(Vec3::new(0.0, -FOREARM_LEN, 0.0), Vec3::new(0.021, 0.021, 0.020), 20, 14, MAT_TITANIUM_DARK, 0.55, b_fo, 0.35);

        // Hand palm + 5 articulated 2-segment fingers
        m.add_ellipsoid(Vec3::new(0.0, -0.042, 0.0), Vec3::new(0.014, 0.044, 0.036), 22, 14, MAT_PORCELAIN, 0.92, b_ha, 0.16);
        m.add_ellipsoid(Vec3::new(-side * 0.006, -0.044, 0.0), Vec3::new(0.010, 0.034, 0.027), 18, 12, MAT_TITANIUM_DARK, 0.58, b_ha, 0.30);

        let finger_specs: [(f32, f32, f32); 5] = [
            (0.0072, 0.028, 0.024),
            (0.0062, 0.036, 0.030),
            (0.0064, 0.040, 0.033),
            (0.0060, 0.037, 0.030),
            (0.0052, 0.030, 0.024),
        ];
        for (fi, &(r, l1, l2)) in finger_specs.iter().enumerate() {
            let b_prox = b_fg + (fi * 2) as u32;
            let b_dist = b_fg + (fi * 2 + 1) as u32;
            m.add_ellipsoid(Vec3::ZERO, Vec3::new(r * 1.15, r * 1.15, r * 1.15), 10, 8, MAT_TITANIUM_DARK, 0.5, b_prox, 0.35);
            m.add_capsule(Vec3::new(0.0, -r * 0.5, 0.0), Vec3::new(0.0, -l1, 0.0), r * 0.96, r * 0.85, 10, 6, MAT_PORCELAIN, 0.92, b_prox, 0.12);
            m.add_ellipsoid(Vec3::ZERO, Vec3::new(r, r, r), 10, 8, MAT_TITANIUM_DARK, 0.5, b_dist, 0.35);
            m.add_capsule(Vec3::new(0.0, -r * 0.4, 0.0), Vec3::new(0.0, -l2, 0.0), r * 0.82, r * 0.62, 10, 6, MAT_PORCELAIN, 0.90, b_dist, 0.15);
        }
    }
}

/// Sculpted athletic thighs, cutaway knee rotary drums, calves, ankles & two-part split feet.
fn build_legs(m: &mut Mesh) {
    for (side, b_th, b_sh, b_ft) in [
        (-1.0f32, B_THIGH_L, B_SHIN_L, B_FOOT_L),
        (1.0f32, B_THIGH_R, B_SHIN_R, B_FOOT_R),
    ] {
        // Thigh
        m.add_lathe(Vec3::ZERO, 32, 16, b_th, MAT_TITANIUM_DARK, |t| {
            (0.056 - 0.018 * t, -0.02 - t * (THIGH_LEN - 0.02), 0.62, 0.25)
        });
        m.add_lofted_shell(48, 28, b_th, MAT_PORCELAIN, true, true, |th, v| {
            let y = -0.020 - v * (THIGH_LEN - 0.044);
            let taper = 1.0 - 0.34 * v;
            let swell = 0.016 * (v * PI).sin();
            let rx = 0.072 * taper + swell;
            let rz = 0.078 * taper + swell * 1.15;
            let z_off = 0.008 * smoothstep(0.0, 0.6, v) - 0.004;
            // Subtle crisp thigh armor seams (image-2/3!)
            let seam = gauss(th.cos().abs(), 0.0, 0.042)
                .max(gauss(v, 0.18 + 0.08 * th.cos(), 0.012) * 0.68);
            (Vec3::new(th.sin() * rx, y, th.cos() * rz + z_off), 0.94 - 0.18 * seam, seam)
        });
        m.add_capsule(Vec3::new(side * 0.074, -0.14, 0.014), Vec3::new(side * 0.062, -0.28, 0.010), 0.0014, 0.0014, 6, 6, MAT_MICRO_LIGHT, 1.0, b_th, 0.0);

        // Knee rotary drum + patella porcelain shield
        let knee_y = -THIGH_LEN;
        m.add_disc_axis(Vec3::new(0.0, knee_y, 0.0), Vec3::X, 0.044, 0.094, 0.008, 36, MAT_TITANIUM_DARK, 0.58, b_th, 0.35);
        for s2 in [-1.0f32, 1.0] {
            m.add_ring_axis(Vec3::new(s2 * 0.048, knee_y, 0.0), Vec3::new(s2, 0.0, 0.0), 0.025, 0.040, 0.010, 32, MAT_CHROME_SATIN, 0.88, b_th, 0.22);
        }
        m.add_ellipsoid(Vec3::new(0.0, knee_y + 0.010, 0.036), Vec3::new(0.038, 0.048, 0.024), 24, 16, MAT_PORCELAIN, 0.96, b_th, 0.12);

        // Shin & sculpted calf
        m.add_lathe(Vec3::ZERO, 28, 16, b_sh, MAT_TITANIUM_DARK, |t| {
            (0.040 - 0.012 * t, -0.015 - t * (SHIN_LEN - 0.01), 0.62, 0.25)
        });
        m.add_lofted_shell(44, 28, b_sh, MAT_PORCELAIN, true, true, |th, v| {
            let y = -0.030 - v * (SHIN_LEN - 0.054);
            let calf = gauss(v, 0.28, 0.24) * smoothstep(0.0, -0.85, th.cos());
            let rx = 0.053 - 0.016 * v + 0.010 * calf;
            let rz = 0.055 - 0.018 * v + 0.022 * calf;
            let z_shift = -0.015 * calf + 0.006 * (1.0 - v);
            let seam = gauss(th.cos().abs(), 0.0, 0.048)
                .max(gauss(v, 0.80, 0.014) * 0.58);
            (Vec3::new(th.sin() * rx, y, th.cos() * rz + z_shift), 0.94 - 0.18 * seam, seam)
        });

        // Ankle rotary gimbal
        let ankle_y = -SHIN_LEN;
        m.add_disc_axis(Vec3::new(0.0, ankle_y, 0.0), Vec3::X, 0.030, 0.066, 0.006, 28, MAT_TITANIUM_DARK, 0.58, b_sh, 0.35);
        m.add_ring_axis(Vec3::new(side * 0.034, ankle_y, 0.0), Vec3::new(side, 0.0, 0.0), 0.016, 0.026, 0.008, 24, MAT_CHROME_SATIN, 0.88, b_sh, 0.20);

        // Two-part split grounded foot (bottom sits exactly on Y=0.0)
        m.add_ellipsoid(Vec3::new(0.0, -ANKLE_Y + 0.032, -0.014), Vec3::new(0.039, 0.032, 0.052), 24, 14, MAT_PORCELAIN, 0.90, b_ft, 0.16);
        m.add_ellipsoid(Vec3::new(0.0, -ANKLE_Y + 0.022, 0.052), Vec3::new(0.038, 0.021, 0.038), 20, 12, MAT_TITANIUM_DARK, 0.55, b_ft, 0.35);
        m.add_ellipsoid(Vec3::new(0.0, -ANKLE_Y + 0.025, 0.112), Vec3::new(0.044, 0.025, 0.068), 26, 14, MAT_PORCELAIN, 0.92, b_ft, 0.14);
        m.add_disc_axis(Vec3::new(0.0, -ANKLE_Y + 0.005, 0.048), Vec3::Y, 0.038, 0.010, 0.003, 24, MAT_GRAPHITE_MATTE, 0.32, b_ft, 0.55);
        m.add_disc_axis(Vec3::new(0.0, -ANKLE_Y + 0.005, 0.122), Vec3::Y, 0.036, 0.010, 0.003, 24, MAT_GRAPHITE_MATTE, 0.32, b_ft, 0.55);
    }
}

fn build_dynamic_struts(m: &mut Mesh) {
    m.add_unit_rod(16, MAT_TITANIUM_DARK, 0.72, B_NECK_PISTON_0, true);
    m.add_unit_rod(16, MAT_CHROME_SATIN, 0.94, B_NECK_PISTON_1, false);
    m.add_unit_rod(16, MAT_TITANIUM_DARK, 0.72, B_NECK_PISTON_2, true);
    m.add_unit_rod(16, MAT_CHROME_SATIN, 0.94, B_NECK_PISTON_3, false);

    m.add_unit_rod(12, MAT_TITANIUM_DARK, 0.70, B_WAIST_STRUT_L0, true);
    m.add_unit_rod(12, MAT_CHROME_SATIN, 0.92, B_WAIST_STRUT_L1, false);
    m.add_unit_rod(12, MAT_TITANIUM_DARK, 0.70, B_WAIST_STRUT_R0, true);
    m.add_unit_rod(12, MAT_CHROME_SATIN, 0.92, B_WAIST_STRUT_R1, false);

    m.add_unit_rod(12, MAT_CARBON_RIB, 0.76, B_NECK_TENDON_L, true);
    m.add_unit_rod(12, MAT_CARBON_RIB, 0.76, B_NECK_TENDON_R, true);
    m.add_unit_rod(12, MAT_CHROME_SATIN, 0.85, B_SPINE_CORE, false);
}
