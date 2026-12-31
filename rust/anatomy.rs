//! Procedural high-detail humanoid mesh builder modeled directly after the porcelain
//! lab-robot reference studies. Every plate is built in its own bone-local coordinate
//! frame (origin = joint pivot) with smooth continuous normals, crisp ceramic seams,
//! recessed dark orbital sockets with beveled almond eyelids, conformal ear-hub collars,
//! athletic tapered torso/waist/pelvis geometry, and machined rotary joints.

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
pub const PELVIS_Y: f32 = 0.938;
pub const HIP_X: f32 = 0.088;
pub const HIP_Y_OFF: f32 = -0.024;
pub const THIGH_LEN: f32 = 0.426;
pub const SHIN_LEN: f32 = 0.420;
pub const ANKLE_Y: f32 = 0.072;

pub const AB_LOW_OFF: Vec3 = Vec3::new(0.0, 0.076, 0.0);
pub const AB_MID_OFF: Vec3 = Vec3::new(0.0, 0.084, 0.0);
pub const THORAX_OFF: Vec3 = Vec3::new(0.0, 0.088, 0.0);
pub const NECK_LOW_OFF: Vec3 = Vec3::new(0.0, 0.242, -0.008);
pub const NECK_UP_OFF: Vec3 = Vec3::new(0.0, 0.046, 0.004);
pub const HEAD_OFF: Vec3 = Vec3::new(0.0, 0.048, 0.006);

pub const EYE_LOCAL_X: f32 = 0.0298;
pub const EYE_LOCAL_Y: f32 = 0.098;
pub const EYE_LOCAL_Z: f32 = 0.0680;
pub const EYE_RADIUS: f32 = 0.0146;

pub const EAR_LOCAL_X: f32 = 0.0685;
pub const EAR_LOCAL_Y: f32 = 0.086;
pub const EAR_LOCAL_Z: f32 = -0.014;

pub const CLAV_X: f32 = 0.048;
pub const CLAV_Y: f32 = 0.214;
pub const CLAV_Z: f32 = 0.004;
pub const SHOULDER_FROM_CLAV_X: f32 = 0.144;
pub const SHOULDER_FROM_CLAV_Y: f32 = -0.018;
pub const SHOULDER_FROM_CLAV_Z: f32 = -0.008;
pub const UPPER_ARM_LEN: f32 = 0.285;
pub const FOREARM_LEN: f32 = 0.258;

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
/// nose, brow, lips, philtrum, and forward-aligned chin (matching image-1.png).
#[inline]
fn profile_relief(ax: f32, y: f32, front: f32) -> (f32, f32, f32, f32) {
    // Smooth forehead convexity tapering cleanly into subtle glabella dip
    let forehead = gauss2(ax, y, 0.0, 0.148, 0.052, 0.036) * front;
    let brow = gauss2(ax, y, 0.029, 0.118, 0.025, 0.011) * front;
    let glabella = gauss2(ax, y, 0.0, 0.114, 0.014, 0.008) * front;
    let nasion_dip = gauss2(ax, y, 0.0, 0.105, 0.017, 0.010) * front;

    // Refined classic nose (gentle ~14mm projection, softly rounded tip, matching image-1.png!)
    let nose_t = smoothstep(0.106, 0.062, y);
    let nose_w = 0.0066 + 0.0052 * nose_t;
    let nose_env = smoothstep(0.110, 0.098, y) * smoothstep(0.049, 0.062, y);
    let nose_ridge = (-((ax / nose_w).powi(2))).exp() * nose_env * front;
    let nose_proj = (0.0022 + 0.0098 * nose_t) * nose_ridge;
    let nose_tip = gauss2(ax, y, 0.0, 0.061, 0.0102, 0.0088) * front;
    let alar = gauss2(ax, y, 0.0110, 0.055, 0.0062, 0.0052) * front;
    let nostril = gauss2(ax, y, 0.0064, 0.050, 0.0038, 0.0028) * front;
    let subnasale = gauss2(ax, y, 0.0, 0.047, 0.012, 0.0046) * front;

    // Delicate philtrum + serene cupid's-bow upper lip + soft lower lip + crisp parting line
    let philtrum = gauss2(ax, y, 0.0, 0.041, 0.0034, 0.0062) * front;
    let lip_w = smoothstep(0.025, 0.002, ax) * front;
    let cupid_dip = 1.0 - 0.14 * gauss(ax, 0.0, 0.0045);
    let upper_lip = gauss(y, 0.0335, 0.0052) * lip_w * cupid_dip;
    let lower_lip = gauss(y, 0.0205, 0.0058) * smoothstep(0.022, 0.002, ax) * front;
    let lip_curve = 0.0014 * (ax / 0.022).powi(2);
    let lip_seam = gauss(y, 0.0268 - lip_curve, 0.0022)
        * smoothstep(0.024, 0.001, ax)
        * front;
    let lip_corner = gauss2(ax, y, 0.022, 0.0255, 0.0048, 0.0045) * front;

    // Soft mentolabial hollow + oval poised chin sitting cleanly below lower lip
    let mento = gauss2(ax, y, 0.0, 0.0115, 0.019, 0.0062) * front;
    let chin_dome = gauss2(ax, y, 0.0, 0.0005, 0.0185, 0.0125) * front;

    let dz = 0.0046 * forehead
        + 0.0034 * brow
        + 0.0010 * glabella
        - 0.0046 * nasion_dip
        + nose_proj
        + 0.0042 * nose_tip
        + 0.0036 * alar
        - 0.0038 * nostril
        - 0.0028 * subnasale
        - 0.0020 * philtrum
        + 0.0074 * upper_lip
        + 0.0068 * lower_lip
        - 0.0052 * lip_seam
        - 0.0026 * lip_corner
        - 0.0038 * mento
        + 0.0086 * chin_dome;

    let dx_alar = 0.0016 * alar;
    let dark = clamp(
        0.38 * nostril + 0.68 * lip_seam + 0.18 * lip_corner + 0.12 * nasion_dip,
        0.0,
        0.88,
    );
    (dz, dx_alar, lip_seam, dark)
}

/// Sculpted serene human porcelain head with non-pinching jaw/chin pole, deeply recessed
/// shadow eye sockets (zero ragged cutouts!), crisp conformal circular ear bezel, and
/// laser-thin panel seam grooves modeled closely on image-1.png and image-4.png.
fn build_head(m: &mut Mesh) {
    // 1. Solid dark anodized titanium inner cranium core (visible inside ear cutaway & neck base)
    m.add_ellipsoid(
        Vec3::new(0.0, 0.098, -0.010),
        Vec3::new(0.064, 0.090, 0.084),
        40,
        28,
        MAT_TITANIUM_DARK,
        0.48,
        B_HEAD,
        0.10,
    );

    // 2. High-res sculpted porcelain cranium & face shell
    let v_start = m.vertex_count();
    let i_start = m.indices.len();
    let nu = 128usize;
    let nv = 96usize;
    let cols = nu + 1;
    let mut skip_vert = vec![false; (nu + 1) * (nv + 1)];

    for j in 0..=nv {
        let v = j as f32 / nv as f32; // 0 = crown, 1 = tucked sub-mandibular pole inside neck
        let phi = v * PI;
        let sp = phi.sin();
        let cp = phi.cos();

        for i in 0..=nu {
            let u = i as f32 / nu as f32;
            let th = (u - 0.5) * TAU; // 0 = +Z front, +-PI = -Z occiput
            let sx = th.sin();
            let cz = th.cos();

            let x0 = sp * sx;
            let y0 = cp;
            let z0 = sp * cz;

            // Classic balanced cranium proportions
            let mut rx = 0.0755;
            let mut rz = 0.0965;

            // Gentle parietal width & occipital fullness (matches image-1.png side silhouette)
            let parietal = gauss(y0, 0.28, 0.42) * (1.0 - smoothstep(0.20, 0.85, z0));
            rx += 0.0042 * parietal;
            let occ = gauss(y0, 0.14, 0.44) * smoothstep(0.05, -0.85, z0);
            rz += 0.0085 * occ;

            // Keep jaw gracefully oval and tapered instead of boxy/square
            let lower_t = smoothstep(0.08, -0.85, y0);
            let jaw_narrow = 1.0 - 0.34 * lower_t.powf(1.22) * smoothstep(-0.25, 0.68, z0);
            rx *= jaw_narrow;

            // Lift lower pole up & slightly back under the mandible so chin face stays unpinched!
            let pole_tuck = smoothstep(-0.66, -1.0, y0);
            let front_keep = smoothstep(-0.14, 0.76, cz);

            let mut x = x0 * rx;
            let chin_y_drop = 0.017 * gauss(y0, -0.74, 0.24) * front_keep;
            let mut y = 0.104 + y0 * 0.104 - chin_y_drop + 0.026 * pole_tuck;
            // Balanced forward lower-face profile (aligns chin under lips cleanly without boxiness)
            let z_chin_shift = 0.036 * smoothstep(-0.06, -0.78, y0) * (1.0 - 0.90 * pole_tuck) * front_keep;
            let mut z = -0.005 + z0 * rz + z_chin_shift - 0.008 * pole_tuck;

            // Subtle refined mandibular angle curving upward toward ear hub
            let jaw_corner = gauss2(x.abs(), y, 0.044, 0.040, 0.018, 0.022) * smoothstep(-0.35, 0.35, cz);
            x += x.signum() * 0.0028 * jaw_corner;
            let sub_mand = smoothstep(0.048, -0.004, y) * smoothstep(0.15, -0.55, z0);
            y += 0.026 * sub_mand;
            z += 0.012 * sub_mand;

            let ax = x.abs();
            let front = smoothstep(0.12, 0.70, cz) * (1.0 - smoothstep(-0.88, -0.99, y0));

            // Refined cheekbone plane (image-1.png)
            let cheek = gauss2(ax, y, 0.038, 0.068, 0.022, 0.022) * smoothstep(0.05, 0.85, z0);
            z += 0.0052 * cheek;
            x += x.signum() * 0.0024 * cheek;
            let temple_flat = gauss2(ax, y, 0.058, 0.122, 0.020, 0.026) * smoothstep(-0.1, 0.65, z0);
            x -= x.signum() * 0.0032 * temple_flat;

            // Nose, lips, brow, philtrum, chin relief
            let (dz_prof, dx_alar, lip_seam, dark_prof) = profile_relief(ax, y, front);
            z += dz_prof;
            x += x.signum() * dx_alar;

            // Smooth recessed almond orbital cavity (ZERO ragged hole cutout!)
            let ex = (ax - EYE_LOCAL_X) / 0.0168;
            let ey = (y - EYE_LOCAL_Y) / 0.0096;
            let tilt = 0.10 * ex;
            let orb_r2 = ex * ex + (ey - tilt) * (ey - tilt);
            let socket_env = smoothstep(2.1, 0.65, orb_r2) * smoothstep(0.45, 0.90, cz);
            let eye_cavity = smoothstep(1.15, 0.55, orb_r2) * smoothstep(0.50, 0.90, cz);
            // Push socket floor cleanly behind eyeball center (z ~ 0.056 vs eyeball front 0.0826)
            z -= 0.0085 * socket_env + 0.0185 * eye_cavity;

            // Flat-machined cheek seat behind circular ear bezel so zero skull edge pokes out
            let ear_dy = y - EAR_LOCAL_Y;
            let ear_dz = z - EAR_LOCAL_Z;
            let ear_r = (ear_dy * ear_dy + ear_dz * ear_dz).sqrt();
            let on_side = x0.abs() > 0.34;
            if on_side {
                let ear_seat = smoothstep(0.062, 0.044, ear_r);
                let target_x = x.signum() * (EAR_LOCAL_X - 0.004);
                x += (target_x - x) * ear_seat * 0.85;
                // Only skip vertices buried well inside the solid dark gasket cylinder (r_in = 0.0385)
                if ear_r < 0.0362 {
                    skip_vert[j * cols + i] = true;
                }
            }

            // Smooth continuous porcelain panel seams (soft machined joinery, zero sawtooth!)
            let mut seam = 0.0f32;
            let jaw_seam_y = 0.066 - (z - 0.028) * 0.64;
            if ax > 0.020 && z > -0.018 && z < 0.066 {
                seam = seam.max(gauss(y, jaw_seam_y, 0.0038) * smoothstep(0.020, 0.036, ax) * smoothstep(0.066, 0.048, z) * 0.56);
            }
            let brow_seam_y = 0.164 - 0.024 * (ax / 0.068).min(1.1);
            if z > -0.025 {
                seam = seam.max(gauss(y, brow_seam_y, 0.0042) * smoothstep(-0.025, 0.020, z) * 0.44);
            }
            if y > 0.145 && z > -0.088 {
                seam = seam.max(gauss(ax, 0.0, 0.0030) * smoothstep(0.145, 0.165, y) * 0.48);
            }
            if z < -0.020 {
                seam = seam.max(gauss(y, 0.118 + (z + 0.020) * 0.36, 0.0040) * 0.46);
                seam = seam.max(gauss(ax, 0.032, 0.0030) * smoothstep(0.038, 0.145, y) * 0.42);
            }
            seam = seam.max(lip_seam * 1.15);

            // Subtle tight machined groove indent
            if seam > 0.12 {
                let d_in = 0.00045 * seam;
                x -= x0 * d_in;
                y -= y0 * d_in;
                z -= z0 * d_in;
            }

            let ao = clamp(
                1.0 - 0.84 * eye_cavity
                    - 0.30 * socket_env
                    - dark_prof
                    - 0.22 * seam
                    - 0.30 * pole_tuck,
                0.08,
                1.0,
            );
            m.push_vert(
                Vec3::new(x, y, z),
                Vec3::Y,
                u,
                v,
                MAT_PORCELAIN,
                ao,
                B_HEAD,
                clamp(seam, 0.0, 1.0),
            );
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
    m.ensure_radial_outward(v_start, i_start, Vec3::new(0.0, 0.104, -0.005));

    // 3. Machined circular porcelain ear-hub bevel collar (proud & overlaps skull seamlessly!)
    for side in [-1.0f32, 1.0] {
        let ear_c = Vec3::new(side * (EAR_LOCAL_X - 0.002), EAR_LOCAL_Y, EAR_LOCAL_Z);
        let ax = Vec3::new(side, 0.0, 0.0);

        // Thick outer chamfered ceramic housing ring seated flush against flattened skull side
        m.add_ring_axis(
            ear_c.add(Vec3::new(-side * 0.003, 0.0, 0.0)),
            ax,
            0.0410,
            0.0558,
            0.016,
            72,
            MAT_PORCELAIN,
            0.96,
            B_HEAD,
            0.12,
        );
        // Inner dark chamfered lip & deep anodized stator barrel extending well inside cranium
        m.add_ring_axis(
            ear_c.add(Vec3::new(side * 0.0005, 0.0, 0.0)),
            ax,
            0.0398,
            0.0428,
            0.022,
            72,
            MAT_TITANIUM_DARK,
            0.46,
            B_HEAD,
            0.45,
        );
        m.add_ring_axis(
            ear_c.add(Vec3::new(-side * 0.003, 0.0, 0.0)),
            ax,
            0.0365,
            0.0414,
            0.032,
            72,
            MAT_GRAPHITE_MATTE,
            0.22,
            B_HEAD,
            0.55,
        );
        // 8 machined micro-hex bolts recessed evenly into outer ceramic bezel
        for k in 0..8 {
            let a = (k as f32 / 8.0) * TAU + 0.39;
            let fp = Vec3::new(
                side * (EAR_LOCAL_X + 0.0032),
                EAR_LOCAL_Y + a.sin() * 0.0496,
                EAR_LOCAL_Z + a.cos() * 0.0496,
            );
            m.add_disc_axis(fp, ax, 0.0018, 0.0025, 0.0004, 8, MAT_TITANIUM_DARK, 0.55, B_HEAD, 0.35);
        }
        // Subtle monochrome white temple optical pin indicators (image-1.png micro lights!)
        for &(dy, dz, r_dot) in &[
            (0.018f32, 0.049f32, 0.0014f32),
            (-0.014, 0.048, 0.0012),
            (-0.038, 0.036, 0.0011),
            (0.046, 0.018, 0.0011),
        ] {
            let p = Vec3::new(side * 0.056, EAR_LOCAL_Y + dy, EAR_LOCAL_Z + dz);
            m.add_disc_axis(p, Vec3::new(side * 0.85, 0.0, 0.52).norm(), r_dot, 0.002, 0.0004, 10, MAT_MICRO_LIGHT, 1.0, B_HEAD, 0.0);
        }
        // Forehead twin micro sensor pin dots (subtle nod to image-4.png!)
        m.add_disc_axis(
            Vec3::new(side * 0.018, 0.160, 0.068),
            Vec3::new(side * 0.25, 0.35, 0.90).norm(),
            0.0014,
            0.0018,
            0.0003,
            10,
            MAT_TITANIUM_DARK,
            0.35,
            B_HEAD,
            0.55,
        );
        // Curved rear braided carbon hydraulic cable tucked cleanly from ear housing into upper neck rear
        let c0 = Vec3::new(side * 0.054, EAR_LOCAL_Y - 0.034, EAR_LOCAL_Z - 0.022);
        let c1 = Vec3::new(side * 0.048, EAR_LOCAL_Y - 0.052, EAR_LOCAL_Z - 0.042);
        let c2 = Vec3::new(side * 0.036, 0.026, -0.046);
        let c3 = Vec3::new(side * 0.024, 0.006, -0.036);
        m.add_bezier_tube(c0, c1, c2, c3, 0.0044, 0.14, 18.0, 22, 12, MAT_CARBON_RIB, 0.65, B_HEAD);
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

/// Unified high-resolution optical glass eyeball spheres (entire iris, limbal ring, radial
/// collagen fibers & live-dilating pupil are shaded procedurally in PBR_FS for razor-sharp
/// optical clarity with ZERO triangle stepping!) + thick beveled almond porcelain eyelids.
fn build_eyes_and_lids(m: &mut Mesh) {
    let configs = [
        (-1.0f32, B_EYE_L, B_LID_UP_L, B_LID_LO_L),
        (1.0f32, B_EYE_R, B_LID_UP_R, B_LID_LO_R),
    ];

    for (side, eye_bone, lid_up, lid_lo) in configs {
        let r = EYE_RADIUS;
        let base = m.vertex_count();
        let cols = 49;
        let rows = 36;
        for j in 0..=rows {
            let v = j as f32 / rows as f32; // 0 = front optical axis (+Z), 1 = back (-Z)
            let phi = v * PI;
            let sp = phi.sin();
            let cp = phi.cos();
            for i in 0..cols {
                let u = i as f32 / 48.0;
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
            for i in 0..48 {
                let a = base + (j * cols + i) as u32;
                m.quad(a, a + cols as u32, a + cols as u32 + 1, a + 1);
            }
        }
        m.ensure_radial_outward(base, m.indices.len() - rows * 48 * 6, Vec3::ZERO);

        // Sculpted beveled almond porcelain eyelids hugging the eyeball and tucking smoothly into socket
        let build_almond_lid = |m: &mut Mesh, bone: u32, is_upper: bool| {
            let l_base = m.vertex_count();
            let l_i = m.indices.len();
            let seg_u = 32usize;
            let seg_v = 12usize;
            let l_cols = seg_u + 1;
            let tilt_sign = side; // outer corner tilts slightly upward for natural serene gaze

            for j in 0..=seg_v {
                let v = j as f32 / seg_v as f32; // 0 = lid margin edge, 1 = deep brow/cheek fold
                for i in 0..=seg_u {
                    let u = i as f32 / seg_u as f32;
                    let s = (u - 0.5) * 2.0; // -1 inner/left, +1 outer/right
                    let s_out = s * tilt_sign;
                    let arch = (1.0 - s * s).max(0.0).sqrt();

                    let lon = s * 0.86;
                    let canthal_lift = 0.070 * s_out;
                    // Serene relaxed almond aperture: upper lid gently overlaps top edge of iris
                    let margin_lat = if is_upper {
                        0.00 + 0.21 * arch.powf(0.80) + canthal_lift
                    } else {
                        0.00 - 0.16 * arch.powf(0.85) + canthal_lift
                    };
                    let fold_lat = if is_upper {
                        0.58 + 0.32 * arch
                    } else {
                        -0.46 - 0.24 * arch
                    };
                    let lat = margin_lat + (fold_lat - margin_lat) * v;

                    // Snug eyelid contour hugging eyeball with crisp dark lash rim
                    let r_lid = if j == 0 {
                        r + 0.0003
                    } else if j == 1 {
                        r + 0.0014
                    } else {
                        r + 0.0018 - 0.0010 * v * v
                    };

                    let nx = lat.cos() * lon.sin();
                    let ny = lat.sin();
                    let nz = lat.cos() * lon.cos();
                    let seam = if j == 0 {
                        0.95
                    } else if j == 1 {
                        0.45
                    } else if is_upper && j == seg_v - 1 {
                        0.32
                    } else {
                        0.0
                    };
                    let ao = if j == 0 {
                        0.16
                    } else if j == 1 {
                        0.45
                    } else {
                        0.94 - 0.14 * v
                    };
                    m.push_vert(
                        Vec3::new(nx * r_lid, ny * r_lid, nz * r_lid),
                        Vec3::new(nx, ny, nz),
                        u,
                        v,
                        MAT_PORCELAIN,
                        ao,
                        bone,
                        seam,
                    );
                }
            }
            for j in 0..seg_v {
                for i in 0..seg_u {
                    let a = l_base + (j * l_cols + i) as u32;
                    m.quad(a, a + 1, a + l_cols as u32 + 1, a + l_cols as u32);
                }
            }
            m.recompute_normals_range(l_base, l_i);
            m.ensure_radial_outward(l_base, l_i, Vec3::ZERO);
        };
        build_almond_lid(m, lid_up, true);
        build_almond_lid(m, lid_lo, false);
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
            Vec3::new(-side * 0.008, 0.0, 0.0),
            axis,
            0.041,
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
            Vec3::new(side * 0.001, 0.0, 0.0),
            axis,
            0.032,
            0.0405,
            0.016,
            64,
            MAT_TITANIUM_DARK,
            0.58,
            outer_b,
            0.35,
        );
        m.add_ring_axis(
            Vec3::new(side * 0.006, 0.0, 0.0),
            axis,
            0.0285,
            0.0345,
            0.010,
            64,
            MAT_GRAPHITE_MATTE,
            0.32,
            outer_b,
            0.58,
        );
        for k in 0..24 {
            let a = (k as f32 / 24.0) * TAU;
            let p0 = Vec3::new(side * 0.0075, a.sin() * 0.0305, a.cos() * 0.0305);
            let p1 = Vec3::new(side * 0.0075, a.sin() * 0.0398, a.cos() * 0.0398);
            let mat = if k % 4 == 0 { MAT_CHROME_SATIN } else { MAT_TITANIUM_DARK };
            m.add_capsule(p0, p1, 0.0012, 0.0012, 8, 4, mat, 0.85, outer_b, 0.12);
        }
        // 4 subtle optical synchronization index pips on outer rotary drum
        for k in 0..4 {
            let a = (k as f32 / 4.0) * TAU + 0.39;
            let p = Vec3::new(side * 0.0105, a.sin() * 0.0365, a.cos() * 0.0365);
            m.add_disc_axis(p, axis, 0.0012, 0.0015, 0.0002, 8, MAT_MICRO_LIGHT, 1.0, outer_b, 0.0);
        }

        // Inner counter-rotating brushed aluminum turned turbine hub + porcelain center ring
        m.add_disc_axis(
            Vec3::new(side * 0.004, 0.0, 0.0),
            axis,
            0.0285,
            0.014,
            0.0022,
            64,
            MAT_CHROME_SATIN,
            0.92,
            inner_b,
            0.08,
        );
        m.add_ring_axis(
            Vec3::new(side * 0.0095, 0.0, 0.0),
            axis,
            0.0222,
            0.0242,
            0.003,
            56,
            MAT_TITANIUM_DARK,
            0.44,
            inner_b,
            0.65,
        );
        m.add_disc_axis(
            Vec3::new(side * 0.0092, 0.0, 0.0),
            axis,
            0.0202,
            0.006,
            0.0018,
            56,
            MAT_PORCELAIN,
            0.96,
            inner_b,
            0.06,
        );
        m.add_ring_axis(
            Vec3::new(side * 0.0108, 0.0, 0.0),
            axis,
            0.0168,
            0.0182,
            0.0026,
            56,
            MAT_TITANIUM_DARK,
            0.46,
            inner_b,
            0.65,
        );
        for k in 0..3 {
            let a = (k as f32 / 3.0) * TAU;
            let p = Vec3::new(side * 0.0114, a.sin() * 0.0108, a.cos() * 0.0108);
            m.add_disc_axis(p, axis, 0.0017, 0.002, 0.0004, 6, MAT_CHROME_SATIN, 0.88, inner_b, 0.25);
        }
        m.add_disc_axis(
            Vec3::new(side * 0.0116, 0.0, 0.0),
            axis,
            0.0042,
            0.003,
            0.0007,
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
    // Broad lower carbon-ribbed sleeve flaring slightly at trapezius root
    m.add_lathe(Vec3::new(0.0, 0.0, -0.014), 40, 32, B_NECK_LOW, MAT_CARBON_RIB, |t| {
        let rib = (t * 16.0 * TAU).sin();
        let flare = 0.012 * (1.0 - t).powi(2);
        let r = 0.044 - 0.005 * t + flare + 0.0014 * rib;
        let ao = 0.68 + 0.14 * rib;
        (r, -0.022 + t * 0.088, ao, (0.5 - 0.5 * rib).powf(2.0) * 0.55)
    });

    // Sleek sculpted porcelain cervical side fairings (replaces clunky floating vertical sausages!)
    for side in [-1.0f32, 1.0] {
        m.add_lofted_shell(18, 16, B_NECK_LOW, MAT_PORCELAIN, true, true, |th, v| {
            let y = -0.016 + v * 0.076;
            let cx = side * (0.048 - 0.012 * v);
            let cz = -0.016 + 0.006 * v;
            let rx = 0.013 - 0.004 * v;
            let rz = 0.022 - 0.005 * v;
            let seam = if v < 0.08 || v > 0.92 { 0.45 } else { gauss(th.cos(), 0.0, 0.25) * 0.28 };
            (Vec3::new(cx + th.sin() * rx, y, cz + th.cos() * rz), 0.92 - 0.16 * seam, seam)
        });
    }

    // Upper neck finely stacked anodized trachea vertebrae + satin rings
    for k in 0..6 {
        let y = -0.004 + k as f32 * 0.0112;
        let r = 0.0245 - k as f32 * 0.0010;
        m.add_disc_axis(Vec3::new(0.0, y, 0.002), Vec3::Y, r, 0.0072, 0.0018, 32, MAT_TITANIUM_DARK, 0.66, B_NECK_UP, 0.22);
        m.add_ring_axis(Vec3::new(0.0, y + 0.0038, 0.002), Vec3::Y, r * 0.78, r * 0.99, 0.0032, 32, MAT_CHROME_SATIN, 0.88, B_NECK_UP, 0.14);
    }
    m.add_lathe(Vec3::new(0.0, 0.0, -0.018), 36, 24, B_NECK_UP, MAT_CARBON_RIB, |t| {
        let rib = (t * 12.0 * TAU).sin();
        let r = 0.039 - 0.003 * t + 0.0012 * rib;
        (r, -0.010 + t * 0.072, 0.64 + 0.14 * rib, (0.5 - 0.5 * rib).powf(2.0) * 0.55)
    });
}

/// Sculpted athletic V-tapered porcelain torso modeled closely after image-2.png & image-3.png:
/// sloped trapezius shoulders rising seamlessly into neck collar (NO flat box lid!),
/// graceful rounded pectoral forms, curved back scapulae, hairline machined seams.
fn build_thorax(m: &mut Mesh) {
    // 1. Recessed dark anodized inner ribcage core (tucked strictly inside porcelain cuirass!)
    m.add_lofted_shell(44, 24, B_THORAX, MAT_TITANIUM_DARK, true, true, |th, v| {
        let y = 0.014 + v * 0.232;
        let taper = smoothstep(0.0, 0.72, v);
        let neck_in = smoothstep(0.76, 1.0, v);
        let w = 0.092 + 0.056 * taper - 0.084 * neck_in;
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
            // sloping gracefully inward across trapezius up to neck collar (v=1.0)!
            let rib_swell = smoothstep(0.0, 0.70, v);
            let trap_in = smoothstep(0.72, 1.0, v);
            let width = 0.106 + 0.068 * rib_swell - 0.106 * trap_in.powf(1.25);
            let depth = 0.074 + 0.034 * rib_swell - 0.042 * trap_in.powf(1.25);

            // Gentle epigastric arch at bottom of ribcage meeting upper ab plate cleanly
            let bottom_arch = 0.010 * smoothstep(0.0, 0.75, cz) * (1.0 - smoothstep(0.0, 0.65, ax)) * (1.0 - v);
            let y_base = 0.002 + v * 0.250 + bottom_arch;
            // Slight sternal notch dip at front neck collar
            let y_adj = y_base - 0.024 * smoothstep(0.84, 1.0, v) * smoothstep(0.10, 0.90, cz);

            let mut x = sx * width;
            let mut z = cz * depth + 0.008 * smoothstep(0.05, 0.62, v);

            // Smooth sculptural pectoral contour (plain & dignified like image-2.png!)
            let pec = gauss2(ax, v, 0.42, 0.56, 0.36, 0.22) * smoothstep(0.05, 0.85, cz);
            z += 0.022 * pec;
            let stern = gauss(ax, 0.0, 0.11) * gauss(v, 0.55, 0.24) * smoothstep(0.20, 0.92, cz);
            z -= 0.005 * stern;

            // Slight clavicle ridge across upper chest
            let clav_ridge = gauss(v, 0.81 - 0.08 * (1.0 - ax), 0.045) * smoothstep(0.15, 0.90, cz);
            z += 0.005 * clav_ridge;

            // Back scapula & graceful thoracic spine hollow
            let scap = gauss2(ax, v, 0.38, 0.62, 0.28, 0.22) * smoothstep(-0.08, -0.85, cz);
            z -= 0.016 * scap;
            let spine = gauss(ax, 0.0, 0.10) * smoothstep(-0.18, -0.92, cz);
            z += 0.009 * spine;

            // Sculpted rounded armhole tuck so deltoid seats tightly into chest
            let arm_d = ((v - 0.64) / 0.22).powi(2) + (cz / 0.48).powi(2);
            let arm_tuck = smoothstep(1.05, 0.50, arm_d) * smoothstep(0.66, 0.96, ax);
            x -= x.signum() * 0.024 * arm_tuck;

            // Delicate continuous porcelain panel seams (zero sawtooth diamonds on diagonal lines)
            let mut seam = 0.0f32;
            let pec_seam_v = 0.35 + 0.08 * ax;
            if cz > 0.06 {
                seam = seam.max(gauss(v, pec_seam_v, 0.024) * 0.50);
            }
            seam = seam.max(gauss(ax, 0.0, 0.020) * smoothstep(0.22, 0.92, cz) * 0.52);
            let clav_seam_v = 0.78 - 0.10 * (1.0 - ax).max(0.0);
            if cz > -0.18 {
                seam = seam.max(gauss(v, clav_seam_v, 0.022) * 0.48);
            }
            seam = seam.max(gauss(ax, 0.0, 0.020) * smoothstep(-0.18, -0.92, cz) * 0.54);
            seam = seam.max(gauss(cz.abs(), 0.16, 0.026) * smoothstep(0.05, 0.62, v) * 0.48);
            seam = seam.max(gauss(v, 0.22 + 0.18 * (1.0 - cz.abs()), 0.022) * smoothstep(0.45, 0.92, ax) * 0.48);

            if seam > 0.08 {
                x -= sx * 0.0010 * seam;
                z -= cz * 0.0010 * seam;
            }
            let ao = clamp(
                1.0 - 0.38 * arm_tuck - 0.24 * seam - 0.14 * stern - 0.12 * spine,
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
    m.recompute_normals_range(c_start, c_i);
    m.ensure_radial_outward(c_start, c_i, Vec3::new(0.0, 0.128, 0.0));

    // 3. Recessed concentric machined neck collar ring sitting flush inside trapezius slope
    m.add_ring_axis(Vec3::new(0.0, 0.236, -0.008), Vec3::Y, 0.049, 0.064, 0.016, 48, MAT_PORCELAIN, 0.92, B_THORAX, 0.14);
    m.add_ring_axis(Vec3::new(0.0, 0.242, -0.008), Vec3::Y, 0.044, 0.052, 0.014, 48, MAT_TITANIUM_DARK, 0.48, B_THORAX, 0.40);

    // 4. Whisper-thin vertical sternum telemetry slit (monochrome cool white)
    m.add_capsule(
        Vec3::new(0.0, 0.120, 0.114),
        Vec3::new(0.0, 0.172, 0.117),
        0.0014,
        0.0014,
        8,
        8,
        MAT_MICRO_LIGHT,
        1.0,
        B_THORAX,
        0.0,
    );

    // 5. Recessed anodized shoulder socket bearings tucked cleanly inside deltoid cap
    for side in [-1.0f32, 1.0] {
        m.add_ring_axis(
            Vec3::new(side * 0.144, 0.184, -0.004),
            Vec3::new(side, 0.0, 0.0),
            0.034,
            0.044,
            0.020,
            40,
            MAT_TITANIUM_DARK,
            0.48,
            B_THORAX,
            0.35,
        );
        let clav_b = if side < 0.0 { B_CLAV_L } else { B_CLAV_R };
        m.add_capsule(
            Vec3::new(0.0, 0.006, 0.018),
            Vec3::new(side * 0.126, 0.004, -0.002),
            0.016,
            0.023,
            20,
            12,
            MAT_PORCELAIN,
            0.94,
            clav_b,
            0.10,
        );
        m.add_ellipsoid(
            Vec3::new(side * SHOULDER_FROM_CLAV_X, SHOULDER_FROM_CLAV_Y, SHOULDER_FROM_CLAV_Z),
            Vec3::new(0.044, 0.044, 0.044),
            28,
            20,
            MAT_TITANIUM_DARK,
            0.52,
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
        (B_AB_LOWER, 0.080f32, 0.058f32, -0.022f32, 0.118f32),
        (B_AB_MID, 0.084f32, 0.062f32, -0.018f32, 0.120f32),
    ] {
        m.add_lofted_shell(36, 18, bone, MAT_CARBON_RIB, true, true, |th, v| {
            let rib = (v * 9.0 * TAU).sin();
            let scale = 1.0 + 0.024 * rib;
            let x = th.sin() * (rx_b + 0.006 * v) * scale;
            let z = th.cos() * (rz_b + 0.006 * v) * scale;
            (Vec3::new(x, y_lo + v * h, z), 0.48 + 0.14 * rib, 0.42)
        });
    }

    // Sleek arched porcelain abdominal chevron plates wrapping cleanly over recessed carbon core
    for &(bone, y_lo, y_hi, w_bot, w_top, d_bot, d_top) in &[
        (B_AB_LOWER, -0.014f32, 0.086f32, 0.096f32, 0.098f32, 0.076f32, 0.078f32),
        (B_AB_MID, -0.012f32, 0.096f32, 0.098f32, 0.108f32, 0.078f32, 0.084f32),
    ] {
        m.add_lofted_shell(56, 18, bone, MAT_PORCELAIN, true, true, |th, v| {
            let sx = th.sin();
            let cz = th.cos();
            let ax = sx.abs();
            // Gentle hourglass contour + chevron forward dip (matches image-2/3!)
            let arch = -0.014 * smoothstep(0.15, 0.90, cz) * (1.0 - smoothstep(0.0, 0.72, ax));
            let y = y_lo + v * (y_hi - y_lo) + arch;
            let curve = (v * PI).sin();
            let rx = (w_bot + (w_top - w_bot) * v) * (0.96 + 0.04 * curve);
            let rz = (d_bot + (d_top - d_bot) * v) * (0.95 + 0.05 * curve);
            // Tuck lateral flanks softly inward so dark carbon obliques read cleanly from 3/4 view
            let obliq_tuck = smoothstep(0.76, 0.98, ax) * smoothstep(0.45, 0.0, cz.abs());
            let x = sx * (rx - 0.014 * obliq_tuck);
            let z = cz * rz;
            let seam = (gauss(cz.abs(), 0.24, 0.032) * 0.62)
                .max(gauss(ax, 0.0, 0.028) * 0.56)
                .max(if v < 0.06 || v > 0.94 { 0.66 } else { 0.0 });
            (Vec3::new(x, y, z), clamp(0.95 - 0.26 * obliq_tuck - 0.18 * seam, 0.36, 1.0), seam)
        });
    }

    // Athletic V-cut porcelain pelvis wrapping gracefully around dark hip balls (image-2.png & image-3.png!)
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

            // High-cut diagonal iliac crest upward on the sides + sweeping groin arch around hip sockets!
            let side_lift = smoothstep(0.25, 0.95, ax) * (1.0 - smoothstep(0.45, 0.95, cz.abs()));
            let groin_lift = 0.072 * side_lift * (1.0 - v).powf(1.3);
            let iliac_rise = 0.022 * side_lift * v;
            let y = -0.096 + v * 0.172 + groin_lift + iliac_rise;

            // Smooth tapered anatomical hip width (NO flat bucket!)
            let w = 0.044 + 0.092 * smoothstep(0.0, 0.72, v) - 0.012 * smoothstep(0.88, 1.0, v);
            let d = 0.056 + 0.036 * smoothstep(0.0, 0.62, v) - 0.010 * smoothstep(0.86, 1.0, v);
            let mut x = sx * w;
            let mut z = cz * d;

            // Graceful sculpted gluteal contour on rear
            let glute = gauss2(ax, v, 0.42, 0.46, 0.34, 0.28) * smoothstep(-0.08, -0.88, cz);
            z -= 0.022 * glute;

            // Subtle inward socket tuck flanking each hip gimbal
            let hip_d = ((v - 0.34) / 0.28).powi(2) + (cz / 0.56).powi(2);
            let hip_tuck = smoothstep(1.0, 0.55, hip_d) * smoothstep(0.62, 0.94, ax);
            x -= x.signum() * 0.018 * hip_tuck;

            let seam = (gauss(v, 0.76, 0.012) * 0.58)
                .max(gauss(ax, 0.0, 0.012) * 0.52)
                .max(gauss(cz.abs(), 0.14, 0.016) * 0.50);
            let ao = clamp(1.0 - 0.34 * hip_tuck - 0.20 * seam, 0.32, 1.0);
            m.push_vert(Vec3::new(x, y, z), Vec3::Y, u, v, MAT_PORCELAIN, ao, B_PELVIS, seam);
        }
    }
    for j in 0..nv {
        for i in 0..nu {
            let a = p_start + (j * (nu + 1) + i) as u32;
            m.quad(a, a + 1, a + (nu + 1) as u32 + 1, a + (nu + 1) as u32);
        }
    }
    m.recompute_normals_range(p_start, p_i);
    m.ensure_radial_outward(p_start, p_i, Vec3::new(0.0, -0.010, 0.0));

    // Inner dark titanium hip-bridge core + recessed spherical hip gimbals
    m.add_ellipsoid(
        Vec3::new(0.0, -0.028, 0.0),
        Vec3::new(0.098, 0.052, 0.054),
        28,
        18,
        MAT_TITANIUM_DARK,
        0.42,
        B_PELVIS,
        0.25,
    );
    for side in [-1.0f32, 1.0] {
        m.add_capsule(
            Vec3::new(side * 0.118, 0.036, 0.038),
            Vec3::new(side * 0.104, 0.018, 0.068),
            0.0012,
            0.0012,
            8,
            6,
            MAT_MICRO_LIGHT,
            1.0,
            B_PELVIS,
            0.0,
        );
        m.add_ellipsoid(
            Vec3::new(side * HIP_X, HIP_Y_OFF, 0.0),
            Vec3::new(0.048, 0.048, 0.048),
            26,
            18,
            MAT_TITANIUM_DARK,
            0.48,
            B_PELVIS,
            0.30,
        );
    }
}

/// Sculpted draping deltoid cap wrapping smoothly onto brushed satin-silver inner biceps,
/// contoured outer ceramic bicep cuff, machined elbow rotary yoke, tapered forearm gauntlet,
/// and sleek articulated 5-finger hands.
fn build_arms(m: &mut Mesh) {
    for (side, b_up, b_fo, b_ha, b_fg) in [
        (-1.0f32, B_UPPER_ARM_L, B_FOREARM_L, B_HAND_L, B_FINGERS_L),
        (1.0f32, B_UPPER_ARM_R, B_FOREARM_R, B_HAND_R, B_FINGERS_R),
    ] {
        // Brushed satin-aluminum inner upper arm cylinder (signature image-3.png look!)
        m.add_lathe(Vec3::ZERO, 36, 20, b_up, MAT_CHROME_SATIN, |t| {
            let y = -0.018 - t * (UPPER_ARM_LEN - 0.028);
            let r = 0.034 - 0.006 * t + 0.004 * (t * PI).sin();
            (r, y, 0.88, 0.08)
        });

        // Sculpted draping porcelain deltoid armor (tapers smoothly down over outer bicep!)
        m.add_lofted_shell(36, 22, b_up, MAT_PORCELAIN, true, true, |th, v| {
            let sx = th.sin();
            let cz = th.cos();
            // Outer-biased vertical drape: lower skirt reaches down further on outer side
            let outer_bias = (sx * side).max(0.0);
            let y_top = 0.046;
            let y_bot = -0.072 - 0.056 * outer_bias;
            let y = y_top + v * (y_bot - y_top);
            let env = (v * PI).sin().max(0.0).powf(0.62);
            let rx = 0.050 * env + 0.008;
            let rz = 0.050 * env + 0.006;
            let x = sx * rx + side * 0.012;
            let z = cz * rz;
            let seam = (gauss(v, 0.56, 0.028) * 0.52).max(gauss(cz.abs(), 0.0, 0.045) * 0.35);
            (Vec3::new(x, y, z), clamp(0.96 - 0.16 * seam, 0.45, 1.0), seam)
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

        // Sculpted curved lateral porcelain cuff hugging the brushed silver bicep (no floating egg!)
        m.add_lofted_shell(24, 16, b_up, MAT_PORCELAIN, true, true, |th, v| {
            let y = -0.092 - v * 0.140;
            let r_base = 0.0365 - 0.005 * v + 0.003 * (v * PI).sin();
            let ang = th;
            // Wrap tightly around lateral/posterior 200-deg arc -> recessed satin inner arm visible
            let x = side * (0.004 + (0.012 + r_base * 0.85) * ang.cos().max(-0.45));
            let z = r_base * 0.88 * ang.sin();
            let seam = if v < 0.08 || v > 0.92 { 0.55 } else { 0.0 };
            (Vec3::new(x, y, z), 0.94 - 0.14 * seam, seam)
        });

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

        // Sculpted hand palm + dorsal ceramic plate + 5 articulated 2-segment fingers
        m.add_ellipsoid(Vec3::new(0.0, -0.042, 0.0), Vec3::new(0.013, 0.044, 0.035), 24, 14, MAT_PORCELAIN, 0.94, b_ha, 0.14);
        m.add_ellipsoid(Vec3::new(-side * 0.006, -0.044, 0.0), Vec3::new(0.010, 0.033, 0.026), 18, 12, MAT_TITANIUM_DARK, 0.54, b_ha, 0.28);

        let finger_specs: [(f32, f32, f32); 5] = [
            (0.0070, 0.028, 0.024),
            (0.0060, 0.036, 0.030),
            (0.0062, 0.040, 0.033),
            (0.0058, 0.037, 0.030),
            (0.0050, 0.030, 0.024),
        ];
        for (fi, &(r, l1, l2)) in finger_specs.iter().enumerate() {
            let b_prox = b_fg + (fi * 2) as u32;
            let b_dist = b_fg + (fi * 2 + 1) as u32;
            m.add_ellipsoid(Vec3::ZERO, Vec3::new(r * 1.12, r * 1.12, r * 1.12), 10, 8, MAT_TITANIUM_DARK, 0.48, b_prox, 0.32);
            m.add_capsule(Vec3::new(0.0, -r * 0.5, 0.0), Vec3::new(0.0, -l1, 0.0), r * 0.94, r * 0.82, 10, 6, MAT_PORCELAIN, 0.92, b_prox, 0.10);
            m.add_ellipsoid(Vec3::ZERO, Vec3::new(r, r, r), 10, 8, MAT_TITANIUM_DARK, 0.48, b_dist, 0.32);
            m.add_capsule(Vec3::new(0.0, -r * 0.4, 0.0), Vec3::new(0.0, -l2, 0.0), r * 0.80, r * 0.60, 10, 6, MAT_PORCELAIN, 0.90, b_dist, 0.12);
        }
    }
}

/// Sculpted athletic thighs (angled upper hip line sweeping cleanly into V-cut pelvis!),
/// shaped rotary knee bearings with beveled patella shields, anatomical calf curve,
/// sleek ankle gimbals, and grounded contoured two-part feet.
fn build_legs(m: &mut Mesh) {
    for (side, b_th, b_sh, b_ft) in [
        (-1.0f32, B_THIGH_L, B_SHIN_L, B_FOOT_L),
        (1.0f32, B_THIGH_R, B_SHIN_R, B_FOOT_R),
    ] {
        // Dark titanium thigh inner core (tucked cleanly inside upper shell -> zero specks!)
        m.add_lathe(Vec3::ZERO, 36, 18, b_th, MAT_TITANIUM_DARK, |t| {
            (0.051 - 0.016 * t, -0.028 - t * (THIGH_LEN - 0.028), 0.58, 0.22)
        });
        m.add_ellipsoid(
            Vec3::new(-side * 0.032, -0.072, 0.018),
            Vec3::new(0.028, 0.068, 0.046),
            20,
            14,
            MAT_CHROME_SATIN,
            0.84,
            b_th,
            0.14,
        );

        // Contoured athletic porcelain thigh shell (oblique top lip curves UP onto outer hip!)
        m.add_lofted_shell(56, 32, b_th, MAT_PORCELAIN, true, true, |th, v| {
            let sx = th.sin();
            let cz = th.cos();
            let outer = (sx * side).max(0.0);
            let y_top = -0.014 + 0.042 * outer * (1.0 - smoothstep(0.55, 1.0, cz.abs()));
            let y_bot = -THIGH_LEN + 0.020;
            let y = y_top + v * (y_bot - y_top);

            let taper = 1.0 - 0.36 * v;
            let quad_swell = 0.016 * gauss(v, 0.38, 0.28) * smoothstep(-0.1, 0.90, cz);
            let ham_swell = 0.011 * gauss(v, 0.42, 0.28) * smoothstep(0.0, -0.90, cz);
            let rx = 0.074 * taper + 0.012 * (v * PI).sin();
            let rz = 0.078 * taper + quad_swell + ham_swell;
            let z_off = 0.008 * smoothstep(0.0, 0.55, v) - 0.004;
            let x_off = side * 0.008 * (1.0 - v);

            let seam = (gauss(cz.abs(), 0.08, 0.028) * 0.65)
                .max(gauss(v, 0.20 + 0.09 * cz, 0.010) * 0.68)
                .max(gauss(v, 0.86, 0.012) * 0.58);
            (
                Vec3::new(sx * rx + x_off, y, cz * rz + z_off),
                clamp(0.95 - 0.16 * seam, 0.40, 1.0),
                seam,
            )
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
        // Prominent patella armor shield bridging thigh & shin smoothly (no horizontal black band!)
        m.add_ellipsoid(
            Vec3::new(0.0, knee_y + 0.006, 0.036),
            Vec3::new(0.042, 0.056, 0.028),
            28,
            18,
            MAT_PORCELAIN,
            0.96,
            b_th,
            0.10,
        );

        // Sculpted shin & athletic calf gastrocnemius swell
        m.add_lathe(Vec3::ZERO, 32, 18, b_sh, MAT_TITANIUM_DARK, |t| {
            (0.040 - 0.012 * t, -0.010 - t * (SHIN_LEN - 0.010), 0.56, 0.22)
        });
        m.add_lofted_shell(52, 32, b_sh, MAT_PORCELAIN, true, true, |th, v| {
            let sx = th.sin();
            let cz = th.cos();
            let y = -0.014 - v * (SHIN_LEN - 0.036);
            let calf = gauss(v, 0.28, 0.23) * smoothstep(0.05, -0.88, cz);
            let shin_crest = gauss(sx.abs(), 0.0, 0.26) * smoothstep(0.15, 0.90, cz);
            let rx = 0.054 - 0.018 * v + 0.012 * calf;
            let rz = 0.054 - 0.018 * v + 0.026 * calf + 0.005 * shin_crest;
            let z_shift = -0.016 * calf + 0.006 * (1.0 - v);
            let seam = (gauss(cz.abs(), 0.10, 0.030) * 0.58)
                .max(gauss(v, 0.80, 0.012) * 0.56)
                .max(gauss(sx.abs(), 0.0, 0.024) * smoothstep(-0.2, -0.9, cz) * 0.48);
            (
                Vec3::new(sx * rx, y, cz * rz + z_shift),
                clamp(0.95 - 0.16 * seam, 0.38, 1.0),
                seam,
            )
        });

        // Refined ankle rotary gimbal + brushed aluminum concentric caps
        let ankle_y = -SHIN_LEN;
        m.add_disc_axis(Vec3::new(0.0, ankle_y, 0.0), Vec3::X, 0.029, 0.064, 0.006, 32, MAT_TITANIUM_DARK, 0.54, b_sh, 0.30);
        for s2 in [-1.0f32, 1.0] {
            m.add_ring_axis(
                Vec3::new(s2 * 0.033, ankle_y, 0.0),
                Vec3::new(s2, 0.0, 0.0),
                0.015,
                0.025,
                0.007,
                28,
                MAT_CHROME_SATIN,
                0.90,
                b_sh,
                0.18,
            );
        }

        // Sleek elongated athletic two-part foot (flush on Y=0.0!)
        m.add_ellipsoid(
            Vec3::new(0.0, -ANKLE_Y + 0.030, -0.018),
            Vec3::new(0.037, 0.029, 0.056),
            26,
            16,
            MAT_PORCELAIN,
            0.92,
            b_ft,
            0.14,
        );
        m.add_ellipsoid(
            Vec3::new(0.0, -ANKLE_Y + 0.021, 0.054),
            Vec3::new(0.036, 0.019, 0.044),
            22,
            12,
            MAT_TITANIUM_DARK,
            0.52,
            b_ft,
            0.30,
        );
        m.add_ellipsoid(
            Vec3::new(0.0, -ANKLE_Y + 0.022, 0.122),
            Vec3::new(0.042, 0.022, 0.078),
            28,
            16,
            MAT_PORCELAIN,
            0.94,
            b_ft,
            0.12,
        );
        // Flat matte obsidian traction sole pads flush with floor Y=0
        m.add_disc_axis(
            Vec3::new(0.0, -ANKLE_Y + 0.004, 0.044),
            Vec3::Y,
            0.036,
            0.008,
            0.002,
            24,
            MAT_GRAPHITE_MATTE,
            0.28,
            b_ft,
            0.50,
        );
        m.add_disc_axis(
            Vec3::new(0.0, -ANKLE_Y + 0.004, 0.136),
            Vec3::Y,
            0.035,
            0.008,
            0.002,
            24,
            MAT_GRAPHITE_MATTE,
            0.28,
            b_ft,
            0.50,
        );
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
