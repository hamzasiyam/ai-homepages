//! Procedural mesh builder outputting tightly packed vertex attributes for zero-copy WebGL2.
//!
//! Vertex layout (12 f32s = 48 bytes):
//!   [0..3]  position (xyz)
//!   [3..6]  normal   (xyz)
//!   [6..8]  uv       (u, v)
//!   [8]     material_id (float-encoded)
//!   [9]     ao       (0..1 cavity occlusion)
//!   [10]    bone_id  (float-encoded index into bone palette)
//!   [11]    seam     (0..1 recessed seam/grooves factor)

use crate::math::{bezier3, Vec3};

pub const STRIDE_F32: usize = 12;

/// Material identifiers decoded directly in the WebGL2 PBR fragment shader.
pub const MAT_PORCELAIN: f32 = 0.0;      // Glossy clearcoat ceramic shell plates
pub const MAT_TITANIUM_DARK: f32 = 1.0;  // Dark anodized titanium joint frames & sockets
pub const MAT_CHROME_SATIN: f32 = 2.0;   // Brushed satin silver/steel inner limbs & pistons
pub const MAT_CARBON_RIB: f32 = 3.0;     // Ribbed matte graphite/carbon neck & joint sleeves
pub const MAT_GLASS_EYE: f32 = 4.0;      // Deep optical iris / corneal lens glass
#[allow(dead_code)]
pub const MAT_IRIS_GLOW: f32 = 5.0;      // Reserved optical aperture ring slot (iris rendered procedurally in MAT_GLASS_EYE)
pub const MAT_MICRO_LIGHT: f32 = 6.0;    // Subtle hairline white telemetry slit
pub const MAT_GRAPHITE_MATTE: f32 = 7.0; // Deep matte black acoustic/fastener recesses
pub const MAT_FLOOR_CYC: f32 = 8.0;      // Lab-in-heaven matte cyclorama floor

#[derive(Default)]
pub struct Mesh {
    pub verts: Vec<f32>,
    pub indices: Vec<u32>,
}

#[allow(dead_code)]
impl Mesh {
    pub fn with_capacity(verts: usize, tris: usize) -> Self {
        Self {
            verts: Vec::with_capacity(verts * STRIDE_F32),
            indices: Vec::with_capacity(tris * 3),
        }
    }

    #[inline]
    pub fn vertex_count(&self) -> u32 {
        (self.verts.len() / STRIDE_F32) as u32
    }

    #[inline]
    pub fn push_vert(
        &mut self,
        p: Vec3,
        n: Vec3,
        u: f32,
        v: f32,
        mat: f32,
        ao: f32,
        bone: u32,
        seam: f32,
    ) -> u32 {
        let idx = self.vertex_count();
        let nn = n.norm();
        self.verts.extend_from_slice(&[
            p.x, p.y, p.z,
            nn.x, nn.y, nn.z,
            u, v,
            mat, ao, bone as f32, seam,
        ]);
        idx
    }

    #[inline]
    pub fn tri(&mut self, a: u32, b: u32, c: u32) {
        self.indices.extend_from_slice(&[a, b, c]);
    }

    #[inline]
    pub fn quad(&mut self, a: u32, b: u32, c: u32, d: u32) {
        self.indices.extend_from_slice(&[a, b, c, a, c, d]);
    }

    /// Flip triangle winding & normals if the closed/cylindrical shell faces inward relative to `center`.
    pub fn ensure_radial_outward(&mut self, v_start: u32, i_start: usize, center: Vec3) {
        let v_end = self.vertex_count();
        let mut score = 0.0f32;
        for v in v_start..v_end {
            let o = v as usize * STRIDE_F32;
            let p = Vec3::new(self.verts[o], self.verts[o + 1], self.verts[o + 2]).sub(center);
            let n = Vec3::new(self.verts[o + 3], self.verts[o + 4], self.verts[o + 5]);
            score += p.dot(n);
        }
        if score < 0.0 {
            let i_end = self.indices.len();
            let mut i = i_start;
            while i + 2 < i_end {
                self.indices.swap(i + 1, i + 2);
                i += 3;
            }
            for v in v_start..v_end {
                let o = v as usize * STRIDE_F32;
                self.verts[o + 3] = -self.verts[o + 3];
                self.verts[o + 4] = -self.verts[o + 4];
                self.verts[o + 5] = -self.verts[o + 5];
            }
        }
    }

    /// Recompute smooth vertex normals across a slice of vertices and indices added since `v_start`/`i_start`.
    pub fn recompute_normals_range(&mut self, v_start: u32, i_start: usize) {
        self.sum_face_normals(v_start, i_start);
        self.normalize_normals(v_start);
    }

    /// The same for a wrapped grid, which stores its first column twice (u = 0 and u = 1). Both
    /// copies take the faces of both sides, or the shading breaks along that column.
    pub fn recompute_wrapped_normals(&mut self, v_start: u32, i_start: usize, cols: usize) {
        self.sum_face_normals(v_start, i_start);
        let rows = (self.vertex_count() - v_start) as usize / cols;
        for j in 0..rows {
            let a = (v_start as usize + j * cols) * STRIDE_F32 + 3;
            let b = a + (cols - 1) * STRIDE_F32;
            for k in 0..3 {
                let n = self.verts[a + k] + self.verts[b + k];
                self.verts[a + k] = n;
                self.verts[b + k] = n;
            }
        }
        self.normalize_normals(v_start);
    }

    fn sum_face_normals(&mut self, v_start: u32, i_start: usize) {
        let v_end = self.vertex_count();
        for v in v_start..v_end {
            let o = v as usize * STRIDE_F32;
            self.verts[o + 3] = 0.0;
            self.verts[o + 4] = 0.0;
            self.verts[o + 5] = 0.0;
        }
        let i_end = self.indices.len();
        let mut i = i_start;
        while i + 2 < i_end {
            let ia = self.indices[i] as usize * STRIDE_F32;
            let ib = self.indices[i + 1] as usize * STRIDE_F32;
            let ic = self.indices[i + 2] as usize * STRIDE_F32;
            let pa = Vec3::new(self.verts[ia], self.verts[ia + 1], self.verts[ia + 2]);
            let pb = Vec3::new(self.verts[ib], self.verts[ib + 1], self.verts[ib + 2]);
            let pc = Vec3::new(self.verts[ic], self.verts[ic + 1], self.verts[ic + 2]);
            let n = pb.sub(pa).cross(pc.sub(pa));
            for off in [ia, ib, ic] {
                self.verts[off + 3] += n.x;
                self.verts[off + 4] += n.y;
                self.verts[off + 5] += n.z;
            }
            i += 3;
        }
    }

    fn normalize_normals(&mut self, v_start: u32) {
        for v in v_start..self.vertex_count() {
            let o = v as usize * STRIDE_F32;
            let n = Vec3::new(self.verts[o + 3], self.verts[o + 4], self.verts[o + 5]);
            let l = n.len();
            if l > 1e-7 {
                self.verts[o + 3] = n.x / l;
                self.verts[o + 4] = n.y / l;
                self.verts[o + 5] = n.z / l;
            } else {
                self.verts[o + 4] = 1.0;
            }
        }
    }

    /// Add a parametric grid surface `(u in 0..nu, v in 0..nv)` with automatic smooth normals.
    pub fn add_grid<F>(&mut self, nu: usize, nv: usize, wrap_u: bool, mut f: F)
    where
        F: FnMut(f32, f32) -> (Vec3, f32, f32, f32), // -> (pos, mat, ao, seam)
    {
        let v_start = self.vertex_count();
        let i_start = self.indices.len();
        let cols = if wrap_u { nu + 1 } else { nu };
        for j in 0..nv {
            let v = j as f32 / (nv - 1).max(1) as f32;
            for i in 0..cols {
                let u = if wrap_u {
                    i as f32 / nu as f32
                } else {
                    i as f32 / (nu - 1).max(1) as f32
                };
                let (p, mat, ao, seam) = f(u, v);
                self.push_vert(p, Vec3::Y, u, v, mat, ao, 0, seam);
            }
        }
        for j in 0..nv - 1 {
            for i in 0..cols - 1 {
                let a = v_start + (j * cols + i) as u32;
                let b = a + 1;
                let c = a + cols as u32 + 1;
                let d = a + cols as u32;
                self.quad(a, b, c, d);
            }
        }
        self.recompute_normals_range(v_start, i_start);
    }

    /// Stamp `bone` onto all vertices created from `v_start` onward.
    pub fn tag_bone(&mut self, v_start: u32, bone: u32) {
        let bf = bone as f32;
        let v_end = self.vertex_count();
        for v in v_start..v_end {
            self.verts[v as usize * STRIDE_F32 + 10] = bf;
        }
    }

    /// Add a surface of revolution around the Y axis centered at `center`.
    pub fn add_lathe<F>(
        &mut self,
        center: Vec3,
        seg_u: usize,
        seg_v: usize,
        bone: u32,
        mat: f32,
        mut profile: F,
    ) where
        F: FnMut(f32) -> (f32, f32, f32, f32), // t -> (radius, y_offset, ao, seam)
    {
        let v_start = self.vertex_count();
        let i_start = self.indices.len();
        let cols = seg_u + 1;
        for j in 0..seg_v {
            let t = j as f32 / (seg_v - 1).max(1) as f32;
            let (r, y, ao, seam) = profile(t);
            for i in 0..cols {
                let u = i as f32 / seg_u as f32;
                let ang = u * std::f32::consts::TAU;
                let p = Vec3::new(center.x + r * ang.cos(), center.y + y, center.z + r * ang.sin());
                self.push_vert(p, Vec3::Y, u, t, mat, ao, bone, seam);
            }
        }
        for j in 0..seg_v - 1 {
            for i in 0..seg_u {
                let a = v_start + (j * cols + i) as u32;
                let b = a + 1;
                let c = a + cols as u32 + 1;
                let d = a + cols as u32;
                self.quad(a, b, c, d);
            }
        }
        self.recompute_wrapped_normals(v_start, i_start, cols);
        self.ensure_radial_outward(v_start, i_start, center);
    }

    /// Add a closed cylinder/disc aligned along an arbitrary axis with flat end caps and optional bevel.
    pub fn add_disc_axis(
        &mut self,
        center: Vec3,
        axis: Vec3,
        radius: f32,
        thickness: f32,
        bevel: f32,
        segs: usize,
        mat: f32,
        ao: f32,
        bone: u32,
        seam: f32,
    ) {
        let up = axis.norm();
        let ref_v = if up.y.abs() < 0.9 { Vec3::Y } else { Vec3::Z };
        let right = up.cross(ref_v).norm();
        let fwd = right.cross(up).norm();
        let half = thickness * 0.5;
        let b = bevel.min(half * 0.48).min(radius * 0.35);

        let rings = [
            (0.0, -half, ao * 0.85, seam),
            (radius - b, -half, ao * 0.92, seam),
            (radius, -half + b, ao, seam * 0.4),
            (radius, half - b, ao, seam * 0.4),
            (radius - b, half, ao * 0.95, seam),
            (0.0, half, ao, seam),
        ];

        let cols = segs + 1;
        // Split hard rings for crisp machined edges.
        for pair in rings.windows(2) {
            let (r0, h0, ao0, s0) = pair[0];
            let (r1, h1, ao1, s1) = pair[1];
            let dr = r1 - r0;
            let dh = h1 - h0;
            let slope_len = (dr * dr + dh * dh).sqrt().max(1e-6);
            let nr = dh / slope_len;
            let nh = -dr / slope_len;
            let base = self.vertex_count();
            for i in 0..cols {
                let u = i as f32 / segs as f32;
                let a = u * std::f32::consts::TAU;
                let radial = right.scale(a.cos()).add(fwd.scale(a.sin()));
                let n = radial.scale(nr).add(up.scale(nh)).norm();
                let p0 = center.add(up.scale(h0)).add(radial.scale(r0));
                let p1 = center.add(up.scale(h1)).add(radial.scale(r1));
                self.push_vert(p0, n, u, 0.0, mat, ao0, bone, s0);
                self.push_vert(p1, n, u, 1.0, mat, ao1, bone, s1);
            }
            for i in 0..segs {
                let a = base + (i * 2) as u32;
                // CCW seen from outside (normal = d/dh x d/dtheta); the reverse order was culled.
                self.quad(a, a + 1, a + 3, a + 2);
            }
        }
    }

    /// Add an annular machined ring (hollow rotary bearing / bezel / ear hub ring).
    pub fn add_ring_axis(
        &mut self,
        center: Vec3,
        axis: Vec3,
        r_inner: f32,
        r_outer: f32,
        thickness: f32,
        segs: usize,
        mat: f32,
        ao: f32,
        bone: u32,
        seam: f32,
    ) {
        let up = axis.norm();
        let ref_v = if up.y.abs() < 0.9 { Vec3::Y } else { Vec3::Z };
        let right = up.cross(ref_v).norm();
        let fwd = right.cross(up).norm();
        let h = thickness * 0.5;
        let profile = [
            (r_inner, -h, ao * 0.72),
            (r_outer, -h, ao * 0.88),
            (r_outer, h, ao),
            (r_inner, h, ao * 0.78),
            (r_inner, -h, ao * 0.72),
        ];
        let cols = segs + 1;
        for pair in profile.windows(2) {
            let (r0, h0, a0) = pair[0];
            let (r1, h1, a1) = pair[1];
            let dr = r1 - r0;
            let dh = h1 - h0;
            let l = (dr * dr + dh * dh).sqrt().max(1e-6);
            let nr = dh / l;
            let nh = -dr / l;
            let base = self.vertex_count();
            for i in 0..cols {
                let u = i as f32 / segs as f32;
                let ang = u * std::f32::consts::TAU;
                let rad = right.scale(ang.cos()).add(fwd.scale(ang.sin()));
                let n = rad.scale(nr).add(up.scale(nh)).norm();
                let p0 = center.add(up.scale(h0)).add(rad.scale(r0));
                let p1 = center.add(up.scale(h1)).add(rad.scale(r1));
                self.push_vert(p0, n, u, 0.0, mat, a0, bone, seam);
                self.push_vert(p1, n, u, 1.0, mat, a1, bone, seam);
            }
            for i in 0..segs {
                let a = base + (i * 2) as u32;
                // CCW seen from outside (normal = d/dh x d/dtheta); the reverse order was culled.
                self.quad(a, a + 1, a + 3, a + 2);
            }
        }
    }

    /// Add a smooth UV ellipsoid transformed by scale vector `(rx, ry, rz)`.
    pub fn add_ellipsoid(
        &mut self,
        center: Vec3,
        radii: Vec3,
        seg_u: usize,
        seg_v: usize,
        mat: f32,
        ao: f32,
        bone: u32,
        seam: f32,
    ) {
        let base = self.vertex_count();
        let cols = seg_u + 1;
        for j in 0..=seg_v {
            let v = j as f32 / seg_v as f32;
            let phi = v * std::f32::consts::PI;
            let sp = phi.sin();
            let cp = phi.cos();
            for i in 0..cols {
                let u = i as f32 / seg_u as f32;
                let th = u * std::f32::consts::TAU;
                let nx = sp * th.cos();
                let ny = cp;
                let nz = sp * th.sin();
                let p = Vec3::new(
                    center.x + nx * radii.x,
                    center.y + ny * radii.y,
                    center.z + nz * radii.z,
                );
                let n = Vec3::new(nx / radii.x, ny / radii.y, nz / radii.z).norm();
                self.push_vert(p, n, u, v, mat, ao, bone, seam);
            }
        }
        for j in 0..seg_v {
            for i in 0..seg_u {
                let a = base + (j * cols + i) as u32;
                let b = a + 1;
                let c = a + cols as u32 + 1;
                let d = a + cols as u32;
                self.quad(a, b, c, d);
            }
        }
    }

    /// Add a rounded capsule tube connecting `a -> b`.
    pub fn add_capsule(
        &mut self,
        a: Vec3,
        b: Vec3,
        r0: f32,
        r1: f32,
        segs: usize,
        rings: usize,
        mat: f32,
        ao: f32,
        bone: u32,
        seam: f32,
    ) {
        let diff = b.sub(a);
        let len = diff.len().max(1e-5);
        let up = diff.scale(1.0 / len);
        let ref_v = if up.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
        let right = up.cross(ref_v).norm();
        let fwd = right.cross(up).norm();
        let base = self.vertex_count();
        let i_start = self.indices.len();
        let cols = segs + 1;
        for j in 0..=rings {
            let v = j as f32 / rings as f32;
            let (pos_c, r) = if v < 0.15 {
                let t = v / 0.15;
                let ang = t * std::f32::consts::FRAC_PI_2;
                (a.sub(up.scale(r0 * ang.cos() * 0.65)), r0 * ang.sin())
            } else if v > 0.85 {
                let t = (1.0 - v) / 0.15;
                let ang = t * std::f32::consts::FRAC_PI_2;
                (b.add(up.scale(r1 * ang.cos() * 0.65)), r1 * ang.sin())
            } else {
                let t = (v - 0.15) / 0.70;
                (a.lerp(b, t), r0 + (r1 - r0) * t)
            };
            for i in 0..cols {
                let u = i as f32 / segs as f32;
                let ang = u * std::f32::consts::TAU;
                let rad = right.scale(ang.cos()).add(fwd.scale(ang.sin()));
                self.push_vert(pos_c.add(rad.scale(r)), Vec3::Y, u, v, mat, ao, bone, seam);
            }
        }
        for j in 0..rings {
            for i in 0..segs {
                let aa = base + (j * cols + i) as u32;
                let bb = aa + 1;
                let cc = aa + cols as u32 + 1;
                let dd = aa + cols as u32;
                self.quad(aa, bb, cc, dd);
            }
        }
        self.recompute_wrapped_normals(base, i_start, cols);
        self.ensure_radial_outward(base, i_start, a.lerp(b, 0.5));
    }

    /// Add a flexible ribbed or smooth braided tube along a cubic Bezier path.
    pub fn add_bezier_tube(
        &mut self,
        p0: Vec3,
        p1: Vec3,
        p2: Vec3,
        p3: Vec3,
        radius: f32,
        rib_amp: f32,
        rib_freq: f32,
        steps: usize,
        segs: usize,
        mat: f32,
        ao: f32,
        bone: u32,
    ) {
        let base = self.vertex_count();
        let i_start = self.indices.len();
        let cols = segs + 1;
        for j in 0..=steps {
            let t = j as f32 / steps as f32;
            let c = bezier3(p0, p1, p2, p3, t);
            let c_prev = bezier3(p0, p1, p2, p3, (t - 0.01).max(0.0));
            let c_next = bezier3(p0, p1, p2, p3, (t + 0.01).min(1.0));
            let tang = c_next.sub(c_prev).norm();
            let ref_v = if tang.x.abs() < 0.85 { Vec3::X } else { Vec3::Z };
            let right = tang.cross(ref_v).norm();
            let fwd = right.cross(tang).norm();
            let wave = (t * rib_freq * std::f32::consts::TAU).sin();
            let r = radius * (1.0 + rib_amp * wave);
            let seam = if rib_amp > 0.0 { (0.5 - 0.5 * wave).powf(2.0) * 0.55 } else { 0.0 };
            for i in 0..cols {
                let u = i as f32 / segs as f32;
                let a = u * std::f32::consts::TAU;
                let p = c.add(right.scale(r * a.cos())).add(fwd.scale(r * a.sin()));
                self.push_vert(p, Vec3::Y, u, t, mat, ao * (1.0 - seam * 0.35), bone, seam);
            }
        }
        for j in 0..steps {
            for i in 0..segs {
                let aa = base + (j * cols + i) as u32;
                let bb = aa + 1;
                let cc = aa + cols as u32 + 1;
                let dd = aa + cols as u32;
                // (right, tangent, fwd) is right-handed, so d/dt x d/dangle points outward.
                self.quad(aa, dd, cc, bb);
            }
        }
        self.recompute_wrapped_normals(base, i_start, cols);
    }

    /// Add a unit cylindrical segment (`y in [0, 1]`, `r = 1`) for dynamic bone-aligned pistons/rods.
    pub fn add_unit_rod(&mut self, segs: usize, mat: f32, ao: f32, bone: u32, collar: bool) {
        let base = self.vertex_count();
        let i_start = self.indices.len();
        let rings: &[(f32, f32, f32)] = if collar {
            &[
                (0.0, 0.0, 0.0),
                (0.0, 1.28, 0.1),
                (0.12, 1.28, 0.15),
                (0.15, 1.0, 0.0),
                (0.85, 1.0, 0.0),
                (0.88, 1.28, 0.15),
                (1.0, 1.28, 0.1),
                (1.0, 0.0, 0.0),
            ]
        } else {
            &[(0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 1.0, 0.0), (1.0, 0.0, 0.0)]
        };
        let cols = segs + 1;
        for &(y, r, s) in rings {
            for i in 0..cols {
                let u = i as f32 / segs as f32;
                let a = u * std::f32::consts::TAU;
                self.push_vert(Vec3::new(a.cos() * r, y, a.sin() * r), Vec3::Y, u, y, mat, ao, bone, s);
            }
        }
        for j in 0..rings.len() - 1 {
            for i in 0..segs {
                let aa = base + (j * cols + i) as u32;
                let bb = aa + 1;
                let cc = aa + cols as u32 + 1;
                let dd = aa + cols as u32;
                self.quad(aa, bb, cc, dd);
            }
        }
        self.recompute_wrapped_normals(base, i_start, cols);
        self.ensure_radial_outward(base, i_start, Vec3::new(0.0, 0.5, 0.0));
    }

    /// Add an organic contoured armor shell using a closure mapping `(theta_u, height_v) -> (r, y, dz_shift, ao, seam)`.
    pub fn add_lofted_shell<F>(
        &mut self,
        seg_u: usize,
        seg_v: usize,
        bone: u32,
        mat: f32,
        cap_bottom: bool,
        cap_top: bool,
        mut shape: F,
    ) where
        F: FnMut(f32, f32) -> (Vec3, f32, f32), // (theta in 0..TAU, v in 0..1) -> (pos, ao, seam)
    {
        let base = self.vertex_count();
        let i_start = self.indices.len();
        let cols = seg_u + 1;
        for j in 0..=seg_v {
            let v = j as f32 / seg_v as f32;
            for i in 0..cols {
                let u = i as f32 / seg_u as f32;
                let th = u * std::f32::consts::TAU;
                let (p, ao, seam) = shape(th, v);
                self.push_vert(p, Vec3::Y, u, v, mat, ao, bone, seam);
            }
        }
        for j in 0..seg_v {
            for i in 0..seg_u {
                let a = base + (j * cols + i) as u32;
                let b = a + 1;
                let c = a + cols as u32 + 1;
                let d = a + cols as u32;
                self.quad(a, b, c, d);
            }
        }
        // Cap fans sit at the end ring's own centroid (shells lofted along x or placed off-axis
        // used to fan back to x = 0) and wind like the walls, so the final outward flip keeps
        // them visible (they used to come out reversed and were culled: see-through ends).
        let ring_centroid = |this: &Self, row: u32| {
            let mut c = Vec3::ZERO;
            for i in 0..seg_u {
                let o = (row + i as u32) as usize * STRIDE_F32;
                c = c.add(Vec3::new(this.verts[o], this.verts[o + 1], this.verts[o + 2]));
            }
            c.scale(1.0 / seg_u as f32)
        };
        if cap_bottom {
            let c = ring_centroid(self, base);
            let c_idx = self.push_vert(c, Vec3::new(0.0, -1.0, 0.0), 0.5, 0.0, mat, 0.55, bone, 0.4);
            for i in 0..seg_u {
                let a = base + i as u32;
                self.tri(c_idx, a + 1, a);
            }
        }
        if cap_top {
            let row = base + (seg_v * cols) as u32;
            let c = ring_centroid(self, row);
            let c_idx = self.push_vert(c, Vec3::new(0.0, 1.0, 0.0), 0.5, 1.0, mat, 0.9, bone, 0.25);
            for i in 0..seg_u {
                let a = row + i as u32;
                self.tri(c_idx, a, a + 1);
            }
        }
        self.recompute_wrapped_normals(base, i_start, cols);
        // Compute geometric centroid to guarantee outward winding regardless of +Y/-Y sweep
        let v_end = self.vertex_count();
        let mut cen = Vec3::ZERO;
        let cnt = (v_end - base).max(1) as f32;
        for v in base..v_end {
            let o = v as usize * STRIDE_F32;
            cen = cen.add(Vec3::new(self.verts[o], self.verts[o + 1], self.verts[o + 2]));
        }
        self.ensure_radial_outward(base, i_start, cen.scale(1.0 / cnt));
    }

    /// Add a recessed curved porcelain panel plate floating slightly above a dark inner chassis,
    /// with crisp beveled edges so seams catch studio highlights cleanly.
    pub fn add_beveled_shell_patch<F>(
        &mut self,
        seg_u: usize,
        seg_v: usize,
        thickness: f32,
        bone: u32,
        mat: f32,
        mut surf: F,
    ) where
        F: FnMut(f32, f32) -> (Vec3, f32, f32), // (u in 0..1, v in 0..1) -> (outer_pos, ao, seam)
    {
        let base = self.vertex_count();
        let i_start = self.indices.len();
        let cols = seg_u + 1;
        let rows = seg_v + 1;

        // Outer face
        for j in 0..rows {
            let v = j as f32 / seg_v as f32;
            for i in 0..cols {
                let u = i as f32 / seg_u as f32;
                let (p, ao, seam) = surf(u, v);
                self.push_vert(p, Vec3::Y, u, v, mat, ao, bone, seam);
            }
        }
        for j in 0..seg_v {
            for i in 0..seg_u {
                let a = base + (j * cols + i) as u32;
                self.quad(a, a + 1, a + cols as u32 + 1, a + cols as u32);
            }
        }
        self.recompute_normals_range(base, i_start);

        // Compute inward bevel rim from smoothed outer normals.
        let mut inner_pts = Vec::with_capacity(cols * rows);
        for k in 0..(cols * rows) {
            let o = (base as usize + k) * STRIDE_F32;
            let p = Vec3::new(self.verts[o], self.verts[o + 1], self.verts[o + 2]);
            let n = Vec3::new(self.verts[o + 3], self.verts[o + 4], self.verts[o + 5]);
            inner_pts.push((p.sub(n.scale(thickness)), n));
        }

        let rim = |this: &mut Self, idx_list: Vec<usize>| {
            let rim_start = this.vertex_count();
            for &k in &idx_list {
                let o = (base as usize + k) * STRIDE_F32;
                let p_out = Vec3::new(this.verts[o], this.verts[o + 1], this.verts[o + 2]);
                let (p_in, n_out) = inner_pts[k];
                this.push_vert(p_out, n_out, 0.0, 0.0, mat, 0.72, bone, 0.55);
                this.push_vert(p_in, n_out, 0.0, 1.0, MAT_TITANIUM_DARK, 0.25, bone, 0.9);
            }
            let rim_i = this.indices.len();
            for i in 0..idx_list.len().saturating_sub(1) {
                let a = rim_start + (i * 2) as u32;
                this.quad(a, a + 1, a + 3, a + 2);
            }
            // Skirt faces outward from the plate edge; opposite +-n per row would interpolate to zero.
            this.recompute_normals_range(rim_start, rim_i);
        };

        // Four perimeter skirts
        rim(self, (0..cols).collect());
        rim(self, (0..rows).map(|j| j * cols + seg_u).collect());
        rim(self, (0..cols).rev().map(|i| seg_v * cols + i).collect());
        rim(self, (0..rows).rev().map(|j| j * cols).collect());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// (triangles whose CCW winding disagrees with their vertex normals, triangle count, signed
    /// volume seen from `o`). Back-face culling keeps CCW faces only, so either a disagreement or
    /// a negative volume means the primitive renders inside out (only its far inner walls show).
    fn winding(m: &Mesh, o: Vec3) -> (usize, usize, f32) {
        let f = |i: u32, k: usize| {
            let b = i as usize * STRIDE_F32 + k;
            Vec3::new(m.verts[b], m.verts[b + 1], m.verts[b + 2])
        };
        let (mut bad, mut total, mut vol) = (0, 0, 0.0);
        for t in m.indices.chunks_exact(3) {
            let (a, b, c) = (f(t[0], 0).sub(o), f(t[1], 0).sub(o), f(t[2], 0).sub(o));
            vol += a.dot(b.cross(c)) / 6.0;
            let w = b.sub(a).cross(c.sub(a));
            if w.len() < 1e-12 {
                continue; // degenerate pole triangle
            }
            total += 1;
            if w.dot(f(t[0], 3).add(f(t[1], 3)).add(f(t[2], 3))) < 0.0 {
                bad += 1;
            }
        }
        (bad, total, vol)
    }

    #[test]
    fn primitive_winding_faces_outward() {
        let c = Vec3::new(0.1, 0.2, 0.3);
        let mid = c.add(Vec3::new(0.0, 0.05, 0.0)); // on the axis of the open lathe and tube
        let builders: [(&str, Vec3, fn(&mut Mesh, Vec3)); 7] = [
            ("disc", c, |m, c| m.add_disc_axis(c, Vec3::new(0.3, 1.0, 0.2), 0.05, 0.02, 0.004, 24, 0.0, 1.0, 0, 0.0)),
            ("ring", c, |m, c| m.add_ring_axis(c, Vec3::X, 0.03, 0.05, 0.02, 24, 0.0, 1.0, 0, 0.0)),
            ("ellipsoid", c, |m, c| m.add_ellipsoid(c, Vec3::new(0.02, 0.03, 0.04), 16, 12, 0.0, 1.0, 0, 0.0)),
            ("capsule", c, |m, c| m.add_capsule(c, c.add(Vec3::new(0.0, -0.1, 0.02)), 0.02, 0.015, 16, 12, 0.0, 1.0, 0, 0.0)),
            ("lathe", mid, |m, c| m.add_lathe(c, 16, 8, 0, 0.0, |t| (0.03 + 0.01 * t, t * 0.1, 1.0, 0.0))),
            ("rod", c, |m, _| m.add_unit_rod(16, 0.0, 1.0, 0, true)),
            ("tube", mid, |m, c| {
                let p = |k: f32| c.add(Vec3::new(0.0, 0.1 * k, 0.0));
                m.add_bezier_tube(p(0.0), p(1.0 / 3.0), p(2.0 / 3.0), p(1.0), 0.01, 0.0, 0.0, 8, 12, 0.0, 1.0, 0)
            }),
        ];
        let mut report = Vec::new();
        for (name, o, build) in builders {
            let mut m = Mesh::default();
            build(&mut m, c);
            let (bad, total, vol) = winding(&m, o);
            if total == 0 || bad > 0 || vol <= 0.0 {
                report.push(format!("{name}: {bad} of {total} triangles disagree with normals, volume {vol:e}"));
            }
        }
        assert!(report.is_empty(), "{}", report.join("; "));
    }

    #[test]
    fn capped_lofted_shell_is_closed_and_outward() {
        // Elliptic tube (semi-axes 10 x 20 mm, 100 mm long) lofted along +x and -x, off the y axis
        // like the clavicle plates. Reversed caps would subtract their cones: about a third of V.
        let exact = std::f32::consts::PI * 0.01 * 0.02 * 0.1 * (24.0 / std::f32::consts::TAU) * (std::f32::consts::TAU / 24.0).sin();
        for dir in [1.0f32, -1.0] {
            let mut m = Mesh::default();
            m.add_lofted_shell(24, 16, 0, 0.0, true, true, |th, v| {
                (Vec3::new(0.05 + dir * 0.1 * v, 0.2 + 0.01 * th.sin(), 0.02 * th.cos()), 1.0, 0.0)
            });
            let (bad, _, vol) = winding(&m, Vec3::new(0.05 + dir * 0.05, 0.2, 0.0));
            assert!(bad == 0 && (vol - exact).abs() < 0.01 * exact, "dir {dir}: volume {vol:e}, expected {exact:e}");
        }
    }

    /// theta = 0 is the front of the figure, so an unwelded wrap column draws a crease down it.
    #[test]
    fn lofted_shell_is_smooth_across_the_wrap() {
        let mut m = Mesh::default();
        m.add_lofted_shell(24, 4, 0, 0.0, true, true, |th, v| (Vec3::new(th.sin(), -v, th.cos()), 1.0, 0.0));
        for row in 1..4 {
            for col in [0, 24] {
                let o = (row * 25 + col) * STRIDE_F32;
                let n = &m.verts[o + 3..o + 6];
                assert!(n[2] > 0.9999, "row {row} column {col} normal leans off the front: {n:?}");
            }
        }
    }

    /// Where a shell closes to a point, one copy of the wrap column touches only empty triangles.
    /// Its placeholder normal must not reach the copy that is drawn.
    #[test]
    fn wrapped_shells_keep_their_normals_at_the_poles() {
        for dir in [-1.0f32, 1.0] {
            let mut m = Mesh::default();
            m.add_lofted_shell(24, 12, 0, 0.0, false, false, |th, v| {
                let (r, y) = (v * std::f32::consts::PI).sin_cos();
                (Vec3::new(r * th.sin(), dir * y, r * th.cos()), 1.0, 0.0)
            });
            m.add_lathe(Vec3::ZERO, 24, 13, 0, 0.0, |t| {
                let (r, y) = (t * std::f32::consts::PI).sin_cos();
                (r, dir * y, 1.0, 0.0)
            });
            let at = |i: u32, o: usize| {
                let k = i as usize * STRIDE_F32 + o;
                Vec3::new(m.verts[k], m.verts[k + 1], m.verts[k + 2])
            };
            for t in m.indices.chunks_exact(3) {
                let face = at(t[1], 0).sub(at(t[0], 0)).cross(at(t[2], 0).sub(at(t[0], 0)));
                if face.len() < 1e-4 {
                    continue;
                }
                for &i in t {
                    let lean = at(i, 3).dot(face.norm());
                    assert!(lean > 0.9, "dir {dir}: normal at {:?} leans {lean} off its face", at(i, 0));
                }
            }
        }
    }
}
