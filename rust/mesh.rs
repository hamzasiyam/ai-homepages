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

use crate::math::{clamp, smoothstep, Mat4, Vec3};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

pub const STRIDE_F32: usize = 12;

/// Material identifiers decoded directly in the WebGL2 PBR fragment shader.
pub const MAT_PORCELAIN: f32 = 0.0; // Glossy white shell plates
pub const MAT_STEEL: f32 = 1.0; // Polished steel of the shoulder joints and trims
pub const MAT_CAP: f32 = 2.0; // White shoulder caps; the shader engraves four lines along uv.y
pub const MAT_FABRIC: f32 = 3.0; // Matte black sleeve of the neck, waist, and ankles
pub const MAT_VISOR: f32 = 4.0; // Black glass face; the shader draws the lines of light in its edge
pub const MAT_GLOSS_BLACK: f32 = 5.0; // Polished black joints, hips, and hands
pub const MAT_GRAPHITE_MATTE: f32 = 7.0; // Matte black cores, soles, and palms
pub const MAT_FLOOR_CYC: f32 = 8.0; // Lab-in-heaven matte cyclorama floor

/// One sample of a shell surface.
pub struct Skin {
    pub p: Vec3,
    pub n: Vec3,
    pub ao: f32,
    pub seam: f32,
}

/// Samples along one edge of a shell: position, outward normal, direction off the shell.
pub type Edge = Vec<(Vec3, Vec3, Vec3)>;

/// Capsule that stands in for a body part when `Mesh::occlude` shades its neighbours, in bone space.
pub struct Blocker {
    pub bone: u32,
    pub a: Vec3,
    pub b: Vec3,
    pub r: f32,
}

#[derive(Default)]
pub struct Mesh {
    pub verts: Vec<f32>,
    pub indices: Vec<u32>,
}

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

    /// Smooth vertex normals for a wrapped grid added since `v_start`/`i_start`. The grid stores its
    /// first column twice (u = 0 and u = 1). Both copies take the faces of both sides, or the shading
    /// breaks along that column.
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
                let ang = u * TAU;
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
                let a = u * TAU;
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
            let phi = v * PI;
            let sp = phi.sin();
            let cp = phi.cos();
            for i in 0..cols {
                let u = i as f32 / seg_u as f32;
                let th = u * TAU;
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

    /// Add a closed or open tube of rings: `shape(theta, v)` returns position, ambient occlusion, seam.
    pub fn add_lofted_shell<F>(
        &mut self,
        seg_u: usize,
        seg_v: usize,
        bone: u32,
        mat: f32,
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
                let th = u * TAU;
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

    /// Push a grid of `cols` x n samples and wind it to match its normals, so mirrored sides and
    /// either sweep direction need no special case.
    pub fn push_grid(&mut self, cols: usize, bone: u32, mat: f32, g: &[Skin]) {
        let base = self.vertex_count();
        let rows = g.len() / cols;
        for (k, s) in g.iter().enumerate() {
            let (u, v) = ((k % cols) as f32 / (cols - 1) as f32, (k / cols) as f32 / (rows - 1) as f32);
            self.push_vert(s.p, s.n, u, v, mat, s.ao, bone, s.seam);
        }
        let cells = || (0..rows - 1).flat_map(move |j| (0..cols - 1).map(move |i| j * cols + i));
        let vote: f32 = cells()
            .map(|k| g[k + 1].p.sub(g[k].p).cross(g[k + cols].p.sub(g[k].p)).dot(g[k].n))
            .sum();
        for k in cells() {
            let (a, b, c, d) = (k as u32, (k + 1) as u32, (k + cols + 1) as u32, (k + cols) as u32);
            if vote > 0.0 {
                self.quad(base + a, base + b, base + c, base + d);
            } else {
                self.quad(base + a, base + d, base + c, base + b);
            }
        }
    }

    /// Shell whose samples bring exact normals, so patches that meet along an edge shade as one
    /// surface. The normals of `f(u, v)` may all share the wrong sign: they are turned away from
    /// `inside`. Returns the edges at v = 0 and v = 1 for `add_rim`.
    pub fn add_skin<F>(&mut self, seg_u: usize, seg_v: usize, bone: u32, mat: f32, inside: Vec3, f: F) -> (Edge, Edge)
    where
        F: Fn(f32, f32) -> Skin,
    {
        let cols = seg_u + 1;
        let mut g: Vec<Skin> = (0..=seg_v)
            .flat_map(|j| (0..cols).map(move |i| (i as f32 / seg_u as f32, j as f32 / seg_v as f32)))
            .map(|(u, v)| f(u, v))
            .collect();
        if g.iter().map(|s| s.n.dot(s.p.sub(inside).norm())).sum::<f32>() < 0.0 {
            for s in &mut g {
                s.n = s.n.scale(-1.0);
            }
        }
        self.push_grid(cols, bone, mat, &g);
        let edge = |row: usize, next: usize| -> Edge {
            (0..cols)
                .map(|i| {
                    let (e, q) = (&g[row * cols + i], &g[next * cols + i]);
                    let d = e.p.sub(q.p);
                    (e.p, e.n, d.sub(e.n.scale(d.dot(e.n))).norm())
                })
                .collect()
        };
        (edge(0, 1), edge(seg_v, seg_v - 1))
    }

    /// Rolled plate edge: a quarter round of radius `r` off the shell, then a skirt `depth` deep
    /// toward the frame. It gives a panel gap its highlight and its dark wall.
    pub fn add_rim(&mut self, edge: &[(Vec3, Vec3, Vec3)], bone: u32, mat: f32, r: f32, depth: f32) {
        const ROLL: usize = 3;
        let mut g = Vec::with_capacity(edge.len() * (ROLL + 2));
        for k in 0..=ROLL + 1 {
            let a = k.min(ROLL) as f32 / ROLL as f32 * FRAC_PI_2;
            let (sin, cos) = a.sin_cos();
            let sink = r * (1.0 - cos) + if k > ROLL { depth } else { 0.0 };
            let ao = if k > ROLL { 0.08 } else { 1.0 - 0.70 * sin * sin };
            // The far half of the roll belongs to the gap: dark, so the line holds at a distance. A matte
            // black roll is all gap: it is a pixel wide, and a highlight on it breaks up into dots.
            let seam = if mat == MAT_GRAPHITE_MATTE { 1.0 } else { smoothstep(0.45, 1.0, a / FRAC_PI_2) };
            for &(p, n, o) in edge {
                g.push(Skin {
                    p: p.add(o.scale(r * sin)).sub(n.scale(sink)),
                    n: n.scale(cos).add(o.scale(sin)),
                    ao,
                    seam,
                });
            }
        }
        self.push_grid(edge.len(), bone, mat, &g);
    }

    /// Cut steel along an edge: flat bands between the folds `prof`, each so far off the shell and so far in
    /// toward the frame. A flat band mirrors one part of the hall at a time, so it flashes when it turns.
    pub fn add_facets(&mut self, edge: &[(Vec3, Vec3, Vec3)], bone: u32, prof: &[(f32, f32)]) {
        for w in prof.windows(2) {
            let (run, drop) = (w[1].0 - w[0].0, w[1].1 - w[0].1);
            let l = run.hypot(drop);
            let mut g = Vec::with_capacity(2 * edge.len());
            for &(off, sink) in w {
                // Deep walls belong to the gap.
                let ao = 1.0 - 0.95 * smoothstep(0.003, 0.008, sink);
                g.extend(edge.iter().map(|&(p, n, o)| Skin {
                    p: p.add(o.scale(off)).sub(n.scale(sink)),
                    n: n.scale(run / l).add(o.scale(drop / l)),
                    ao,
                    seam: 0.0,
                }));
            }
            self.push_grid(edge.len(), bone, MAT_STEEL, &g);
        }
    }

    /// Adds the mirror image in x of all that came after the vertex `v0` and the index `i0`, on the bones that `bone` names.
    pub fn mirror(&mut self, v0: u32, i0: usize, bone: impl Fn(u32) -> u32) {
        let shift = self.vertex_count() - v0;
        for k in v0 as usize..(v0 + shift) as usize {
            let mut v: [f32; STRIDE_F32] = self.verts[k * STRIDE_F32..(k + 1) * STRIDE_F32].try_into().unwrap();
            (v[0], v[3], v[10]) = (-v[0], -v[3], bone(v[10] as u32) as f32);
            self.verts.extend_from_slice(&v);
        }
        for k in (i0..self.indices.len()).step_by(3) {
            let [a, b, c] = [0, 1, 2].map(|n| self.indices[k + n] + shift);
            self.indices.extend_from_slice(&[a, c, b]);
        }
    }

    /// Bakes how much of its open sky each vertex loses to other body parts into the ambient
    /// occlusion channel. `bones` is the rest pose; a part never shades itself.
    pub fn occlude(&mut self, bones: &[Mat4], blockers: &[Blocker], part: impl Fn(u32) -> u32) {
        let caps: Vec<(Vec3, Vec3, f32, u32)> = blockers
            .iter()
            .map(|k| {
                let m = bones[k.bone as usize];
                (m.transform_point(k.a), m.transform_point(k.b), k.r, part(k.bone))
            })
            .collect();
        for v in self.verts.chunks_exact_mut(STRIDE_F32) {
            if v[8] == MAT_FLOOR_CYC {
                continue;
            }
            let own = part(v[10] as u32);
            let (m, l) = (bones[v[10] as usize], Vec3::new(v[0], v[1], v[2]));
            let p = m.transform_point(l);
            let n = m.transform_point(l.add(Vec3::new(v[3], v[4], v[5]))).sub(p).norm();
            let mut open = 1.0;
            for &(a, b, r, _) in caps.iter().filter(|c| c.3 != own) {
                let ab = b.sub(a);
                let h = clamp(p.sub(a).dot(ab) / ab.len_sq().max(1e-9), 0.0, 1.0);
                let d = a.add(ab.scale(h)).sub(p);
                let l = d.len().max(r);
                let c = n.dot(d) / l;
                // View factor of a cylinder, with its length and the horizon faded in smoothly.
                let half = 0.5 * ab.len() + r;
                let f = 0.5 * (c + (c * c + 0.04).sqrt()) * (r / l) * half / (half * half + l * l).sqrt();
                open *= 1.0 - clamp(f, 0.0, 0.92);
            }
            // White neighbours light each other, so even a touching pair keeps a third.
            v[9] *= 0.32 + 0.68 * open;
        }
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

    /// Ball whose normals all carry the wrong sign, which `add_skin` has to correct.
    fn ball(m: &mut Mesh, c: Vec3, side: f32) {
        m.add_skin(16, 12, 0, 0.0, c, |u, v| {
            let ((s, k), (sp, cp)) = ((u * TAU).sin_cos(), (v * PI).sin_cos());
            let d = Vec3::new(sp * k, side * cp, sp * s);
            Skin { p: c.add(d.scale(0.03)), n: d.scale(-1.0), ao: 1.0, seam: 0.0 }
        });
    }

    #[test]
    fn primitive_winding_faces_outward() {
        let c = Vec3::new(0.1, 0.2, 0.3);
        let mid = c.add(Vec3::new(0.0, 0.05, 0.0)); // on the axis of the open lathe
        let builders: [(&str, Vec3, fn(&mut Mesh, Vec3)); 5] = [
            ("disc", c, |m, c| m.add_disc_axis(c, Vec3::new(0.3, 1.0, 0.2), 0.05, 0.02, 0.004, 24, 0.0, 1.0, 0, 0.0)),
            ("ellipsoid", c, |m, c| m.add_ellipsoid(c, Vec3::new(0.02, 0.03, 0.04), 16, 12, 0.0, 1.0, 0, 0.0)),
            ("lathe", mid, |m, c| m.add_lathe(c, 16, 8, 0, 0.0, |t| (0.03 + 0.01 * t, t * 0.1, 1.0, 0.0))),
            ("skin", c, |m, c| ball(m, c, 1.0)),
            ("mirrored skin", c, |m, c| ball(m, c, -1.0)),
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

    /// Upper half of a ball. Returns its lower edge.
    fn dome(m: &mut Mesh) -> Edge {
        let (_, edge) = m.add_skin(24, 8, 0, 0.0, Vec3::ZERO, |u, v| {
            let ((s, k), (sp, cp)) = ((u * TAU).sin_cos(), (v * FRAC_PI_2).sin_cos());
            let d = Vec3::new(sp * k, cp, sp * s);
            Skin { p: d.scale(0.03), n: d, ao: 1.0, seam: 0.0 }
        });
        edge
    }

    /// Each band of cut steel is flat from fold to fold, and faces away from the body.
    #[test]
    fn facets_are_flat_and_face_out() {
        let edge = dome(&mut Mesh::default());
        let mut m = Mesh::default();
        m.add_facets(&edge, 0, &[(0.0, 0.0), (0.0008, 0.0012), (0.0018, -0.0003), (0.0018, 0.0080)]);
        let (bad, total, _) = winding(&m, Vec3::ZERO);
        assert!(bad == 0 && total == 3 * 48, "{bad} of {total} triangles disagree with their normals");
        let at = |v: &[f32], k: usize| Vec3::new(v[k], v[k + 1], v[k + 2]);
        for band in m.verts.chunks_exact(2 * edge.len() * STRIDE_F32) {
            let (from, to) = band.split_at(band.len() / 2);
            for (a, b) in from.chunks_exact(STRIDE_F32).zip(to.chunks_exact(STRIDE_F32)) {
                let (n, way) = (at(a, 3), at(b, 0).sub(at(a, 0)));
                assert!(n.dot(way).abs() < 1e-3 * way.len() && n.sub(at(b, 3)).len() < 1e-6, "the band is not flat: {n:?}");
                assert!(n.dot(at(a, 0)) > 0.0, "the band faces the body: {n:?}");
            }
        }
        assert!(m.verts[m.verts.len() - STRIDE_F32 + 9] < 0.1, "the gap wall is not dark");
    }

    /// The rim of a dome rolls off the edge by its radius, then runs straight in to the frame.
    #[test]
    fn rim_rolls_off_the_edge_and_turns_in() {
        let mut m = Mesh::default();
        let edge = dome(&mut m);
        let start = m.verts.len();
        m.add_rim(&edge, 0, 0.0, 0.002, 0.005);
        let (bad, total, _) = winding(&m, Vec3::ZERO);
        assert!(bad == 0 && total >= 192, "{bad} of {total} triangles disagree with their normals");
        let (first, last) = (&m.verts[start..], &m.verts[m.verts.len() - STRIDE_F32..]);
        assert!((first[0].hypot(first[2]) - 0.03).abs() < 1e-5 && first[1].abs() < 1e-5, "rim leaves the edge");
        assert!((last[0].hypot(last[2]) - 0.023).abs() < 1e-5 && (last[1] + 0.002).abs() < 1e-5, "skirt misses the frame");
        assert!(last[9] < 0.1 && last[11] == 1.0, "the gap wall is not dark");
    }

    #[test]
    fn parts_shade_each_other_but_not_themselves() {
        let pair = |part: fn(u32) -> u32| {
            let mut m = Mesh::default();
            for bone in 0..2 {
                m.add_ellipsoid(Vec3::ZERO, Vec3::new(0.04, 0.04, 0.04), 16, 12, 0.0, 1.0, bone, 0.0);
            }
            let stand = |bone| Blocker { bone, a: Vec3::Y.scale(-0.01), b: Vec3::Y.scale(0.01), r: 0.036 };
            let bones = [Mat4::translate(Vec3::X.scale(-0.041)), Mat4::translate(Vec3::X.scale(0.041))];
            m.occlude(&bones, &[stand(0), stand(1)], part);
            m
        };
        for v in pair(|bone| bone).verts.chunks_exact(STRIDE_F32) {
            let toward = if v[10] == 0.0 { v[3] } else { -v[3] };
            assert!((0.32..=1.0).contains(&v[9]), "shade out of range: {}", v[9]);
            assert!(toward < 0.95 || v[9] < 0.70, "touching sides stay bright: {}", v[9]);
            assert!(toward > -0.50 || v[9] > 0.97, "far side is shaded: {}", v[9]);
        }
        assert!(pair(|_| 0).verts.chunks_exact(STRIDE_F32).all(|v| v[9] > 0.999), "a part shades itself");
    }

    /// theta = 0 is the front of the figure, so an unwelded wrap column draws a crease down it.
    #[test]
    fn lofted_shell_is_smooth_across_the_wrap() {
        let mut m = Mesh::default();
        m.add_lofted_shell(24, 4, 0, 0.0, |th, v| (Vec3::new(th.sin(), -v, th.cos()), 1.0, 0.0));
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
            m.add_lofted_shell(24, 12, 0, 0.0, |th, v| {
                let (r, y) = (v * PI).sin_cos();
                (Vec3::new(r * th.sin(), dir * y, r * th.cos()), 1.0, 0.0)
            });
            m.add_lathe(Vec3::ZERO, 24, 13, 0, 0.0, |t| {
                let (r, y) = (t * PI).sin_cos();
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
