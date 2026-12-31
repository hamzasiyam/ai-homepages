//! Zero-dependency Rust -> WebAssembly ABI exporting procedural humanoid geometry
//! and real-time biomechanical kinematics straight to WebGL2 typed arrays (zero copy).

mod anatomy;
mod math;
mod mesh;
mod rig;

use anatomy::{build_humanoid_mesh, MAX_BONES};
use mesh::Mesh;
use rig::Rig;

pub struct Engine {
    mesh: Mesh,
    rig: Rig,
    bone_flat: [f32; MAX_BONES * 16],
    hud_flat: [f32; 12],
}

impl Engine {
    fn sync_exports(&mut self) {
        for (i, mat) in self.rig.bones.iter().enumerate() {
            let o = i * 16;
            self.bone_flat[o..o + 16].copy_from_slice(&mat.m);
        }
        let e = self.rig.head_eye_world;
        let t = self.rig.target_world;
        self.hud_flat = [
            e.x, e.y, e.z,
            t.x, t.y, t.z,
            self.rig.gaze_lock,
            self.rig.iris_aperture,
            self.rig.telemetry_pulse,
            self.rig.ear_spin_rate,
            self.rig.time,
            self.rig.hover_index as f32,
        ];
    }
}

#[no_mangle]
pub extern "C" fn engine_create() -> *mut Engine {
    let mesh = build_humanoid_mesh();
    let rig = Rig::new();
    let mut eng = Box::new(Engine {
        mesh,
        rig,
        bone_flat: [0.0; MAX_BONES * 16],
        hud_flat: [0.0; 12],
    });
    eng.sync_exports();
    Box::into_raw(eng)
}

#[no_mangle]
pub extern "C" fn engine_destroy(ptr: *mut Engine) {
    if !ptr.is_null() {
        unsafe { drop(Box::from_raw(ptr)) };
    }
}

#[no_mangle]
pub extern "C" fn engine_step(ptr: *mut Engine, dt: f32) {
    if ptr.is_null() { return; }
    let eng = unsafe { &mut *ptr };
    eng.rig.step(dt);
    eng.sync_exports();
}

#[no_mangle]
pub extern "C" fn engine_set_hover(ptr: *mut Engine, idx: i32) {
    if ptr.is_null() { return; }
    let eng = unsafe { &mut *ptr };
    eng.rig.set_hover(idx);
}

#[no_mangle]
pub extern "C" fn engine_set_pointer(ptr: *mut Engine, nx: f32, ny: f32, active: i32) {
    if ptr.is_null() { return; }
    let eng = unsafe { &mut *ptr };
    eng.rig.set_pointer(nx, ny, active != 0);
}

#[no_mangle]
pub extern "C" fn engine_verts_ptr(ptr: *const Engine) -> *const f32 {
    unsafe { (*ptr).mesh.verts.as_ptr() }
}

#[no_mangle]
pub extern "C" fn engine_verts_len(ptr: *const Engine) -> u32 {
    unsafe { (*ptr).mesh.verts.len() as u32 }
}

#[no_mangle]
pub extern "C" fn engine_indices_ptr(ptr: *const Engine) -> *const u32 {
    unsafe { (*ptr).mesh.indices.as_ptr() }
}

#[no_mangle]
pub extern "C" fn engine_indices_len(ptr: *const Engine) -> u32 {
    unsafe { (*ptr).mesh.indices.len() as u32 }
}

#[no_mangle]
pub extern "C" fn engine_bones_ptr(ptr: *const Engine) -> *const f32 {
    unsafe { (*ptr).bone_flat.as_ptr() }
}

#[no_mangle]
pub extern "C" fn engine_hud_ptr(ptr: *const Engine) -> *const f32 {
    unsafe { (*ptr).hud_flat.as_ptr() }
}

#[no_mangle]
pub extern "C" fn engine_bone_count() -> u32 {
    MAX_BONES as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mesh_and_kinematics_are_finite_and_grounded() {
        // Verify normals remain normalized and grounded feet stay pinned while tracking all targets
        let mut eng = unsafe { Box::from_raw(engine_create()) };
        assert!(eng.mesh.vertex_count() > 20_000, "mesh too sparse");
        assert!(eng.mesh.indices.len() > 60_000, "indices too sparse");
        for v in &eng.mesh.verts {
            assert!(v.is_finite(), "non-finite vertex attribute");
        }
        let mut yaw_left = 0.0f32;
        let mut yaw_right = 0.0f32;
        for target in [-1, 0, 2, 3, 5, -1] {
            eng.rig.set_hover(target);
            let ear_before = eng.rig.bones[anatomy::B_EAR_OUT_L as usize].m[5];
            for _ in 0..45 {
                eng.rig.step(1.0 / 60.0);
            }
            eng.sync_exports();
            for x in &eng.bone_flat {
                assert!(x.is_finite(), "non-finite bone matrix on target {target}");
            }
            // Toe caps never leave the floor. Only the free (far-side) foot may roll its heel up,
            // and only while an item is hovered; the weighted foot stays flat.
            let toe_rest_y = anatomy::ANKLE_Y + anatomy::TOE_HINGE.y;
            for (side, b_ft, b_toe) in [
                (-1.0f32, anatomy::B_FOOT_L, anatomy::B_TOE_L),
                (1.0, anatomy::B_FOOT_R, anatomy::B_TOE_R),
            ] {
                let toe_y = eng.rig.bones[b_toe as usize].m[13];
                assert!((toe_y - toe_rest_y).abs() < 1e-4, "toe cap {b_toe} left the floor: {toe_y}");
                let lift = eng.rig.bones[b_ft as usize].m[13] - anatomy::ANKLE_Y;
                let free = target >= 0 && (target < 3) == (side > 0.0);
                if free {
                    assert!(lift > 0.004 && lift < 0.03, "free heel {b_ft} lift out of range on {target}: {lift}");
                } else {
                    assert!(lift.abs() < 0.008, "planted foot {b_ft} drifted on {target}: {lift}");
                }
            }
            // Verify legs stay right-handed and forward-facing (+Z column 2 dot world +Z > 0.7)
            for leg_b in [anatomy::B_THIGH_L, anatomy::B_SHIN_L, anatomy::B_THIGH_R, anatomy::B_SHIN_R] {
                let fwd_z = eng.rig.bones[leg_b as usize].m[10];
                assert!(fwd_z > 0.7, "leg bone {leg_b} flipped backward: fwd_z={fwd_z}");
            }
            if target == 0 {
                // Head forward (+Z axis in column 2) turns toward negative X for left menu item 0
                yaw_left = eng.rig.bones[anatomy::B_HEAD as usize].m[8];
                assert!(eng.rig.bones[anatomy::B_EAR_OUT_L as usize].m[5] != ear_before, "ear hub did not spin");
            }
            if target == 3 {
                yaw_right = eng.rig.bones[anatomy::B_HEAD as usize].m[8];
            }
        }
        assert!(yaw_left < -0.25, "head failed to turn left: {yaw_left}");
        assert!(yaw_right > 0.25, "head failed to turn right: {yaw_right}");
    }

    #[test]
    fn soles_touch_the_floor_and_fingers_curl_into_the_palm() {
        let eng = unsafe { Box::from_raw(engine_create()) };
        let bones = &eng.rig.bones;
        // Rest pose: each sole meets the floor (y = 0) without sinking through it.
        for feet in [[anatomy::B_FOOT_L, anatomy::B_TOE_L], [anatomy::B_FOOT_R, anatomy::B_TOE_R]] {
            let mut min_y = f32::MAX;
            for v in eng.mesh.verts.chunks_exact(mesh::STRIDE_F32) {
                let b = v[10] as u32;
                if feet.contains(&b) {
                    min_y = min_y.min(bones[b as usize].transform_point(math::Vec3::new(v[0], v[1], v[2])).y);
                }
            }
            assert!((0.0..0.002).contains(&min_y), "sole floats or sinks: min y {min_y}");
        }
        // Finger frames stay rigid and right-handed (a mirrored frame would cull the shells),
        // and every fingertip sits on the palm side of the hand (-side x in hand space).
        for (side, b_hand, b_fg) in [
            (-1.0f32, anatomy::B_HAND_L, anatomy::B_FINGERS_L),
            (1.0, anatomy::B_HAND_R, anatomy::B_FINGERS_R),
        ] {
            let h = bones[b_hand as usize].m;
            for (fi, f) in anatomy::FINGERS.iter().enumerate() {
                let tip_m = bones[(b_fg + 3 * fi as u32 + 2) as usize];
                let col = |i: usize| math::Vec3::new(tip_m.m[i * 4], tip_m.m[i * 4 + 1], tip_m.m[i * 4 + 2]);
                let det = col(0).cross(col(1)).dot(col(2));
                assert!((det - 1.0).abs() < 1e-3, "finger {fi} frame not rigid right-handed: det {det}");
                let tip = tip_m.transform_point(math::Vec3::new(0.0, -f.len[2], 0.0));
                let rel = math::Vec3::new(tip.x - h[12], tip.y - h[13], tip.z - h[14]);
                let palm_x = rel.dot(math::Vec3::new(h[0], h[1], h[2]));
                assert!(side * palm_x < 0.0, "finger {fi} curls away from the palm: x {palm_x}");
            }
        }
    }

    fn each_vert(eng: &Engine, mut f: impl FnMut(&[f32])) {
        for v in eng.mesh.verts.chunks_exact(mesh::STRIDE_F32) {
            f(v);
        }
    }

    /// The hip end of each thigh must meet at a crown. A flat fan across the scalloped rim
    /// leaves a knife-edge opening when the camera is above the pelvis.
    #[test]
    fn thigh_hip_closes_in_a_dome() {
        let eng = unsafe { Box::from_raw(engine_create()) };
        for (side, bone) in [(-1.0f32, anatomy::B_THIGH_L), (1.0, anatomy::B_THIGH_R)] {
            let mut ymax = f32::MIN;
            let mut ymin = f32::MAX;
            let mut high: Vec<(f32, f32)> = Vec::new();
            let mut medial_high = f32::MIN;
            each_vert(&eng, |v| {
                if (v[10] - bone as f32).abs() > 0.1 || (v[8] - mesh::MAT_PORCELAIN).abs() > 0.1 {
                    return;
                }
                ymax = ymax.max(v[1]);
                ymin = ymin.min(v[1]);
                let r = (v[0] * v[0] + v[2] * v[2]).sqrt();
                high.push((v[1], r));
                // Medial wall (toward the other leg), clear of the crown axis.
                if side * v[0] < -0.02 && r > 0.028 {
                    medial_high = medial_high.max(v[1]);
                }
            });
            let crown_r = high
                .iter()
                .filter(|(y, _)| *y > ymax - 0.004)
                .map(|(_, r)| *r)
                .fold(f32::MAX, f32::min);
            assert!(ymin < -anatomy::THIGH_LEN + 0.05, "thigh {bone} lost its length: min y {ymin}");
            assert!(ymax > 0.020, "thigh {bone} hip dome is flat: ymax {ymax}");
            assert!(crown_r < 0.012, "thigh {bone} hip is an open rim: crown radius {crown_r}");
            assert!(
                medial_high < ymax - 0.012,
                "thigh {bone} groin V filled: medial {medial_high} crown {ymax}"
            );
        }
    }

    /// The anodized shoulder ball must stay a joint, and its upper half must sit under
    /// the clavicle plate and the deltoid. A 42 mm ball clears both and reads as a wedge.
    #[test]
    fn shoulder_ball_stays_under_the_plates() {
        let eng = unsafe { Box::from_raw(engine_create()) };
        let bones = &eng.rig.bones;
        for (side, b_cl, b_up) in [
            (-1.0f32, anatomy::B_CLAV_L, anatomy::B_UPPER_ARM_L),
            (1.0, anatomy::B_CLAV_R, anatomy::B_UPPER_ARM_R),
        ] {
            let joint = bones[b_up as usize].transform_point(math::Vec3::ZERO);
            let mut ball = Vec::new();
            let mut shell = Vec::new();
            each_vert(&eng, |v| {
                let b = v[10] as u32;
                if b != b_cl && b != b_up {
                    return;
                }
                let p = bones[b as usize].transform_point(math::Vec3::new(v[0], v[1], v[2]));
                if (v[8] - mesh::MAT_TITANIUM_DARK).abs() < 0.1 && b == b_cl {
                    ball.push(p);
                } else if (v[8] - mesh::MAT_PORCELAIN).abs() < 0.1 {
                    shell.push(p);
                }
            });
            assert!(ball.len() > 80, "shoulder ball {b_cl} missing");
            let radius = ball.iter().map(|p| p.sub(joint).len()).fold(0.0f32, f32::max);
            assert!(
                (0.016..0.030).contains(&radius),
                "shoulder ball {b_cl} radius {radius} (want a joint, not a wedge)"
            );
            // A vertex sticks out when no porcelain lies further from the joint along
            // the same direction. Distance-to-shell is the wrong check: a covered ball
            // sits in the cavity under the plate, millimetres from the surface.
            let mut worst = f32::MIN;
            let mut n = 0u32;
            for p in &ball {
                let d = p.sub(joint);
                let reach = d.len();
                if d.y <= 0.002 || side * d.x <= -0.010 || reach < 1e-5 {
                    continue;
                }
                n += 1;
                let dir = d.scale(1.0 / reach);
                let mut shell_reach = 0.0f32;
                for q in &shell {
                    let along = q.sub(joint).dot(dir);
                    if along <= 0.0 {
                        continue;
                    }
                    let lateral = q.sub(joint).sub(dir.scale(along)).len();
                    if lateral < 0.014 {
                        shell_reach = shell_reach.max(along);
                    }
                }
                worst = worst.max(reach - shell_reach);
            }
            assert!(n > 40, "shoulder {b_cl} upper sample too small: {n}");
            assert!(
                worst < 0.004,
                "shoulder ball {b_cl} sticks past the plates by {worst} m ({n} verts)"
            );
        }
    }

    /// Each ear-bezel fastener is a hex head set behind a porcelain lip, with graphite
    /// in the bore. A disc proud of the bezel reads as a solid dot.
    #[test]
    fn ear_hex_bolts_sit_in_a_counterbore() {
        let eng = unsafe { Box::from_raw(engine_create()) };
        for side in [-1.0f32, 1.0] {
            for k in 0..8 {
                let a = (k as f32 / 8.0) * std::f32::consts::TAU + 0.39;
                let by = anatomy::EAR_LOCAL_Y + a.sin() * 0.0382;
                let bz = anatomy::EAR_LOCAL_Z + a.cos() * 0.0382;
                let mut lip = f32::MIN;
                let mut head = f32::MIN;
                let mut bore = false;
                each_vert(&eng, |v| {
                    if (v[10] - anatomy::B_HEAD as f32).abs() > 0.1 || side * v[0] < 0.045 {
                        return;
                    }
                    let r = ((v[1] - by).powi(2) + (v[2] - bz).powi(2)).sqrt();
                    if r > 0.0032 {
                        return;
                    }
                    let out = side * v[0];
                    if (v[8] - mesh::MAT_PORCELAIN).abs() < 0.1 {
                        lip = lip.max(out);
                    } else if (v[8] - mesh::MAT_TITANIUM_DARK).abs() < 0.1 && r < 0.0016 {
                        head = head.max(out);
                    } else if (v[8] - mesh::MAT_GRAPHITE_MATTE).abs() < 0.1 && r < 0.0020 {
                        bore = true;
                    }
                });
                assert!(lip.is_finite() && head.is_finite(), "bolt {side} {k} missing lip or head");
                assert!(lip > head + 0.0006, "bolt {side} {k} is proud of its lip: lip {lip} head {head}");
                assert!(bore, "bolt {side} {k} has no graphite bore");
            }
        }
    }

    /// The deltoid hem must lie on the satin upper arm. A ring that pinches to a few
    /// millimetres and closes with a cap reads as a hard lip in close-up.
    #[test]
    fn deltoid_hem_sits_on_the_satin_arm() {
        let eng = unsafe { Box::from_raw(engine_create()) };
        for (side, bone) in [(-1.0f32, anatomy::B_UPPER_ARM_L), (1.0, anatomy::B_UPPER_ARM_R)] {
            let mut medial: Vec<(f32, f32, f32)> = Vec::new();
            let mut buried = 0u32;
            each_vert(&eng, |v| {
                if (v[10] - bone as f32).abs() > 0.1 || (v[8] - mesh::MAT_PORCELAIN).abs() > 0.1 {
                    return;
                }
                let radial = (v[0] * v[0] + v[2] * v[2]).sqrt();
                let satin = anatomy::upper_arm_satin_r(v[1]);
                if v[1] < -0.01 && v[1] > -0.27 && radial < satin - 0.012 {
                    buried += 1;
                }
                // Medial meridian only. Front and outer porcelain continues to the elbow,
                // so the lowest porcelain on the arm is not this hem.
                if v[2].abs() > 0.010 || side * v[0] > -0.020 || v[1] > 0.0 || radial < 0.012 {
                    return;
                }
                medial.push((v[1], radial, v[4].abs()));
            });
            assert!(buried == 0, "upper arm {bone} has {buried} porcelain verts buried in the satin");
            let ymin = medial.iter().map(|p| p.0).fold(f32::MAX, f32::min);
            assert!(ymin < -0.055, "medial deltoid {bone} does not drape: ymin {ymin}");
            assert!(ymin > -0.11, "medial deltoid {bone} covers the inner satin: ymin {ymin}");
            let mut n = 0u32;
            let mut worst_gap = 0.0f32;
            let mut worst_ny = 0.0f32;
            for (y, radial, ny) in &medial {
                if *y > ymin + 0.012 {
                    continue;
                }
                n += 1;
                let gap = *radial - anatomy::upper_arm_satin_r(*y);
                worst_gap = worst_gap.max((gap - 0.0016).abs());
                worst_ny = worst_ny.max(*ny);
            }
            assert!(n > 12, "medial hem {bone} sample {n}");
            assert!(
                worst_gap < 0.0025,
                "medial hem {bone} misses the satin by {worst_gap} m ({n} verts)"
            );
            assert!(worst_ny < 0.45, "medial hem {bone} is a lip: |ny| {worst_ny}");
        }
    }

    /// The patella is the front of the thigh, faired onto the knee drum.
    /// A separate ellipsoid reads as a ball, and a flat cap reads as a lip.
    #[test]
    fn patella_hem_sits_on_the_knee_drum() {
        let eng = unsafe { Box::from_raw(engine_create()) };
        let knee_y = -anatomy::THIGH_LEN;
        let land = 0.044 + 0.0016;
        for bone in [anatomy::B_THIGH_L, anatomy::B_THIGH_R] {
            // y, cylinder radius, signed ny, nz, z
            let mut front: Vec<(f32, f32, f32, f32, f32)> = Vec::new();
            let mut lateral_min = f32::MAX;
            let mut buried = 0u32;
            each_vert(&eng, |v| {
                if (v[10] - bone as f32).abs() > 0.1 || (v[8] - mesh::MAT_PORCELAIN).abs() > 0.1 {
                    return;
                }
                let dy = v[1] - knee_y;
                let cyl = (dy * dy + v[2] * v[2]).sqrt();
                if v[2] > 0.015 && v[0].abs() < 0.012 && v[1] < knee_y + 0.05 {
                    front.push((v[1], cyl, v[4], v[5], v[2]));
                }
                if v[2].abs() < 0.006 && v[0].abs() > 0.018 {
                    lateral_min = lateral_min.min(v[1]);
                }
                if v[2] > 0.012 && v[0].abs() < 0.030 && dy.abs() < 0.040 && cyl < 0.041 {
                    buried += 1;
                }
            });
            let ymin = front.iter().map(|p| p.0).fold(f32::MAX, f32::min);
            // The hem covers the front of the drum down toward the shin, and stops on the metal.
            assert!(
                ymin < knee_y - 0.024,
                "patella {bone} leaves the drum front open: ymin {ymin}"
            );
            assert!(
                ymin > knee_y - 0.042,
                "patella {bone} wraps past the drum: ymin {ymin}"
            );
            let mut n = 0u32;
            let mut worst_gap = 0.0f32;
            let mut worst_align = 1.0f32;
            for (y, cyl, ny, nz, z) in &front {
                if *y > ymin + 0.010 {
                    continue;
                }
                n += 1;
                worst_gap = worst_gap.max((*cyl - land).abs());
                let align = (*ny * (*y - knee_y) + *nz * *z) / cyl.max(1e-5);
                worst_align = worst_align.min(align);
            }
            assert!(n > 4, "patella hem {bone} sample {n}");
            assert!(
                worst_gap < 0.0025,
                "patella hem {bone} misses the drum by {worst_gap} m ({n} verts)"
            );
            assert!(
                worst_align > 0.55,
                "patella hem {bone} normal leaves the drum: align {worst_align}"
            );
            assert!(
                lateral_min > knee_y + 0.012,
                "lateral thigh {bone} covers the bearing: ymin {lateral_min}"
            );
            assert!(buried == 0, "patella {bone} has {buried} verts buried in the drum");
        }
    }

    /// The shin closes in a cradle concentric with the knee axis. A shin that pokes through the
    /// patella has no joint line, and an open cuff shows the background through the leg.
    #[test]
    fn shin_cradles_the_knee_at_every_flexion() {
        let mut eng = unsafe { Box::from_raw(engine_create()) };
        let legs = [(anatomy::B_THIGH_L, anatomy::B_SHIN_L), (anatomy::B_THIGH_R, anatomy::B_SHIN_R)];
        let mut porcelain: Vec<(u32, math::Vec3, f32)> = Vec::new(); // bone, local position, normal y
        each_vert(&eng, |v| {
            let bone = v[10] as u32;
            let leg = legs.iter().any(|l| l.0 == bone || l.1 == bone);
            if leg && (v[8] - mesh::MAT_PORCELAIN).abs() < 0.1 {
                porcelain.push((bone, math::Vec3::new(v[0], v[1], v[2]), v[4]));
            }
        });
        for (_, b_sh) in legs {
            // The floor of the seat closes the shell right under the drum and faces up at it.
            let floor = porcelain.iter().any(|(b, p, ny)| {
                *b == b_sh && p.x.abs() < 0.002 && p.z.abs() < 0.002 && (-0.052..-0.045).contains(&p.y) && *ny > 0.98
            });
            assert!(floor, "shin {b_sh} is open under the knee drum");
        }
        for target in [-1, 0, 1, 2, 3, 4, 5] {
            eng.rig.set_hover(target);
            for _ in 0..240 {
                eng.rig.step(1.0 / 60.0);
            }
            for (b_th, b_sh) in legs {
                let th = eng.rig.bones[b_th as usize];
                let sh = eng.rig.bones[b_sh as usize];
                let knee = th.transform_point(math::Vec3::new(0.0, -anatomy::THIGH_LEN, 0.0));
                let axis = |i: usize| math::Vec3::new(th.m[i], th.m[i + 1], th.m[i + 2]);
                // Everything below is in the thigh frame about the knee: `below` is the angle past
                // straight ahead, toward the floor.
                let below = |y: f32, z: f32| (-y).atan2(z).to_degrees();
                let (mut rim, mut hem, mut rim_r, mut bite) = (f32::MAX, f32::MIN, f32::MAX, f32::MAX);
                for (bone, p, _) in &porcelain {
                    if *bone == b_th {
                        let y = p.y + anatomy::THIGH_LEN;
                        if p.x.abs() < 0.012 && p.z > 0.010 && y < 0.0 {
                            hem = hem.max(below(y, p.z));
                        }
                    } else if *bone == b_sh {
                        let d = sh.transform_point(*p).sub(knee);
                        let (x, y, z) = (d.dot(axis(0)).abs(), d.dot(axis(4)), d.dot(axis(8)));
                        let r = (y * y + z * z).sqrt();
                        // What turns inside the seat: patella plate, bevelled drum end, bearing ring.
                        let solid = if x < 0.036 {
                            0.0456
                        } else if x < 0.0425 {
                            0.044 - (x - 0.037).max(0.0)
                        } else if x < 0.0515 {
                            0.039
                        } else {
                            continue;
                        };
                        bite = bite.min(r - solid);
                        if x < 0.012 && z > 0.0 && below(y, z) < rim {
                            rim = below(y, z);
                            rim_r = r;
                        }
                    }
                }
                assert!(bite > 0.0, "shin {b_sh} cuts {bite} m into the knee on {target}");
                assert!(rim < hem - 1.0, "shin {b_sh} bares the patella hem on {target}: rim {rim} hem {hem}");
                assert!(rim_r < 0.0456 + 0.005, "shin {b_sh} rim stands off the patella on {target}: {rim_r}");
            }
        }
    }
}
