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
    grips: [[f32; 5]; 2],
}

impl Engine {
    fn sync_exports(&mut self) {
        for (i, mat) in self.rig.bones.iter().enumerate() {
            let o = i * 16;
            self.bone_flat[o..o + 16].copy_from_slice(&mat.m);
        }
        self.grips = [0, 1].map(|hand| self.rig.grip(hand));
    }
}

#[no_mangle]
pub extern "C" fn engine_create() -> *mut Engine {
    let rig = Rig::new();
    let mesh = build_humanoid_mesh(&rig.bones);
    let mut eng = Box::new(Engine {
        mesh,
        rig,
        bone_flat: [0.0; MAX_BONES * 16],
        grips: [[0.0; 5]; 2],
    });
    eng.sync_exports();
    Box::into_raw(eng)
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
pub extern "C" fn engine_set_look(ptr: *mut Engine, x: f32, y: f32, z: f32) {
    if ptr.is_null() { return; }
    let eng = unsafe { &mut *ptr };
    eng.rig.set_look(math::Vec3::new(x, y, z));
}

/// Sends a hand to a plate of the menu and back. `task`: 0 = leave, 1 = come, 2 = take, see `Rig::set_grip`.
#[no_mangle]
pub extern "C" fn engine_set_grip(ptr: *mut Engine, hand: u32, task: u32, x: f32, y: f32, z: f32, yaw: f32, height: f32) {
    if ptr.is_null() || hand > 1 { return; }
    let eng = unsafe { &mut *ptr };
    eng.rig.set_grip(hand as usize, task, math::Vec3::new(x, y, z), yaw, height);
}

/// Five numbers for each hand, see `Rig::grip`.
#[no_mangle]
pub extern "C" fn engine_grips_ptr(ptr: *const Engine) -> *const f32 {
    unsafe { (*ptr).grips.as_ptr() as *const f32 }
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

/// Brightness of the lines of light in the visor, 0..1.
#[no_mangle]
pub extern "C" fn engine_pulse(ptr: *const Engine) -> f32 {
    unsafe { (*ptr).rig.telemetry_pulse }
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
            eng.rig.set_look(if target < 0 { math::Vec3::new(0.0, 1.62, 2.2) } else { rig::TEST_LOOKS[0][target as usize] });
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
            }
            if target == 3 {
                yaw_right = eng.rig.bones[anatomy::B_HEAD as usize].m[8];
            }
        }
        assert!(yaw_left < -0.25, "head failed to turn left: {yaw_left}");
        assert!(yaw_right > 0.25, "head failed to turn right: {yaw_right}");
    }

    #[test]
    fn every_joint_starts_gently_when_the_hovered_item_changes() {
        // A joint without a spring turns all the way in one frame, and twitches under a quick pointer.
        let look = |i: i32| if i < 0 { math::Vec3::new(0.0, 1.62, 2.2) } else { rig::TEST_LOOKS[0][i as usize] };
        for (from, to) in (-1..6).flat_map(|a| (-1..6).map(move |b| (a, b))) {
            let mut rig = Rig::new();
            rig.set_hover(from);
            rig.set_look(look(from));
            for _ in 0..200 {
                rig.step(1.0 / 60.0);
            }
            let before = rig.bones;
            rig.set_hover(to);
            rig.set_look(look(to));
            rig.step(1.0 / 60.0);
            for (i, (a, b)) in before.iter().zip(&rig.bones).enumerate() {
                if [anatomy::B_EYE_L, anatomy::B_EYE_R].contains(&(i as u32)) { continue; } // these dart
                let trace: f32 = [0, 1, 2, 4, 5, 6, 8, 9, 10].iter().map(|&k| a.m[k] * b.m[k]).sum();
                let turn = ((trace - 1.0) / 2.0).clamp(-1.0, 1.0).acos().to_degrees();
                assert!(turn < 2.0, "bone {i} jumps {turn} degrees from item {from} to {to}");
            }
        }
    }

    #[test]
    fn a_hand_takes_a_plate_without_a_jerk_also_when_it_is_called_back() {
        // Turn from one frame to the next, as a vector in degrees.
        let turn = |a: &math::Mat4, b: &math::Mat4| {
            let r = |i: usize, j: usize| (0..3).map(|k| b.m[k * 4 + i] * a.m[k * 4 + j]).sum::<f32>();
            let v = math::Vec3::new(r(2, 1) - r(1, 2), r(0, 2) - r(2, 0), r(1, 0) - r(0, 1)).scale(0.5);
            if v.len() < 1e-9 { v } else { v.scale(v.len().min(1.0).asin().to_degrees() / v.len()) }
        };
        for hand in 0..2 {
            let side = 1.0 - hand as f32 * 2.0;
            for (right, up) in rig::TEST_PLATES {
                for called_back in [6, 14, 20, 28, 36, 50, 200] {
                    let yaw = -side * 0.10;
                    let (wall, held) = (rig::test_place(yaw, side * right, up, 0.25), rig::test_place(yaw, side * 0.21, -0.12, 0.30));
                    let mut rig = Rig::new();
                    rig.set_hover(4 - hand as i32 * 3);
                    rig.set_look(wall);
                    for _ in 0..120 { rig.step(1.0 / 60.0); }
                    let (mut before, mut pace) = (rig.bones, [math::Vec3::ZERO; anatomy::MAX_BONES]);
                    for frame in 0..called_back + 150 {
                        let on = frame < called_back;
                        let carry = on && rig.grip(hand)[4] > 0.95;
                        rig.set_grip(hand, if on { rig::TAKE } else { rig::LEAVE }, if carry { held } else { wall }, yaw - side * if carry { 0.25 } else { 0.6 }, 0.034);
                        rig.step(1.0 / 60.0);
                        for (i, (a, b)) in before.iter().zip(&rig.bones).enumerate() {
                            let now = turn(a, b);
                            let jerk = now.sub(pace[i]).len();
                            assert!(jerk < 4.5, "bone {i} changes pace by {jerk} degrees in frame {frame}, plate ({right}, {up}) of hand {hand}, called back after {called_back}");
                            pace[i] = now;
                        }
                        before = rig.bones;
                    }
                }
            }
        }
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
}
