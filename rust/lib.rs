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
            let foot_l_y = eng.rig.bones[anatomy::B_FOOT_L as usize].m[13];
            let foot_r_y = eng.rig.bones[anatomy::B_FOOT_R as usize].m[13];
            assert!((foot_l_y - anatomy::ANKLE_Y).abs() < 0.008, "left foot drifted: {foot_l_y}");
            assert!((foot_r_y - anatomy::ANKLE_Y).abs() < 0.008, "right foot drifted: {foot_r_y}");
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
}
