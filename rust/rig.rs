//! Extensive hierarchical biomechanical kinematics engine.
//! Hovering any of the 6 flanking menu items triggers a layered multi-stage gaze sequence:
//!   1. Saccadic eye pre-lead + lid follow + optical iris dilation
//!   2. Ear-hub outer damper ring spin & counter-rotating gyro lock + telemetry slit pulse
//!   3. Distributed C1-C7 cervical yaw/pitch/roll + curious head tilt + micro-jaw relax
//!   4. Live anchor-to-anchor dual hydraulic neck piston extension & rear tendon flex
//!   5. Delayed thoracic twist, asymmetric clavicle rise, progressive abdominal counter-twist
//!   6. Poised shoulder/elbow/wrist counter-balance + staggered wave through 15 finger joints
//!      per hand (MCP/PIP/DIP split like a human hand) with a fan-out spread of the fingers
//!   7. Contrapposto weight shift onto the near foot (weighted hip rises) while the free leg
//!      relaxes and peels its heel up about the planted toe hinge; 2-bone leg IK follows

use crate::anatomy::*;
use crate::math::{clamp, two_bone_ik, Mat4, Spring, Vec3};

/// 3D world-space anchor positions corresponding to the 6 menu items:
///   0, 1, 2 = Left  (top, middle, bottom)
///   3, 4, 5 = Right (top, middle, bottom)
pub const MENU_TARGETS: [Vec3; 6] = [
    Vec3::new(-1.12, 1.66, 0.58), // L0 top
    Vec3::new(-1.18, 1.24, 0.62), // L1 mid
    Vec3::new(-1.08, 0.80, 0.58), // L2 bottom
    Vec3::new(1.12, 1.66, 0.58),  // R0 top
    Vec3::new(1.18, 1.24, 0.62),  // R1 mid
    Vec3::new(1.08, 0.80, 0.58),  // R2 bottom
];

/// Subtle personality profile per menu item (curiosity head roll, iris aperture, poise gesture).
const ITEM_ROLL: [f32; 6] = [-0.12, 0.06, -0.08, 0.12, -0.06, 0.09];
const ITEM_IRIS: [f32; 6] = [1.28, 1.04, 0.84, 1.26, 1.06, 0.82];
const ITEM_ARM_LIFT: [f32; 6] = [0.14, 0.09, 0.04, 0.14, 0.09, 0.04];
/// Fan-out weight per finger about the palm normal (index and little finger splay most).
const FINGER_SPREAD: [f32; 5] = [0.0, 1.0, 0.3, -0.45, -1.1];
/// Flexion split over the three joints of a chain: thumb CMC/MCP/IP, fingers MCP/PIP/DIP.
const THUMB_SPLIT: [f32; 3] = [0.45, 0.80, 1.0];
const FINGER_SPLIT: [f32; 3] = [1.0, 1.15, 0.80];

/// Thumb CMC frame: local -y runs down the thumb (forward and toward the palm) and local
/// -side x is its flexion direction, across the palm toward the little finger.
fn thumb_base(side: f32, anchor: Vec3) -> Mat4 {
    let d = Vec3::new(-side * 0.30, -0.85, 0.42).norm();
    let f0 = Vec3::new(-side * 0.85, 0.0, -0.40);
    let f = f0.sub(d.scale(f0.dot(d))).norm();
    let pos = Vec3::new(side * anchor.x, anchor.y, anchor.z);
    Mat4::from_basis(pos, f.scale(-side), d.scale(-1.0), f.cross(d).scale(side))
}

pub struct Rig {
    pub bones: [Mat4; MAX_BONES],
    pub time: f32,
    pub hover_index: i32, // -1 = none, 0..=5 = menu item
    pub pointer_x: f32,   // normalized -1..1
    pub pointer_y: f32,   // normalized -1..1
    pub pointer_active: bool,

    // Exported HUD telemetry for subtle hairline optical sightline
    pub head_eye_world: Vec3,
    pub target_world: Vec3,
    pub gaze_lock: f32,
    pub iris_aperture: f32,
    pub telemetry_pulse: f32,
    pub ear_spin_rate: f32,

    // --- Critically damped spring banks (fast eyes -> medium head -> heavy torso -> slow weight) ---
    eye_yaw: Spring,
    eye_pitch: Spring,
    lid_open: Spring,
    blink_val: f32,
    next_blink: f32,
    blink_timer: f32,
    micro_sacc_timer: f32,
    micro_sacc_x: f32,
    micro_sacc_y: f32,

    head_yaw: Spring,
    head_pitch: Spring,
    head_roll: Spring,
    jaw_drop: Spring,

    neck_yaw: Spring,
    neck_pitch: Spring,
    neck_roll: Spring,

    thorax_yaw: Spring,
    thorax_pitch: Spring,
    thorax_roll: Spring,

    ab_yaw: Spring,
    ab_pitch: Spring,
    pelvis_shift_x: Spring,
    pelvis_drop: Spring,
    pelvis_roll: Spring,

    clav_l_lift: Spring,
    clav_r_lift: Spring,

    arm_l_pitch: Spring,
    arm_l_roll: Spring,
    elbow_l: Spring,
    wrist_l_pitch: Spring,
    arm_r_pitch: Spring,
    arm_r_roll: Spring,
    elbow_r: Spring,
    wrist_r_pitch: Spring,

    finger_curl_l: [Spring; 5],
    finger_curl_r: [Spring; 5],
    finger_spread_l: Spring,
    finger_spread_r: Spring,
    heel_l: Spring,
    heel_r: Spring,

    ear_outer_angle: f32,
    ear_inner_angle: f32,
    ear_speed: Spring,
    lock_spring: Spring,
    iris_spring: Spring,
    focus_x: Spring,
    focus_y: Spring,
    focus_z: Spring,
    hover_elapsed: f32,
    last_hover: i32,
    rng_state: u32,
}

impl Rig {
    pub fn new() -> Self {
        let mk_fingers = |base_omega: f32| {
            [
                Spring::new(0.18, base_omega, 0.86),
                Spring::new(0.22, base_omega + 1.2, 0.85),
                Spring::new(0.28, base_omega + 0.6, 0.86),
                Spring::new(0.34, base_omega - 0.3, 0.88),
                Spring::new(0.40, base_omega - 0.9, 0.89),
            ]
        };

        let mut rig = Self {
            bones: [Mat4::IDENTITY; MAX_BONES],
            time: 0.0,
            hover_index: -1,
            pointer_x: 0.0,
            pointer_y: 0.0,
            pointer_active: false,

            head_eye_world: Vec3::new(0.0, 1.62, 0.08),
            target_world: Vec3::new(0.0, 1.62, 2.2),
            gaze_lock: 0.0,
            iris_aperture: 1.0,
            telemetry_pulse: 0.35,
            ear_spin_rate: 0.3,

            // Eyes snap first (omega 26)
            eye_yaw: Spring::new(0.0, 26.0, 0.92),
            eye_pitch: Spring::new(0.0, 26.0, 0.92),
            lid_open: Spring::new(0.80, 18.0, 0.88),
            blink_val: 0.0,
            next_blink: 2.8,
            blink_timer: -1.0,
            micro_sacc_timer: 1.1,
            micro_sacc_x: 0.0,
            micro_sacc_y: 0.0,

            // Head follows crisply with slight expressive settle (zeta 0.82)
            head_yaw: Spring::new(0.0, 10.5, 0.82),
            head_pitch: Spring::new(0.0, 10.2, 0.83),
            head_roll: Spring::new(0.0, 8.2, 0.78),
            jaw_drop: Spring::new(0.0, 7.0, 0.90),

            // Neck glides right behind head
            neck_yaw: Spring::new(0.0, 8.8, 0.86),
            neck_pitch: Spring::new(0.0, 8.5, 0.87),
            neck_roll: Spring::new(0.0, 7.2, 0.84),

            // Thorax has real mass & inertia
            thorax_yaw: Spring::new(0.0, 5.2, 0.88),
            thorax_pitch: Spring::new(0.0, 4.8, 0.90),
            thorax_roll: Spring::new(0.0, 4.6, 0.90),

            // Abdomen & pelvis shift with graceful poise
            ab_yaw: Spring::new(0.0, 4.5, 0.92),
            ab_pitch: Spring::new(0.0, 4.2, 0.92),
            pelvis_shift_x: Spring::new(0.0, 3.6, 0.92),
            pelvis_drop: Spring::new(0.0, 3.8, 0.90),
            pelvis_roll: Spring::new(0.0, 3.4, 0.92),

            clav_l_lift: Spring::new(0.0, 6.2, 0.86),
            clav_r_lift: Spring::new(0.0, 6.2, 0.86),

            arm_l_pitch: Spring::new(0.03, 4.4, 0.86),
            arm_l_roll: Spring::new(-0.16, 4.6, 0.88),
            elbow_l: Spring::new(0.24, 5.0, 0.86),
            wrist_l_pitch: Spring::new(0.0, 6.0, 0.84),
            arm_r_pitch: Spring::new(0.03, 4.4, 0.86),
            arm_r_roll: Spring::new(0.16, 4.6, 0.88),
            elbow_r: Spring::new(0.24, 5.0, 0.86),
            wrist_r_pitch: Spring::new(0.0, 6.0, 0.84),

            finger_curl_l: mk_fingers(7.5),
            finger_curl_r: mk_fingers(7.5),
            finger_spread_l: Spring::new(0.02, 6.0, 0.86),
            finger_spread_r: Spring::new(0.02, 6.0, 0.86),
            // Heel lift is the slowest layer: weight settles before the free heel peels up.
            heel_l: Spring::new(0.0, 4.6, 0.90),
            heel_r: Spring::new(0.0, 4.6, 0.90),

            ear_outer_angle: 0.0,
            ear_inner_angle: 0.0,
            ear_speed: Spring::new(0.32, 6.5, 0.82),
            lock_spring: Spring::new(0.0, 7.5, 0.88),
            iris_spring: Spring::new(1.0, 14.0, 0.86),
            focus_x: Spring::new(0.0, 14.0, 0.90),
            focus_y: Spring::new(1.62, 14.0, 0.90),
            focus_z: Spring::new(2.2, 14.0, 0.90),
            hover_elapsed: 0.0,
            last_hover: -1,
            rng_state: 0x9E37_79B9,
        };
        rig.step(0.016);
        rig
    }

    #[inline]
    fn rand01(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng_state = x;
        (x as f32) / (u32::MAX as f32)
    }

    pub fn set_hover(&mut self, index: i32) {
        let clamped = if index >= 0 && index < 6 { index } else { -1 };
        if clamped != self.hover_index {
            self.hover_index = clamped;
            self.hover_elapsed = 0.0;
            // Trigger crisp subtle transition blink on large gaze switches (real human physiology!)
            if clamped != self.last_hover && clamped >= 0 && self.blink_timer < 0.0 {
                self.blink_timer = 0.0;
            }
            self.last_hover = clamped;
        }
    }

    pub fn set_pointer(&mut self, nx: f32, ny: f32, active: bool) {
        self.pointer_x = clamp(nx, -1.0, 1.0);
        self.pointer_y = clamp(ny, -1.0, 1.0);
        self.pointer_active = active;
    }

    pub fn step(&mut self, raw_dt: f32) {
        let dt = clamp(raw_dt, 0.0005, 0.05);
        self.time += dt;
        self.hover_elapsed += dt;

        // --- Spontaneous physiological breathing & micro-saccades ---
        let breath = (self.time * 1.18).sin() * 0.5 + 0.5;
        let breath_slow = (self.time * 0.42).sin();

        self.micro_sacc_timer -= dt;
        if self.micro_sacc_timer <= 0.0 {
            self.micro_sacc_timer = 0.7 + self.rand01() * 1.9;
            self.micro_sacc_x = (self.rand01() - 0.5) * 0.022;
            self.micro_sacc_y = (self.rand01() - 0.5) * 0.015;
        }

        // --- Natural eyelid blink envelope (fast close, soft open) ---
        if self.blink_timer < 0.0 {
            self.next_blink -= dt;
            if self.next_blink <= 0.0 {
                self.blink_timer = 0.0;
                self.next_blink = 2.6 + self.rand01() * 3.8;
            }
        }
        if self.blink_timer >= 0.0 {
            self.blink_timer += dt;
            let close_t = 0.068;
            let hold_t = 0.032;
            let open_t = 0.145;
            if self.blink_timer < close_t {
                self.blink_val = (self.blink_timer / close_t).powf(0.75);
            } else if self.blink_timer < close_t + hold_t {
                self.blink_val = 1.0;
            } else if self.blink_timer < close_t + hold_t + open_t {
                let u = (self.blink_timer - close_t - hold_t) / open_t;
                self.blink_val = (1.0 - u).powf(1.55);
            } else {
                self.blink_val = 0.0;
                self.blink_timer = -1.0;
            }
        }

        // --- Compute active gaze target in world space ---
        let hovering = self.hover_index >= 0;
        let (raw_tx, raw_ty, raw_tz) = if hovering {
            let p = MENU_TARGETS[self.hover_index as usize];
            (p.x, p.y, p.z)
        } else if self.pointer_active {
            // Serene reduced-gain idle tracking of pointer
            (self.pointer_x * 0.85, 1.56 - self.pointer_y * 0.48, 1.65)
        } else {
            // Contemplative breathing sway
            (breath_slow * 0.14, 1.62 + (self.time * 0.65).sin() * 0.04, 2.2)
        };

        let fx = self.focus_x.step(raw_tx, dt);
        let fy = self.focus_y.step(raw_ty, dt);
        let fz = self.focus_z.step(raw_tz, dt);
        self.target_world = Vec3::new(fx, fy, fz);

        // Compute relative angles from head origin
        let to_t = self.target_world.sub(self.head_eye_world);
        let horiz = (to_t.x * to_t.x + to_t.z * to_t.z).sqrt().max(1e-4);
        let total_yaw = clamp(to_t.x.atan2(to_t.z), -1.28, 1.28);
        let total_pitch = clamp(-to_t.y.atan2(horiz), -0.62, 0.56);

        let is_left = if hovering { self.hover_index < 3 } else { total_yaw < 0.0 };
        let side_sign = if is_left { -1.0f32 } else { 1.0f32 };
        let hover_amt = if hovering { 1.0 } else { 0.0 };

        // --- Distribute kinematics across the chain: eyes -> head -> neck -> thorax -> abdomen ---
        let t_yaw = clamp(total_yaw * 0.30, -0.34, 0.34);
        let t_pitch = clamp(total_pitch * 0.16, -0.10, 0.12) + breath * 0.022;
        let t_roll = clamp(-total_yaw * 0.08, -0.09, 0.09);

        let a_yaw = t_yaw * 0.48;
        let a_pitch = t_pitch * 0.45 - breath * 0.012;

        let rem_yaw_after_thorax = total_yaw - t_yaw;
        let n_yaw_tgt = clamp(rem_yaw_after_thorax * 0.48, -0.45, 0.45);
        let n_pitch_tgt = clamp(total_pitch * 0.42, -0.26, 0.24);
        let roll_bias = if hovering { ITEM_ROLL[self.hover_index as usize] } else { breath_slow * 0.03 };
        let n_roll_tgt = roll_bias * 0.40;

        let h_yaw_tgt = clamp(rem_yaw_after_thorax - n_yaw_tgt, -0.56, 0.56);
        let h_pitch_tgt = clamp(total_pitch - n_pitch_tgt - t_pitch, -0.38, 0.34);
        let h_roll_tgt = roll_bias * 0.72 + clamp(-total_yaw * 0.06, -0.08, 0.08);

        // Step springs (eyes dart instantly with micro-saccade; body carries graceful inertia)
        let ab_yaw = self.ab_yaw.step(a_yaw, dt);
        let ab_pitch = self.ab_pitch.step(a_pitch, dt);
        let thorax_yaw = self.thorax_yaw.step(t_yaw, dt);
        let thorax_pitch = self.thorax_pitch.step(t_pitch, dt);
        let thorax_roll = self.thorax_roll.step(t_roll, dt);

        let neck_yaw = self.neck_yaw.step(n_yaw_tgt, dt);
        let neck_pitch = self.neck_pitch.step(n_pitch_tgt, dt);
        let neck_roll = self.neck_roll.step(n_roll_tgt, dt);

        let head_yaw = self.head_yaw.step(h_yaw_tgt, dt);
        let head_pitch = self.head_pitch.step(h_pitch_tgt, dt);
        let head_roll = self.head_roll.step(h_roll_tgt, dt);

        // Eyes absorb remaining instantaneous target angle (true vestibulo-ocular reflex!)
        let achieved_yaw = thorax_yaw + neck_yaw + head_yaw;
        let achieved_pitch = thorax_pitch + neck_pitch + head_pitch;
        let eye_yaw_tgt = clamp(total_yaw - achieved_yaw + self.micro_sacc_x, -0.44, 0.44);
        let eye_pitch_tgt = clamp(total_pitch - achieved_pitch + self.micro_sacc_y, -0.30, 0.28);
        let eye_yaw = self.eye_yaw.step(eye_yaw_tgt, dt);
        let eye_pitch = self.eye_pitch.step(eye_pitch_tgt, dt);

        // Relaxed half-lidded rest (1.0 = lids fully retracted behind the mask); eyes widen on a target
        let lid_tgt = if hovering { 1.0 } else { 0.80 - 0.04 * breath };
        let lid_open = self.lid_open.step(lid_tgt, dt);

        // Jaw relaxes fractionally when looking down or intently inspecting
        let jaw_tgt = if hovering { 0.015 + (-eye_pitch).max(0.0) * 0.02 } else { 0.005 * breath };
        let jaw_drop = self.jaw_drop.step(jaw_tgt, dt);

        // Ear rotary hub spins briskly while reacquiring target, settles into calm harmonic drift
        let angular_err = (total_yaw - achieved_yaw).abs() + (total_pitch - achieved_pitch).abs();
        let ear_tgt_speed = if hovering { 0.95 + angular_err * 9.0 } else { 0.26 + angular_err * 2.5 };
        let ear_spd = self.ear_speed.step(ear_tgt_speed, dt);
        self.ear_spin_rate = ear_spd;
        self.ear_outer_angle += ear_spd * dt * side_sign;
        self.ear_inner_angle -= ear_spd * 1.65 * dt * side_sign;

        // Iris dilation & monochrome telemetry slit pulse
        let iris_tgt = if hovering { ITEM_IRIS[self.hover_index as usize] } else { 1.0 + 0.05 * breath_slow };
        self.iris_aperture = self.iris_spring.step(iris_tgt, dt);
        let lock_tgt = if hovering && angular_err < 0.22 { 1.0 } else { 0.0 };
        self.gaze_lock = self.lock_spring.step(lock_tgt, dt);
        self.telemetry_pulse = 0.28 + 0.14 * breath + 0.58 * self.gaze_lock * (0.85 + 0.15 * (self.time * 4.5).sin());

        // --- Pelvis weight shift & poise (taller gaze on top items, lower attentive dip on bottom) ---
        let tier = if hovering { (self.hover_index % 3) as f32 } else { 1.0 };
        let p_shift_tgt = if hovering { side_sign * 0.042 } else { breath_slow * 0.008 };
        let p_drop_tgt = if hovering { -0.006 - tier * 0.012 } else { -0.003 * (1.0 - breath) };
        // Contrapposto: the weighted (near) hip rises and the pelvis drops toward the free leg.
        let p_roll_tgt = if hovering { side_sign * 0.038 } else { breath_slow * 0.006 };
        let pelvis_x = self.pelvis_shift_x.step(p_shift_tgt, dt);
        let pelvis_drop = self.pelvis_drop.step(p_drop_tgt, dt);
        let pelvis_roll = self.pelvis_roll.step(p_roll_tgt, dt);

        // --- Clavicles & poised contrapposto arms + staggered 5-finger articulation wave ---
        let arm_lift = if hovering { ITEM_ARM_LIFT[self.hover_index as usize] } else { 0.0 };
        let l_near = hovering && is_left;
        let r_near = hovering && !is_left;

        let clav_l = self.clav_l_lift.step(0.014 * breath + if l_near { 0.038 } else { -0.012 * hover_amt }, dt);
        let clav_r = self.clav_r_lift.step(0.014 * breath + if r_near { 0.038 } else { -0.012 * hover_amt }, dt);

        // Subtle serene contrapposto counter-balance (never stiffly flapping sideways)
        let a_lp = self.arm_l_pitch.step(if l_near { -0.18 - arm_lift * 0.90 } else if r_near { 0.08 } else { 0.03 + 0.015 * breath_slow }, dt);
        let a_lr = self.arm_l_roll.step(if l_near { -0.155 - arm_lift * 0.24 } else { -0.125 - 0.012 * breath }, dt);
        let el_l = self.elbow_l.step(if l_near { 0.42 + arm_lift * 1.05 } else { 0.25 + 0.025 * breath }, dt);
        let wr_l = self.wrist_l_pitch.step(if l_near { -0.16 - 0.05 * tier } else { 0.03 }, dt);

        let a_rp = self.arm_r_pitch.step(if r_near { -0.18 - arm_lift * 0.90 } else if l_near { 0.08 } else { 0.03 - 0.015 * breath_slow }, dt);
        let a_rr = self.arm_r_roll.step(if r_near { 0.155 + arm_lift * 0.24 } else { 0.125 + 0.012 * breath }, dt);
        let el_r = self.elbow_r.step(if r_near { 0.42 + arm_lift * 1.05 } else { 0.25 + 0.025 * breath }, dt);
        let wr_r = self.wrist_r_pitch.step(if r_near { -0.16 - 0.05 * tier } else { 0.03 }, dt);

        // Staggered delicate finger wave when near-side arm responds
        let mut fc_l = [0.0f32; 5];
        let mut fc_r = [0.0f32; 5];
        for i in 0..5 {
            let phase = (self.hover_elapsed - i as f32 * 0.060).max(0.0);
            let wave = (phase * 2.8).sin() * (-phase * 1.4).exp() * 0.16;
            let base = 0.22 + i as f32 * 0.065;
            let l_tgt = if l_near { base + 0.16 + wave } else { base + 0.025 * breath };
            let r_tgt = if r_near { base + 0.16 + wave } else { base + 0.025 * breath };
            fc_l[i] = self.finger_curl_l[i].step(l_tgt, dt);
            fc_r[i] = self.finger_curl_r[i].step(r_tgt, dt);
        }
        // The poised hand opens: fingers fan out as they curl through the wave.
        let spread_l = self.finger_spread_l.step(if l_near { 0.09 } else { 0.02 + 0.01 * breath }, dt);
        let spread_r = self.finger_spread_r.step(if r_near { 0.09 } else { 0.02 + 0.01 * breath }, dt);

        // Free (far) leg relaxes: its heel peels up about the toe hinge, more on low items.
        let heel_l = self.heel_l.step(if r_near { 0.10 + 0.025 * tier } else { 0.0 }, dt);
        let heel_r = self.heel_r.step(if l_near { 0.10 + 0.025 * tier } else { 0.0 }, dt);

        // --- Assemble hierarchical world matrices ---
        let mut b = [Mat4::IDENTITY; MAX_BONES];
        b[B_WORLD as usize] = Mat4::IDENTITY;

        // Pelvis
        let pelvis_m = Mat4::translate(Vec3::new(pelvis_x, PELVIS_Y + pelvis_drop, 0.0))
            .mul(Mat4::euler_yxz(ab_yaw * 0.35, 0.0, pelvis_roll));
        b[B_PELVIS as usize] = pelvis_m;

        // Abdomen Lower & Mid (progressive counter-twist from L5 -> T12)
        let ab_low_m = pelvis_m
            .mul(Mat4::translate(AB_LOW_OFF))
            .mul(Mat4::euler_yxz(ab_yaw * 0.45, ab_pitch * 0.45, -pelvis_roll * 0.35));
        b[B_AB_LOWER as usize] = ab_low_m;

        let ab_mid_m = ab_low_m
            .mul(Mat4::translate(AB_MID_OFF))
            .mul(Mat4::euler_yxz(ab_yaw * 0.55, ab_pitch * 0.55, -pelvis_roll * 0.35));
        b[B_AB_MID as usize] = ab_mid_m;

        // Thorax
        let thorax_m = ab_mid_m
            .mul(Mat4::translate(THORAX_OFF))
            .mul(Mat4::euler_yxz(thorax_yaw - ab_yaw * 0.5, thorax_pitch, thorax_roll));
        b[B_THORAX as usize] = thorax_m;

        // Neck Lower & Upper (smooth C7 -> C1 distribution)
        let neck_low_m = thorax_m
            .mul(Mat4::translate(NECK_LOW_OFF))
            .mul(Mat4::euler_yxz(neck_yaw * 0.48, neck_pitch * 0.48, neck_roll * 0.45));
        b[B_NECK_LOW as usize] = neck_low_m;

        let neck_up_m = neck_low_m
            .mul(Mat4::translate(NECK_UP_OFF))
            .mul(Mat4::euler_yxz(neck_yaw * 0.52, neck_pitch * 0.52, neck_roll * 0.55));
        b[B_NECK_UP as usize] = neck_up_m;

        // Head
        let head_m = neck_up_m
            .mul(Mat4::translate(HEAD_OFF))
            .mul(Mat4::euler_yxz(head_yaw, head_pitch, head_roll));
        b[B_HEAD as usize] = head_m;

        // Jaw micro-plate
        b[B_JAW as usize] = head_m.mul(Mat4::rot_x(jaw_drop));

        // Track world optical midpoint between both eyes
        self.head_eye_world = head_m.transform_point(Vec3::new(0.0, EYE_LOCAL_Y, EYE_LOCAL_Z));

        // Eyes & articulated eyelids (with physiological blink + lid-follow!)
        let eye_rot = Mat4::euler_yxz(eye_yaw, eye_pitch, 0.0);
        for (side, b_eye, b_lup, b_llo) in [
            (-1.0f32, B_EYE_L, B_LID_UP_L, B_LID_LO_L),
            (1.0f32, B_EYE_R, B_LID_UP_R, B_LID_LO_R),
        ] {
            let e_pos = Vec3::new(side * EYE_LOCAL_X, EYE_LOCAL_Y, EYE_LOCAL_Z);
            b[b_eye as usize] = head_m.mul(Mat4::translate(e_pos)).mul(eye_rot);
            // Clamshell lids rotate about the eye centre (+ = down): relax/widen, follow pitch, blink
            let up_ang = 0.30 * (1.0 - lid_open) + eye_pitch * 0.80 + self.blink_val * 0.72;
            let lo_ang = -0.15 * (1.0 - lid_open) + eye_pitch * 0.35 - self.blink_val * 0.34;
            b[b_lup as usize] = head_m.mul(Mat4::translate(e_pos)).mul(Mat4::rot_x(up_ang));
            b[b_llo as usize] = head_m.mul(Mat4::translate(e_pos)).mul(Mat4::rot_x(lo_ang));
        }

        // Counter-rotating ear rotary actuator hubs
        b[B_EAR_OUT_L as usize] = head_m
            .mul(Mat4::translate(Vec3::new(-EAR_LOCAL_X, EAR_LOCAL_Y, EAR_LOCAL_Z)))
            .mul(Mat4::rot_x(self.ear_outer_angle));
        b[B_EAR_IN_L as usize] = head_m
            .mul(Mat4::translate(Vec3::new(-EAR_LOCAL_X, EAR_LOCAL_Y, EAR_LOCAL_Z)))
            .mul(Mat4::rot_x(self.ear_inner_angle));
        b[B_EAR_OUT_R as usize] = head_m
            .mul(Mat4::translate(Vec3::new(EAR_LOCAL_X, EAR_LOCAL_Y, EAR_LOCAL_Z)))
            .mul(Mat4::rot_x(-self.ear_outer_angle));
        b[B_EAR_IN_R as usize] = head_m
            .mul(Mat4::translate(Vec3::new(EAR_LOCAL_X, EAR_LOCAL_Y, EAR_LOCAL_Z)))
            .mul(Mat4::rot_x(-self.ear_inner_angle));

        // Clavicles + Arms + 5-finger articulated hands
        for (side, b_cl, clav_lift, b_up, ap, ar, b_fo, el, b_ha, wr, b_fg, fc, spread) in [
            (-1.0f32, B_CLAV_L, clav_l, B_UPPER_ARM_L, a_lp, a_lr, B_FOREARM_L, el_l, B_HAND_L, wr_l, B_FINGERS_L, fc_l, spread_l),
            (1.0f32, B_CLAV_R, clav_r, B_UPPER_ARM_R, a_rp, a_rr, B_FOREARM_R, el_r, B_HAND_R, wr_r, B_FINGERS_R, fc_r, spread_r),
        ] {
            let is_near = (side < 0.0 && l_near) || (side > 0.0 && r_near);
            let scap_yaw = if is_near { side * 0.14 } else if hovering { -side * 0.06 } else { 0.0 };
            let clav_m = thorax_m
                .mul(Mat4::translate(Vec3::new(side * CLAV_X, CLAV_Y, CLAV_Z)))
                .mul(Mat4::euler_yxz(scap_yaw, 0.0, -side * clav_lift));
            b[b_cl as usize] = clav_m;

            let up_m = clav_m
                .mul(Mat4::translate(Vec3::new(side * SHOULDER_FROM_CLAV_X, SHOULDER_FROM_CLAV_Y, SHOULDER_FROM_CLAV_Z)))
                .mul(Mat4::euler_yxz(side * 0.12, ap, ar));
            b[b_up as usize] = up_m;

            let fo_m = up_m
                .mul(Mat4::translate(Vec3::new(0.0, -UPPER_ARM_LEN, 0.0)))
                .mul(Mat4::rot_x(-el));
            b[b_fo as usize] = fo_m;

            let wrist_yaw = if is_near { -side * (0.24 + 0.06 * tier) } else { 0.0 };
            let ha_m = fo_m
                .mul(Mat4::translate(Vec3::new(0.0, -FOREARM_LEN, 0.0)))
                .mul(Mat4::euler_yxz(wrist_yaw, wr, -side * 0.10));
            b[b_ha as usize] = ha_m;

            // Each chain flexes about its local z, toward the palm (-side x).
            for (fi, f) in FINGERS.iter().enumerate() {
                let (mut chain, split) = if fi == 0 {
                    (ha_m.mul(thumb_base(side, f.anchor)), THUMB_SPLIT)
                } else {
                    (ha_m.mul(Mat4::translate(f.anchor)).mul(Mat4::rot_x(-FINGER_SPREAD[fi] * spread)), FINGER_SPLIT)
                };
                for k in 0..3 {
                    if k > 0 {
                        chain = chain.mul(Mat4::translate(Vec3::new(0.0, -f.len[k - 1], 0.0)));
                    }
                    chain = chain.mul(Mat4::rot_z(-side * fc[fi] * split[k]));
                    b[(b_fg + 3 * fi as u32 + k as u32) as usize] = chain;
                }
            }
        }

        // --- Grounded legs via analytical 2-bone IK: toe caps stay PLANTED on Y = 0.0 ---
        for (side, b_th, b_sh, b_ft, b_toe, heel) in [
            (-1.0f32, B_THIGH_L, B_SHIN_L, B_FOOT_L, B_TOE_L, heel_l),
            (1.0f32, B_THIGH_R, B_SHIN_R, B_FOOT_R, B_TOE_R, heel_r),
        ] {
            let hip_w = pelvis_m.transform_point(Vec3::new(side * HIP_X, HIP_Y_OFF, 0.0));
            // Planted stance with subtle natural toe-out; the heel lift rolls the foot about the toe hinge.
            let stance = Mat4::translate(Vec3::new(side * 0.108, ANKLE_Y, 0.010 * side)).mul(Mat4::rot_y(side * 0.10));
            let toe_m = stance.mul(Mat4::translate(TOE_HINGE));
            let foot_m = toe_m.mul(Mat4::rot_x(heel)).mul(Mat4::translate(TOE_HINGE.scale(-1.0)));
            let ankle_target = foot_m.transform_point(Vec3::ZERO);
            let pole = Vec3::new(side * 0.06, 0.0, 1.0);
            let (knee_w, foot_ankle_w) = two_bone_ik(hip_w, ankle_target, THIGH_LEN, SHIN_LEN, pole);

            // Right-handed leg basis with local -Y pointing down the limb and +Z pointing forward.
            let th_down = knee_w.sub(hip_w).norm();
            let th_up = th_down.scale(-1.0);
            let th_right = Vec3::new(0.0, 0.0, 1.0).cross(th_down).norm();
            let th_fwd = th_right.cross(th_up).norm();
            b[b_th as usize] = Mat4::from_basis(hip_w, th_right, th_up, th_fwd);

            let sh_down = foot_ankle_w.sub(knee_w).norm();
            let sh_up = sh_down.scale(-1.0);
            let sh_right = Vec3::new(0.0, 0.0, 1.0).cross(sh_down).norm();
            let sh_fwd = sh_right.cross(sh_up).norm();
            b[b_sh as usize] = Mat4::from_basis(knee_w, sh_right, sh_up, sh_fwd);

            // Feet follow the planted target, not the IK clamp: a straight leg can fall ~2 mm short
            // of the floor, and that gap stays hidden inside the ankle drum instead of under the sole.
            b[b_ft as usize] = foot_m;
            b[b_toe as usize] = toe_m;
        }

        // --- Live anchor-to-anchor hydraulic neck pistons seated cleanly inside jaw & collar ---
        let n_piston_l_top = head_m.transform_point(Vec3::new(-0.021, 0.022, 0.008));
        let n_piston_l_bot = thorax_m.transform_point(Vec3::new(-0.028, 0.226, 0.016));
        let n_piston_l_mid = n_piston_l_bot.lerp(n_piston_l_top, 0.54);
        b[B_NECK_PISTON_0 as usize] = Mat4::align_segment(n_piston_l_bot, n_piston_l_mid, 0.0044);
        b[B_NECK_PISTON_1 as usize] = Mat4::align_segment(n_piston_l_mid, n_piston_l_top, 0.0029);

        let n_piston_r_top = head_m.transform_point(Vec3::new(0.021, 0.022, 0.008));
        let n_piston_r_bot = thorax_m.transform_point(Vec3::new(0.028, 0.226, 0.016));
        let n_piston_r_mid = n_piston_r_bot.lerp(n_piston_r_top, 0.54);
        b[B_NECK_PISTON_2 as usize] = Mat4::align_segment(n_piston_r_bot, n_piston_r_mid, 0.0044);
        b[B_NECK_PISTON_3 as usize] = Mat4::align_segment(n_piston_r_mid, n_piston_r_top, 0.0029);

        // Side-rear neck tendon damper rods tucked smoothly between occipital base & trapezius
        let ten_l_top = head_m.transform_point(Vec3::new(-0.033, 0.026, -0.026));
        let ten_l_bot = thorax_m.transform_point(Vec3::new(-0.044, 0.228, -0.026));
        b[B_NECK_TENDON_L as usize] = Mat4::align_segment(ten_l_bot, ten_l_top, 0.0036);

        let ten_r_top = head_m.transform_point(Vec3::new(0.033, 0.026, -0.026));
        let ten_r_bot = thorax_m.transform_point(Vec3::new(0.044, 0.228, -0.026));
        b[B_NECK_TENDON_R as usize] = Mat4::align_segment(ten_r_bot, ten_r_top, 0.0036);

        // Waist oblique hydraulic stabilizers routed cleanly inside lateral oblique channels
        let w_l_bot = pelvis_m.transform_point(Vec3::new(-0.086, 0.068, -0.006));
        let w_l_top = thorax_m.transform_point(Vec3::new(-0.092, 0.028, -0.006));
        let w_l_mid = w_l_bot.lerp(w_l_top, 0.55);
        b[B_WAIST_STRUT_L0 as usize] = Mat4::align_segment(w_l_bot, w_l_mid, 0.0048);
        b[B_WAIST_STRUT_L1 as usize] = Mat4::align_segment(w_l_mid, w_l_top, 0.0032);

        let w_r_bot = pelvis_m.transform_point(Vec3::new(0.086, 0.068, -0.006));
        let w_r_top = thorax_m.transform_point(Vec3::new(0.092, 0.028, -0.006));
        let w_r_mid = w_r_bot.lerp(w_r_top, 0.55);
        b[B_WAIST_STRUT_R0 as usize] = Mat4::align_segment(w_r_bot, w_r_mid, 0.0048);
        b[B_WAIST_STRUT_R1 as usize] = Mat4::align_segment(w_r_mid, w_r_top, 0.0032);

        // Inner cervical central core shaft
        let sp_bot = thorax_m.transform_point(Vec3::new(0.0, 0.232, -0.006));
        let sp_top = head_m.transform_point(Vec3::new(0.0, 0.020, -0.010));
        b[B_SPINE_CORE as usize] = Mat4::align_segment(sp_bot, sp_top, 0.010);

        self.bones = b;
    }
}
