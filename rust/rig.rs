//! Extensive hierarchical biomechanical kinematics engine.
//! Hovering any of the 6 flanking menu items triggers a layered multi-stage gaze sequence:
//!   1. The lines of light in the edge of the visor wake, run ahead of the turn, and fan out
//!   2. The helmet turns, tilts, and settles; the black neck sleeve twists with it
//!   3. Delayed torso twist over the pleated waist
//!   4. Asymmetric shoulder rise and a poised near arm + staggered wave through 15 finger joints
//!      per hand (MCP/PIP/DIP split like a human hand) with a fan-out spread of the fingers
//!   5. Contrapposto weight shift onto the near foot (weighted hip rises) while the free leg
//!      relaxes and peels its heel up about the planted toe hinge; 2-bone leg IK follows, and
//!      each kneecap turns by half the knee flexion

use crate::anatomy::*;
use crate::math::{clamp, smoothstep, two_bone_ik, Mat4, Spring, Vec3};

/// Points to look at while each menu item is hovered, for the tests: beside the robot, then further
/// round and lower or higher than its neck can follow, as after a full orbit of the camera.
///   0, 1, 2 = Left  (top, middle, bottom)
///   3, 4, 5 = Right (top, middle, bottom)
#[cfg(test)]
pub const TEST_LOOKS: [[Vec3; 6]; 2] = [
    [
        Vec3::new(-1.12, 1.66, 0.58),
        Vec3::new(-1.18, 1.24, 0.62),
        Vec3::new(-1.08, 0.80, 0.58),
        Vec3::new(1.12, 1.66, 0.58),
        Vec3::new(1.18, 1.24, 0.62),
        Vec3::new(1.08, 0.80, 0.58),
    ],
    [
        Vec3::new(1.00, 2.90, -0.60),
        Vec3::new(1.00, 0.20, -0.60),
        Vec3::new(-1.00, 0.20, -0.60),
        Vec3::new(-1.00, 2.90, -0.60),
        Vec3::new(-1.00, 0.20, -0.60),
        Vec3::new(1.00, 0.20, -0.60),
    ],
];

/// Where the plates of the menu hang in windows from square to very wide, for the tests: outward and up from the
/// middle of the bust.
#[cfg(test)]
pub const TEST_PLATES: [(f32, f32); 6] = [(0.26, 0.135), (0.30, 0.0), (0.26, -0.12), (0.26, 0.31), (0.26, -0.30), (0.57, 0.13)];

/// The place this far to the right, up and toward a viewer at this angle, like `place` in main.js.
#[cfg(test)]
pub fn test_place(yaw: f32, right: f32, up: f32, near: f32) -> Vec3 {
    let (s, c) = yaw.sin_cos();
    Vec3::new(s * near + c * right, 1.47 + up, c * near - s * right)
}

/// Subtle personality profile per menu item (curiosity head roll, poise gesture).
const ITEM_ROLL: [f32; 6] = [-0.12, 0.06, -0.08, 0.12, -0.06, 0.09];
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

/// Where a hand holds a plate of the menu: between the tips of thumb and index finger, this far along the
/// hand and out of the palm. Its edge with the little finger turns to the viewer, who sees the two tips from the side.
const PINCH_ALONG: f32 = 0.096;
const PINCH_OUT: f32 = 0.070;
const PINCH_TURN: f32 = 0.10;
/// Gap between the open fingertips and the edges of the plate.
const PINCH_OPEN: f32 = 0.016;
/// Share of the way to a plate that a hand makes per second, and how fast that pace can change: a hand that is called
/// back half way slows down first.
const REACH_PACE: f32 = 1.3;
const REACH_PUSH: f32 = 8.0;
/// Direction of the elbow while the hand is at a plate: outward, up, forward. Inward, the arm would cut into the chest.
const PINCH_ELBOW: [f32; 3] = [0.50, -0.85, 0.0];
/// The arm crosses in front of the chest, and the opening of the chest lets it in by 5 degrees only: so the chest turns
/// until it faces the plate, this far at most, and the shoulder comes forward.
const PINCH_CHEST: f32 = 1.10;
const PINCH_SHOULDER: f32 = 0.15;
/// Height at which the hand crosses in front of the chest: higher, it would pass in front of the face.
const PINCH_LOW: f32 = 1.26;
/// How far the chest turns for each step of its own joint: the waist below it turns along.
const WAIST: f32 = 1.41;
/// Pads of thumb and index finger: way from the last joint, radius, and bend of that joint by the one before it.
const PAD: [(f32, f32, f32); 2] = [(0.018, 0.0093, 0.6), (0.014, 0.0083, 0.5)];
/// Curl of the other three fingers meanwhile.
const PINCH_CURL: [f32; 3] = [0.16, 0.24, 0.36];

/// What a hand does, see `Rig::set_grip`. 1 = it comes and waits.
pub const LEAVE: u32 = 0;
pub const TAKE: u32 = 2;

/// The way of one hand to a plate of the menu and back.
struct Grip {
    task: u32,
    /// Middle between the two fingertips, then the way the plate faces (yaw): where it should be, and where it is.
    goal: [f32; 4],
    at: [Spring; 4],
    height: f32,
    /// Share of the way from the pose without a plate to the plate, and its change per second.
    reach: f32,
    pace: f32,
    /// 0 = thumb and index finger are apart, 1 = they hold the plate.
    close: Spring,
    /// What the springs of `at` and `close` follow: softened, so that every joint starts gently.
    soft: [f32; 5],
    /// The chest is this far (yaw) from facing the plate, and the hand as far from the plate: the body carries the arm.
    behind: f32,
}

impl Grip {
    /// The way the chest faces while the hand is at the plate.
    fn chest(&self) -> f32 {
        clamp(self.at[0].value.atan2(self.at[2].value), -PINCH_CHEST, PINCH_CHEST)
    }
}

/// The hand stands upright at a plate this high, and leans out to a low one: its forearm stays off the face.
fn pinch_lean(y: f32) -> f32 {
    0.6 * smoothstep(1.62, 1.34, y)
}

/// What is left of the way `len` to a goal: close to its `full` length a limb gives way softly, because one that locks
/// would snap open again.
fn within(len: f32, full: f32, soft: f32) -> f32 {
    let near = full - soft;
    if len > near { full - soft * ((near - len) / soft).exp() } else { len }
}

/// Bends a finger of the plane (along the hand, out of the palm) until the pad of its tip is at `to`: the
/// angle of its first bone from the hand, and the bend of its middle joint. The last joint bends by `share` of that.
/// `way`: 1 = it curls out of the palm like a finger, -1 = back toward the hand like the thumb against it.
fn bend_to(f: &Finger, base: (f32, f32), pad: f32, share: f32, way: f32, to: (f32, f32)) -> (f32, f32) {
    let (x, y) = (to.0 - base.0, to.1 - base.1);
    let tip = |q: f32| {
        let (s1, c1) = q.sin_cos();
        let (s2, c2) = (q * (1.0 + share)).sin_cos();
        (f.len[0] + f.len[1] * c1 + pad * c2, f.len[1] * s1 + pad * s2)
    };
    let reach = within(x.hypot(y), f.len[0] + f.len[1] + pad, 0.004);
    let (mut lo, mut hi) = (0.0f32, 2.2f32);
    for _ in 0..16 {
        let q = 0.5 * (lo + hi);
        let t = tip(q);
        if t.0.hypot(t.1) > reach { lo = q } else { hi = q }
    }
    let t = tip(lo);
    (y.atan2(x) - way * t.1.atan2(t.0), lo)
}

pub struct Rig {
    pub bones: [Mat4; MAX_BONES],
    time: f32,
    hover_index: i32, // -1 = none, 0..=5 = menu item
    /// World point to look at: the hovered word or the pointer, as the camera sees them.
    pub look: Vec3,

    head_eye_world: Vec3,
    /// Brightness of the lines of light in the visor, 0..1.
    pub telemetry_pulse: f32,

    // --- Critically damped spring banks (fast gaze -> medium head -> heavy torso -> slow weight) ---
    eye_yaw: Spring,
    eye_pitch: Spring,
    /// 0 = the lines of light run close together, 1 = they fan out.
    wake: Spring,

    head_yaw: Spring,
    head_pitch: Spring,
    head_roll: Spring,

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
    /// Turn of the shoulder blades and of the wrists, left and right.
    scap_yaw: [Spring; 2],
    wrist_yaw: [Spring; 2],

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

    lock_spring: Spring,
    focus_x: Spring,
    focus_y: Spring,
    focus_z: Spring,
    hover_elapsed: f32,
    grips: [Grip; 2],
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
            look: Vec3::new(0.0, 1.62, 2.2),

            head_eye_world: Vec3::new(0.0, 1.62, 0.08),
            telemetry_pulse: 0.35,

            // The gaze snaps first (omega 26)
            eye_yaw: Spring::new(0.0, 26.0, 0.92),
            eye_pitch: Spring::new(0.0, 26.0, 0.92),
            wake: Spring::new(0.0, 13.0, 0.72),

            // Head follows crisply with slight expressive settle (zeta 0.82)
            head_yaw: Spring::new(0.0, 10.5, 0.82),
            head_pitch: Spring::new(0.0, 10.2, 0.83),
            head_roll: Spring::new(0.0, 8.2, 0.78),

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
            scap_yaw: [Spring::new(0.0, 6.2, 0.86); 2],
            wrist_yaw: [Spring::new(0.0, 6.0, 0.84); 2],

            arm_l_pitch: Spring::new(0.03, 4.4, 0.86),
            arm_l_roll: Spring::new(-0.19, 4.6, 0.88),
            elbow_l: Spring::new(0.24, 5.0, 0.86),
            wrist_l_pitch: Spring::new(0.0, 6.0, 0.84),
            arm_r_pitch: Spring::new(0.03, 4.4, 0.86),
            arm_r_roll: Spring::new(0.19, 4.6, 0.88),
            elbow_r: Spring::new(0.24, 5.0, 0.86),
            wrist_r_pitch: Spring::new(0.0, 6.0, 0.84),

            finger_curl_l: mk_fingers(7.5),
            finger_curl_r: mk_fingers(7.5),
            finger_spread_l: Spring::new(0.02, 6.0, 0.86),
            finger_spread_r: Spring::new(0.02, 6.0, 0.86),
            // Heel lift is the slowest layer: weight settles before the free heel peels up.
            heel_l: Spring::new(0.0, 4.6, 0.90),
            heel_r: Spring::new(0.0, 4.6, 0.90),

            lock_spring: Spring::new(0.0, 7.5, 0.88),
            focus_x: Spring::new(0.0, 14.0, 0.90),
            focus_y: Spring::new(1.62, 14.0, 0.90),
            focus_z: Spring::new(2.2, 14.0, 0.90),
            hover_elapsed: 0.0,
            grips: [(); 2].map(|_| Grip {
                task: LEAVE,
                goal: [0.0; 4],
                at: [Spring::new(0.0, 12.0, 1.0); 4],
                height: 0.04,
                reach: 0.0,
                pace: 0.0,
                close: Spring::new(0.0, 30.0, 1.0),
                soft: [0.0; 5],
                behind: 0.0,
            }),
        };
        rig.step(0.016);
        rig
    }

    pub fn set_hover(&mut self, index: i32) {
        let clamped = if index >= 0 && index < 6 { index } else { -1 };
        if clamped != self.hover_index {
            self.hover_index = clamped;
            self.hover_elapsed = 0.0;
        }
    }

    pub fn set_look(&mut self, p: Vec3) {
        // One NaN would stay in the springs for good.
        if p.x.is_finite() && p.y.is_finite() && p.z.is_finite() {
            self.look = p;
        }
    }

    /// Sends a hand (0 = left on the page, 1 = right) to a plate of this height. `task` 1: it waits there with open fingers.
    /// TAKE: it takes the plate between two of them. LEAVE: it brings the plate to this place, lets go of it there, and
    /// leaves. `at` is the place between the fingertips, `yaw` the way the plate faces.
    pub fn set_grip(&mut self, hand: usize, task: u32, at: Vec3, yaw: f32, height: f32) {
        let (g, goal) = (&mut self.grips[hand], [at.x, at.y, at.z, yaw]);
        if !goal.iter().chain([&height]).all(|v| v.is_finite()) { return; }
        if g.reach == 0.0 {
            for (s, v) in g.at.iter_mut().zip(goal) { s.value = v; s.vel = 0.0; }
            g.soft[..4].copy_from_slice(&goal);
        }
        g.task = task;
        g.goal = goal;
        g.height = height;
    }

    /// Where a hand holds its plate: the place between the fingertips, the way the plate faces, and how far
    /// the fingers have closed.
    pub fn grip(&self, hand: usize) -> [f32; 5] {
        let (g, f) = (&self.grips[hand], self.pinch_point(hand));
        [f.x, f.y, f.z, g.at[3].value + g.behind, g.close.value]
    }

    fn pinch_point(&self, hand: usize) -> Vec3 {
        let side = hand as f32 * 2.0 - 1.0;
        self.bones[[B_HAND_L, B_HAND_R][hand] as usize]
            .transform_point(Vec3::new(-side * PINCH_OUT, -PINCH_ALONG, FINGERS[1].anchor.z))
    }

    pub fn step(&mut self, raw_dt: f32) {
        let dt = clamp(raw_dt, 0.0005, 0.05);
        self.time += dt;
        self.hover_elapsed += dt;

        // --- Spontaneous physiological breathing ---
        let breath = (self.time * 1.18).sin() * 0.5 + 0.5;
        let breath_slow = (self.time * 0.42).sin();

        // --- Glide to the point to look at ---
        let hovering = self.hover_index >= 0;
        let fx = self.focus_x.step(self.look.x, dt);
        let fy = self.focus_y.step(self.look.y, dt);
        let fz = self.focus_z.step(self.look.z, dt);

        // Compute relative angles from head origin
        let to_t = Vec3::new(fx, fy, fz).sub(self.head_eye_world);
        let horiz = (to_t.x * to_t.x + to_t.z * to_t.z).sqrt().max(1e-4);
        let total_yaw = clamp(to_t.x.atan2(to_t.z), -1.28, 1.28);
        let total_pitch = clamp(-to_t.y.atan2(horiz), -0.62, 0.56);

        let is_left = if hovering { self.hover_index < 3 } else { total_yaw < 0.0 };
        let side_sign = if is_left { -1.0f32 } else { 1.0f32 };
        let hover_amt = if hovering { 1.0 } else { 0.0 };

        // --- Distribute kinematics across the chain: gaze -> head -> neck -> thorax -> abdomen ---
        let mut t_yaw = clamp(total_yaw * 0.30, -0.34, 0.34);
        // The chest turns to the plate of a hand, and sooner to one that it goes to take than to one that it leaves.
        for coming in [false, true] {
            for g in self.grips.iter().filter(|g| (g.task != LEAVE) == coming) {
                t_yaw += (g.chest() / WAIST - t_yaw) * smoothstep(0.0, 0.12, g.reach);
            }
        }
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

        // Step springs (the gaze darts ahead; body carries graceful inertia)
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

        // The gaze absorbs the remaining target angle at once (true vestibulo-ocular reflex!)
        let achieved_yaw = thorax_yaw + neck_yaw + head_yaw;
        let achieved_pitch = thorax_pitch + neck_pitch + head_pitch;
        let eye_yaw_tgt = clamp(total_yaw - achieved_yaw, -0.44, 0.44);
        let eye_pitch_tgt = clamp(total_pitch - achieved_pitch, -0.30, 0.28);
        let eye_yaw = self.eye_yaw.step(eye_yaw_tgt, dt);
        let eye_pitch = self.eye_pitch.step(eye_pitch_tgt, dt);

        let wake = self.wake.step(hover_amt, dt);

        // Gaze lock & monochrome light pulse
        let angular_err = (total_yaw - achieved_yaw).abs() + (total_pitch - achieved_pitch).abs();
        let lock_tgt = if hovering && angular_err < 0.22 { 1.0 } else { 0.0 };
        let gaze_lock = self.lock_spring.step(lock_tgt, dt);
        self.telemetry_pulse = 0.28 + 0.14 * breath + 0.58 * gaze_lock * (0.85 + 0.15 * (self.time * 4.5).sin());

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
        let a_lr = self.arm_l_roll.step(if l_near { -0.220 - arm_lift * 0.24 } else { -0.190 - 0.010 * breath }, dt);
        let el_l = self.elbow_l.step(if l_near { 0.42 + arm_lift * 1.05 } else { 0.25 + 0.025 * breath }, dt);
        let wr_l = self.wrist_l_pitch.step(if l_near { -0.16 - 0.05 * tier } else { 0.03 }, dt);

        let a_rp = self.arm_r_pitch.step(if r_near { -0.18 - arm_lift * 0.90 } else if l_near { 0.08 } else { 0.03 - 0.015 * breath_slow }, dt);
        let a_rr = self.arm_r_roll.step(if r_near { 0.220 + arm_lift * 0.24 } else { 0.190 + 0.010 * breath }, dt);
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

        // World point on the visor midway between the pivots: the gaze starts here
        self.head_eye_world = head_m.transform_point(Vec3::new(0.0, EYE_LOCAL_Y, VISOR_Z));

        // Gaze pivots: the rotation leads the lines of light, the scale wakes them
        let gaze = Mat4::euler_yxz(eye_yaw, eye_pitch, 0.0).mul(Mat4::scale(Vec3::new(wake, wake, 1.0)));
        for (side, b_eye) in [(-1.0f32, B_EYE_L), (1.0, B_EYE_R)] {
            b[b_eye as usize] = head_m
                .mul(Mat4::translate(Vec3::new(side * EYE_LOCAL_X, EYE_LOCAL_Y, EYE_LOCAL_Z)))
                .mul(gaze);
        }

        // Sleeve chains: every bone of a chain maps rest positions in the first bone's frame
        let chain = |b: &mut [Mat4; MAX_BONES], first: u32, bones: [u32; 4], offs: [Vec3; 3]| {
            let mut rest = Vec3::ZERO;
            for (k, bone) in bones.into_iter().enumerate() {
                if k > 0 {
                    rest = rest.add(offs[k - 1]);
                }
                b[first as usize + k] = b[bone as usize].mul(Mat4::translate(rest.scale(-1.0)));
            }
        };
        chain(&mut b, B_NECK_SKIN, [B_THORAX, B_NECK_LOW, B_NECK_UP, B_HEAD], [NECK_LOW_OFF, NECK_UP_OFF, HEAD_OFF]);
        chain(&mut b, B_WAIST_SKIN, [B_PELVIS, B_AB_LOWER, B_AB_MID, B_THORAX], [AB_LOW_OFF, AB_MID_OFF, THORAX_OFF]);

        // Clavicles + Arms + 5-finger articulated hands
        for (side, b_cl, clav_lift, b_up, ap, ar, b_fo, el, b_ha, wr, b_fg, fc, spread) in [
            (-1.0f32, B_CLAV_L, clav_l, B_UPPER_ARM_L, a_lp, a_lr, B_FOREARM_L, el_l, B_HAND_L, wr_l, B_FINGERS_L, fc_l, spread_l),
            (1.0f32, B_CLAV_R, clav_r, B_UPPER_ARM_R, a_rp, a_rr, B_FOREARM_R, el_r, B_HAND_R, wr_r, B_FINGERS_R, fc_r, spread_r),
        ] {
            let is_near = (side < 0.0 && l_near) || (side > 0.0 && r_near);
            let k = (side > 0.0) as usize;
            let scap_yaw = self.scap_yaw[k].step(if is_near { side * 0.14 } else { -side * 0.06 * hover_amt }, dt);
            let scap_yaw = scap_yaw + (-side * PINCH_SHOULDER - scap_yaw) * smoothstep(0.0, 0.88, self.grips[k].reach);
            let clav_m = thorax_m
                .mul(Mat4::translate(Vec3::new(side * CLAV_X, CLAV_Y, CLAV_Z)))
                .mul(Mat4::euler_yxz(scap_yaw, 0.0, -side * clav_lift));
            b[b_cl as usize] = clav_m;

            let joint = clav_m.mul(Mat4::translate(Vec3::new(side * SHOULDER_FROM_CLAV_X, SHOULDER_FROM_CLAV_Y, SHOULDER_FROM_CLAV_Z)));
            let wrist_yaw = self.wrist_yaw[k].step(if is_near { -side * (0.24 + 0.06 * tier) } else { 0.0 }, dt);
            let mut up_m = joint.mul(Mat4::euler_yxz(side * 0.12, ap, ar));
            let mut elbow = el;
            let mut wrist = Mat4::translate(Vec3::new(0.0, -FOREARM_LEN, 0.0)).mul(Mat4::euler_yxz(wrist_yaw, wr, -side * 0.10));

            // A hand on its way to a plate: first the arm swings up to a place behind it, then the open fingers
            // come around its edges, and close.
            let other = self.grips[1 - k].reach;
            let g = &mut self.grips[k];
            g.behind = thorax_m.m[8].atan2(thorax_m.m[10]) - g.chest();
            let off = (0..3).map(|i| (g.at[i].value - g.goal[i]).powi(2)).sum::<f32>().sqrt() + 0.4 * g.behind.abs();
            let there = g.close.value > 0.5 || g.task == TAKE && g.reach > 0.82 && off < 0.018;
            let hold = if g.task != LEAVE { there } else { g.close.value > 0.95 && off > 0.012 };
            g.soft[4] += (hold as u32 as f32 - g.soft[4]) * (1.0 - (-30.0 * dt).exp());
            let close = g.close.step(g.soft[4], dt);
            // Both arms would meet in front of the chest: one waits until the other is well on its way down.
            let free = other < 0.60 || g.reach > other;
            let pace = if g.task != LEAVE && free || close > 0.1 { REACH_PACE } else { -REACH_PACE };
            g.pace += clamp(pace - g.pace, -REACH_PUSH * dt, REACH_PUSH * dt);
            g.reach = clamp(g.reach + g.pace * dt, 0.0, 1.0);
            if g.reach == 0.0 { g.pace = 0.0; }
            let reach = g.reach;
            let [px, py, pz, yaw] = [0, 1, 2, 3].map(|i| {
                g.soft[i] += (g.goal[i] - g.soft[i]) * (1.0 - (-22.0 * dt).exp());
                g.at[i].step(g.soft[i], dt)
            });
            let swing = smoothstep(0.0, 0.88, reach);
            if swing > 0.0 {
                let (s, c) = g.behind.sin_cos();
                let (px, pz, yaw) = (px * c + pz * s, pz * c - px * s, yaw + g.behind);
                let (face, right) = (Vec3::new(yaw.sin(), 0.0, yaw.cos()), Vec3::new(yaw.cos(), 0.0, -yaw.sin()));
                // It crosses low in front of the chest and rises beside the face, a little nearer to the viewer. Then it
                // moves back, and the plate slides between the open fingers.
                let rise = smoothstep(0.45, 1.0, reach) * (1.0 - smoothstep(0.15, 0.75, g.behind.abs()));
                let py = py - (py - PINCH_LOW).max(0.0) * (1.0 - rise);
                let (rho, lean) = (PINCH_TURN, pinch_lean(py));
                let tips = right.scale(-side * rho.cos()).sub(face.scale(rho.sin()));
                let along = Vec3::Y.scale(lean.cos()).add(tips.scale(lean.sin()));
                let out = tips.scale(lean.cos()).sub(Vec3::Y.scale(lean.sin()));
                let (x, y) = (out.scale(-side), along.scale(-1.0));
                let z = x.cross(y);
                let hand = Vec3::new(px, py, pz)
                    .add(Vec3::Z.scale(0.08 * (1.0 - smoothstep(0.75, 1.0, reach))))
                    .sub(along.scale(PINCH_ALONG))
                    .sub(out.scale(PINCH_OUT))
                    .sub(z.scale(FINGERS[1].anchor.z));
                let from = joint.transform_point(Vec3::ZERO);
                let way = hand.sub(from);
                let hand = from.add(way.scale(within(way.len(), UPPER_ARM_LEN + FOREARM_LEN, 0.05) / way.len()));
                let chest = |v: Vec3| thorax_m.transform_point(v).sub(thorax_m.transform_point(Vec3::ZERO));
                let pole = chest(Vec3::new(side * PINCH_ELBOW[0], PINCH_ELBOW[1], PINCH_ELBOW[2]));
                let (mid, hand) = two_bone_ik(from, hand, UPPER_ARM_LEN, FOREARM_LEN, pole);
                let (upper, fore) = (mid.sub(from).norm(), hand.sub(mid).norm());
                let bend = upper.dot(fore).min(1.0).acos();
                let (up, fwd) = (upper.scale(-1.0), fore.sub(upper.scale(upper.dot(fore))).norm());
                let held = Mat4::from_basis(from, up.cross(fwd), up, fwd);
                let fo_m = held.mul(Mat4::translate(Vec3::new(0.0, -UPPER_ARM_LEN, 0.0))).mul(Mat4::rot_x(-bend));
                up_m = up_m.blend(held, swing);
                elbow += (bend - elbow) * swing;
                wrist = wrist.blend(fo_m.inverse().mul(Mat4::from_basis(hand, x, y, z)), swing);
            }
            b[b_up as usize] = up_m;
            let fo_m = up_m.mul(Mat4::translate(Vec3::new(0.0, -UPPER_ARM_LEN, 0.0))).mul(Mat4::rot_x(-elbow));
            b[b_fo as usize] = fo_m;
            let ha_m = fo_m.mul(wrist);
            b[b_ha as usize] = ha_m;

            // Each chain flexes about its local z, toward the palm (-side x).
            for (fi, f) in FINGERS.iter().enumerate() {
                let split = if fi == 0 { THUMB_SPLIT } else { FINGER_SPLIT };
                let mut bends = split.map(|s| fc[fi] * s);
                let mut chain = if fi == 0 {
                    thumb_base(side, f.anchor)
                } else {
                    let fan = spread + if fi == 1 { -spread * swing } else { 0.0 };
                    Mat4::translate(Vec3::new(side * f.anchor.x, f.anchor.y, f.anchor.z)).mul(Mat4::rot_x(-FINGER_SPREAD[fi] * fan))
                };
                let mut hold = [0.0; 3];
                if fi < 2 {
                    // The index finger goes over the plate, the thumb under it.
                    let way = if fi == 0 { -1.0 } else { 1.0 };
                    let h = way * (0.5 * g.height + PINCH_OPEN * (1.0 - close) + PAD[fi].1);
                    let lean = pinch_lean(py); // as at the plate: with the tilt of the rising hand the finger would jerk
                    let to = (PINCH_ALONG + h * lean.cos(), PINCH_OUT - h * lean.sin());
                    let (first, mid) = bend_to(f, (-f.anchor.y, -f.anchor.x), PAD[fi].0, PAD[fi].2, way, to);
                    hold = [first, mid, mid * PAD[fi].2];
                    if fi == 0 {
                        // The thumb turns round to face the finger.
                        let (s, c) = first.sin_cos();
                        let (d, flex) = (Vec3::new(-side * s, -c, 0.0), Vec3::new(side * c, -s, 0.0));
                        let base = chain.transform_point(Vec3::ZERO);
                        chain = chain.blend(Mat4::from_basis(base, flex.scale(-side), d.scale(-1.0), flex.cross(d).scale(side)), swing);
                        hold[0] = 0.0;
                    }
                } else {
                    for (h, s) in hold.iter_mut().zip(split) { *h = PINCH_CURL[fi - 2] * s; }
                }
                chain = ha_m.mul(chain);
                for k in 0..3 {
                    bends[k] += (hold[k] - bends[k]) * swing;
                    if k > 0 {
                        chain = chain.mul(Mat4::translate(Vec3::new(0.0, -f.len[k - 1], 0.0)));
                    }
                    chain = chain.mul(Mat4::rot_z(-side * bends[k]));
                    b[(b_fg + 3 * fi as u32 + k as u32) as usize] = chain;
                }
            }
        }

        // --- Grounded legs via analytical 2-bone IK: toe caps stay PLANTED on Y = 0.0 ---
        for (side, b_th, b_kn, b_sh, b_ft, b_toe, heel) in [
            (-1.0f32, B_THIGH_L, B_KNEE_L, B_SHIN_L, B_FOOT_L, B_TOE_L, heel_l),
            (1.0f32, B_THIGH_R, B_KNEE_R, B_SHIN_R, B_FOOT_R, B_TOE_R, heel_r),
        ] {
            let hip_w = pelvis_m.transform_point(Vec3::new(side * HIP_X, HIP_Y_OFF, 0.0));
            // Planted stance with subtle natural toe-out; the heel lift rolls the foot about the toe hinge.
            let stance = Mat4::translate(Vec3::new(side * 0.114, ANKLE_Y, 0.010 * side)).mul(Mat4::rot_y(side * 0.10));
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

            // The kneecap splits the flexion, so it stays centred between thigh and calf.
            let kn_up = th_up.add(sh_up).norm();
            b[b_kn as usize] = Mat4::from_basis(knee_w, th_right, kn_up, th_right.cross(kn_up).norm());

            // Feet follow the planted target, not the IK clamp: a straight leg can fall ~2 mm short
            // of the floor, and that gap stays hidden inside the ankle drum instead of under the sole.
            b[b_ft as usize] = foot_m;
            b[b_toe as usize] = toe_m;
        }

        self.bones = b;
    }
}
