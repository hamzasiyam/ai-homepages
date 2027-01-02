import { BONE_COUNT, HumanoidRenderer } from "./renderer.js";
import { Words } from "./words.js";

// Visitors see the bust view only. Set this to false to bring back the zoom (wheel or pinch) and the keys
// 1, 2 and 3 for the full, bust and profile views.
const BUST_ONLY = true;

const SPECS = [
  {
    title: "Architecture",
    body: "Sixty-six bone frames carry full, rounded ceramic shells over a matte black core. Every shell ends in a rolled edge, so each panel gap is real geometry. Only the black sleeves of the neck and waist flex.",
    metrics: [
      ["Rig Hierarchy", "66 Bone Frames"],
      ["Hand Articulation", "5 Fingers × 3 Phalanges"],
      ["Shell Material", "Clearcoat Ceramic"],
      ["Build Runtime", "Zero-Dependency Rust"],
    ],
  },
  {
    title: "Perception",
    body: "Hovering triggers an authentic vestibulo-ocular sequence: six lines of light in the edge of the black visor wake and run ahead of the turn, then fan out toward you and hold while the helmet settles on its target.",
    metrics: [
      ["Gaze Lead Omega", "26.0 rad/s"],
      ["Light Lines", "6 Edge Contours"],
      ["Visor", "Smoked Black Glass"],
      ["Line Spread", "1.1 - 6.2 mm"],
    ],
  },
  {
    title: "Kinematics",
    body: "Each gaze runs down the body: helmet, neck, chest, hips. The neck and waist sleeves blend along four bones each, so they twist without a crease. Analytical two-bone leg inverse kinematics keeps both toe caps planted while the free heel peels up through each weight shift.",
    metrics: [
      ["Neck and Waist", "4-Bone Sleeves"],
      ["Kneecaps", "Half-Flexion Split"],
      ["Ground Lock", "2-Bone Analytical IK"],
      ["Solver Method", "Sub-Stepped Springs"],
    ],
  },
  {
    title: "Telemetry",
    body: "Procedural geometry generation, physics integration, and matrix composition run inside a compact WebAssembly module written in pure Rust. Typed-array views expose bone palettes to WebGL2 without copying.",
    metrics: [
      ["Core Binary", "Rust to wasm32"],
      ["External Crates", "None"],
      ["Memory Transfer", "Zero-Copy Float32"],
      ["Bone Buffer", "4.13 KB Uniform Block"],
    ],
  },
  {
    title: "Material",
    body: "White lacquer, black glass, and polished steel all mirror one hall of arched windows and ceiling lamps, each as sharply as its own skin allows. Matte black sleeves absorb the light between them.",
    metrics: [
      ["Shadow Map", "1024 px Soft PCF"],
      ["Reflection", "512 px Baked Cube Map"],
      ["Floor Optics", "Stencil Planar Mirror"],
      ["Tone Mapping", "Monochrome ACES"],
    ],
  },
  {
    title: "Synthesis",
    body: "Restrained to pure black, white, and cool architectural grey inside an alabaster cyclorama chamber.",
    metrics: [
      ["Palette", "Monochrome Lab"],
      ["Navigation", "3 Left / 3 Right"],
      ["Post-Processing", "Soft Bloom + Film Grain"],
      ["Frame Control", BUST_ONLY ? "Orbit" : "Orbit & Zoom"],
    ],
  },
];

// Orbit angles and distance. The height and lens follow from the distance, see viewAt.
const CAM_PRESETS = {
  full: { yaw: 0.0, pitch: 0.04, dist: 3.12 },
  bust: { yaw: 0.42, pitch: 0.03, dist: 1.10 },
  profile: { yaw: -0.95, pitch: 0.02, dist: 0.66 },
};

// The plates of the menu hang this far in front of the robot, in m: its hands reach them there.
const WALL = 0.286;
// Where a hand holds a plate while its text is open: outward, up and toward the viewer from the middle of the bust, in
// m, and its turn. On a tall page the text needs that place, and the hand sinks into the mist with the plate.
const HOLD = [0.21, -0.12, 0.30], HOLD_TURN = -0.25, HOLD_IN_MIST = [0, -0.5, 0.2];
// The robot takes a plate with the hand of the other side, and its arm has room in front of the chest only when the
// viewer stands so far to that other side (rad), give or take.
const FACING = 0.30, FACING_ROOM = 0.20;

const params = new URLSearchParams(window.location.search);
const shotMode = params.get("shot");
const anyView = !BUST_ONLY || shotMode; // the screenshot tool still takes every view
const initialHover = params.has("hover") ? parseInt(params.get("hover"), 10) : -1;
const initialYaw = params.has("yaw") ? parseFloat(params.get("yaw")) : null;
const initialPitch = params.has("pitch") ? parseFloat(params.get("pitch")) : null;
const initialDist = anyView && params.has("dist") ? parseFloat(params.get("dist")) : null;
const initialTargetY = anyView && params.has("ty") ? parseFloat(params.get("ty")) : null;

const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));

// The scene draws the menu, plates with a word each. The HTML text is transparent then, and stays
// for the layout, the pointer, and screen readers. It shows when the scene cannot draw them.
function sceneHasWords(on) {
  document.body.classList.toggle("has-words", on);
}

function showError(text) {
  document.getElementById("page-error").textContent = text;
  sceneHasWords(false);
}

async function boot() {
  sceneHasWords(true);
  const canvas = document.getElementById("scene");
  const rails = document.querySelectorAll(".menu-rail");
  const menuButtons = Array.from(document.querySelectorAll(".menu-item"));
  const labels = menuButtons.map((b) => b.querySelector(".item-label"));
  const spec = document.getElementById("spec");
  const title = document.getElementById("spec-title");
  const closeButton = document.getElementById("spec-close");

  const { fontWeight, fontFamily, fontSize, letterSpacing } = getComputedStyle(labels[0]);
  const fontReady = document.fonts.load(`${fontWeight} 1em ${fontFamily}`).catch(() => {});

  // The browser builds the shaders while the robot loads.
  const renderer = new HumanoidRenderer(canvas);
  const wordShaders = Words.start(renderer.gl);
  canvas.addEventListener("webglcontextlost", (e) => {
    e.preventDefault();
    canvas.style.visibility = "hidden"; // Safari keeps the last picture: each word would show twice
    showError("WebGL context lost. Reload page to resume.");
  });
  canvas.addEventListener("webglcontextrestored", () => window.location.reload());

  const wasmRes = await window.robot; // on its way since index.html
  if (!wasmRes.ok) throw new Error(`Failed to fetch humanoid.wasm (${wasmRes.status})`);
  const { instance } = await WebAssembly.instantiate(await wasmRes.arrayBuffer(), {});
  const ex = instance.exports;
  if (ex.engine_bone_count() !== BONE_COUNT) {
    throw new Error(`pkg/humanoid.wasm has ${ex.engine_bone_count()} bones, renderer expects ${BONE_COUNT}: rebuild with build.ps1`);
  }
  const eng = ex.engine_create();

  const memBuf = () => ex.memory.buffer;
  const verts = new Float32Array(memBuf(), ex.engine_verts_ptr(eng), ex.engine_verts_len(eng));
  const indices = new Uint32Array(memBuf(), ex.engine_indices_ptr(eng), ex.engine_indices_len(eng));
  const bones = () => new Float32Array(memBuf(), ex.engine_bones_ptr(eng), ex.engine_bone_count() * 16);

  // A slow font must not hold back the robot for long.
  await Promise.race([fontReady, new Promise((ok) => setTimeout(ok, 2500))]);
  const words = new Words(renderer.gl, labels.map((l) => l.textContent.toUpperCase()),
    [fontWeight, fontFamily, parseFloat(letterSpacing) / parseFloat(fontSize)], wordShaders);
  sceneHasWords(words.ready);
  renderer.load(verts, indices);

  let W = 1, H = 1, tall = false, shore = 0, labelEm = 1, titleEm = 1;
  let share = 1; // of the full resolution, see keepPace
  function resize() {
    W = window.innerWidth;
    H = window.innerHeight;
    tall = window.matchMedia("(max-aspect-ratio: 9/10)").matches; // same split as in style.css
    shore = 1 - 2 * rails[0].getBoundingClientRect().top / H; // top of the words, -1..1
    labelEm = parseFloat(getComputedStyle(labels[0]).fontSize);
    titleEm = parseFloat(getComputedStyle(title).fontSize);
    const dpr = Math.min(window.devicePixelRatio || 1, 2) * share;
    renderer.ensureSize(Math.floor(W * dpr), Math.floor(H * dpr));
  }
  window.addEventListener("resize", resize);
  resize();

  // ---- Camera: an orbit around the figure, damped
  const p0 = CAM_PRESETS[anyView && params.get("cam")] || CAM_PRESETS.bust;
  const cam = { yaw: initialYaw ?? p0.yaw, pitch: initialPitch ?? p0.pitch, dist: initialDist ?? p0.dist };
  let camGoal = { ...cam };
  const lens = [0, 0];       // where the figure stands on the page, from the middle, in half pages
  const mist = [0, 0, 0, 0]; // see render() in renderer.js
  const lean = [0, 0];       // the viewer leans toward the pointer, -1..1
  let view = null;

  // What an orbit distance shows: the whole figure from far, the bust near, the face closest.
  function viewAt({ yaw, pitch, dist }) {
    const far = clamp((dist - 1.10) / 2.02, 0, 1);
    // The bust needs room beside it for the words, and their size in style.css has the same 1.9.
    // A tall page shows it above them instead.
    const room = tall ? clamp(0.6 * H / W, 1.2, 1.35) : clamp(1.9 * H / W, 1, 2.1);
    const d = dist * (room + (1 - room) * far);
    const y = initialTargetY ?? 1.47 - 0.61 * far + 0.08 * clamp((1.10 - dist) / 0.44, 0, 1);
    const back = [Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), Math.cos(yaw) * Math.cos(pitch)];
    return { yaw, pitch, dist: d, back, target: [0, y, 0], eye: [back[0] * d, y + back[1] * d, back[2] * d], fov: 30 + 5 * far, lens, mist };
  }

  // The place in the room this far to the right, up, and toward the viewer from the middle of a view.
  function place(right, up, near, { yaw, pitch, back, target } = view) {
    const sp = Math.sin(pitch);
    return [
      back[0] * near + Math.cos(yaw) * right - Math.sin(yaw) * sp * up,
      target[1] + back[1] * near + Math.cos(pitch) * up,
      back[2] * near - Math.sin(yaw) * right - Math.cos(yaw) * sp * up,
    ];
  }

  // m in the room for 1 px on the page, at a share k of the way to the figure
  const wall = () => 1 - WALL / view.dist; // where the plates hang, as such a share
  const scaleAt = (k) => 2 * Math.tan(view.fov * Math.PI / 360) * view.dist * k / H;

  // The place behind a spot on the page, at a share k of the way to the figure, and back: [x, y, k].
  function behind(x, y, k, from = view) {
    const m = scaleAt(k), [right, up] = from.lens;
    return place((x - W / 2 * (1 + right)) * m, (H / 2 * (1 - up) - y) * m, view.dist * (1 - k), from);
  }

  function onPage([x, y, z]) {
    const { yaw, pitch, dist, back, target } = view;
    const right = x * Math.cos(yaw) - z * Math.sin(yaw), deep = x * Math.sin(yaw) + z * Math.cos(yaw);
    const k = 1 - (deep * Math.cos(pitch) + (y - target[1]) * back[1]) / dist, m = scaleAt(k);
    const up = (y - target[1]) * Math.cos(pitch) - deep * Math.sin(pitch);
    return [W / 2 * (1 + lens[0]) + right / m, H / 2 * (1 - lens[1]) - up / m, k];
  }

  // ---- Menu: hovering an item turns the robot to it, a click opens its text
  let hoveredIdx = -1;
  let openIdx = -1;
  let active = -1;           // the item the robot looks at
  let opener = null;         // takes the focus back when its text closes
  let pointer = null;
  let letGo;                 // timer: the pointer has left a word

  function update() {
    active = openIdx >= 0 ? openIdx : hoveredIdx;
    ex.engine_set_hover(eng, active);
  }

  function applyHover(idx) {
    clearTimeout(letGo);
    hoveredIdx = idx;
    update();
  }

  function openSpec(idx, byKeyboard) {
    const s = SPECS[idx];
    title.textContent = s.title;
    document.getElementById("spec-body").textContent = s.body;
    const dl = document.getElementById("spec-metrics");
    dl.innerHTML = "";
    for (const [k, v] of s.metrics) {
      const dt = document.createElement("dt"); dt.textContent = k;
      const dd = document.createElement("dd"); dd.textContent = v;
      dl.append(dt, dd);
    }
    document.getElementById("spec-text").scrollTop = 0;
    spec.classList.toggle("is-left", idx < 3);
    opener = byKeyboard ? menuButtons[idx] : null; // focus turns the robot, a pointer already does
    showSpec(idx);
    closeButton.focus({ preventScroll: true });
  }

  function closeSpec() {
    if (openIdx < 0) return;
    showSpec(-1);
    opener?.focus({ preventScroll: true });
  }

  function showSpec(idx) {
    openIdx = idx;
    spec.classList.toggle("is-open", idx >= 0);
    spec.inert = idx < 0;
    rails.forEach((r) => { r.inert = idx >= 0; });
    update();
  }

  // The second click of a double click on a menu word can land here: the text is only just opening.
  closeButton.addEventListener("click", (e) => { if (e.detail < 2) closeSpec(); });
  menuButtons.forEach((btn, i) => {
    btn.addEventListener("pointerenter", () => applyHover(i));
    // Long enough to reach the next word: the robot glides there and does not drop its pose on the way.
    btn.addEventListener("pointerleave", () => { letGo = setTimeout(applyHover, 300, -1); });
    btn.addEventListener("focus", () => applyHover(i));
    btn.addEventListener("blur", () => applyHover(-1));
    btn.addEventListener("click", (e) => openSpec(i, e.detail === 0));
  });

  // ---- Pointer: drag to orbit, scroll or pinch to zoom (see BUST_ONLY)
  const held = new Map();    // the mouse button or the fingers on the scene: where each one is
  let moved = 0;             // px, since the first one went down
  const zoom = (dist) => { if (anyView) camGoal.dist = clamp(dist, 0.42, 4.8); };
  const span = () => { const [a, b] = held.values(); return Math.hypot(a.x - b.x, a.y - b.y); };

  canvas.addEventListener("pointerdown", (e) => {
    if (e.button || held.size > 1) return; // the right button, a third finger
    moved = held.size ? Infinity : 0;      // two fingers are never a click
    held.set(e.pointerId, { x: e.clientX, y: e.clientY });
    canvas.setPointerCapture(e.pointerId);
  });

  window.addEventListener("pointermove", (e) => {
    const was = held.get(e.pointerId), at = { x: e.clientX, y: e.clientY };
    if (e.isPrimary) pointer = at;
    if (!was) return;
    const apart = held.size > 1 && span();
    held.set(e.pointerId, at);
    if (apart) return zoom(camGoal.dist * apart / span());
    const dx = at.x - was.x, dy = at.y - was.y;
    moved += Math.abs(dx) + Math.abs(dy);
    camGoal.yaw -= dx * 0.0075;
    turned = false; // the visitor chose this view: it stays
    camGoal.pitch = clamp(camGoal.pitch + dy * 0.0055, -0.22, 0.68);
  });

  window.addEventListener("pointerup", (e) => {
    if (held.delete(e.pointerId) && moved < 6) closeSpec(); // a plain click beside the text
  });
  window.addEventListener("pointercancel", (e) => { held.delete(e.pointerId); });
  document.documentElement.addEventListener("pointerleave", (e) => { if (e.isPrimary) pointer = null; });

  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    // A pinch on a touchpad comes as a wheel with Ctrl, 100 for each factor of e. The limit is for a real wheel.
    zoom(e.ctrlKey ? camGoal.dist * Math.exp(clamp(e.deltaY, -25, 25) / 100) : camGoal.dist + e.deltaY * 0.0018);
  }, { passive: false });

  window.addEventListener("keydown", (e) => {
    const preset = { 1: "full", 2: "bust", 3: "profile" }[e.key];
    if (e.key === "Escape") closeSpec();
    else if (preset && anyView) camGoal = { ...CAM_PRESETS[preset] };
  });

  // ---- Motion: everything glides to its goal, and the camera starts there
  const calm = shotMode || window.matchMedia("(prefers-reduced-motion: reduce)").matches; // no swaying view
  const glide = (list, key, goal, rate, dt) => {
    list[key] += (goal - list[key]) * (shotMode || !view ? 1 : 1 - Math.exp(-dt * rate));
  };
  // Starts gently too: a critically damped spring like the ones that move the hands
  const swing = (list, key, goal, dt) => {
    const speed = list.speed ??= [0, 0], off = list[key] - goal, push = speed[key] + 12 * off;
    const left = shotMode || !view ? 0 : Math.exp(-12 * dt);
    list[key] = goal + (off + push * dt) * left;
    speed[key] = (speed[key] - 12 * push * dt) * left;
  };
  const pose = (i) => ({ text: i, left: i < 3, x: 0, y: 0, em: 1, far: 1, half: [0, 0], turn: 0, rise: -1, glass: 0, fly: 0, held: 0 });
  const plates = labels.map((_, i) => pose(i));
  const head = { ...pose(0), fly: 1, way: 0 }; // the letters that fly from the plate to the head of the text

  // How far a view has to turn back (rad) until a hand reaches the plates on this side. From behind it goes around the
  // way that the head looks already, over the shoulder.
  function astray(yaw, side) {
    const to = yaw + FACING * side, turn = to - 2 * Math.PI * Math.round((to + 0.25 * side) / (2 * Math.PI));
    return turn - clamp(turn, -FACING_ROOM, FACING_ROOM);
  }

  let spin = 0;              // rad/s: the view turns by itself to let the robot take a plate, and back afterwards
  let most = Infinity;       // rad: no drag turns it away again meanwhile
  let turned = false;

  function turnToPlate(side, busy, dt) {
    let over = 0;
    if (busy) {
      const was = astray(camGoal.yaw, side);
      over = clamp(was, -most, most);
      camGoal.yaw += over - was;
      camGoal.pitch = clamp(camGoal.pitch, -0.1, 0.3);
      turned = true;
    } else if (turned && active < 0) {
      const away = camGoal.yaw - CAM_PRESETS.bust.yaw;
      over = away - 2 * Math.PI * Math.round(away / (2 * Math.PI));
    }
    most = busy ? Math.abs(over) : Infinity;
    // Starts and ends gently, and a turn from behind takes its time.
    spin += (clamp(-4.5 * over, -2.1, 2.1) - spin) * (1 - Math.exp(-18 * dt));
    camGoal.yaw += spin * dt;
  }

  const home = () => [0, tall ? 0.36 + 0.5 * shore : 0]; // lens while no text is open

  function moveCamera(dt, time) {
    const held = hands.find((h) => h.holds)?.item ?? openIdx, busy = held >= 0, at = busy ? held : active;
    const side = at < 0 ? 0 : at < 3 ? -1 : 1, up = taken();
    turnToPlate(side, busy, dt);
    (up ? [beside().lens, tall ? 0.5 : 0] : home()).forEach((goal, i) => swing(lens, i, goal, dt));
    swing(mist, 0, up ? 0.02 : shore, dt);
    swing(mist, 1, up ? 0.36 : shore + 0.4, dt);
    glide(mist, 3, up ? 0.5 : 0.15, up ? 2 : 4.5, dt); // closes over the hand that has the plate
    mist[2] = tall ? 1 : 0;

    glide(lean, 0, calm ? 0 : pointer ? 2 * pointer.x / W - 1 : 0.35 * Math.sin(time * 0.31), 3, dt);
    glide(lean, 1, calm ? 0 : pointer ? 2 * pointer.y / H - 1 : 0.25 * Math.sin(time * 0.23), 3, dt);
    glide(cam, "yaw", camGoal.yaw + (busy ? 0 : 0.055 * side), busy ? 9 : 5.2, dt);
    glide(cam, "pitch", camGoal.pitch, 5.2, dt);
    glide(cam, "dist", busy ? CAM_PRESETS.bust.dist : camGoal.dist, 5.2, dt);
    view = viewAt({ ...cam, yaw: cam.yaw + 0.035 * lean[0], pitch: cam.pitch - 0.02 * lean[1] });
  }

  // Each plate on the wall, where its HTML label stands
  function poseWords(dt) {
    plates.forEach((w, i) => {
      const inHand = hands[+(i < 3)].item === i, on = i === active && openIdx < 0 && !inHand;
      glide(w, "rise", i === openIdx ? (w.held < 0.5 ? 1 : tall ? -1 : 0) : openIdx >= 0 && !inHand ? -1 : on ? 1 : 0, 8, dt);
      glide(w, "glass", on ? 1 : 0, 9, dt);
      const from = labels[i].getBoundingClientRect();
      w.x = from.left + from.width / 2;
      w.y = from.top + from.height / 2;
      w.em = labelEm;
      w.far = view.dist - WALL;
      w.half = [from.width / 2 / labelEm, from.height / 2 / labelEm];
      w.turn = (tall ? 0.4 : 0.85) * (1 - 2 * w.x / W); // along a round wall, so perspective slants it
    });
  }

  // ---- Hands: on a click the one of the other side takes the plate between two fingers, holds it beside the text, and
  // hangs it back in the end
  const hands = [0, 1].map(() => ({ item: -1, holds: false, goal: [0, 0, 0, 0, 0.03] }));
  const taken = () => openIdx >= 0 && hands.some((h) => h.holds && h.item === openIdx); // the plate of the open text
  const grips = (k) => new Float32Array(memBuf(), ex.engine_grips_ptr(eng) + 20 * k, 5);

  // From the middle of a plate to the place between the fingers, close to its end at the robot
  function toFingers(w, yaw) {
    const em = labelEm * scaleAt(wall()), in_ = (w.left ? 1 : -1) * (w.half[0] - 1.2 * w.half[1]) * em, up = 0.78 * Math.max(w.rise, 0) * em;
    return [Math.cos(yaw) * in_ + Math.sin(yaw) * up, 0, -Math.sin(yaw) * in_ + Math.cos(yaw) * up];
  }

  // For the open text: how far the robot steps aside (lens), and where its hand holds the plate, clear of the text. In a
  // narrow window the robot steps further, because the hand needs 0.18 m beside the middle of the chest.
  function beside() {
    const w = plates[openIdx], side = w.left ? -1 : 1, hold = ([right, up, near]) => place(side * right, up, near);
    if (tall) return { lens: 0, at: hold(HOLD_IN_MIST) };
    // In half pages from the middle of the page: the edge of the text, 28 px and the plate
    const text = spec.getBoundingClientRect(), m = scaleAt(1 - HOLD[2] / view.dist) * W / 2;
    const plate = (2 * w.half[0] - 1.2 * w.half[1]) * labelEm * scaleAt(wall()) / m;
    const full = (w.left ? 2 * text.right / W - 1 : 1 - 2 * text.left / W) + 56 / W + plate;
    const aside = clamp(full + 0.18 / m, 0.44, 0.56);
    return { lens: -side * aside, at: hold([clamp((aside - full) * m, 0.08, HOLD[0]), HOLD[1], HOLD[2]]) };
  }

  function moveHands() {
    hands.forEach((hand, k) => {
      // It sets out in the last part of the turn. Its goal is where the plate will be when the robot stands still.
      const closed = grips(k)[4], far = astray(cam.yaw, k ? -1 : 1), front = view.yaw - far;
      const wanted = openIdx >= 0 && +(openIdx < 3) === k && (hand.holds || Math.abs(far) < 0.6) ? openIdx : -1;
      if (closed < 0.1) hand.item = wanted;
      const i = hand.item, on = i >= 0 && i === wanted;
      hand.holds = closed > 0.95 && (hand.holds || on);
      if (i >= 0) {
        const w = plates[i], side = w.left ? -1 : 1, out = hand.holds && on, yaw = front + (out ? side * HOLD_TURN : w.turn);
        const then = { ...viewAt({ ...cam, yaw: front, pitch: view.pitch }), lens: home() };
        const at = out ? beside().at : behind(w.x, w.y, wall(), then).map((v, n) => v + toFingers(w, yaw)[n]);
        hand.goal = [...at, yaw, 2 * w.half[1] * labelEm * scaleAt(wall())];
      }
      ex.engine_set_grip(eng, k, !on ? 0 : Math.abs(far) > 0.02 ? 1 : 2, ...hand.goal);
    });
  }

  // A plate in a hand, and the letters that leave it for the head of the text
  function carry(dt) {
    plates.forEach((w, i) => {
      const k = +(i < 3), [x, y, z, yaw] = grips(k), to = toFingers(w, yaw);
      glide(w, "held", hands[k].holds && hands[k].item === i ? 1 : 0, 20, dt);
      const [px, py, far] = onPage([x - to[0], y - to[1], z - to[2]]);
      const mix = (key, goal) => { w[key] += (goal - w[key]) * w.held; };
      mix("x", px);
      mix("y", py);
      mix("em", labelEm * wall() / far);
      mix("far", far * view.dist);
      mix("turn", yaw - view.yaw);
    });
    const up = taken();
    spec.classList.toggle("is-shown", up);
    if (up) head.text = openIdx;
    glide(head, "way", up ? 1 : 0, up ? 7 : 10, dt);
    const w = plates[head.text], to = title.getBoundingClientRect(), f = head.way * head.way * (3 - 2 * head.way);
    head.rise = head.way > 0.03 ? 0 : -1;
    head.x = w.x + (to.left + words.widths[head.text] * titleEm / 2 - w.x) * f;
    head.y = w.y + (to.top + to.height / 2 - w.y) * f;
    head.em = w.em + (titleEm - w.em) * f;
    head.half = w.half;
    head.far = 0.1; // in front of all
    head.turn = w.turn * (1 - f);
  }

  function lookThrough(x, y, k) { ex.engine_set_look(eng, ...behind(x, y, k)); }

  function aim(time) {
    if (active >= 0) {
      const w = plates[active];
      lookThrough(w.x, w.y, w.held > 0.5 ? 0.5 : 0.66);
    } else if (pointer) {
      lookThrough(pointer.x, pointer.y, 0.45);
    } else {
      const yaw = view.yaw + 0.09 * Math.sin(time * 0.42);
      ex.engine_set_look(eng, 2 * Math.sin(yaw), 1.6 + 0.04 * Math.sin(time * 0.65), 2 * Math.cos(yaw));
    }
  }

  // ---- Pace: a graphics card that is too slow for this window gets fewer pixels
  const GOOD = 1 / 45;       // s per frame
  let times = [], spent = 0; // s: the frames of this second
  let limit = GOOD;          // s per frame that call for a cut
  let cut = null;            // pace and share before the last cut, until a good second follows
  let good = 0, patience = 3; // good seconds, and how many it takes to try more pixels

  function keepPace(gap) {
    times.push(gap);
    spent += gap;
    if (spent < 1 || times.length < 5) return;
    const pace = times.sort((a, b) => a - b)[times.length >> 1]; // the middle one: a hiccup does not count
    times = [];
    spent = 0;
    if (pace < GOOD) {
      cut = null;
      limit = GOOD;
      if (share === 1 || ++good < patience) return;
      share = Math.min(1, share * 1.25); // something else may have kept the card busy
    } else if (cut && pace > 0.85 * cut.pace) {
      share = cut.share; // fewer pixels did not help: the screen or the battery sets this pace
      limit = 1.5 * pace;
      cut = null;
    } else if (pace > limit) {
      cut = { pace, share };
      share = Math.max(0.4, share * Math.sqrt(0.015 / pace));
      patience *= 2;
    } else return;
    good = 0;
    resize();
  }

  let prev = performance.now();
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) prev = performance.now();
  });

  // ?hover=... starts on that item, already turned to it
  if (initialHover >= 0 && initialHover < 6) applyHover(initialHover);

  function frame(now) {
    const gap = Math.max(now - prev, 0) * 0.001; // a frame can carry a time before the start
    const dt = Math.min(gap, 0.25);
    prev = now;
    const time = shotMode ? 0 : now * 0.001;

    keepPace(gap);
    moveCamera(dt, time);
    poseWords(dt);
    moveHands();
    aim(time);
    // The rig takes at most 0.05 s at once. A still for the screenshot tool settles first.
    const steps = shotMode ? 90 : Math.ceil(dt / 0.05);
    for (let i = steps; i > 0; i--) ex.engine_step(eng, shotMode ? 1 / 60 : dt / steps);
    carry(dt);

    // The words run back to a point behind the figure, seen from where the viewer leans.
    const from = [W / 2 * (1 + lens[0] + 0.3 * lean[0]), H / 2 * (1 - lens[1] + 0.3 * lean[1]), H / 2 / Math.tan(view.fov * Math.PI / 360)];
    renderer.render(bones(), ex.engine_pulse(eng), time, view, () => words.ready && words.draw([W, H], from, renderer.view, renderer.proj, [...plates, head]));

    if (shotMode) {
      if (params.get("upload")) {
        const name = params.get("upload");
        fetch(`/__shot/${encodeURIComponent(name)}`, {
          method: "POST",
          body: canvas.toDataURL("image/png"),
        }).finally(() => { window.__SHOT_READY = true; });
      } else {
        window.__SHOT_READY = true;
      }
      return;
    }
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

boot().catch((err) => {
  console.error(err);
  showError(`ERROR · ${err.message}`);
});
