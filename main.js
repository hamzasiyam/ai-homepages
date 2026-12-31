import { BONE_COUNT, HumanoidRenderer, projectPoint } from "./renderer.js";

const SPECS = [
  {
    index: "01",
    title: "Architecture",
    body: "Sixty-six bone frames carry full, rounded ceramic shells over a matte black core. Every shell ends in a rolled edge, so each panel gap is real geometry. Only the black sleeves of the neck and waist flex.",
    metrics: [
      ["Rig Hierarchy", "66 Bone Frames"],
      ["Hand Articulation", "5 Fingers x 3 Phalanges"],
      ["Shell Material", "Clearcoat Ceramic"],
      ["Build Runtime", "Zero-Dependency Rust"],
    ],
  },
  {
    index: "02",
    title: "Perception",
    body: "Hovering triggers an authentic vestibulo-ocular sequence: two lights behind the black visor wake, blink, and dart ahead with micro-saccades, then hold the target while the helmet turns in to meet it.",
    metrics: [
      ["Eye Lead Omega", "26.0 rad/s"],
      ["Blink Cadence", "2.6 - 6.4 s"],
      ["Visor", "Smoked Black Glass"],
      ["Light Aperture", "45% Rest / 100% Lock"],
    ],
  },
  {
    index: "03",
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
    index: "04",
    title: "Telemetry",
    body: "Procedural geometry generation, physics integration, and matrix composition run inside a compact WebAssembly module written in pure Rust. Typed-array views expose bone palettes to WebGL2 without copying.",
    metrics: [
      ["Core Binary", "Rust -> wasm32"],
      ["External Crates", "None"],
      ["Memory Transfer", "Zero-Copy Float32"],
      ["Bone Buffer", "4.13 KB Uniform Block"],
    ],
  },
  {
    index: "05",
    title: "Material",
    body: "Cook-Torrance GGX shading pairs satin white shells with a thin clearcoat. The visor and the polished black joints mirror a hall of tall arched windows, while matte black sleeves absorb the light between them.",
    metrics: [
      ["Shadow Map", "1024 px Soft PCF"],
      ["Reflection", "Analytical Studio IBL"],
      ["Floor Optics", "Stencil Planar Mirror"],
      ["Tone Mapping", "Monochrome ACES"],
    ],
  },
  {
    index: "06",
    title: "Synthesis",
    body: "Restrained to pure black, white, and cool architectural grey inside an alabaster cyclorama chamber. Hairline optical sightlines project directly from the humanoid's live eye midpoint to hovered targets.",
    metrics: [
      ["Palette", "Monochrome Lab"],
      ["Navigation", "3 Left / 3 Right"],
      ["Post-Processing", "Soft Bloom + Film Grain"],
      ["Frame Control", "Orbit & Zoom"],
    ],
  },
];

const CAM_PRESETS = {
  full: { yaw: 0.0, pitch: 0.04, dist: 3.12, targetY: 0.86, fov: 35 },
  bust: { yaw: 0.42, pitch: 0.03, dist: 1.10, targetY: 1.47, fov: 30 },
  profile: { yaw: -0.95, pitch: 0.02, dist: 0.66, targetY: 1.55, fov: 30 },
};

const params = new URLSearchParams(window.location.search);
const shotMode = params.get("shot");
const initialHover = params.has("hover") ? parseInt(params.get("hover"), 10) : -1;
const initialPreset = params.get("cam") || "full";
const initialYaw = params.has("yaw") ? parseFloat(params.get("yaw")) : null;
const initialPitch = params.has("pitch") ? parseFloat(params.get("pitch")) : null;
const initialDist = params.has("dist") ? parseFloat(params.get("dist")) : null;
const initialTargetY = params.has("ty") ? parseFloat(params.get("ty")) : null;

async function boot() {
  const canvas = document.getElementById("scene");
  const statusEl = document.getElementById("status-readout");
  const perfEl = document.getElementById("perf-readout");
  const sightSvg = document.getElementById("sightline");
  const sightRay = document.getElementById("sight-ray");
  const sightOrigin = document.getElementById("sight-origin");
  const sightRing = document.getElementById("sight-ring");
  const menuButtons = Array.from(document.querySelectorAll(".menu-item"));
  const camButtons = Array.from(document.querySelectorAll("[data-cam]"));
  const drawer = document.getElementById("spec-drawer");

  const wasmRes = await fetch("./pkg/humanoid.wasm");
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
  const hud = () => new Float32Array(memBuf(), ex.engine_hud_ptr(eng), 10);

  const renderer = new HumanoidRenderer(canvas, verts, indices);
  perfEl.textContent = `${(verts.length / 12 / 1000).toFixed(1)}K vertices, ${(indices.length / 3 / 1000).toFixed(1)}K triangles`;

  // Camera state with smooth damped orbiting
  const p0 = CAM_PRESETS[initialPreset] || CAM_PRESETS.full;
  let cam = {
    yaw: initialYaw ?? p0.yaw,
    pitch: initialPitch ?? p0.pitch,
    dist: initialDist ?? p0.dist,
    targetY: initialTargetY ?? p0.targetY,
    fov: p0.fov,
  };
  let camGoal = { ...cam };

  function setPreset(name) {
    const p = CAM_PRESETS[name];
    if (!p) return;
    camGoal = { ...p };
    camButtons.forEach((b) => b.classList.toggle("is-active", b.dataset.cam === name));
  }
  camButtons.forEach((b) => {
    b.classList.toggle("is-active", b.dataset.cam === initialPreset);
    b.addEventListener("click", () => setPreset(b.dataset.cam));
  });

  // Hover & click wiring for 3 left + 3 right menu items
  let hoveredIdx = -1;
  let hoveredEl = null;

  function applyHover(idx) {
    hoveredIdx = idx;
    hoveredEl = idx >= 0 ? menuButtons[idx] : null;
    ex.engine_set_hover(eng, idx);
    document.body.classList.toggle("has-hover", idx >= 0);
    menuButtons.forEach((b, i) => b.classList.toggle("is-hovered", i === idx));
    if (idx >= 0) {
      statusEl.textContent = `Tracking ${SPECS[idx].title}`;
    } else {
      statusEl.textContent = "Drag to orbit, scroll to inspect";
    }
  }

  function openSpec(idx) {
    const s = SPECS[idx];
    document.getElementById("spec-index").textContent = s.index;
    document.getElementById("spec-title").textContent = s.title;
    document.getElementById("spec-body").textContent = s.body;
    const dl = document.getElementById("spec-metrics");
    dl.innerHTML = "";
    for (const [k, v] of s.metrics) {
      const dt = document.createElement("dt"); dt.textContent = k;
      const dd = document.createElement("dd"); dd.textContent = v;
      dl.append(dt, dd);
    }
    drawer.classList.add("is-open");
    drawer.setAttribute("aria-hidden", "false");
  }

  document.getElementById("spec-close").addEventListener("click", () => {
    drawer.classList.remove("is-open");
    drawer.setAttribute("aria-hidden", "true");
  });

  menuButtons.forEach((btn, i) => {
    btn.addEventListener("pointerenter", () => applyHover(i));
    btn.addEventListener("pointerleave", () => applyHover(-1));
    btn.addEventListener("focus", () => applyHover(i));
    btn.addEventListener("blur", () => applyHover(-1));
    btn.addEventListener("click", () => openSpec(i));
  });

  // Pointer orbit + idle gaze tracking + zoom
  let dragging = false;
  let lastX = 0;
  let lastY = 0;

  canvas.addEventListener("pointerdown", (e) => {
    dragging = true;
    lastX = e.clientX;
    lastY = e.clientY;
    canvas.setPointerCapture(e.pointerId);
  });

  window.addEventListener("pointermove", (e) => {
    const nx = (e.clientX / window.innerWidth) * 2 - 1;
    const ny = (e.clientY / window.innerHeight) * 2 - 1;
    ex.engine_set_pointer(eng, nx, ny, 1);

    if (dragging) {
      const dx = e.clientX - lastX;
      const dy = e.clientY - lastY;
      lastX = e.clientX;
      lastY = e.clientY;
      camGoal.yaw -= dx * 0.0075;
      camGoal.pitch = Math.max(-0.22, Math.min(0.68, camGoal.pitch + dy * 0.0055));
    }
  });

  window.addEventListener("pointerup", () => { dragging = false; });
  window.addEventListener("pointerleave", () => ex.engine_set_pointer(eng, 0, 0, 0));

  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    camGoal.dist = Math.max(0.42, Math.min(4.8, camGoal.dist + e.deltaY * 0.0018));
    // Gently lift camera target toward head as user zooms right in!
    const t = Math.max(0, Math.min(1, (2.2 - camGoal.dist) / 1.7));
    camGoal.targetY = 0.86 + t * 0.69;
  }, { passive: false });

  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      drawer.classList.remove("is-open");
      drawer.setAttribute("aria-hidden", "true");
    } else if (e.key === "1") setPreset("full");
    else if (e.key === "2") setPreset("bust");
    else if (e.key === "3") setPreset("profile");
  });

  canvas.addEventListener("webglcontextlost", (e) => {
    e.preventDefault();
    statusEl.textContent = "WebGL context lost. Reload page to resume.";
  });

  function resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    renderer.ensureSize(Math.floor(window.innerWidth * dpr), Math.floor(window.innerHeight * dpr));
  }
  window.addEventListener("resize", resize);
  resize();

  let prev = performance.now();
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) prev = performance.now();
  });

  // Deterministic pre-warm when capturing verification screenshots via ?hover=...
  if (initialHover >= 0 && initialHover < 6) {
    applyHover(initialHover);
    for (let i = 0; i < 65; i++) ex.engine_step(eng, 1 / 60);
  } else if (shotMode) {
    for (let i = 0; i < 12; i++) ex.engine_step(eng, 1 / 60);
  }

  function frame(now) {
    const dt = Math.min((now - prev) * 0.001, 0.05);
    prev = now;

    if (!shotMode) {
      ex.engine_step(eng, dt);
    }

    // Subtle responsive camera drift toward hovered side so composition breathes
    const hoverYawShift = hoveredIdx >= 0 ? (hoveredIdx < 3 ? -0.055 : 0.055) : 0;
    const ease = 1 - Math.exp(-dt * 5.2);
    cam.yaw += (camGoal.yaw + hoverYawShift - cam.yaw) * (shotMode ? 1 : ease);
    cam.pitch += (camGoal.pitch - cam.pitch) * (shotMode ? 1 : ease);
    cam.dist += (camGoal.dist - cam.dist) * (shotMode ? 1 : ease);
    cam.targetY += (camGoal.targetY - cam.targetY) * (shotMode ? 1 : ease);
    cam.fov += (camGoal.fov - cam.fov) * (shotMode ? 1 : ease);

    const eye = [
      Math.sin(cam.yaw) * Math.cos(cam.pitch) * cam.dist,
      cam.targetY + Math.sin(cam.pitch) * cam.dist,
      Math.cos(cam.yaw) * Math.cos(cam.pitch) * cam.dist,
    ];
    const target = [0, cam.targetY, 0];

    const hData = hud();
    const vp = renderer.render(bones(), hData, eye, target, cam.fov);

    // Update whisper-thin optical sightline from live eye world coords -> hovered menu button
    if (hoveredEl && hData[6] > 0.02) {
      const origin2D = projectPoint(vp, [hData[0], hData[1], hData[2]], window.innerWidth, window.innerHeight);
      if (origin2D) {
        const rect = hoveredEl.getBoundingClientRect();
        const tx = hoveredIdx < 3 ? rect.right + 14 : rect.left - 14;
        const ty = rect.top + rect.height * 0.5;
        sightRay.setAttribute("x1", origin2D[0].toFixed(1));
        sightRay.setAttribute("y1", origin2D[1].toFixed(1));
        sightRay.setAttribute("x2", tx.toFixed(1));
        sightRay.setAttribute("y2", ty.toFixed(1));
        sightOrigin.setAttribute("cx", origin2D[0].toFixed(1));
        sightOrigin.setAttribute("cy", origin2D[1].toFixed(1));
        sightRing.setAttribute("cx", tx.toFixed(1));
        sightRing.setAttribute("cy", ty.toFixed(1));
        sightRing.setAttribute("r", (11 - hData[6] * 4).toFixed(1));
        sightSvg.classList.add("is-active");
      }
    } else {
      sightSvg.classList.remove("is-active");
    }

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
  const s = document.getElementById("status-readout");
  if (s) s.textContent = `ERROR · ${err.message}`;
});
