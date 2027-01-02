// Tests for main.js, renderer.js and words.js. Run them with: node --test
// They need no browser and no package: the real WebAssembly module runs against small stand-ins for
// WebGL, the 2D canvas and the page. What the shaders draw is not tested here.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { afterEach, describe, it, mock } from "node:test";
import { BONE_COUNT, HumanoidRenderer, link, mat4LookAt, mat4Mul, mat4Ortho, mat4Perspective, ready } from "../renderer.js";
import { Words } from "../words.js";

const read = (name) => readFileSync(new URL(`../${name}`, import.meta.url));
const HTML = String(read("index.html")), CSS = String(read("style.css")), MAIN = String(read("main.js"));
const ROBOT = HTML.match(/window\.robot = fetch\("\.\/([^"]+)"\)/)[1], WASM = read(ROBOT);
const LABELS = [...HTML.matchAll(/class="item-label">([^<]+)</g)].map((m) => m[1]);
const EM = 64; // texture pixels per em in words.js

const near = (got, want, tol = 1e-5) =>
  [].concat(want).forEach((w, i) => assert.ok(Math.abs([].concat(got)[i] - w) <= tol, `${got} is not ${want}`));

// --- Stand-ins ------------------------------------------------------------------------------

const uniforms = (program) => [...program.src.matchAll(/uniform (?:\w+ )+(\w+);/g)].map((m) => m[1]);

// A WebGL2 context that notes every call. A constant is its own name: gl.BLEND === "BLEND".
function fakeGl({ links = true, log = "" } = {}) {
  const calls = [];
  const copy = (a) => (ArrayBuffer.isView(a) || Array.isArray(a) ? a.slice() : a); // the page reuses its arrays
  const answers = {
    createProgram: () => ({ src: "" }),
    shaderSource: (shader, src) => { shader.src = src; },
    attachShader: (program, shader) => { program.src += shader.src; },
    getShaderInfoLog: () => log,
    getProgramParameter: (program, what) => (what === "ACTIVE_UNIFORMS" ? uniforms(program).length : links),
    getProgramInfoLog: () => "no vP",
    getActiveUniform: (program, i) => ({ name: uniforms(program)[i] }),
    getUniformLocation: (program, name) => (uniforms(program).includes(name) ? name : null),
  };
  return new Proxy({
    calls,
    of: (name) => calls.filter((c) => c[0] === name).map((c) => c.slice(1)),
    last: (name, first) => calls.findLast((c) => c[0] === name && c[1] === first)?.slice(2),
  }, {
    get(own, name) {
      if (name in own) return own[name];
      if (/^[A-Z]/.test(name)) return name;
      return (...args) => {
        calls.push([name, ...args.map(copy)]);
        return answers[name] ? answers[name](...args) : name.startsWith("create") ? { made: name } : undefined;
      };
    },
  });
}

// A 2D canvas that draws each letter as a disc, so the true distance to the outline is known.
const LETTER = 48, RADIUS = 20, CAPITAL = 48; // px: width, size, height of a letter
function fakeCanvas({ noise = 0 } = {}) {
  const discs = [], texts = [], size = { width: 300, height: 150 }, canvas = {};
  const plain = { font: "10px sans-serif", letterSpacing: "0px" };
  const step = () => LETTER + parseFloat(ctx.letterSpacing);
  const ctx = {
    canvas, discs, texts, ...plain,
    measureText: (t) => ({ width: step() * t.length, actualBoundingBoxAscent: CAPITAL }),
    fillText(t, x, y) {
      texts.push([t, x, y, ctx.font]);
      [...t].forEach((_, k) => discs.push([x + step() * k + LETTER / 2, y - CAPITAL / 2]));
    },
    getImageData(_x, _y, w, h) {
      const data = new Uint8ClampedArray(w * h * 4).fill(noise);
      for (const [cx, cy] of discs) {
        for (let y = Math.floor(cy - RADIUS - 1); y <= cy + RADIUS + 1; y++) {
          for (let x = Math.floor(cx - RADIUS - 1); x <= cx + RADIUS + 1; x++) {
            data[(y * w + x) * 4 + 3] = 255 * (RADIUS + 0.5 - Math.hypot(x + 0.5 - cx, y + 0.5 - cy));
          }
        }
      }
      return { data };
    },
  };
  for (const side of ["width", "height"]) {
    Object.defineProperty(canvas, side, {
      get: () => size[side],
      set(v) { size[side] = v; Object.assign(ctx, plain); discs.length = 0; }, // as in a browser
    });
  }
  canvas.getContext = () => ctx;
  return canvas;
}

class Element {
  constructor(page, text = "") {
    const names = new Set();
    Object.assign(this, { page, textContent: text, children: [], heard: {}, style: {}, inert: false, box: { left: 0, top: 0, width: 0, height: 0 } });
    this.classList = { contains: (n) => names.has(n), toggle: (n, on) => { on ? names.add(n) : names.delete(n); } };
  }
  addEventListener(type, fn) { (this.heard[type] ??= []).push(fn); }
  fire(type, e = {}) { for (const fn of this.heard[type] ?? []) fn({ preventDefault() {}, isPrimary: true, button: 0, ...e }); }
  append(...more) { this.children.push(...more); }
  set innerHTML(_) { this.children = []; }
  getBoundingClientRect() { return this.box; }
  setPointerCapture() {}
  toDataURL() { return "data:image/png;base64,AAAA"; }
  focus() {
    const before = this.page.focused;
    this.page.focused = this;
    before?.fire("blur");
    this.fire("focus");
  }
}

// main.js with the switch BUST_ONLY set to one side. It runs from a data URL, which needs whole addresses.
const switched = (bustOnly) => "data:text/javascript," + encodeURIComponent(
  MAIN.replace(/BUST_ONLY = \w+/, `BUST_ONLY = ${bustOnly}`).replaceAll('from "./', `from "${new URL("../", import.meta.url)}`));

// Starts main.js on a page made from index.html, and runs its frames by hand.
let started = 0;
async function openPage({ bustOnly, width = 1536, height = 730, search = "", status = 200, gl = fakeGl(), noise, calm = true, font = Promise.resolve() } = {}) {
  const page = { gl, focused: null, posts: [], delays: [], loads: 0, reloads: 0 };
  const byId = {};
  for (const [, id] of HTML.matchAll(/ id="([\w-]+)"/g)) byId[id] = new Element(page);
  const labels = LABELS.map((text, i) => {
    const label = new Element(page, text);
    label.box = { left: i < 3 ? 100 : width - 260, top: height / 2 - 24 + 200 * (i % 3 - 1), width: 160, height: 48 };
    return label;
  });
  const words = labels.map((label) => Object.assign(new Element(page), { querySelector: () => label }));
  const rails = [new Element(page), new Element(page)];
  rails[0].box = { left: 100, top: width < 0.9 * height ? 0.8 * height : 120, width: 160, height: 448 };
  byId["spec-title"].box = { left: 1000, top: 180, width: 300, height: 90 };
  byId.spec.getBoundingClientRect = () => (byId.spec.classList.contains("is-left") ? { left: 69, right: 500 } : { left: width - 500, right: width - 69 });
  byId.scene.getContext = () => gl;

  let next = null, now = performance.now();
  const timers = new Set();
  const body = new Element(page), root = new Element(page), win = new Element(page);
  const doc = Object.assign(new Element(page), {
    body, documentElement: root, hidden: false, fonts: { load: () => font },
    getElementById: (id) => byId[id] ?? null,
    querySelectorAll: (q) => ({ ".menu-rail": rails, ".menu-item": words })[q],
    createElement: (tag) => (tag === "canvas" ? page.canvas = fakeCanvas({ noise }) : new Element(page)),
  });
  Object.assign(win, {
    innerWidth: width, innerHeight: height, devicePixelRatio: 1,
    location: { search, reload: () => { page.reloads++; } },
    matchMedia: (query) => ({ matches: query.includes("aspect-ratio") ? width <= 0.9 * height : calm }),
  });
  Object.assign(globalThis, {
    window: win, document: doc,
    getComputedStyle: (e) => ({ fontWeight: "400", fontFamily: "Michroma", letterSpacing: "3.6px", fontSize: e === byId["spec-title"] ? "60px" : "36px" }),
    requestAnimationFrame: (fn) => { next = fn; },
    setTimeout: (fn, ms, ...args) => {
      page.delays.push(ms);
      if (!next) return fn(...args); // the start does not wait here
      const timer = { due: now + ms, ring: () => fn(...args) };
      timers.add(timer);
      return timer;
    },
    clearTimeout: (timer) => { timers.delete(timer); },
    fetch: async (url, post) => {
      if (post) page.posts.push([url, post]); else page.loads++;
      return { ok: status === 200, status, arrayBuffer: async () => { gl?.calls.push(["robot"]); return WASM; } };
    },
  });
  win.robot = globalThis.fetch(ROBOT);
  page.logged = mock.method(console, "error", () => {}).mock;

  await import(bustOnly === undefined ? `../main.js?start=${++started}` : `${switched(bustOnly)}#${++started}`);
  while (!next && !byId["page-error"].textContent) await new Promise(setImmediate);
  return Object.assign(page, {
    byId, labels, words, rails, body, win, root, doc,
    error: () => byId["page-error"].textContent,
    isOpen: () => byId.spec.classList.contains("is-open"),
    waiting: () => next !== null,
    run(frames, ms = 1000 / 60) {
      for (; frames > 0 && next; frames--) {
        now += ms;
        for (const timer of timers) if (timer.due <= now) { timers.delete(timer); timer.ring(); }
        const fn = next;
        next = null;
        fn(now);
      }
    },
    // What the scene was last told: the way the head faces, the camera, and the place or state of the i-th thing that
    // words.js drew. That is plate i, except where some are gone.
    face: () => gl.last("bufferSubData", "UNIFORM_BUFFER")[1].slice(7 * 16 + 8, 7 * 16 + 11),
    eye: () => gl.last("uniform3fv", "uCamPos")[0],
    share: () => byId.scene.width / width, // of the full resolution
    plate: (i, what = "uWord") => gl.calls.slice(gl.calls.findLastIndex((c) => c[1] === "uPage")).filter((c) => c[1] === what)[i]?.slice(2),
    hasText: () => byId.spec.classList.contains("is-shown"), // the hand has the plate, and the text appears
  });
}

const { fetch, setTimeout, clearTimeout } = globalThis;
afterEach(() => {
  Object.assign(globalThis, { fetch, setTimeout, clearTimeout });
  mock.restoreAll();
});

// --- renderer.js ----------------------------------------------------------------------------

describe("matrices", () => {
  const mat = () => new Float32Array(16);
  const put = (m, [x, y, z]) => {
    const row = (r) => m[r] * x + m[4 + r] * y + m[8 + r] * z + m[12 + r];
    return [0, 1, 2].map((r) => row(r) / row(3));
  };

  it("perspective: near plane at -1, far plane at 1, edge of the view at the edge of the page", () => {
    const m = mat4Perspective(mat(), Math.PI / 2, 2, 0.1, 40);
    near(put(m, [0, 0, -0.1]), [0, 0, -1]);
    near(put(m, [0, 0, -40]), [0, 0, 1]);
    near(put(m, [20, -10, -10]).slice(0, 2), [1, -1]);
  });

  it("ortho: the corners of its box are the corners of the page", () => {
    const m = mat4Ortho(mat(), -1, 3, -2, 6, 0.5, 9.5);
    near(put(m, [-1, 6, -0.5]), [-1, 1, -1]);
    near(put(m, [3, -2, -9.5]), [1, -1, 1]);
  });

  it("look-at: eye at the origin, target straight ahead, up is up", () => {
    const m = mat4LookAt(mat(), [3, 1, 4], [0, 1, 0], [0, 1, 0]);
    near(put(m, [3, 1, 4]), [0, 0, 0]);
    near(put(m, [0, 1, 0]), [0, 0, -5]);
    near(put(m, [3, 2, 4]), [0, 1, 0]);
  });

  it("look-at without a direction or a side gives numbers, not NaN", () => {
    for (const eye of [[0, 1, 0], [0, 5, 0]]) {
      assert.ok(mat4LookAt(mat(), eye, [0, 1, 0], [0, 1, 0]).every(Number.isFinite), `eye ${eye}`);
    }
  });

  it("product: the right one acts first", () => {
    const grow = mat4Ortho(mat(), -0.5, 0.5, -0.5, 0.5, 1, -1); // doubles x and y
    const move = mat4LookAt(mat(), [-1, 0, 0], [-1, 0, -1], [0, 1, 0]); // adds 1 to x
    near(put(mat4Mul(mat(), grow, move), [2, 0, 0]), [6, 0, 0]);
    near(put(mat4Mul(mat(), move, grow), [2, 0, 0]), [5, 0, 0]);
  });
});

describe("link and ready", () => {
  it("hands over both shaders without waiting for them, and returns the program when asked", () => {
    const gl = fakeGl(), started = link(gl, "vertex;", "fragment;");
    assert.deepEqual(gl.calls.filter((c) => /^get/.test(c[0])), [], "a question makes the browser wait");
    assert.equal(ready(gl, started).src, "vertex;fragment;");
  });
  it("says what is wrong with a shader, or why a program does not link", () => {
    for (const [log, want] of [["line 7", /Shader error: line 7/], ["", /Shader error: no vP/]]) {
      const gl = fakeGl({ links: false, log });
      assert.throws(() => ready(gl, link(gl, "", "")), want);
    }
  });
});

describe("HumanoidRenderer", () => {
  // One triangle for each material given; 8 is the floor.
  const make = (gl, ...materials) => {
    const verts = new Float32Array(materials.length * 36);
    materials.forEach((m, t) => [8, 20, 32].forEach((k) => { verts[t * 36 + k] = m; }));
    const r = new HumanoidRenderer({ getContext: () => gl });
    r.load(verts, Uint32Array.from({ length: materials.length * 3 }, (_, i) => i));
    return r;
  };
  const draw = (r, view, over = () => {}) => r.render(new Float32Array(BONE_COUNT * 16), 0.5, 1, view, over);
  const view = { eye: [0, 1.5, 3], target: [0, 1, 0], fov: 30, lens: [0, 0], mist: [0, 0, 0, 0] };

  it("says so when the browser has no WebGL2", () => {
    assert.throws(() => make(null, 8, 0), /WebGL2 required/);
  });

  it("counts the floor triangles at the head of the index list", () => {
    assert.equal(make(fakeGl(), 8, 8, 0, 7).floorCount, 6);
    assert.equal(make(fakeGl(), 0, 8).floorCount, 0);
    assert.equal(make(fakeGl(), 8).floorCount, 3);
  });

  it("looks up only uniforms that its shaders declare", () => {
    const gl = fakeGl();
    make(gl, 8, 0);
    const asked = gl.of("getUniformLocation");
    assert.ok(asked.length > 10);
    assert.deepEqual(asked.filter(([program, name]) => !uniforms(program).includes(name)).map((c) => c[1]), []);
  });

  it("bakes the hall level by level, and never reads the level it draws", () => {
    const gl = fakeGl();
    make(gl, 8, 0);
    const range = {}, drawn = [];
    let bound, level;
    for (const [name, a, b, c, d, e] of gl.calls) {
      if (name === "bindTexture" && a === "TEXTURE_CUBE_MAP") bound = b;
      if (name === "texParameteri" && a === "TEXTURE_CUBE_MAP") range[b] = c;
      if (name === "framebufferTexture2D" && /CUBE/.test(c)) level = e;
      if (name !== "drawArrays") continue;
      drawn.push(level);
      if (level) near([range.TEXTURE_BASE_LEVEL, range.TEXTURE_MAX_LEVEL], [level - 1, level - 1]);
      else assert.equal(bound, null);
    }
    assert.deepEqual(drawn, [0, 1, 2, 3, 4, 5, 6, 7].flatMap((l) => Array(6).fill(l)));
    near([range.TEXTURE_BASE_LEVEL, range.TEXTURE_MAX_LEVEL], [0, 7]);
  });

  it("takes no slopes in a loop that skips, where browsers on Windows turn them into zero", () => {
    const gl = fakeGl();
    make(gl, 8, 0);
    Words.start(gl);
    let loops = 0;
    for (const [, src] of gl.of("shaderSource")) {
      for (const { index } of src.matchAll(/\bfor \(/g)) {
        let end = src.indexOf("{", index), depth = 0;
        do depth += { "{": 1, "}": -1 }[src[end++]] ?? 0; while (depth); // to the brace that closes the loop
        const loop = src.slice(index, end);
        if (!/\b(continue|break|return)\b/.test(loop)) continue;
        loops++;
        assert.doesNotMatch(loop, /\b(dFdx|dFdy|fwidth)\b/);
      }
    }
    assert.ok(loops, "found the loop over the rays");
  });

  it("frees the old picture buffers on a new size, and keeps them on the same size", () => {
    const gl = fakeGl(), r = make(gl, 8, 0);
    const count = (verb) => gl.calls.filter((c) => c[0].startsWith(verb)).length;
    r.ensureSize(800, 600);
    const live = count("create") - count("delete"), calls = gl.calls.length;
    r.ensureSize(800, 600);
    assert.equal(gl.calls.length, calls);
    for (let w = 801; w < 806; w++) r.ensureSize(w, 600);
    assert.equal(count("create") - count("delete"), live);
    assert.equal(r.canvas.width, 805);
  });

  it("draws the floor once, the figure in its four passes, then the words, then the finished picture", () => {
    const gl = fakeGl(), r = make(gl, 8, 8, 0);
    r.ensureSize(800, 600);
    gl.calls.length = 0;
    draw(r, view, () => gl.calls.push(["words"]));
    const drawn = gl.of("drawElements").map(([, count, , from]) => `${count} from ${from}`);
    assert.deepEqual(drawn, ["3 from 24", "6 from 0", "3 from 24", "3 from 24", "3 from 24"]);
    const order = gl.calls.map((c) => c[0]).filter((n) => ["drawElements", "words", "blitFramebuffer"].includes(n));
    assert.deepEqual(order.slice(-3), ["drawElements", "words", "blitFramebuffer"]);
    const textures = gl.calls.slice(0, gl.calls.findIndex((c) => c[0] === "words")).filter((c) => /Texture$/.test(c[0]));
    assert.deepEqual(textures.slice(-2), [["activeTexture", "TEXTURE1"], ["bindTexture", "TEXTURE_CUBE_MAP", r.hall]], "the plates mirror it");
    assert.equal(gl.of("drawArrays").length, 3); // backdrop, bright parts and finish
  });

  it("hides the foot of the figure in mist, and not the hands that come forward", () => {
    const gl = fakeGl(), r = make(gl, 8, 0);
    draw(r, { ...view, mist: [0.1, 0.5, 1, 0.15] });
    near(gl.last("uniform4f", "uMist"), [0.1, 0.5, 1, Math.hypot(0.5, 3) - 0.15]);
  });

  it("leaves out the reflection in the floor only where all of it is below the page", () => {
    const gl = fakeGl(), r = make(gl, 8, 0);
    r.ensureSize(1536, 730);
    const figures = (eyeY, far, more) => {
      gl.calls.length = 0;
      draw(r, { ...view, eye: [0, eyeY, far], target: [0, 1.47, 0], ...more });
      return gl.of("drawElements").filter((c) => c[3] > 0).length; // shadow, two for the reflection, figure
    };
    assert.equal(figures(1.5, 1.1), 2);
    assert.equal(figures(1.5, 5), 4);
    assert.equal(figures(3, 2), 4); // from above
    assert.equal(figures(1.5, 1.1, { fov: 110 }), 4);
  });
});

// --- words.js -------------------------------------------------------------------------------

describe("Words", () => {
  const make = (texts, options) => {
    const canvas = fakeCanvas(options), gl = fakeGl();
    globalThis.document = { createElement: () => canvas };
    return { gl, canvas, ctx: canvas.getContext(), words: new Words(gl, texts, ["400", "Michroma", 0.125], Words.start(gl)) };
  };
  const pose = (more) => ({ text: 0, far: 0.8, left: true, x: 300, y: 200, em: 14, half: [8.45, 1.975], turn: 0, rise: 0, glass: 0, fly: 0, ...more });

  it("draws every text in the given font and spacing, also after the canvas got its size", () => {
    const { words, ctx } = make(["ab", "abc"]);
    assert.deepEqual(ctx.texts.map(([t, , , font]) => [t, font]), [["ab", "400 64px Michroma"], ["abc", "400 64px Michroma"]]);
    assert.equal(ctx.letterSpacing, "8px");
    near(words.widths, [2 * 0.75 + 0.125, 3 * 0.75 + 2 * 0.125]); // no space after the last letter
    assert.equal(words.ready, true);
  });

  it("measures the distance to the outline in em, negative inside", () => {
    const { gl, canvas, ctx } = make(["a", "ab"]);
    const field = gl.of("texImage2D").find((c) => c[2] === "R16F")[8], w = canvas.width;
    assert.equal(field.length, w * canvas.height);
    let off = 0, mixed = 0;
    field.forEach((d, i) => {
      const x = i % w + 0.5, y = Math.floor(i / w) + 0.5;
      const real = Math.min(...ctx.discs.map(([cx, cy]) => Math.hypot(x - cx, y - cy) - RADIUS));
      off = Math.max(off, Math.abs(d * EM - real));
      if (Math.abs(real) > 0.05 && d * real < 0) mixed++;
    });
    assert.equal(mixed, 0, "inside and outside mixed up");
    assert.ok(off < 0.6, `off by ${off} px`);
  });

  it("puts the middle of each word at 0, 0, with room around it and no letter of another word", () => {
    const { gl, words, canvas, ctx } = make(["abc", "a"]), [halfW, halfH] = gl.last("uniform2f", "uText");
    words.cells.forEach(([x, y, sx, sy], i) => {
      const at = ([cx, cy]) => [(cx / canvas.width - x) / sx, (cy / canvas.height - y) / sy]; // em from the middle
      const inside = ctx.discs.map(at).filter(([, up]) => Math.abs(up) < halfH);
      assert.equal(inside.length, ctx.texts[i][0].length);
      near([inside[0][0] + inside.at(-1)[0], inside[0][1]], [0, 0], 1e-6);
      assert.ok(words.widths[i] / 2 + 0.25 <= halfW && CAPITAL / EM / 2 + 0.25 <= halfH, "no room");
    });
  });

  it("is not ready when the browser fills the canvas with noise", () => {
    assert.equal(make(["a"], { noise: 200 }).words.ready, false);
    assert.equal(make(["a"], { noise: 7 }).words.ready, true); // a little noise is fine
  });

  it("tells the shader the state of each plate, skips one that is gone, and leaves blending off", () => {
    const { gl, words } = make(["a", "b", "c"]);
    gl.calls.length = 0;
    const proj = mat4Perspective(new Float32Array(16), 0.5, 1, 0.08, 40);
    words.draw([800, 600], [400, 300, 900], new Float32Array(16), proj, [pose({ rise: 1, glass: 1 }), pose({ rise: -1 }), pose({ text: 2, left: false, rise: -0.5 })]);
    assert.equal(gl.of("drawArrays").length, 2);
    const [near1, half2] = gl.of("uniform4f").filter((c) => c[0] === "uState").map((c) => c.slice(1));
    near(near1, [1, 0, 1, 0.78]); // black, still a plate, robot to the right, over the wall
    near(half2, [0, 0, -1, 0]);
    assert.deepEqual(gl.of("uniform1f").filter((c) => c[0] === "uShow").map((c) => c[1]), [1, 0.5]);
    assert.deepEqual(gl.of("uniform4fv").filter((c) => c[0] === "uCell").map((c) => c[1]), [words.cells[0], words.cells[2]]);
    // As deep in the scene as a point 0.8 m away, so that a hand can be in front of it or behind it
    const [slope, offset] = gl.last("uniform2f", "uDepth");
    near(slope + offset, (proj[10] * -0.8 + proj[14]) / 0.8);
    assert.deepEqual(gl.calls.slice(-2), [["disable", "BLEND"], ["depthMask", true]]);
  });
});

// --- pkg/humanoid.wasm ----------------------------------------------------------------------

describe("humanoid.wasm", () => {
  it("offers what main.js calls, and builds a mesh that stays inside its buffers, floor first", async () => {
    const ex = (await WebAssembly.instantiate(WASM, {})).instance.exports;
    const called = new Set([...MAIN.matchAll(/ex\.(engine_\w+)/g)].map((m) => m[1]));
    assert.deepEqual([...called].filter((name) => typeof ex[name] !== "function"), []);
    assert.equal(ex.engine_bone_count(), BONE_COUNT);

    const eng = ex.engine_create(), memory = ex.memory.buffer;
    const verts = new Float32Array(memory, ex.engine_verts_ptr(eng), ex.engine_verts_len(eng));
    const indices = new Uint32Array(memory, ex.engine_indices_ptr(eng), ex.engine_indices_len(eng));
    assert.ok(verts.every(Number.isFinite));
    assert.ok(indices.length > 0 && indices.length % 3 === 0 && indices.every((i) => i * 12 < verts.length));
    const floor = Array.from(indices, (i) => verts[i * 12 + 8] === 8);
    assert.ok(floor[0] && !floor.includes(true, floor.indexOf(false)), "floor triangles after the figure");
    for (let v = 10; v < verts.length; v += 12) assert.ok(verts[v] >= 0 && verts[v] < BONE_COUNT, `bone ${verts[v]}`);
  });
});

// --- main.js --------------------------------------------------------------------------------

describe("menu", () => {
  it("has the same six titles in index.html and main.js, each with a text and four rows", async () => {
    const page = await openPage();
    assert.equal(LABELS.length, 6);
    assert.deepEqual(page.canvas.getContext().texts.map(([t]) => t), LABELS.map((l) => l.toUpperCase())); // michroma.woff2 has only capitals
    page.words.forEach((word, i) => {
      word.fire("click", { detail: 1 });
      assert.equal(page.byId["spec-title"].textContent, LABELS[i]);
      assert.ok(page.byId["spec-body"].textContent.length > 50);
      assert.equal(page.byId["spec-metrics"].children.length, 8);
      assert.equal(page.byId.spec.classList.contains("is-left"), i < 3);
    });
  });

  it("turns the robot to the word under the pointer, and back", async () => {
    const page = await openPage();
    page.win.fire("pointermove", { clientX: 768, clientY: 365 }); // without a pointer the gaze wanders
    const look = (i, type) => { page.words[i].fire(type); page.run(200); return page.face()[0]; };
    const rest = look(1, "pointerleave"), left = look(1, "pointerenter"), right = look(4, "pointerenter");
    assert.ok(left < rest - 0.15 && right > rest + 0.15, `faces ${left}, ${rest}, ${right}`);
    near(look(4, "pointerleave"), rest, 0.05);
  });

  it("holds the robot's pose on the way to the next word, then lets go without a jump", async () => {
    const page = await openPage();
    const shoulder = () => page.gl.last("bufferSubData", "UNIFORM_BUFFER")[1].slice(12 * 16 + 12, 12 * 16 + 15);
    const black = () => LABELS.map((_, i) => page.plate(i, "uState")[0]); // 1 = the plate that the robot looks at
    page.words[0].fire("pointerenter");
    page.run(200);
    for (const i of [0, 1, 2, 1, 0]) {
      page.words[i].fire("pointerenter");
      page.run(6);
      page.words[i].fire("pointerleave");
      page.run(15); // 0.25 s between two words
      near(black(), LABELS.map((_, k) => +(k === i)), 0.06);
    }
    let worst = 0;
    for (let i = 0; i < 200; i++) {
      const at = shoulder();
      page.run(1);
      worst = Math.max(worst, Math.hypot(...shoulder().map((v, k) => v - at[k])));
    }
    near(black(), [0, 0, 0, 0, 0, 0], 0.01);
    assert.ok(worst < 0.01, `the shoulder jumps ${worst} m in one frame`);
  });

  it("wakes the lights behind the visor on a word", async () => {
    const page = await openPage();
    const light = (type) => { page.words[1].fire(type); page.run(200); return page.gl.last("uniform1f", "uTelemetryPulse")[0]; };
    const asleep = light("pointerleave"), awake = light("pointerenter");
    assert.ok(asleep > 0 && asleep < 0.5 && awake > 0.6 && awake <= 1, `asleep ${asleep}, awake ${awake}`);
  });

  it("lifts the plate under the pointer and turns it black, and leaves the others white on the wall", async () => {
    const page = await openPage();
    for (const at of [1, 5]) {
      page.words[at].fire("pointerenter");
      page.run(90);
      LABELS.forEach((_, i) => {
        near(page.plate(i, "uState"), [i === at ? 1 : 0, 0, i < 3 ? 1 : -1, i === at ? 0.78 : 0], 0.01);
        near(page.plate(i, "uShow"), 1);
      });
    }
    near(page.plate(1, "uHalf")[0], [160 / 36 / 2, 48 / 36 / 2]); // the size of its HTML label
  });

  it("opens on a click: the menu rests, Back has the focus, a hand takes the plate, and its word lands on the title", async () => {
    const page = await openPage();
    page.run(60);
    near(page.plate(4), [1536 - 180, 365, 36], 0.01); // where its HTML text stands
    page.words[4].fire("click", { detail: 1 });
    assert.ok(page.isOpen() && !page.byId.spec.inert && page.rails.every((r) => r.inert));
    assert.equal(page.focused, page.byId["spec-close"]);
    page.run(20);
    assert.ok(!page.hasText(), "the text comes before the hand has the plate");
    page.run(220);
    assert.ok(page.hasText());
    const [x, , size] = page.plate(0); // the plate in the hand, between the robot and the text, white
    assert.ok(x > 768 - 0.44 * 768 + 100 && x < 1036 - 100 && size > 30 && size < 40, `plate at ${x}, size ${size}`);
    near(page.plate(0, "uState"), [0, 0, -1, 0], 0.01);
    near(page.plate(1), [1000 + (8 * 0.75 + 7 * 0.1) * 60 / 2, 225, 60], 0.01); // the word alone: left edge and middle of the title
    near(page.plate(1, "uState")[1], 1);
    assert.equal(page.plate(2), undefined, "the other plates are gone");
  });

  it("hangs the plate back on its place, lets go, and only then takes the next one on that side", async () => {
    const page = await openPage(), wall = [180, 365 - 200, 36];
    page.words[0].fire("click", { detail: 1 });
    page.run(120);
    const off = () => Math.hypot(...page.plate(0).slice(0, 2).map((v, k) => v - wall[k]));
    const far = off();
    page.win.fire("keydown", { key: "Escape" });
    page.words[1].fire("click", { detail: 1 });
    page.run(20);
    assert.ok(far > 200 && off() < far && !page.hasText(), `${far} px from its place, then ${off()}`);
    page.run(200);
    assert.ok(page.hasText());
    page.win.fire("keydown", { key: "Escape" });
    page.run(200);
    near(page.plate(0), wall, 0.01);
    near(page.plate(1), [180, 365, 36], 0.01);
    near(page.plate(0, "uState"), [0, 0, 1, 0], 0.01);
    page.words[0].fire("click", { detail: 1 });
    page.run(5);
    near(page.plate(0), wall, 0.5); // it waits there for the hand
  });

  it("takes a plate on the other side only after the first one hangs on its place again", async () => {
    const page = await openPage();
    page.words[0].fire("click", { detail: 1 });
    page.run(120);
    page.win.fire("keydown", { key: "Escape" });
    page.words[4].fire("click", { detail: 1 });
    let last; // where the first plate was before it faded out with the rest of the menu
    for (let frame = 0; frame < 300 && !(frame && page.hasText()); frame++) {
      page.run(1);
      if (page.plate(0, "uState")[2] === 1) last = page.plate(0);
    }
    assert.ok(page.hasText());
    near(last, [180, 365 - 200, 36], 2);
  });

  it("moves the robot away from the text once it has the plate, and back to the middle", async () => {
    const page = await openPage();
    const aside = (run, frames) => { run(); page.run(frames); return page.gl.last("uniform2fv", "uLens")[0][0]; };
    near(aside(() => page.words[1].fire("click", { detail: 1 }), 20), 0);
    near(aside(() => {}, 240), 0.44, 0.01);
    near(aside(() => page.words[5].fire("click", { detail: 1 }), 240), -0.44, 0.01);
    near(aside(() => page.win.fire("keydown", { key: "Escape" }), 240), 0, 0.01);
  });

  it("closes by Back, by Escape and by a click beside the text", async () => {
    const page = await openPage();
    const ways = {
      back: () => page.byId["spec-close"].fire("click", { detail: 1 }),
      escape: () => page.win.fire("keydown", { key: "Escape" }),
      beside: () => { page.byId.scene.fire("pointerdown", { clientX: 700, clientY: 300 }); page.win.fire("pointerup"); },
    };
    page.words[0].fire("click", { detail: 1 });
    page.byId.scene.fire("pointerdown", { clientX: 700, clientY: 300, button: 2 });
    page.win.fire("pointerup", { button: 2 });
    assert.ok(page.isOpen(), "the right button closed the text");
    for (const [name, close] of Object.entries(ways)) {
      page.words[0].fire("click", { detail: 1 });
      assert.ok(page.isOpen());
      close();
      assert.ok(!page.isOpen() && page.byId.spec.inert && page.rails.every((r) => !r.inert), name);
    }
  });

  it("stays open on the second click of a double click, and on a drag", async () => {
    const page = await openPage();
    page.words[2].fire("click", { detail: 1 });
    page.byId["spec-close"].fire("click", { detail: 2 });
    page.byId.scene.fire("pointerdown", { clientX: 700, clientY: 300 });
    page.win.fire("pointermove", { clientX: 720, clientY: 300 });
    page.win.fire("pointerup");
    assert.ok(page.isOpen());
  });

  it("gives the focus back to the word after the keyboard, not after the pointer", async () => {
    const page = await openPage();
    const back = page.byId["spec-close"];
    page.words[3].fire("click", { detail: 0 });
    back.fire("click", { detail: 0 });
    assert.equal(page.focused, page.words[3]);
    page.words[1].fire("click", { detail: 1 });
    back.fire("click", { detail: 1 });
    assert.equal(page.focused, back);
  });
});

describe("camera", () => {
  const distance = ([x, , z]) => Math.hypot(x, z) / Math.cos(0.03); // the bust view looks down a little

  it("shows nothing but the bust when BUST_ONLY is set, whatever the wheel, two fingers, a key or the address ask for", async () => {
    const page = await openPage({ bustOnly: true, search: "?cam=full&dist=3&ty=0.5" });
    const { scene } = page.byId;
    const acts = [
      () => {},
      () => scene.fire("wheel", { deltaY: 5000 }),
      () => scene.fire("wheel", { ctrlKey: true, deltaY: -10 }),
      () => {
        for (const [pointerId, clientX] of [[1, 600], [2, 700]]) scene.fire("pointerdown", { pointerId, clientX, clientY: 300 });
        page.win.fire("pointermove", { pointerId: 2, clientX: 650, clientY: 300 });
      },
      ...["1", "2", "3"].map((key) => () => page.win.fire("keydown", { key })),
    ];
    for (const act of acts) {
      act();
      page.run(240);
      near(page.eye(), [Math.sin(0.42) * Math.cos(0.03) * 1.1, 1.47 + Math.sin(0.03) * 1.1, Math.cos(0.42) * Math.cos(0.03) * 1.1]);
    }
  });

  it("keeps the wheel between the face and the whole figure", async () => {
    const page = await openPage({ bustOnly: false });
    const zoom = (deltaY) => { for (let i = 0; i < 9; i++) page.byId.scene.fire("wheel", { deltaY }); page.run(240); return distance(page.eye()); };
    near(zoom(5000), 4.8, 0.01);
    near(zoom(-5000), 0.42, 0.01);
  });

  it("orbits with a drag, and stops when the touch is taken away", async () => {
    const page = await openPage();
    const yaw = () => { page.run(240); const [x, , z] = page.eye(); return Math.atan2(x, z); };
    const start = yaw();
    page.byId.scene.fire("pointerdown", { clientX: 700, clientY: 300 });
    page.win.fire("pointermove", { clientX: 600, clientY: 300 });
    near(yaw() - start, 0.75, 0.01);
    page.win.fire("pointercancel");
    page.win.fire("pointermove", { clientX: 100, clientY: 300 });
    near(yaw() - start, 0.75, 0.01);
  });

  it("steps aside without a jolt when the hand has the plate", async () => {
    const page = await openPage(), lens = () => page.gl.last("uniform2fv", "uLens")[0][0];
    page.words[0].fire("click", { detail: 1 });
    let was = 0, pace = 0, jolt = 0;
    for (let frame = 0; frame < 240; frame++) {
      page.run(1);
      [was, pace, jolt] = [lens(), lens() - was, Math.max(jolt, Math.abs(lens() - was - pace))];
    }
    near(was, 0.44, 1e-3);
    assert.ok(jolt < 0.05 * was, `${jolt} half pages more in a frame than in the one before`);
  });

  it("turns gently to the side where the other hand reaches the plate, takes it there, and turns back in the end", async () => {
    const page = await openPage({ bustOnly: false });
    const turn = (way) => {
      page.byId.scene.fire("pointerdown", { clientX: 700, clientY: 300 });
      page.win.fire("pointermove", { clientX: 700 - way / 0.0075, clientY: 300 });
      page.win.fire("pointerup");
    };
    const yaw = () => { const [x, , z] = page.eye(); return Math.atan2(x, z); };
    const at = () => { page.run(240); return [yaw(), distance(page.eye())]; };
    turn(2 * Math.PI + 2.2); // the robot shows its back
    for (let i = 0; i < 3; i++) page.byId.scene.fire("wheel", { deltaY: 300 });
    page.words[4].fire("pointerenter");
    let before = at()[0], pace = 0, fastest = 0, hardest = 0;
    page.words[4].fire("click", { detail: 1 });
    for (let frame = 0; frame < 240; frame++) {
      page.run(1);
      const step = (yaw() - before + 3 * Math.PI) % (2 * Math.PI) - Math.PI; // rad in this frame
      [fastest, hardest] = [Math.max(fastest, Math.abs(step)), Math.max(hardest, Math.abs(step - pace))];
      assert.ok(!page.hasText() || Math.abs(yaw() + 0.5) < 0.03, `takes the plate at ${yaw()} rad`);
      [before, pace] = [yaw(), step];
    }
    assert.ok(fastest < 2.3 / 60 && hardest < 0.008, `${fastest} rad in a frame, and ${hardest} more than in the one before`);
    assert.ok(page.hasText());
    near(at(), [-0.5, 1.1], 0.01);
    turn(3); // as far as the arm has room, and no further
    near(at()[0], -0.1, 0.01);
    page.words[4].fire("pointerleave");
    page.win.fire("keydown", { key: "Escape" });
    near(at()[0], 0.42, 0.01);
  });

  it("stays where the visitor turns it after the text has closed", async () => {
    const page = await openPage();
    page.words[4].fire("click", { detail: 1 });
    page.run(240);
    page.win.fire("keydown", { key: "Escape" });
    page.byId.scene.fire("pointerdown", { clientX: 700, clientY: 300 });
    page.run(200);
    page.win.fire("pointermove", { clientX: 600, clientY: 300 });
    page.run(240);
    const [x, , z] = page.eye();
    near(Math.atan2(x, z), 0.42 + 0.75, 0.01);
  });

  it("zooms with two fingers without turning, and orbits on with the one that stays", async () => {
    const page = await openPage({ bustOnly: false });
    const finger = (pointerId) => (type, clientX) => (type === "down" ? page.byId.scene : page.win).fire(`pointer${type}`, { pointerId, clientX, clientY: 300, isPrimary: pointerId === 1 });
    const [one, two, three] = [1, 2, 3].map(finger);
    const at = () => { page.run(240); const eye = page.eye(); return [Math.atan2(eye[0], eye[2]), distance(eye)]; };
    const [yaw] = at();
    one("down", 600);
    two("down", 700);
    near(at(), [yaw, 1.1], 0.01);
    one("move", 500);
    near(at(), [yaw, 0.55], 0.01); // twice as far apart, half as far away
    three("down", 0);
    three("move", 900);
    near(at(), [yaw, 0.55], 0.01);
    one("up", 500);
    two("move", 600);
    near(at(), [yaw + 0.75, 0.55], 0.01);
    two("up", 600);
    page.win.fire("pointermove", { pointerId: 2, clientX: 100, clientY: 300 });
    near(at()[0], yaw + 0.75, 0.01);
    page.words[1].fire("click", { detail: 1 });
    one("down", 600);
    two("down", 700);
    one("up", 600);
    two("up", 700);
    assert.ok(page.isOpen(), "a pinch is not a click beside the text");
  });

  it("lets the robot look at the first finger, not at the second", async () => {
    const page = await openPage();
    const face = () => { page.run(200); return page.face()[0]; };
    page.win.fire("pointermove", { pointerId: 1, clientX: 100, clientY: 300 });
    const left = face();
    page.win.fire("pointermove", { pointerId: 2, clientX: 1500, clientY: 300, isPrimary: false });
    near(face(), left, 0.03);
    page.root.fire("pointerleave", { pointerId: 2, isPrimary: false });
    near(face(), left, 0.03);
    page.root.fire("pointerleave", { pointerId: 1 });
    assert.ok(face() > left + 0.15, "nobody is there any more");
  });

  it("stays whole when two fingers meet in one place", async () => {
    const page = await openPage({ bustOnly: false });
    for (const [pointerId, clientX] of [[1, 600], [2, 600]]) page.byId.scene.fire("pointerdown", { pointerId, clientX, clientY: 300 });
    page.win.fire("pointermove", { pointerId: 2, clientX: 610, clientY: 300 });
    page.win.fire("pointermove", { pointerId: 2, clientX: 600, clientY: 300 });
    page.run(60);
    assert.ok(page.eye().every(Number.isFinite), `eye ${page.eye()}`);
  });

  it("follows a pinch on a touchpad, which comes as a wheel with Ctrl", async () => {
    const page = await openPage({ bustOnly: false });
    for (let i = 0; i < 10; i++) page.byId.scene.fire("wheel", { ctrlKey: true, deltaY: -10 * Math.LN2 });
    page.run(240);
    near(distance(page.eye()), 0.55, 0.01);
    page.byId.scene.fire("wheel", { ctrlKey: true, deltaY: 120 }); // one notch of a real wheel
    page.run(240);
    near(distance(page.eye()), 0.55 * Math.exp(0.25), 0.01);
  });

  it("goes to the full, bust and profile views on 1, 2 and 3", async () => {
    const page = await openPage({ bustOnly: false });
    for (const [key, dist] of [["1", 3.12], ["3", 0.66], ["2", 1.1], ["x", 1.1]]) {
      page.win.fire("keydown", { key });
      page.run(300);
      near(distance(page.eye()), dist, 0.01);
    }
  });

  it("leans with the pointer, but holds still for a visitor who asked for less motion", async () => {
    for (const calm of [false, true]) {
      const page = await openPage({ calm });
      const at = (clientX) => { page.win.fire("pointermove", { clientX, clientY: 300 }); page.run(240); return page.eye()[0]; };
      near(at(1536) - at(0), calm ? 0 : 0.07 * Math.cos(0.42) * 1.1, 1e-3);
    }
  });

  it("steps back in a narrow window, and shows mist on a tall page", async () => {
    const narrow = await openPage({ width: 1000, height: 1000 });
    narrow.run(1);
    near(distance(narrow.eye()), 1.1 * 1.9, 0.01);
    assert.equal(narrow.gl.last("uniform4f", "uMist")[2], 0);
    const edge = await openPage({ width: 900, height: 1000 });
    edge.run(1);
    assert.equal(edge.gl.last("uniform4f", "uMist")[2], 1); // style.css has the tall page from here on
    const tall = await openPage({ width: 390, height: 844 });
    tall.run(1);
    assert.equal(tall.gl.last("uniform4f", "uMist")[2], 1);
    tall.words[0].fire("click", { detail: 1 });
    tall.run(240);
    // Under the robot, behind the text, and over the hand that has the plate.
    near(tall.gl.last("uniform4f", "uMist"), [0.02, 0.36, 1, distance(tall.eye()) - 0.5], 1e-3);
  });
});

describe("pace", () => {
  // Draws for a while on a card that needs ms(share of the resolution) for a frame, and notes every new share.
  const draw = (page, seconds, ms) => {
    const shares = [page.share()];
    for (let t = 0; t < seconds * 1000;) {
      const step = Math.max(1000 / 60, ms(page.share()));
      page.run(1, step);
      t += step;
      if (page.share() !== shares.at(-1)) shares.push(page.share());
    }
    return shares;
  };
  const weak = (share) => 40 * share * share;

  it("turns the robot as far at 5 frames a second as at 60", async () => {
    const turned = [];
    for (const fps of [60, 20, 5]) {
      const page = await openPage();
      page.win.fire("pointermove", { clientX: 768, clientY: 365 });
      page.run(2 * fps, 1000 / fps);
      page.words[4].fire("pointerenter");
      page.run(0.6 * fps, 1000 / fps);
      turned.push(page.face()[0]);
    }
    near(turned.slice(1), [turned[0], turned[0]], 0.03);
  });

  it("gives a slow card fewer pixels until it keeps up", async () => {
    const page = await openPage();
    const shares = draw(page, 4, weak);
    assert.equal(shares.length, 2, `shares ${shares}`);
    near(shares[1], Math.sqrt(0.015 / 0.040), 0.001);
  });

  it("tries a little more after a while, and less often each time it was too much", async () => {
    const page = await openPage();
    draw(page, 2, weak);
    const tries = draw(page, 120, weak);
    assert.ok(tries.length >= 5 && tries.length <= 9, `shares ${tries}`);
    assert.ok(Math.max(...tries) < 0.8, `shares ${tries}`);
  });

  it("goes back to the full picture when the card was only busy with something else", async () => {
    const page = await openPage();
    assert.ok(draw(page, 3, weak).at(-1) < 0.7);
    assert.equal(draw(page, 30, () => 5).at(-1), 1);
  });

  it("keeps the full picture where fewer pixels do not help, and after a hiccup", async () => {
    const page = await openPage();
    assert.deepEqual(draw(page, 60, () => 1000 / 30).length, 3); // one try, and back
    assert.equal(page.share(), 1);
    draw(page, 2, () => 5); // the battery no longer sets the pace
    assert.ok(draw(page, 3, weak).at(-1) < 0.7, "a slow card after that");
    const quick = await openPage();
    for (let i = 0; i < 10; i++) assert.deepEqual([...draw(quick, 0.7, () => 8), ...draw(quick, 0.1, () => 700)], [1, 1]);
    assert.deepEqual(draw(quick, 3, () => 3000), [1]); // a window that was covered
  });

  it("stops at two fifths of the resolution", async () => {
    const page = await openPage();
    const shares = draw(page, 60, (share) => 300 + 600 * share * share);
    near(shares, [1, 0.4], 0.001);
    assert.equal(shares.length, 2);
  });
});

describe("start", () => {
  it("starts all shaders before it waits for the robot, and waits for them after it", async () => {
    const page = await openPage();
    const order = page.gl.calls.map((c) => c[0]), robot = order.indexOf("robot");
    assert.equal(order.slice(0, robot).filter((name) => name === "linkProgram").length, 6);
    assert.ok(robot < order.findIndex((name) => name.startsWith("getProgram")));
    assert.equal(page.loads, 1);
  });

  it("asks early for the files of the first view that are found late, and only for those", () => {
    const early = [...HTML.matchAll(/<link rel="(?:module)?preload" href="\.\/([^"]+)"/g)].map((m) => m[1]);
    const late = [...MAIN.matchAll(/from "\.\/([^"]+)"/g), ...CSS.matchAll(/url\("\.\/([^"]+)"\)/g)].map((m) => m[1]);
    assert.deepEqual(early.sort(), late.filter((name) => name !== "fonts/jost.woff2").sort()); // only the texts need that one
    assert.ok(HTML.indexOf("window.robot") < HTML.indexOf('rel="stylesheet"'), "a script waits for the style sheets before it");
  });

  it("names the scene for a screen reader, and leaves no icon to look for", () => {
    assert.match(HTML, /<canvas id="scene" role="img" aria-label="[^"]+"/);
    assert.match(HTML, /<link rel="icon" href="data:,"/);
  });

  it("shows why it failed, and the plain words, when the robot cannot load", async () => {
    const page = await openPage({ status: 404 });
    assert.equal(page.error(), "ERROR · Failed to fetch humanoid.wasm (404)");
    assert.equal(page.body.classList.contains("has-words"), false);
    assert.equal(page.logged.callCount(), 1);
  });

  it("names the cure when the module and the renderer count different bones", async () => {
    mock.method(WebAssembly, "instantiate", async () => ({ instance: { exports: { engine_bone_count: () => 3 } } }));
    const page = await openPage();
    assert.match(page.error(), /has 3 bones, renderer expects 66: rebuild with build\.ps1/);
  });

  it("says so without WebGL2, and when the graphics card is taken away", async () => {
    assert.equal((await openPage({ gl: null })).error(), "ERROR · WebGL2 required");
    const page = await openPage();
    assert.equal(page.error(), "");
    page.byId.scene.fire("webglcontextlost");
    assert.match(page.error(), /WebGL context lost/);
    assert.equal(page.byId.scene.style.visibility, "hidden");
    assert.equal(page.body.classList.contains("has-words"), false);
    assert.equal(page.reloads, 0);
    page.byId.scene.fire("webglcontextrestored");
    assert.equal(page.reloads, 1);
  });

  it("draws in the pixels of the screen, at most two for each pixel of the page", async () => {
    const page = await openPage();
    const size = (dpr) => {
      page.win.devicePixelRatio = dpr;
      page.win.fire("resize");
      return [page.byId.scene.width, page.byId.scene.height];
    };
    assert.deepEqual([1, 1.25, 3].map(size), [[1536, 730], [1920, 912], [3072, 1460]]);
  });

  it("waits no longer than 2.5 s for the font", async () => {
    const page = await openPage({ font: new Promise(() => {}) });
    assert.deepEqual(page.delays, [2500]);
    assert.ok(page.waiting());
  });

  it("keeps the HTML words when the canvas returns noise", async () => {
    const page = await openPage({ noise: 200 });
    page.run(2);
    assert.equal(page.body.classList.contains("has-words"), false);
    assert.equal(page.gl.of("uniform3f").filter((c) => c[0] === "uWord").length, 0);
  });

  it("starts on the item in ?hover=, and ignores one that does not exist", async () => {
    const faces = [];
    for (const i of [1, 4, 6]) {
      const page = await openPage({ search: `?hover=${i}` });
      page.run(200);
      faces.push(page.face()[0]);
    }
    const [left, right, none] = faces;
    assert.ok(left < none - 0.1 && right > none + 0.1, `faces ${faces}`);
  });

  it("takes one still for the screenshot tool, sends it, and stops", async () => {
    const page = await openPage({ search: "?shot=1&upload=a%20b&hover=1" });
    page.run(1);
    await new Promise(setImmediate);
    assert.equal(page.waiting(), false);
    assert.equal(page.posts[0][0], "/__shot/a%20b");
    assert.equal(page.win.__SHOT_READY, true);
  });
});

// --- numbers that two files share -----------------------------------------------------------

describe("main.js and style.css", () => {
  it("split tall from wide pages at the same shape, and size words and robot by the same rule", () => {
    const split = MAIN.match(/matchMedia\("(\(max-aspect-ratio: [^"]+\))"\)/)[1];
    for (const [query] of CSS.matchAll(/\([a-z]+-aspect-ratio[^)]*\)/g)) assert.equal(query, split);
    assert.equal(CSS.match(/min\(1vw, ([\d.]+)vh\)/)[1], MAIN.match(/clamp\(([\d.]+) \* H \/ W, 1, 2\.1\)/)[1]);
  });
});
