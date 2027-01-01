// The menu words: thin letters of black glass that stand a little in front of a round wall behind the robot.
// A canvas draws each word once, a distance field is taken from that picture, and the shader extrudes
// the field per pixel. The page keeps the layout: every length here is in CSS pixels or in em, and each
// word stands where its transparent HTML text stands.
import { ENCODE, link, ready } from "./renderer.js";

const EM = 128;                 // texture pixels per em
const PAD = 84 / EM;            // em around a word, for its shadow
const UP = 0.80, DOWN = 0.27;   // reach of the letters above and below the baseline, in em
const THICK = 0.045;            // of the letters
const WALL = -0.16;             // the wall, behind the plane of the page

const VS = `#version 300 es
precision highp float;
uniform vec2 uPage;  // px: size of the page
uniform vec3 uEye;   // px: the viewer over the page, and the distance to it
uniform vec3 uWord;  // px: middle of the word, size of one em
uniform vec2 uTurn;  // cosine and sine of its angle to the page, about the upright through its middle
uniform vec4 uBox;   // em: the rectangle to draw
uniform float uZ;    // em: how far it stands out
out vec2 vP;
flat out vec3 vEye;
void main() {
  vP = mix(uBox.xy, uBox.zw, vec2(gl_VertexID & 1, gl_VertexID >> 1));
  mat2 turn = mat2(uTurn.x, -uTurn.y, uTurn.y, uTurn.x); // takes x and z of the word to those of the page
  vec3 eye = vec3(uEye.x - uWord.x, uWord.y - uEye.y, uEye.z) / uWord.z;
  vEye = vec3(eye.xz * turn, eye.y).xzy;
  vec2 q = turn * vec2(vP.x, uZ);
  float w = 1.0 - q.y / eye.z; // the nearer end looks larger
  vec2 s = uWord.xy + vec2(uWord.z, -uWord.z) * (eye.xy + (vec2(q.x, vP.y) - eye.xy) / w);
  gl_Position = vec4((s / uPage * 2.0 - 1.0) * vec2(w, -w), 0.0, w);
}`;

const BODY_FS = `#version 300 es
precision highp float;
in vec2 vP;
flat in vec3 vEye;
uniform sampler2D uField;
uniform vec4 uCell;   // em to texture: offset, scale
uniform float uZ;     // em: height of the faces
uniform vec3 uInk;    // black 0..1, where it fills from, 1 / distance it has to run
uniform float uShow;
out vec4 outColor;
${ENCODE}
const float DEEP = ${(THICK / 2).toFixed(4)};  // from the middle of a letter to its face
const float EDGE = 0.012;   // radius of the rolled edge

float ink(vec2 p) { return texture(uField, uCell.xy + p * uCell.zw).r; }

// p.z is measured from the middle of the letter.
vec2 corner(vec3 p) { return vec2(ink(p.xy), abs(p.z) - DEEP) + EDGE; }

float solid(vec3 p) {
  vec2 q = corner(p);
  return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - EDGE;
}

// A white room: light from everywhere, more from above and from the right.
vec3 shade(vec3 n, vec3 v, float dark) {
  float lamp = dot(reflect(-v, n), vec3(0.120, 0.940, 0.320));
  float light = mix(0.34, 0.80, n.y * 0.5 + 0.5) + 0.85 * max(dot(n, vec3(0.421, 0.742, 0.521)), 0.0);
  float f = 0.04 + 0.45 * pow(1.0 - max(dot(n, v), 0.0), 5.0);
  vec3 white = vec3(0.86 * light + 4.0 * f * smoothstep(0.72, 0.98, lamp));
  vec3 black = vec3(0.0165 + 0.03 * smoothstep(0.45, 1.0, lamp)); // the black of the visor
  return mix(white, black, dark);
}

void main() {
  vec2 dx = dFdx(vP), dy = dFdy(vP);
  float px = 0.5 * (length(dx) + length(dy));
  float reach = 2.0 * DEEP * (length(vP - vEye.xy) + 0.5) / vEye.z;
  vec3 sum = vec3(0.0);
  float cover = 0.0;
  // Four rays per pixel: an edge is about one pixel wide.
  for (int s = 0; s < 4 && ink(vP) < reach + px; s++) {
    vec2 o = vec2(s & 1, s >> 1) * 0.5 - 0.25;
    o = vec2(o.x * 0.894 - o.y * 0.447, o.x * 0.447 + o.y * 0.894);
    vec3 p = vec3(vP + o.x * dx + o.y * dy, uZ);
    vec3 ray = normalize(p - vEye);
    p.z = DEEP;
    float end = -2.0 * DEEP / ray.z, t = 0.0, near = 1e3;
    for (int i = 0; i < 28; i++) {
      float d = solid(p + ray * t);
      near = min(near, d - 0.0006);
      if (d < 0.0006 || t > end) break;
      t += max(d, 0.0015);
    }
    float a = clamp(1.0 - near / (0.6 * px), 0.0, 1.0);
    if (a <= 0.0) continue;
    p += ray * min(t, end);
    float e = max(0.02, 0.35 * px);
    vec2 g = vec2(ink(p.xy + vec2(e, 0)) - ink(p.xy - vec2(e, 0)), ink(p.xy + vec2(0, e)) - ink(p.xy - vec2(0, e)));
    vec2 q = max(corner(p), 0.0);
    vec3 n = normalize(vec3(g / max(length(g), 1e-4) * q.x, sign(p.z) * q.y) + vec3(0, 0, 1e-4));
    float dark = smoothstep(0.0, 1.0, uInk.x * 1.6 - 0.6 * (p.x - uInk.y) * uInk.z);
    sum += a * encode(shade(n, -ray, dark));
    cover += a;
  }
  outColor = vec4(sum, cover) * 0.25 * uShow;
}`;

const WALL_FS = `#version 300 es
precision highp float;
in vec2 vP;
uniform sampler2D uMask;
uniform vec4 uCell;
uniform vec4 uShadow;  // em: offset, softness; strength
out vec4 outColor;

void main() {
  float lod = max(log2(uShadow.z * ${(EM * 0.55).toFixed(1)}), 0.0), sum = 0.0, w = 0.0;
  for (int i = 0; i < 20; i++) {
    float k = (float(i) + 0.5) / 20.0, a = float(i) * 2.3999632, g = exp(-2.2 * k);
    vec2 q = vP - uShadow.xy + vec2(cos(a), sin(a)) * sqrt(k) * uShadow.z * 1.6;
    sum += g * textureLod(uMask, uCell.xy + q * uCell.zw, lod).r;
    w += g;
  }
  outColor = vec4(vec3(0.0), sum / w * uShadow.w);
}`;

// Squared distance to the nearest zero along one row or column (Felzenszwalb and Huttenlocher, 2012).
function spread(f, at, step, n, v, z, line) {
  for (let q = 0; q < n; q++) line[q] = f[at + q * step];
  let k = 0;
  v[0] = 0; z[0] = -Infinity; z[1] = Infinity;
  for (let q = 1; q < n; q++) {
    let s;
    do {
      const r = v[k];
      s = (line[q] - line[r] + q * q - r * r) / (2 * (q - r));
    } while (s <= z[k] && --k >= 0);
    v[++k] = q; z[k] = s; z[k + 1] = Infinity;
  }
  k = 0;
  for (let q = 0; q < n; q++) {
    while (z[k + 1] < q) k++;
    f[at + q * step] = line[v[k]] + (q - v[k]) ** 2;
  }
}

// Signed distance to the outline in em, negative inside. Grey pixels tell where the outline cuts them.
// The ends of the scale are wide because some browsers add noise to what they read from a canvas.
function distanceField(alpha, w, h) {
  const out = new Float32Array(w * h), inn = new Float32Array(w * h);
  for (let i = 0; i < alpha.length; i++) {
    const d = 0.5 - alpha[i] / 255;
    out[i] = alpha[i] < 8 ? 1e10 : Math.max(d, 0) ** 2;
    inn[i] = alpha[i] > 247 ? 1e10 : Math.max(-d, 0) ** 2;
  }
  const n = Math.max(w, h), v = new Uint16Array(n), z = new Float64Array(n + 1), line = new Float64Array(n);
  for (const f of [out, inn]) {
    for (let x = 0; x < w; x++) spread(f, x, w, h, v, z, line);
    for (let y = 0; y < h; y++) spread(f, y * w, 1, w, v, z, line);
  }
  return out.map((d, i) => (Math.sqrt(d) - Math.sqrt(inn[i])) / EM);
}

export class Words {
  static start(gl) { return [WALL_FS, BODY_FS].map((fs) => link(gl, VS, fs)); }

  // font: CSS weight and family, already loaded. started: from start().
  constructor(gl, texts, [weight, family], started) {
    this.gl = gl;
    const g = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
    const font = `${weight} ${EM}px ${family}`;
    g.font = font;
    const m = texts.map((t) => g.measureText(t));
    this.widths = m.map((x) => x.width / EM);
    // The middle of a line of HTML text lies this far above its baseline.
    const mid = (m[0].fontBoundingBoxAscent - m[0].fontBoundingBoxDescent) / 2 / EM;
    this.top = UP - mid + PAD;
    const row = Math.ceil((UP + DOWN + 2 * PAD) * EM);
    const w = g.canvas.width = Math.ceil((Math.max(...this.widths) + 2 * PAD) * EM);
    const h = g.canvas.height = row * texts.length;
    g.font = font; // sizing the canvas reset it
    texts.forEach((t, i) => g.fillText(t, PAD * EM, i * row + (PAD + UP) * EM));
    const rgba = g.getImageData(0, 0, w, h).data, alpha = new Uint8Array(w * h);
    for (let i = 0; i < alpha.length; i++) alpha[i] = rgba[i * 4 + 3];
    // A browser that guards against fingerprints fills the picture: then the words stay plain text.
    this.ready = alpha[0] < 8;

    // In em, the middle of a word and of its line of text is at 0, 0.
    this.cells = this.widths.map((wide, i) => [(PAD + wide / 2) * EM / w, (i * row + this.top * EM) / h, EM / w, -EM / h]);
    this.low = this.top - row / EM;

    const texture = (format, type, data, mips) => {
      const t = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texImage2D(gl.TEXTURE_2D, 0, format, w, h, 0, gl.RED, type, data);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, mips ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      if (mips) gl.generateMipmap(gl.TEXTURE_2D);
      return t;
    };
    const program = (s) => {
      const p = ready(gl, s), u = {};
      for (let i = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS) - 1; i >= 0; i--) {
        const { name } = gl.getActiveUniform(p, i);
        u[name] = gl.getUniformLocation(p, name);
      }
      return { p, u };
    };
    // The pictures first: they give the browser time to finish the programs.
    const mask = texture(gl.R8, gl.UNSIGNED_BYTE, alpha, true), field = texture(gl.R16F, gl.FLOAT, distanceField(alpha, w, h), false);
    this.wall = { ...program(started[0]), texture: mask };
    this.body = { ...program(started[1]), texture: field };
  }

  // page: [width, height] and eye: [x, y, distance] in px. words: one entry per text, with
  //   x, y, em  middle and size in px
  //   turn      angle to the page in radians; above 0 its right end is further away
  //   rise      1 = pushed out to the viewer, 0 = at rest, -1 = back on the wall and gone
  //   ink       1 = black, 0 = white; it runs from the robot's side, given by left
  draw(page, eye, words) {
    const gl = this.gl;
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.CULL_FACE);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.activeTexture(gl.TEXTURE0);
    for (const pass of [this.wall, this.body]) {
      const { p, u, texture } = pass;
      gl.useProgram(p);
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.uniform2fv(u.uPage, page);
      gl.uniform3fv(u.uEye, eye);
      words.forEach((w, i) => {
        const show = Math.min(1, (1 + w.rise) * 4);
        if (show < 0.01) return;
        const half = this.widths[i] / 2, front = w.rise * (w.rise > 0 ? 0.15 : -WALL - THICK);
        gl.uniform3f(u.uWord, w.x, w.y, w.em);
        gl.uniform2f(u.uTurn, Math.cos(w.turn), Math.sin(w.turn));
        gl.uniform4f(u.uBox, -half - PAD, this.low, half + PAD, this.top);
        gl.uniform4fv(u.uCell, this.cells[i]);
        if (pass === this.wall) {
          const high = front - THICK / 2 - WALL;
          gl.uniform1f(u.uZ, WALL);
          gl.uniform4f(u.uShadow, -0.45 * high, -1.2 * high, 0.02 + 0.6 * high, show * (0.13 - 0.05 * Math.max(w.rise, 0)));
        } else {
          gl.uniform1f(u.uZ, front);
          gl.uniform3f(u.uInk, w.ink, w.left ? half : -half, (w.left ? -0.5 : 0.5) / half);
          gl.uniform1f(u.uShow, show);
        }
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      });
    }
    gl.disable(gl.BLEND);
  }
}
