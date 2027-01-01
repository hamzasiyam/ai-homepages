// The menu words, raised from the wall of the scene: black glass faces in white ceramic bodies, like
// the head of the robot. A canvas draws each word once, a distance field is taken from that picture,
// and the shader extrudes the field per pixel. The page keeps the layout: every length here is in CSS
// pixels or in em, and each word stands where its transparent HTML text stands.
import { ENCODE, link } from "./renderer.js";

const EM = 128;                 // texture pixels per em
const PAD = 84 / EM;            // em around a word, for its depth, shadow and glow
const UP = 0.80, DOWN = 0.27;   // reach of the letters above and below the baseline, in em
const BACK = -0.12;             // the back of a body, behind the plane of the page
const WALL = -0.22;             // the wall behind it

const VS = `#version 300 es
precision highp float;
uniform vec2 uPage;  // px: size of the page
uniform vec3 uEye;   // px: the viewer over the page, and the distance to it
uniform vec3 uWord;  // px: start and middle line of the word, size of one em
uniform vec4 uBox;   // em: the rectangle to draw
uniform float uZ;    // em: its height over the page
out vec2 vP;
flat out vec3 vEye;
void main() {
  vP = mix(uBox.xy, uBox.zw, vec2(gl_VertexID & 1, gl_VertexID >> 1));
  vEye = vec3(uEye.x - uWord.x, uWord.y - uEye.y, uEye.z) / uWord.z;
  vec2 q = vEye.xy + (vP - vEye.xy) * vEye.z / (vEye.z - uZ);
  vec2 s = uWord.xy + vec2(q.x, -q.y) * uWord.z;
  gl_Position = vec4(s.x / uPage.x * 2.0 - 1.0, 1.0 - s.y / uPage.y * 2.0, 0.0, 1.0);
}`;

const BODY_FS = `#version 300 es
precision highp float;
in vec2 vP;
flat in vec3 vEye;
uniform sampler2D uField;
uniform vec4 uCell;   // em to texture: offset, scale
uniform float uZ;     // em: height of the faces
uniform vec3 uInk;    // black of the faces 0..1, where it fills from, 1 / distance it has to run
uniform float uShow;
out vec4 outColor;
${ENCODE}
const float RIM = 0.022;   // white around the black face
const float EDGE = 0.024;  // radius of the rolled edge

float ink(vec2 p) { return texture(uField, uCell.xy + p * uCell.zw).r; }

float solid(vec3 p, float mid, float deep, float edge) {
  vec2 q = vec2(ink(p.xy) - RIM, abs(p.z - mid) - deep) + edge;
  return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - edge;
}

// A white room: light from everywhere, more from above and from the right.
vec3 shade(vec3 n, vec3 v, float dark) {
  vec3 r = reflect(-v, n);
  float f = 0.04 + 0.45 * pow(1.0 - max(dot(n, v), 0.0), 5.0);
  float lamp = smoothstep(0.72, 0.98, dot(r, vec3(0.120, 0.940, 0.320)));
  float key = max(dot(n, vec3(0.421, 0.742, 0.521)), 0.0);
  vec3 white = vec3(0.86) * (mix(0.34, 0.80, n.y * 0.5 + 0.5) + 0.85 * key) + 4.0 * lamp * f;
  vec3 black = vec3(0.006) + f * (0.16 + 16.0 * lamp);
  return mix(white, black, dark);
}

void main() {
  vec2 dx = dFdx(vP), dy = dFdy(vP);
  float px = 0.5 * (length(dx) + length(dy));
  float mid = 0.5 * (uZ + ${BACK.toFixed(3)}), deep = 0.5 * (uZ - ${BACK.toFixed(3)}), edge = min(EDGE, deep);
  float reach = RIM + 2.0 * deep * (length(vP - vEye.xy) + 0.5) / vEye.z;
  vec3 sum = vec3(0.0);
  float cover = 0.0;
  // Four rays per pixel: an edge is about one pixel wide.
  for (int s = 0; s < 4 && ink(vP) < reach + px; s++) {
    vec2 o = vec2(s & 1, s >> 1) * 0.5 - 0.25;
    o = vec2(o.x * 0.894 - o.y * 0.447, o.x * 0.447 + o.y * 0.894);
    vec3 p = vec3(vP + o.x * dx + o.y * dy, uZ);
    vec3 ray = normalize(p - vEye);
    float end = -2.0 * deep / ray.z, t = 0.0, near = 1e3;
    for (int i = 0; i < 28; i++) {
      float d = solid(p + ray * t, mid, deep, edge);
      near = min(near, d - 0.0006);
      if (d < 0.0006 || t > end) break;
      t += max(d, 0.0015);
    }
    float a = clamp(1.0 - near / (0.6 * px), 0.0, 1.0);
    if (a <= 0.0) continue;
    p += ray * min(t, end);
    float e = max(0.02, 0.35 * px);
    vec2 g = vec2(ink(p.xy + vec2(e, 0)) - ink(p.xy - vec2(e, 0)), ink(p.xy + vec2(0, e)) - ink(p.xy - vec2(0, e)));
    vec2 q = max(vec2(ink(p.xy) - RIM, abs(p.z - mid) - deep) + edge, 0.0);
    vec3 n = normalize(vec3(g / max(length(g), 1e-4) * q.x, sign(p.z - mid) * q.y) + vec3(0, 0, 1e-4));
    float dark = smoothstep(0.5 * px, -0.5 * px, ink(p.xy) + 0.004) * smoothstep(0.6, 0.9, n.z);
    dark *= smoothstep(0.0, 1.0, uInk.x * 1.6 - 0.6 * (p.x - uInk.y) * uInk.z);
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
uniform float uGlow;
out vec4 outColor;

float blurred(vec2 p, float r) {
  float lod = max(log2(r * ${(EM * 0.55).toFixed(1)}), 0.0), sum = 0.0, w = 0.0;
  for (int i = 0; i < 20; i++) {
    float k = (float(i) + 0.5) / 20.0, a = float(i) * 2.3999632, g = exp(-2.2 * k);
    vec2 q = p + vec2(cos(a), sin(a)) * sqrt(k) * r * 1.6;
    sum += g * textureLod(uMask, uCell.xy + q * uCell.zw, lod).r;
    w += g;
  }
  return sum / w;
}

void main() {
  float shadow = blurred(vP - uShadow.xy, uShadow.z) * uShadow.w;
  float glow = uGlow > 0.002 ? min(blurred(vP, 0.30) * uGlow, 1.0) : 0.0;
  outColor = vec4(vec3(0.80) * glow, 1.0 - (1.0 - shadow) * (1.0 - glow));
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
  // font: CSS weight and family, already loaded.
  constructor(gl, texts, [weight, family]) {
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

    // In em, a word starts at x = 0 and its line of text has its middle at y = 0.
    this.cells = texts.map((_, i) => [PAD * EM / w, (i * row + this.top * EM) / h, EM / w, -EM / h]);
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
    const program = (fs) => {
      const p = link(gl, VS, fs), u = {};
      for (let i = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS) - 1; i >= 0; i--) {
        const { name } = gl.getActiveUniform(p, i);
        u[name] = gl.getUniformLocation(p, name);
      }
      return { p, u };
    };
    this.wall = { ...program(WALL_FS), texture: texture(gl.R8, gl.UNSIGNED_BYTE, alpha, true) };
    this.body = { ...program(BODY_FS), texture: texture(gl.R16F, gl.FLOAT, distanceField(alpha, w, h), false) };
  }

  // page: [width, height] and eye: [x, y, distance] in px. words: one entry per text, with
  //   x, y, em  start, middle line and size in px
  //   rise      1 = pushed out to the viewer, 0 = at rest, -1 = sunk into the wall and gone
  //   ink       1 = black face, 0 = white; it runs from the robot's side, given by left
  //   glow      0..1, light on the wall behind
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
        const width = this.widths[i], front = w.rise * (w.rise > 0 ? 0.15 : -BACK);
        gl.uniform3f(u.uWord, w.x, w.y, w.em);
        gl.uniform4f(u.uBox, -PAD, this.low, width + PAD, this.top);
        gl.uniform4fv(u.uCell, this.cells[i]);
        if (pass === this.wall) {
          const high = (front + BACK) / 2 - WALL;
          gl.uniform1f(u.uZ, WALL);
          gl.uniform4f(u.uShadow, -0.45 * high, -1.2 * high, 0.02 + 0.6 * high, show * (0.42 - 0.22 * w.glow));
          gl.uniform1f(u.uGlow, show * w.glow * 2.2);
        } else {
          gl.uniform1f(u.uZ, front);
          gl.uniform3f(u.uInk, w.ink, w.left ? width : 0, (w.left ? -1 : 1) / width);
          gl.uniform1f(u.uShow, show);
        }
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      });
    }
    gl.disable(gl.BLEND);
  }
}
