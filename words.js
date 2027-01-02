// The menu: plates of white lacquer, like the robot's shells, on a round wall behind it. Under the pointer a
// plate steps forward, and the black glass of the visor spreads over it from its middle. On a click it shrinks
// back to that middle while its letters fly to the head of the text.
// A canvas draws each word once, a distance field is taken from that picture, and the shader extrudes
// plates and letters per pixel. The page keeps the layout: every length here is in CSS pixels or in em,
// and each plate stands where its HTML label stands.
import { DECODE, ENCODE, link, ready } from "./renderer.js";

const EM = 64;    // texture pixels per em
const PAD = 0.25; // em around a word in its picture

const WORD = `#version 300 es
precision highp float;
uniform vec2 uTurn;  // cosine and sine of the plate's angle to the page, about the upright through its middle
uniform vec2 uHalf;  // em: half the size of the plate
uniform vec4 uState; // size of the black glass 0..1, flight to the title 0..1, side of the robot (1 = right), em over the wall

// em: from the middle of a plate to its face, and the radius of its rolled edge. The title is thinner.
vec2 body() { return mix(vec2(0.21, 0.14), vec2(0.0225, 0.012), uState.y); }
`;

const VS = `${WORD}
uniform vec2 uPage;  // px: size of the page
uniform vec3 uEye;   // px: the viewer over the page, and the distance to it
uniform vec3 uWord;  // px: middle of the plate, size of one em
uniform vec2 uDepth; // turns the distance of a point into its depth, so that fingers can close around a plate
out vec2 vP;         // em: a place on the plane of the faces
flat out vec3 vEye;  // em: the viewer
void main() {
  vP = (vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0 - 1.0) * (uHalf + 0.1 + 2.7 * uState.w); // room for the shadow
  mat2 turn = mat2(uTurn.x, -uTurn.y, uTurn.y, uTurn.x); // takes x and z of the word to those of the page
  vec3 eye = vec3(uEye.x - uWord.x, uWord.y - uEye.y, uEye.z) / uWord.z;
  vEye = vec3(eye.xz * turn, eye.y).xzy;
  vec2 q = turn * vec2(vP.x, uState.w + body().x);
  float w = 1.0 - q.y / eye.z; // the nearer end looks larger
  vec2 s = uWord.xy + vec2(uWord.z, -uWord.z) * (eye.xy + (vec2(q.x, vP.y) - eye.xy) / w);
  gl_Position = vec4((s / uPage * 2.0 - 1.0) * vec2(w, -w), uDepth.x * w + uDepth.y, w);
}`;

const FS = `${WORD}
in vec2 vP;
flat in vec3 vEye;
uniform sampler2D uField;
uniform vec4 uCell;  // em to texture: offset, scale
uniform vec2 uText;  // em: half the size of a word's picture
uniform samplerCube uHall; // see HALL_FS in renderer.js
uniform mat4 uView;  // the camera
uniform float uShow;
out vec4 outColor;
${ENCODE}
${DECODE}
const float PX = 0.0693; // em: 1 px on a page of 1536 x 730
const float INK = 0.0165; // the black of the visor

// Small letters are a little heavier than the typeface, the title is a little lighter.
float letters(vec2 p) {
  return textureLod(uField, uCell.xy + clamp(p, -uText, uText) * uCell.zw, 0.0).r + mix(-0.006, 0.010, uState.y);
}

// Way to the outline of a plate of this size: 1 = whole, 0 = nothing.
float plate(vec2 p, float size) {
  vec2 h = size * uHalf;
  return length(vec2(max(abs(p.x) - h.x + h.y, 0.0), p.y)) - h.y + 0.1 * (1.0 - size);
}
float plate(vec2 p) { return plate(p, 1.0 - uState.y); }
float ink(vec2 p) { return min(letters(p), plate(p)); }

// p.z is measured from the middle of the plate.
vec2 corner(vec3 p) { return vec2(ink(p.xy), abs(p.z) - body().x) + body().y; }

float solid(vec3 p) {
  vec2 q = corner(p);
  return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - body().y;
}

vec3 hallAt(vec3 r, float level) { return decode(textureLod(uHall, r, level).rgb); }

// The plate at p, lit and mirroring the hall like the shells and the visor. n: the way it faces, v: to the viewer.
// flatness: 1 on the face, 0 on the rolled edge. px: em that a pixel spans.
float shade(vec2 p, vec3 n, vec3 v, float flatness, float px) {
  float clear = smoothstep(0.98, 1.0, n.z);
  n = normalize(n + vec3(0.16 * p / uHalf, 0.0) * flatness); // the face is a little domed
  mat3 page = transpose(mat3(uView)), hall = page * mat3(uTurn.x, 0, -uTurn.y, 0, 1, 0, uTurn.y, 0, uTurn.x);
  vec3 r = reflect(-v, n), R = hall * r, N = page * n; // lit as if not turned: as white on the right as on the left
  float fresnel = pow(1.0 - max(dot(n, v), 0.001), 5.0), high = smoothstep(-0.1, 0.1, R.y - 1.6 * abs(R.x));

  // Four engraved lines, like those of the shoulders. They run together outside and fan out toward the robot.
  float gap = PX * mix(1.6, 5.0, pow(clamp(0.5 + 0.5 * p.x * uState.z / uHalf.x, 0.0, 1.0), 5.0)), x = -plate(p) - 4.0 * PX;
  x -= gap * clamp(round(x / gap), 0.0, 3.0);
  float cut = flatness * (1.0 - uState.y) * (1.0 - smoothstep(0.42 * PX - 0.6 * px, 0.42 * PX + 0.6 * px, abs(x)));

  vec3 soft = hallAt(N, 7.0), sharp = hallAt(R, 2.6), satin = hallAt(R, 5.2);
  float F = (0.045 + 0.89 * fresnel) * (1.0 - 0.9 * cut);
  float light = 1.15 * pow(soft.x + soft.z, 1.35) + 0.46 * smoothstep(-0.2, 1.0, dot(N, vec3(0.24, 0.46, 0.855))) + soft.y;
  // The rolled edge mirrors the white wall behind the plate. The dark hall would leave specks there.
  float seen = mix(sharp.x + sharp.y + sharp.z * (1.0 - high), 0.93, smoothstep(0.0, -0.4, r.z));
  float lacquer = mix(0.84, 0.09, cut) * (1.0 - F) * light + F * seen
                + 0.03 * (1.0 - cut) * (satin.x + satin.y + satin.z);

  // On the rolled edge the picture in the glass is thinner than a pixel: there it is soft and weak.
  vec3 deep = hallAt(R, mix(6.0, 1.5, clear)) * mix(0.03, 0.6, clear);
  float glass = 0.0035 + (0.045 + 0.94 * fresnel) * (deep.x + deep.y + deep.z * high);

  float word = flatness * clamp(0.5 - letters(p) / px, 0.0, 1.0);
  float black = clamp(0.5 - plate(p, 1.06 * uState.x * (1.0 - uState.y)) / px, 0.0, 1.0);
  return mix(mix(lacquer, glass, black), mix(INK, 1.5, black), word);
}

void main() {
  vec2 dx = dFdx(vP), dy = dFdy(vP);
  float px = 0.5 * (length(dx) + length(dy)), deep = body().x, up = uState.w;
  float reach = 2.0 * deep * (length(vP - vEye.xy) + 0.5) / vEye.z;
  vec4 sum = vec4(0.0);
  // Four rays per pixel: an edge is about one pixel wide.
  for (int s = 0; s < 4 && ink(vP) < reach + px; s++) {
    vec2 o = vec2(s & 1, s >> 1) * 0.5 - 0.25;
    o = vec2(o.x * 0.894 - o.y * 0.447, o.x * 0.447 + o.y * 0.894);
    vec3 p = vec3(vP + o.x * dx + o.y * dy, up + deep);
    vec3 ray = normalize(p - vEye);
    p.z = deep;
    float end = -2.0 * deep / ray.z, t = 0.0, near = 1e3, at = 0.0;
    for (int i = 0; i < 32 && t <= end; i++) {
      float d = solid(p + ray * t);
      if (d < near) { near = d; at = t; }
      if (d < 0.0006) break;
      t += max(d, 0.0015);
    }
    float a = clamp(1.0 - (near - 0.0006) / (0.6 * px), 0.0, 1.0);
    if (a <= 0.0) continue;
    p += ray * at;
    float e = max(0.02, 0.35 * px);
    vec2 g = vec2(ink(p.xy + vec2(e, 0)) - ink(p.xy - vec2(e, 0)), ink(p.xy + vec2(0, e)) - ink(p.xy - vec2(0, e)));
    vec2 q = max(corner(p), 0.0);
    vec3 n = normalize(vec3(g / max(length(g), 1e-4) * q.x, sign(p.z) * q.y) + vec3(0, 0, 1e-4));
    float tone = plate(p.xy) < letters(p.xy) ? shade(p.xy, n, -ray, smoothstep(0.5, 0.95, n.z), px) : INK;
    sum += 0.25 * a * vec4(encode(vec3(tone)), 1.0);
  }
  // Its shadow on the wall, seen past it
  vec2 wall = vP + (vP - vEye.xy) * (up + deep) / (vEye.z - up - deep) + vec2(0.45, 1.2) * up;
  float soft = 0.03 + 0.9 * up;
  sum.a += (1.0 - sum.a) * 0.12 * smoothstep(0.0, 0.3, up) * (1.0 - smoothstep(-soft, soft, plate(wall)));
  outColor = sum * uShow;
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
  static start(gl) { return link(gl, VS, FS); }

  // font: CSS weight and family, already loaded, and the space between letters in em. started: from start().
  constructor(gl, texts, [weight, family, spacing], started) {
    this.gl = gl;
    const g = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
    const setFont = () => { g.font = `${weight} ${EM}px ${family}`; g.letterSpacing = `${spacing * EM}px`; };
    setFont();
    this.widths = texts.map((t) => g.measureText(t).width / EM - spacing); // no space after the last letter
    const capital = g.measureText("H").actualBoundingBoxAscent;
    const row = Math.ceil(capital + 2 * PAD * EM);
    const w = g.canvas.width = Math.ceil((Math.max(...this.widths) + 2 * PAD) * EM);
    const h = g.canvas.height = row * texts.length;
    setFont(); // sizing the canvas reset it
    texts.forEach((t, i) => g.fillText(t, (w - this.widths[i] * EM) / 2, (i + 0.5) * row + capital / 2));
    const rgba = g.getImageData(0, 0, w, h).data, alpha = new Uint8Array(w * h);
    for (let i = 0; i < alpha.length; i++) alpha[i] = rgba[i * 4 + 3];
    // A browser that guards against fingerprints fills the picture: then the words stay plain text.
    this.ready = alpha[0] < 8;

    // In em, the middle of a word is at 0, 0.
    this.cells = texts.map((_, i) => [0.5, (i + 0.5) / texts.length, EM / w, -EM / h]);

    this.field = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.field);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R16F, w, h, 0, gl.RED, gl.FLOAT, distanceField(alpha, w, h));
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    // The picture first: it gives the browser time to finish the program.
    const p = this.program = ready(gl, started), u = this.u = {};
    for (let i = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS) - 1; i >= 0; i--) {
      const { name } = gl.getActiveUniform(p, i);
      u[name] = gl.getUniformLocation(p, name);
    }
    gl.useProgram(p);
    gl.uniform1i(u.uHall, 1); // the renderer leaves the hall there
    gl.uniform2f(u.uText, w / 2 / EM, row / 2 / EM);
  }

  // page: [width, height] and eye: [x, y, distance] in px. view, proj: the matrices of the camera.
  // plates: a list of
  //   text      number of the word
  //   x, y, em  middle and size in px
  //   far       distance from the viewer in m: what is nearer covers the plate
  //   half      half the size of the plate in em
  //   turn      angle to the page in radians; above 0 its right end is further away
  //   left      it stands to the left of the robot
  //   rise      1 = pushed out to the viewer, 0 = at rest, -1 = gone
  //   glass     how far the black glass has spread: 0 = white lacquer, 1 = all black
  //   fly       1 = the letters alone, as the title
  draw(page, eye, view, proj, plates) {
    const { gl, u } = this;
    gl.enable(gl.DEPTH_TEST);
    gl.depthMask(false);
    gl.disable(gl.CULL_FACE);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(this.program);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.field);
    gl.uniform2fv(u.uPage, page);
    gl.uniform3fv(u.uEye, eye);
    gl.uniformMatrix4fv(u.uView, false, view);
    plates.forEach((w) => {
      const show = Math.min(1, 1 + w.rise);
      if (show < 0.01) return;
      gl.uniform3f(u.uWord, w.x, w.y, w.em);
      gl.uniform2f(u.uDepth, -proj[10], proj[14] / w.far);
      gl.uniform2f(u.uTurn, Math.cos(w.turn), Math.sin(w.turn));
      gl.uniform2fv(u.uHalf, w.half);
      gl.uniform4f(u.uState, w.glass, w.fly, w.left ? 1 : -1, 0.78 * Math.max(w.rise, 0));
      gl.uniform4fv(u.uCell, this.cells[w.text]);
      gl.uniform1f(u.uShow, show);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    });
    gl.disable(gl.BLEND);
    gl.depthMask(true);
  }
}
