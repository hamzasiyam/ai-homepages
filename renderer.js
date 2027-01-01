// Zero-copy WebGL2 PBR renderer for the monochrome "lab in heaven" humanoid sculpture.
// Once at the start: the hall around the robot, baked into a cube map (HALL_FS). It is the light of every
// surface, from the sharp picture in the glass to the soft light on the white shells.
// Pipeline:
//   1. 1024x1024 directional shadow depth pass, read back with soft 16-tap filters
//   2. Scene, 4x multisampled: backdrop, an etched floor that dissolves into it, the mirrored
//      figure, then the figure (lit by the hall; panel lines are drawn per pixel), then the menu
//      words of words.js
//   3. The bright parts at a quarter of the size, then the monochrome ACES Filmic post pass (soft
//      glow around the lights + anti-banding grain)

// Must equal MAX_BONES in rust/anatomy.rs. The palette lives in a std140 uniform block: 66 mat4
// would need 264 default-block vectors, past the WebGL2 minimum of 256 that some GPUs stop at.
export const BONE_COUNT = 66;
const BONES_BLOCK = `layout(std140) uniform Bones { mat4 uBones[${BONE_COUNT}]; };`;
// The neck and waist sleeves store a fraction: they blend bone b into bone b + 1.
const BONE_AT = `mat4 boneAt(float bone) {
  int b = int(bone);
  float w = bone - float(b);
  return w > 0.0 ? uBones[b] * (1.0 - w) + uBones[b + 1] * w : uBones[b];
}`;

// The scene is stored in 10 bits per channel under an invertible tone curve. Multisampling then
// averages what the eye sees, so black limbs keep clean edges against the white hall, and the
// format needs no extension.
export const ENCODE = `vec3 encode(vec3 c) { return sqrt(c / (1.0 + c)); }`;
const DECODE = `vec3 decode(vec3 e) { return e * e / max(1.0 - e * e, 1e-3); }`;

// Toward the key light: 68 degrees to the right, 48 up.
const KEY = [0.6204, 0.7431, 0.2507];

export function mat4Perspective(out, fovY, aspect, near, far) {
  const f = 1.0 / Math.tan(fovY * 0.5);
  out.fill(0);
  out[0] = f / aspect;
  out[5] = f;
  out[10] = (far + near) / (near - far);
  out[11] = -1;
  out[14] = (2 * far * near) / (near - far);
  return out;
}

export function mat4LookAt(out, eye, target, up) {
  let zx = eye[0] - target[0];
  let zy = eye[1] - target[1];
  let zz = eye[2] - target[2];
  let len = Math.hypot(zx, zy, zz) || 1;
  zx /= len; zy /= len; zz /= len;

  let xx = up[1] * zz - up[2] * zy;
  let xy = up[2] * zx - up[0] * zz;
  let xz = up[0] * zy - up[1] * zx;
  len = Math.hypot(xx, xy, xz) || 1;
  xx /= len; xy /= len; xz /= len;

  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;

  out[0] = xx; out[4] = xy; out[8] = xz; out[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
  out[1] = yx; out[5] = yy; out[9] = yz; out[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
  out[2] = zx; out[6] = zy; out[10] = zz; out[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
  out[3] = 0;  out[7] = 0;  out[11] = 0;  out[15] = 1;
  return out;
}

export function mat4Ortho(out, l, r, b, t, n, f) {
  out.fill(0);
  out[0] = 2 / (r - l);
  out[5] = 2 / (t - b);
  out[10] = -2 / (f - n);
  out[12] = -(r + l) / (r - l);
  out[13] = -(t + b) / (t - b);
  out[14] = -(f + n) / (f - n);
  out[15] = 1;
  return out;
}

export function mat4Mul(out, a, b) {
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      out[c * 4 + r] =
        a[r] * b[c * 4] +
        a[4 + r] * b[c * 4 + 1] +
        a[8 + r] * b[c * 4 + 2] +
        a[12 + r] * b[c * 4 + 3];
    }
  }
  return out;
}

const SHADOW_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
layout(location = 5) in float aBone;
uniform mat4 uLightVP;
${BONES_BLOCK}
${BONE_AT}
void main() {
  gl_Position = uLightVP * (boneAt(aBone) * vec4(aPos, 1.0));
}`;

const SHADOW_FS = `#version 300 es
precision mediump float;
void main() {}`;

const SKY_VS = `#version 300 es
precision highp float;
out vec2 vUv;
void main() {
  vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  vUv = p;
  gl_Position = vec4(p * 2.0 - 1.0, 0.9999, 1.0);
}`;

const SKY_FS = `#version 300 es
precision highp float;
in vec2 vUv;
uniform vec2 uResolution;
uniform vec2 uLens;  // where the figure stands on the page: its light moves along
uniform vec3 uMist;  // height where the mist is full, height where it starts, strength; 0 = plain backdrop
out vec4 outColor;
${ENCODE}

void main() {
  vec2 p = vUv * 2.0 - 1.0;
  float aspect = uResolution.x / max(uResolution.y, 1.0);
  vec2 pa = vec2((p.x - uLens.x) * aspect, p.y - uLens.y);

  // Serene "lab in heaven" alabaster cyclorama backdrop with crisp tonal depth:
  // sculpted cool-grey floor edge -> luminous studio horizon -> clean overhead oculus glow.
  float h = smoothstep(-0.92, 0.22, p.y);
  float topFade = smoothstep(0.18, 1.12, p.y);
  vec3 bg = mix(vec3(0.79, 0.80, 0.825), vec3(0.955, 0.96, 0.968), h);
  bg = mix(bg, vec3(0.84, 0.855, 0.875), topFade * 0.62);

  // Overhead skylight halo directly framing the sculpture silhouette
  float halo = exp(-dot(pa - vec2(0.0, 0.36), pa - vec2(0.0, 0.36)) * 1.25);
  bg += vec3(0.105) * halo;

  // Soft vertical luminous architectural chamber bay behind figure
  float pillar = exp(-pa.x * pa.x * 2.2) * smoothstep(-0.75, 0.30, p.y);
  bg += vec3(0.042) * pillar;

  outColor = vec4(encode(bg), uMist.z > 0.0 ? uMist.z * (1.0 - smoothstep(uMist.x, uMist.y, p.y)) : 1.0);
}`;

const PBR_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aUv;
layout(location = 3) in float aMat;
layout(location = 4) in float aAo;
layout(location = 5) in float aBone;
layout(location = 6) in float aSeam;

uniform mat4 uVP;
uniform mat4 uLightVP;
${BONES_BLOCK}
${BONE_AT}
uniform float uMirror; // 1.0 = normal, -1.0 = planar floor reflection

out vec3 vWorldPos;
// Centroid: at a silhouette the pixel centre misses the triangle, and a normal read there prints
// bright dots along thin rims.
centroid out vec3 vWorldN;
out vec3 vTurnN; // the same at the pixel centre: its slope is steady where the centroid jumps about
out vec3 vLocalPos;
out vec2 vUv;
out float vMat;
out float vAo;
out float vSeam;
out float vBone;
out vec4 vLightPos;

void main() {
  mat4 M = boneAt(aBone);
  vec4 wp = M * vec4(aPos, 1.0);
  // Inverse-transpose approximated cleanly via normalized 3x3 for mostly rigid bones
  vec3 wn = normalize(mat3(M) * aNormal);
  vLightPos = uLightVP * wp; // the mirror image is lit like the figure itself

  if (uMirror < 0.0) {
    wp.y = -wp.y;
    wn.y = -wn.y;
  }

  vWorldPos = wp.xyz;
  vWorldN = wn;
  vTurnN = wn;
  vLocalPos = aPos;
  vUv = aUv;
  vMat = aMat;
  vAo = aAo;
  vSeam = aSeam;
  vBone = aBone;
  gl_Position = uVP * wp;
}`;

const PBR_FS = `#version 300 es
precision highp float;

in vec3 vWorldPos;
centroid in vec3 vWorldN;
in vec3 vTurnN;
in vec3 vLocalPos;
in vec2 vUv;
in float vMat;
in float vAo;
in float vSeam;
in float vBone;
in vec4 vLightPos;

uniform vec3 uCamPos;
uniform float uMirror;
uniform float uTelemetryPulse;
${BONES_BLOCK}
uniform vec2 uFootL;
uniform vec2 uFootR;
uniform highp sampler2DShadow uShadowMap;
uniform samplerCube uHall; // see HALL_FS

out vec4 outColor;
${ENCODE}
${DECODE}

const float PI = 3.14159265359;

// The hall toward r: x = walls and windows, y = the key light, z = the lamps and the light slot. Level 0 is sharp,
// each level after it twice as soft, and 7 is the light on a matt surface.
vec3 hallAt(vec3 r, float level) {
  return decode(textureLod(uHall, vec3(r.x, r.y * uMirror, r.z), level).rgb);
}

// Key light on the figure: a tent over 8x8 shadow texels (2.6 mm each) in 16 taps. Each tap stands
// for two neighbours by their weights, so the edge shows no texel steps.
float shadowOnFigure(vec3 p, float NdotL) {
  float z = p.z - max(0.0044 * (1.0 - NdotL), 0.0015);
  vec2 at = p.xy * 1024.0 - 0.5;
  vec2 f = fract(at);
  float sum = 0.0;
  for (int i = 0; i < 16; i++) {
    vec2 o = vec2(i & 3, i >> 2) * 2.0 - 3.0;
    vec2 a = 4.0 - abs(o - f);
    vec2 b = 4.0 - abs(o + 1.0 - f);
    vec2 w = a + b;
    sum += w.x * w.y * texture(uShadowMap, vec3((at - f + o + b / w + 0.5) / 1024.0, z));
  }
  return sum / 256.0;
}

// Key light on the floor: a Vogel disk of spread texels, turned per pixel. Fine grain, not bands.
float shadowOnFloor(vec3 p, float spread) {
  if (max(abs(p.x - 0.5), abs(p.y - 0.5)) > 0.498 || p.z > 0.999) return 1.0;
  float turn = 6.2831853 * fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
  float sum = 0.0;
  for (int i = 0; i < 16; i++) {
    float fi = float(i) + 0.5;
    float ang = fi * 2.3999632 + turn;
    vec2 off = vec2(cos(ang), sin(ang)) * sqrt(fi / 16.0) * spread / 1024.0;
    sum += texture(uShadowMap, vec3(p.xy + off, p.z - 0.00055 * spread));
  }
  return sum / 16.0;
}

// Crisp anti-aliased hairline distance-field panel line helper (uniform derivative safe).
float panelLine(float d, float halfW, float aa) {
  float w = max(aa * 0.9, halfW * 0.35);
  return 1.0 - smoothstep(halfW - w, halfW + w, abs(d));
}

// Rounded box outline: distance from q to a box of half size b with corner radius r.
float boxLine(vec2 q, vec2 b, float r) {
  vec2 d = abs(q) - b + r;
  return length(max(d, 0.0)) + min(max(d.x, d.y), 0.0) - r;
}

float segLine(vec2 q, vec2 a, vec2 b) {
  vec2 d = b - a;
  return length(q - a - d * clamp(dot(q - a, d) / dot(d, d), 0.0, 1.0));
}

// Panel lines cut into the shells, drawn per pixel in bone-local coordinates. aa = size of a pixel there.
float evalPanels(vec3 p, float boneF, float aa) {
  int b = int(boneF + 0.5);
  float ax = abs(p.x);
  float cut = 1.0;  // distance to the nearest line
  if (b == 4 && p.z > 0.0) {
    // Chest: a line from each arm opening forward and down to the hem.
    vec2 q = 0.052 - vec2(ax - 0.098, 0.036 - p.y);
    cut = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - 0.052;
  } else if (b == 4) {
    // Back: service hatch over a spine line.
    cut = abs(boxLine(p.xy - vec2(0.0, 0.082), vec2(0.064, 0.078), 0.024));
    cut = min(cut, segLine(p.xy, vec2(0.0, 0.004), vec2(0.0, -0.2)));
  } else if (b == 13 || b == 16) {
    // Forearm: shell split along the underside.
    if (p.z < 0.0) cut = segLine(p.xy, vec2(0.0, -0.122), vec2(0.0, -0.3));
  } else if (b == 18 || b == 23) {
    // Thigh: side seam below the hip ring.
    cut = segLine(p.zy, vec2(0.004, -0.136), vec2(0.004, -0.5));
  } else if (b == 20 || b == 25) {
    // Calf: side seam into an ankle ring.
    cut = min(segLine(p.zy, vec2(-0.004, -0.060), vec2(-0.004, -0.344)), abs(p.y + 0.344));
  } else if (b == 1) {
    // Hip block: end pods.
    cut = min(abs(ax - 0.112), 1.0);
  }
  return panelLine(cut, 0.0006, aa);
}

// --- Six lines of light in the edge of the glass. They run together on one side and fan out on the other: up and
// to the left at rest, and where the viewer sees the glass when the robot looks at something. Bone 8 leads them:
// its turn runs ahead of the head, and its scale wakes them. On the visor vUv.x runs around the face, from the
// forehead, and vUv.y is the metres in from the edge. px: metres that a pixel spans across the lines.
float contour(float px) {
  float wake = smoothstep(0.0, 1.0, length(uBones[8][0].xyz));
  vec2 seen = ((normalize(uCamPos - uBones[7][3].xyz) - 1.5 * uBones[8][2].xyz) * mat3(uBones[7])).xy;
  vec2 to = mix(vec2(-0.45, 0.89), normalize(seen + vec2(0.0, 1e-3)), wake);
  float turn = 6.2831853 * vUv.x, fan = pow(abs(cos(0.5 * (turn - atan(to.x, to.y)))), 3.2);
  float gap = mix(0.0011, mix(0.0040, 0.0062, wake), fan);
  float level = mix(0.62, 0.95, wake) * (0.45 + 0.62 * uTelemetryPulse), c = 0.045 * exp(-vUv.y / 0.012) * level;
  // Lines closer than two pixels melt into one band: drawn one by one they would beat against the pixels.
  float melt = 0.5 * gap * (1.0 - smoothstep(1.5 * px, 3.0 * px, gap));
  for (int i = 0; i < 6; i++) {
    float off = abs(vUv.y - 0.0032 - float(i) * gap);
    c += level * (0.06 + 0.24 * level * level) * exp(-off / 0.002);
    // Laid over its glow as the eye sees it, and so the edge of a line stays smooth. Too thin a line gets dimmer.
    float w = 0.0005 - 0.00004 * float(i), k = max(max(w, 0.5 * px), melt);
    float cover = (1.0 - smoothstep(k - 0.5 * px, k + 0.5 * px, off)) * w / k;
    // No brighter than 1.7: the glow in the lens picks up what is brighter, in patches along a line this thin.
    c = decode(mix(encode(vec3(c)), encode(vec3(max(min(3.9 * level, 1.7), c))), cover)).x;
    level *= 0.72;
  }
  // The last pixel of the glass stays dark: between two bright sides the thin gap beside it breaks up into dashes.
  return c * smoothstep(px, 2.0 * px, vUv.y);
}

// What steel mirrors toward r: the hall, and the white set behind the camera.
vec3 steelAt(vec3 r, float level) {
  vec3 h = hallAt(r, level);
  return vec3(h.x + h.z + 0.45 * smoothstep(-0.3, 1.0, dot(vec3(r.x, r.y * uMirror, r.z), vec3(0.24, 0.46, 0.855))), h.y, 0.0);
}

float hash2(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }

// Share of a pixel, px wide at x, that lies between a and b
float within(float x, float a, float b, float px) {
  return clamp((min(x + 0.5 * px, b) - max(x - 0.5 * px, a)) / px, 0.0, 1.0);
}

// Brushed steel shoulder cap. The brush went around the opening for the arm joint, so its strokes draw the hall
// out away from it. vUv.y is the way from that opening in metres, and up the direction in which it grows.
vec3 brushed(vec3 N, vec3 V, vec3 up, float level, float px) {
  // Strokes of three widths. Those finer than a pixel fade out.
  float grain = 0.0;
  for (int i = 0; i < 3; i++) {
    float n = float(8 << i), w = 0.0016 / float(1 << i);
    vec2 p = vec2(vUv.x * n, vUv.y / w), c = floor(p), f = p - c;
    f = f * f * (3.0 - 2.0 * f);
    vec2 x = mod(vec2(c.x, c.x + 1.0), n);
    float a = mix(hash2(vec2(x.x, c.y)), hash2(vec2(x.y, c.y)), f.x), b = mix(hash2(vec2(x.x, c.y + 1.0)), hash2(vec2(x.y, c.y + 1.0)), f.x);
    grain += (mix(a, b, f.y) * 1.1 - 0.55) * (1.0 - smoothstep(0.3, 0.8, px / w));
  }
  vec3 sum = vec3(0.0);
  float total = 0.0;
  for (int i = 0; i < 9; i++) {
    float s = (float(i) - 4.0) / 4.0, g = exp(-1.6 * s * s);
    sum += g * steelAt(reflect(-V, normalize(N + (0.42 * s + 0.10 * grain) * up)), max(level, 4.8));
    total += g;
  }
  sum *= (1.0 + 0.12 * grain) / total;
  // Four grooves around the opening, 0.9 mm wide, with polished flanks. They run together under the arm and fan
  // out over the shoulder, like the lines of light in the visor.
  float gap = mix(0.0030, 0.0085, 0.5 + 0.5 * cos(2.0 * PI * vUv.x)), x = vUv.y - 0.0085;
  x -= gap * clamp(round(x / gap), 0.0, 3.0);
  for (float k = -1.0; k < 2.0; k += 2.0) {
    vec3 flank = 0.8 * steelAt(reflect(-V, normalize(N - 0.9 * k * up)), 3.0);
    sum = decode(mix(encode(sum), encode(flank), within(k * x, 0.0, 0.00045, px)));
  }
  return sum;
}

void main() {
  vec3 N = normalize(vWorldN);
  vec3 V = normalize(uCamPos - vWorldPos);
  float NdotV = max(dot(N, V), 0.001);
  vec3 R = reflect(-V, N);

  int mat = int(clamp(vMat + 0.5, 0.0, 8.0));

  // --- Matte Lab-in-Heaven Infinite Cyclorama Floor ---
  if (mat == 8) {
    float dist = length(vWorldPos.xz);
    vec3 floorBase = vec3(0.925, 0.932, 0.942) * (0.94 + 0.11 * exp(-dist * dist * 0.18));

    // Crisp etched radial calibration rings + subtle degree ticks at r = 0.88m
    float ring = 0.0;
    float radii[4] = float[4](0.46, 0.88, 1.44, 2.28);
    for (int i = 0; i < 4; i++) {
      float dr = abs(dist - radii[i]);
      float w = fwidth(dist) * 1.15 + 0.0012;
      ring = max(ring, 1.0 - smoothstep(0.0, w, dr));
    }
    float ang = atan(vWorldPos.z, vWorldPos.x);
    float tickPhase = abs(fract(ang * (72.0 / (2.0 * PI)) + 0.5) - 0.5);
    float tickBand = smoothstep(0.84, 0.86, dist) * (1.0 - smoothstep(0.90, 0.92, dist));
    float tick = (1.0 - smoothstep(0.0, 0.05, tickPhase)) * tickBand * 0.075;

    float axX = 1.0 - smoothstep(0.0, fwidth(vWorldPos.x) * 1.1 + 0.0010, abs(vWorldPos.x));
    float axZ = 1.0 - smoothstep(0.0, fwidth(vWorldPos.z) * 1.1 + 0.0010, abs(vWorldPos.z));
    float crossMask = max(axX, axZ) * smoothstep(0.20, 0.46, dist) * (1.0 - smoothstep(1.40, 1.56, dist));
    float etch = max(max(ring * 0.16, crossMask * 0.095), tick) * (1.0 - smoothstep(1.9, 4.0, dist));

    // The penumbra opens with the distance from the feet, as under a broad skylight.
    float shadow = shadowOnFloor(vLightPos.xyz * 0.5 + 0.5, 1.5 + 13.0 * smoothstep(0.1, 1.7, dist));
    // Live contact shadows tracking actual foot positions from Rust bone palette
    vec2 fL = uFootL + vec2(0.0, 0.045);
    vec2 fR = uFootR + vec2(0.0, 0.045);
    float footL = exp(-dot(vWorldPos.xz - fL, vWorldPos.xz - fL) * 20.0);
    float footR = exp(-dot(vWorldPos.xz - fR, vWorldPos.xz - fR) * 20.0);
    float bodyOcc = exp(-dot(vWorldPos.xz, vWorldPos.xz) * 1.8) * 0.17;
    float contact = clamp((footL + footR) * 0.52 + bodyOcc, 0.0, 0.68);

    // Far from the feet the many lamps fill the shadow.
    shadow = mix(shadow, 1.0, 0.10 + 0.75 * smoothstep(0.4, 1.7, dist));
    vec3 col = floorBase * (1.0 - etch) * mix(0.64, 1.0, shadow) * (1.0 - contact);
    // Far floor dissolves into the backdrop behind it: a cyclorama has no horizon line.
    outColor = vec4(encode(col), 1.0 - smoothstep(2.4, 9.8, dist));
    return;
  }

  // --- What the surface is made of ---
  float matt = 0.0;    // share of the light that it scatters
  float F0 = 0.045;    // share that its skin mirrors head-on
  float rough = 0.0;   // of that skin
  float sheen = 0.0;   // soft gloss under the skin
  float glow = 0.0;    // light of its own
  float ao = clamp(vAo, 0.06, 1.0);

  // Evaluate screen-space derivatives in uniform control flow across all materials
  vec3 dpdx = dFdx(vWorldPos);
  vec3 dpdy = dFdy(vWorldPos);
  float inPx = length(vec2(dFdx(vUv.y), dFdy(vUv.y))) + 1e-6;
  float seamPxAA = max(length(fwidth(vLocalPos)), 0.00018);
  float panel = evalPanels(vLocalPos, vBone, seamPxAA);
  float seamAA = max(fwidth(vSeam), 0.02);
  float seamMask = clamp(max(smoothstep(0.32 - seamAA * 0.5, 0.78 + seamAA * 0.5, vSeam), panel), 0.0, 1.0);

  // Height of the fine relief in metres: panel lines, and the ribs of the knitted sleeves.
  float height = 0.0, ribs = 0.0;
  if (mat == 0) height = -0.00045 * seamMask;
  if (mat == 3 && vBone > 57.5) {
    float n = vUv.x * (vBone < 61.5 ? 200.0 : 300.0);
    ribs = (0.5 + 0.5 * cos(6.2831853 * n)) * (1.0 - smoothstep(0.20, 0.5, fwidth(n)));
    height = 0.00006 * ribs;
  }
  vec3 r1 = cross(dpdy, N), r2 = cross(N, dpdx);
  float det = dot(dpdx, r1);
  vec3 up = normalize(sign(det) * (dFdx(vUv.y) * r1 + dFdy(vUv.y) * r2) + 1e-9 * N); // where vUv.y grows
  if (abs(det) > 1e-12 && (mat == 0 || mat == 3)) {
    vec3 grad = sign(det) * (dFdx(height) * r1 + dFdy(height) * r2) / abs(det);
    N = normalize(N - clamp(grad, vec3(-0.5), vec3(0.5)));
    NdotV = max(dot(N, V), 0.001);
    R = reflect(-V, N);
  }

  if (mat == 0) {
    // White lacquer
    matt = mix(0.74, 0.05, seamMask * 0.90);
    rough = mix(0.11, 0.6, seamMask);
    sheen = 0.030 * (1.0 - seamMask);
  } else if (mat == 1) {
    // Polished steel
    F0 = 0.76;
    rough = 0.14;
  } else if (mat == 2) {
    // Brushed steel
    F0 = 0.68;
    rough = 0.30;
  } else if (mat == 3) {
    // Knitted black sleeve
    matt = 0.011 + 0.002 * ribs;
    F0 = 0.016;
    rough = 0.55;
    ao *= 0.9 + 0.1 * ribs;
  } else if (mat == 4) {
    // Black glass
    rough = 0.03;
    glow = contour(inPx);
  } else if (mat == 5) {
    // Polished black polymer
    matt = 0.008;
    rough = mix(0.20, 0.6, panel);
  } else if (mat == 7) {
    // Matte black cores, soles, hinges, and palms
    matt = 0.014;
    F0 = 0.025;
    rough = 0.50;
  }

  // The level of the hall that is as soft as this skin. Specular antialiasing (Tokuyoshi & Kaplanyan
  // 2019): where the normal turns within a pixel the picture is softer. Unfiltered, rims, bevels and
  // fingertips break up into white specks.
  vec3 dNdx = dFdx(vTurnN), dNdy = dFdy(vTurnN);
  float turn = min(1.5 * (dot(dNdx, dNdx) + dot(dNdy, dNdy)), 0.25);
  float level = clamp(log2(437.0 * sqrt(pow(rough, 4.0) + turn)), 0.0, 7.0); // 437 texels of level 0 to a radian
  vec3 soft = hallAt(N, 7.0), sharp = hallAt(R, level), satin = hallAt(R, 5.2);
  if (mat == 1) sharp = steelAt(R, level);
  if (mat == 2) sharp = brushed(N, V, up, level, inPx);

  const vec3 KEY = vec3(${KEY});
  float shadow = shadowOnFigure(vLightPos.xyz * 0.5 + 0.5, max(dot(vec3(N.x, N.y * uMirror, N.z), KEY), 0.0));

  // Fresnel: every skin mirrors more at a flat angle. The gaps between the plates mirror nothing.
  float F = (F0 + (1.0 - F0) * pow(1.0 - NdotV, 5.0) * (1.0 - 0.6 * rough)) * (1.0 - 0.9 * seamMask);
  // Share of the mirrored hall that the robot itself does not hide (Lagarde & de Rousiers 2014)
  float open = clamp(pow(NdotV + ao, exp2(-16.0 * rough * rough - 1.0)) - 1.0 + ao, 0.0, 1.0);

  // The hall lights a matt surface with some extra contrast. A soft light from the front helps: the
  // glass does not show it, or it would hide the hall.
  soft.x = 1.15 * pow(soft.x + soft.z, 1.35) + 0.46 * smoothstep(-0.2, 1.0, dot(N, vec3(0.24, 0.46, 0.855)));
  // The lamps mirror in the black parts only: on white they would read as spots. The light slot, low on the wall,
  // stays out of the glass: there it would read as one more line.
  float high = smoothstep(-0.1, 0.1, R.y * uMirror - 1.6 * abs(R.x));
  sharp.x += sharp.z * (mat == 0 ? 1.0 - high : mat == 4 ? high : 1.0);

  float c = matt * (1.0 - F) * (soft.x * ao * ao + soft.y * shadow)
          + F * (sharp.x + sharp.y * shadow) * open
          + sheen * ((satin.x + satin.z) * ao + satin.y * shadow)
          + glow;
  vec3 color = c * vec3(0.985, 1.0, 1.02);

  if (uMirror < 0.0) {
    float hFade = exp(vWorldPos.y * 1.38);
    float alpha = clamp(hFade * 0.27, 0.0, 0.27);
    outColor = vec4(encode(color * 0.90), alpha);
    return;
  }

  outColor = vec4(encode(color), 1.0);
}`;

const POST_FS = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uColor;
uniform sampler2D uBright;
uniform bool uPick; // first pass: only the bright parts
uniform vec2 uTexel;
uniform float uTime;
out vec4 outColor;
${DECODE}
${ENCODE}

// ACES Filmic monochrome-preserving tone mapping
vec3 aces(vec3 x) {
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

float hash(vec2 p) {
  return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453);
}

float luma3(vec3 c) {
  return dot(c, vec3(0.299, 0.587, 0.114));
}

void main() {
  vec3 c = decode(texture(uColor, vUv).rgb);

  if (uPick) { // what is brighter than white paper, into a quarter of the size
    vec3 sum = vec3(0.0);
    for (int i = 0; i < 4; i++) {
      vec3 b = decode(texture(uColor, vUv + (vec2(i & 1, i >> 1) * 2.0 - 1.0) * uTexel).rgb);
      sum += min(b, vec3(6.0)) * smoothstep(1.3, 2.6, luma3(b));
    }
    outColor = vec4(sum / 24.0, 1.0); // plain light, 1 = 6: under the tone curve each bright pixel kept a hard core
    return;
  }
  // Glow in the lens around the bright parts, from tight to wide. Cubic B-spline in four taps (Sigg and
  // Hadwiger 2005): a thin line leaves no beads.
  vec3 glow = vec3(0.0);
  for (int k = 0; k < 4; k++) {
    vec2 size = vec2(textureSize(uBright, k)), p = vUv * size - 0.5, f = fract(p), e = 1.0 - f;
    vec2 a = e * e * e / 6.0, b = 2.0 / 3.0 - 0.5 * f * f * (2.0 - f), d = f * f * f / 6.0, w = 1.0 - a - b;
    vec2 lo = (p - f - 0.5 + b / (a + b)) / size, hi = (p - f + 1.5 + d / w) / size;
    for (int i = 0; i < 4; i++) {
      vec2 s = vec2(i & 1, i >> 1), m = mix(1.0 - w, w, s);
      glow += textureLod(uBright, mix(lo, hi, s), float(k)).rgb * m.x * m.y * (k == 0 ? 0.60 : 0.42);
    }
  }
  c += glow;

  // ACES Filmic monochrome cool studio grade
  c = aces(c * 0.94);
  float g = luma3(c);
  c = mix(vec3(g), c, 0.14);
  c = pow(c, vec3(1.0 / 2.2));

  // Subtle architectural studio vignette
  vec2 d = vUv - 0.5;
  c *= 1.0 - dot(d, d) * 0.22;

  // Anti-banding fine film grain
  float grain = (hash(vUv * 1024.0 + fract(uTime)) - 0.5) * 0.007;
  c = clamp(c + grain, 0.0, 1.0);

  outColor = vec4(c, 1.0);
}`;

// The hall around the robot, as its surfaces mirror it: lamps in the ceiling, arched windows, a slot of
// light and a pale floor. It is drawn once into a cube map whose levels get softer, see hallAt. Green
// holds the key light, because only that one throws shadows, and blue the lamps and the slot.
const HALL_SIZE = 512, HALL_LEVELS = 8; // the last level has 4 x 4 texels per face
const HALL_FS = `#version 300 es
precision highp float;
in vec2 vUv;
uniform int uFace;
uniform int uLevel;
uniform samplerCube uBelow;
out vec4 outColor;

${ENCODE}
${DECODE}

vec3 along(vec2 p) {
  vec3 d = uFace < 2 ? vec3(1.0, -p.y, -p.x) : uFace < 4 ? vec3(p.x, 1.0, p.y) : vec3(p.x, -p.y, 1.0);
  if ((uFace & 1) == 1) d *= uFace == 3 ? vec3(1.0, -1.0, -1.0) : vec3(-1.0, 1.0, -1.0);
  return normalize(d);
}

// Distance to an arched window, half width w, sill at y0, arch from y1.
float arch(vec2 p, float w, float y0, float y1) {
  return p.y > y1 ? length(p - vec2(0.0, y1)) - w : max(abs(p.x) - w, y0 - p.y);
}

const vec3 KEY = vec3(${KEY});

// x = the hall, y = the key light, z = the ceiling lamps and the light slot
vec3 hall(vec3 r) {
  // Key light: a window panel of 2 x 2 panes, 3 m away.
  float kd = dot(r, KEY);
  if (kd > 0.1) {
    vec3 x = normalize(cross(vec3(0, 1, 0), KEY)), q = r * (3.0 / kd);
    vec2 a = vec2(dot(q, x), dot(q, cross(KEY, x)));
    if (max(abs(a.x), abs(a.y)) < 0.55) return vec3(0.02, min(abs(a.x), abs(a.y)) < 0.018 ? 1.0 : 30.0, 0.0);
  }
  // A room 7 m wide, 5 m high and 24 m long around the head of the robot
  vec3 s = r + vec3(equal(r, vec3(0.0))) * 1e-6;
  vec3 w = max(vec3(-3.5, -1.45, -12.0) / s, vec3(3.5, 3.55, 12.0) / s);
  float t = min(w.x, min(w.y, w.z));
  vec3 p = r * t;
  float c;
  if (t == w.y && r.y > 0.0) {
    // Ceiling with round lamps
    c = 0.20;
    vec2 g = vec2(abs(p.x) - 1.25, mod(p.z + 1.2, 2.4) - 1.2);
    if (length(g) < 0.20 && p.z < 5.5) return vec3(c, 0.0, 42.0);
  } else if (t == w.y) {
    // Pale floor, lighter below the windows
    c = 0.08 + 0.20 * exp(-0.02 * dot(p.xz, p.xz)) + 0.20 * exp(-pow(abs(p.x) - 2.6, 2.0) * 3.0) * step(p.z, 2.0);
  } else if (t == w.x) {
    c = 0.05 + 0.03 * (p.y + 1.45);
    if (p.x < 0.0 && abs(p.z) < 0.055 && p.y > -1.2 && p.y < 3.3) return vec3(c, 0.0, 42.0); // light slot
    float z = mod(p.z + 1.0, 2.0) - 1.0, d = arch(vec2(z, p.y), 0.42, -0.95, 1.75);
    if (p.z < (p.x < 0.0 ? -4.3 : 0.5) && p.z > (p.x < 0.0 ? -11.0 : -3.0) && d < 0.0) {
      float bars = min(abs(z), abs(mod(p.y + 0.95, 0.9) - 0.45));
      c = bars < 0.020 || d > -0.03 ? 0.15 : 3.6;
    }
  } else {
    c = 0.05 + 0.03 * (p.y + 1.45);
    if (p.z < 0.0 && arch(p.xy, 1.7, -1.2, 1.0) < 0.0 && min(abs(mod(p.x + 0.57, 1.14) - 0.57), abs(mod(p.y, 1.1) - 0.55)) > 0.03) c = 3.6;
  }
  return vec3(c, 0.0, 0.0);
}

void main() {
  float size = float(${HALL_SIZE} >> uLevel);
  vec3 sum = vec3(0.0);
  if (uLevel == 0) {
    for (int i = 0; i < 16; i++) {
      vec2 o = (vec2(i & 3, i >> 2) - 1.5) * 0.25;
      sum += hall(along(vUv * 2.0 - 1.0 + o * 2.0 / size));
    }
    outColor = vec4(encode(sum / 16.0), 1.0);
    return;
  }
  vec3 n = along(vUv * 2.0 - 1.0);
  vec3 u = normalize(cross(n, abs(n.y) < 0.9 ? vec3(0, 1, 0) : vec3(1, 0, 0))), v = cross(n, u);
  float reach = 2.6 * 2.0 / size, total = 0.0;
  for (int i = 0; i < 40; i++) {
    float k = (float(i) + 0.5) / 40.0, a = float(i) * 2.3999632, g = exp(-2.5 * k);
    sum += g * decode(textureLod(uBelow, n + (u * cos(a) + v * sin(a)) * sqrt(k) * reach, 0.0).rgb);
    total += g;
  }
  outColor = vec4(encode(sum / total), 1.0);
}`;

function compile(gl, type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  return s;
}

// Starts building a program. The browser works on it beside the page until ready() asks for it.
export function link(gl, vsSrc, fsSrc) {
  const p = gl.createProgram();
  const shaders = [compile(gl, gl.VERTEX_SHADER, vsSrc), compile(gl, gl.FRAGMENT_SHADER, fsSrc)];
  for (const s of shaders) gl.attachShader(p, s);
  gl.linkProgram(p);
  return { p, shaders };
}

export function ready(gl, { p, shaders }) {
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
    throw new Error(`Shader error: ${shaders.map((s) => gl.getShaderInfoLog(s)).join("") || gl.getProgramInfoLog(p)}`);
  }
  return p;
}

function bakeHall(gl, program) {
  const tex = gl.createTexture(), fbo = gl.createFramebuffer(), vao = gl.createVertexArray();
  const at = (name) => gl.getUniformLocation(program, name);
  gl.activeTexture(gl.TEXTURE1);
  gl.bindTexture(gl.TEXTURE_CUBE_MAP, tex);
  gl.texStorage2D(gl.TEXTURE_CUBE_MAP, HALL_LEVELS, gl.RGB10_A2, HALL_SIZE, HALL_SIZE);
  gl.texParameteri(gl.TEXTURE_CUBE_MAP, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  gl.texParameteri(gl.TEXTURE_CUBE_MAP, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.useProgram(program);
  gl.uniform1i(at("uBelow"), 1);
  gl.bindVertexArray(vao);
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.disable(gl.DEPTH_TEST); gl.disable(gl.BLEND); gl.disable(gl.CULL_FACE); gl.disable(gl.STENCIL_TEST);
  for (let level = 0; level < HALL_LEVELS; level++) {
    gl.viewport(0, 0, HALL_SIZE >> level, HALL_SIZE >> level);
    gl.uniform1i(at("uLevel"), level);
    // A level is drawn from the one before it. The range of the texture must leave out the level being drawn.
    gl.bindTexture(gl.TEXTURE_CUBE_MAP, level ? tex : null);
    if (level) for (const end of [gl.TEXTURE_BASE_LEVEL, gl.TEXTURE_MAX_LEVEL]) gl.texParameteri(gl.TEXTURE_CUBE_MAP, end, level - 1);
    for (let face = 0; face < 6; face++) {
      gl.uniform1i(at("uFace"), face);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_CUBE_MAP_POSITIVE_X + face, tex, level);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
  }
  gl.texParameteri(gl.TEXTURE_CUBE_MAP, gl.TEXTURE_BASE_LEVEL, 0);
  gl.texParameteri(gl.TEXTURE_CUBE_MAP, gl.TEXTURE_MAX_LEVEL, HALL_LEVELS - 1);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.deleteFramebuffer(fbo);
  gl.deleteVertexArray(vao);
  gl.activeTexture(gl.TEXTURE0);
  return tex;
}

export class HumanoidRenderer {
  // Starts the shaders. The robot follows in load().
  constructor(canvas) {
    // The canvas gets only the finished picture, so it needs no depth and no smoothing of its own.
    const gl = canvas.getContext("webgl2", { alpha: false, antialias: false, depth: false, powerPreference: "high-performance" });
    if (!gl) throw new Error("WebGL2 required");
    this.gl = gl;
    this.canvas = canvas;
    this.started = [[SHADOW_VS, SHADOW_FS], [SKY_VS, SKY_FS], [PBR_VS, PBR_FS], [SKY_VS, POST_FS], [SKY_VS, HALL_FS]].map(([v, f]) => link(gl, v, f));
  }

  load(verts, indices) {
    const gl = this.gl;
    // The floor leads the index buffer. Each pass draws only its own range, so no shader has to
    // discard and hidden surfaces are rejected before they are shaded.
    this.floorCount = 0;
    while (verts[indices[this.floorCount] * 12 + 8] > 7.5) this.floorCount++;
    this.indexCount = indices.length;

    // Shaders
    let hallProg;
    [this.shadowProg, this.skyProg, this.pbrProg, this.postProg, hallProg] = this.started.map((s) => ready(gl, s));
    this.hall = bakeHall(gl, hallProg);

    // Uniform locations
    this.uShadow = {
      lightVP: gl.getUniformLocation(this.shadowProg, "uLightVP"),
    };
    // One bone UBO on binding point 0, shared by the shadow and PBR passes.
    this.boneUbo = gl.createBuffer();
    gl.bindBuffer(gl.UNIFORM_BUFFER, this.boneUbo);
    gl.bufferData(gl.UNIFORM_BUFFER, BONE_COUNT * 64, gl.DYNAMIC_DRAW);
    gl.bindBufferBase(gl.UNIFORM_BUFFER, 0, this.boneUbo);
    for (const p of [this.shadowProg, this.pbrProg]) {
      gl.uniformBlockBinding(p, gl.getUniformBlockIndex(p, "Bones"), 0);
    }
    this.uSky = {
      res: gl.getUniformLocation(this.skyProg, "uResolution"),
      lens: gl.getUniformLocation(this.skyProg, "uLens"),
      mist: gl.getUniformLocation(this.skyProg, "uMist"),
    };
    this.uPbr = {
      vp: gl.getUniformLocation(this.pbrProg, "uVP"),
      lightVP: gl.getUniformLocation(this.pbrProg, "uLightVP"),
      mirror: gl.getUniformLocation(this.pbrProg, "uMirror"),
      camPos: gl.getUniformLocation(this.pbrProg, "uCamPos"),
      pulse: gl.getUniformLocation(this.pbrProg, "uTelemetryPulse"),
      footL: gl.getUniformLocation(this.pbrProg, "uFootL"),
      footR: gl.getUniformLocation(this.pbrProg, "uFootR"),
      shadowMap: gl.getUniformLocation(this.pbrProg, "uShadowMap"),
      hall: gl.getUniformLocation(this.pbrProg, "uHall"),
    };
    this.uPost = {
      color: gl.getUniformLocation(this.postProg, "uColor"),
      texel: gl.getUniformLocation(this.postProg, "uTexel"),
      time: gl.getUniformLocation(this.postProg, "uTime"),
      bright: gl.getUniformLocation(this.postProg, "uBright"),
      pick: gl.getUniformLocation(this.postProg, "uPick"),
    };

    // Upload static Rust-generated geometry once (interleaved 12 f32 = 48 bytes)
    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    const vbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);

    const stride = 48;
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, stride, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, stride, 12);
    gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 2, gl.FLOAT, false, stride, 24);
    gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 1, gl.FLOAT, false, stride, 32);
    gl.enableVertexAttribArray(4); gl.vertexAttribPointer(4, 1, gl.FLOAT, false, stride, 36);
    gl.enableVertexAttribArray(5); gl.vertexAttribPointer(5, 1, gl.FLOAT, false, stride, 40);
    gl.enableVertexAttribArray(6); gl.vertexAttribPointer(6, 1, gl.FLOAT, false, stride, 44);

    const ebo = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ebo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);
    gl.bindVertexArray(null);

    this.emptyVao = gl.createVertexArray();

    // 1024x1024 shadow map
    this.shadowTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.shadowTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.DEPTH_COMPONENT24, 1024, 1024, 0, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_FUNC, gl.LEQUAL);

    this.shadowFbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.shadowFbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, this.shadowTex, 0);
    gl.drawBuffers([gl.NONE]);
    gl.readBuffer(gl.NONE);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    // Light view-projection matrix (fixed architectural studio key light, 3.9 m from the middle of the robot)
    const lView = mat4LookAt(new Float32Array(16), [3.9 * KEY[0], 0.92 + 3.9 * KEY[1], 3.9 * KEY[2]], [0, 0.92, 0], [0, 1, 0]);
    const lProj = mat4Ortho(new Float32Array(16), -1.35, 1.35, -1.25, 1.55, 0.5, 9.5);
    this.lightVP = mat4Mul(new Float32Array(16), lProj, lView);

    this.proj = new Float32Array(16);
    this.view = new Float32Array(16);
    this.vp = new Float32Array(16);

    this.sceneFbo = null;
    this.sceneTex = null;
    this.sceneDepth = null;
    this.w = 0;
    this.h = 0;
  }

  ensureSize(width, height) {
    if (this.w === width && this.h === height) return;
    this.w = width;
    this.h = height;
    const gl = this.gl;
    this.canvas.width = width;
    this.canvas.height = height;

    if (this.sceneFbo) {
      gl.deleteFramebuffer(this.sceneFbo);
      gl.deleteFramebuffer(this.resolveFbo);
      gl.deleteTexture(this.sceneTex);
      gl.deleteFramebuffer(this.brightFbo);
      gl.deleteTexture(this.brightTex);
      gl.deleteRenderbuffer(this.sceneColor);
      gl.deleteRenderbuffer(this.sceneDepth);
    }
    this.sceneTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.sceneTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB10_A2, width, height, 0, gl.RGBA, gl.UNSIGNED_INT_2_10_10_10_REV, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    this.resolveFbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.resolveFbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.sceneTex, 0);

    // The bright parts at a quarter of the size, for the glow
    this.bw = Math.max(width >> 2, 8);
    this.bh = Math.max(height >> 2, 8);
    this.brightTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.brightTex);
    gl.texStorage2D(gl.TEXTURE_2D, 4, gl.RGB10_A2, this.bw, this.bh);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    this.brightFbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.brightFbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.brightTex, 0);

    // 4x multisampled scene: the panel gaps are about a pixel wide in the full view.
    this.sceneColor = gl.createRenderbuffer();
    this.sceneDepth = gl.createRenderbuffer();
    this.sceneFbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.sceneFbo);
    for (const [point, buffer, format] of [
      [gl.COLOR_ATTACHMENT0, this.sceneColor, gl.RGB10_A2],
      [gl.DEPTH_STENCIL_ATTACHMENT, this.sceneDepth, gl.DEPTH24_STENCIL8],
    ]) {
      gl.bindRenderbuffer(gl.RENDERBUFFER, buffer);
      gl.renderbufferStorageMultisample(gl.RENDERBUFFER, 4, format, width, height);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, point, gl.RENDERBUFFER, buffer);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  // lens: how far the figure stands from the middle of the page, in half pages.
  // mist: backdrop drawn over the foot of the figure, see SKY_FS. drawOver: draws last into the scene.
  // pulse: brightness of the lines of light in the visor. time: moves the film grain, in seconds.
  render(bones, pulse, time, { eye: camPos, target: camTarget, fov: fovDeg, lens, mist }, drawOver) {
    const gl = this.gl;
    const aspect = this.w / Math.max(this.h, 1);
    mat4Perspective(this.proj, fovDeg * Math.PI / 180, aspect, 0.08, 40.0);
    this.proj[8] = -lens[0];
    this.proj[9] = -lens[1];
    mat4LookAt(this.view, camPos, camTarget, [0, 1, 0]);
    mat4Mul(this.vp, this.proj, this.view);
    gl.bindBuffer(gl.UNIFORM_BUFFER, this.boneUbo);
    gl.bufferSubData(gl.UNIFORM_BUFFER, 0, bones);

    // 1. Shadow depth pass
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.shadowFbo);
    gl.viewport(0, 0, 1024, 1024);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.CULL_FACE);
    gl.cullFace(gl.BACK);
    gl.useProgram(this.shadowProg);
    gl.uniformMatrix4fv(this.uShadow.lightVP, false, this.lightVP);
    gl.bindVertexArray(this.vao);
    const drawFigure = () =>
      gl.drawElements(gl.TRIANGLES, this.indexCount - this.floorCount, gl.UNSIGNED_INT, this.floorCount * 4);
    drawFigure();

    // 2. Scene pass (exact stencil-masked planar floor reflection)
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.sceneFbo);
    gl.viewport(0, 0, this.w, this.h);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT | gl.STENCIL_BUFFER_BIT);

    // Sky cyclorama backdrop
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.STENCIL_TEST);
    gl.useProgram(this.skyProg);
    gl.uniform2f(this.uSky.res, this.w, this.h);
    gl.uniform2fv(this.uSky.lens, lens);
    gl.uniform3f(this.uSky.mist, 0, 0, 0);
    gl.bindVertexArray(this.emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    // Bind PBR program & shadow map
    gl.useProgram(this.pbrProg);
    gl.uniformMatrix4fv(this.uPbr.vp, false, this.vp);
    gl.uniformMatrix4fv(this.uPbr.lightVP, false, this.lightVP);
    gl.uniform3fv(this.uPbr.camPos, camPos);
    gl.uniform1f(this.uPbr.pulse, pulse);
    gl.uniform2f(this.uPbr.footL, bones[21 * 16 + 12], bones[21 * 16 + 14]);
    gl.uniform2f(this.uPbr.footR, bones[26 * 16 + 12], bones[26 * 16 + 14]);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.shadowTex);
    gl.uniform1i(this.uPbr.shadowMap, 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_CUBE_MAP, this.hall);
    gl.uniform1i(this.uPbr.hall, 1);

    gl.bindVertexArray(this.vao);

    // 2a. Floor only (stamps stencil = 1, depth off so mirror sits beneath real humanoid cleanly)
    gl.disable(gl.DEPTH_TEST);
    gl.depthMask(false);
    gl.enable(gl.STENCIL_TEST);
    gl.stencilFunc(gl.ALWAYS, 1, 0xff);
    gl.stencilOp(gl.KEEP, gl.KEEP, gl.REPLACE);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.uniform1f(this.uPbr.mirror, 1.0);
    gl.cullFace(gl.BACK);
    gl.drawElements(gl.TRIANGLES, this.floorCount, gl.UNSIGNED_INT, 0);

    // 2b. Self-occluding mirrored humanoid reflection masked to floor pixels
    gl.enable(gl.DEPTH_TEST);
    gl.depthMask(true);
    gl.stencilFunc(gl.EQUAL, 1, 0xff);
    gl.stencilOp(gl.KEEP, gl.KEEP, gl.KEEP);
    gl.cullFace(gl.FRONT);
    gl.uniform1f(this.uPbr.mirror, -1.0);
    // It hangs from the floor down, within 0.8 m of the middle. In the bust view all of that is below the page.
    const m = this.vp, top = m[13] + m[15] + 0.8 * (Math.abs(m[1] + m[3]) + Math.abs(m[9] + m[11]));
    if (top > 0) {
      // Depth first: the blend must see only the nearest surface, not the parts inside it.
      gl.colorMask(false, false, false, false);
      drawFigure();
      gl.colorMask(true, true, true, true);
      gl.depthFunc(gl.LEQUAL);
      drawFigure();
      gl.depthFunc(gl.LESS);
    }

    // 2c. Real humanoid (clear depth so real feet/legs always sit cleanly over reflection)
    gl.clear(gl.DEPTH_BUFFER_BIT);
    gl.disable(gl.STENCIL_TEST);
    gl.disable(gl.BLEND);
    gl.cullFace(gl.BACK);
    gl.uniform1f(this.uPbr.mirror, 1.0);
    drawFigure();

    // 2d. Mist over the foot of the figure, then the menu words
    gl.bindVertexArray(this.emptyVao);
    if (mist[2] > 0) {
      gl.disable(gl.DEPTH_TEST);
      gl.enable(gl.BLEND);
      gl.useProgram(this.skyProg);
      gl.uniform3fv(this.uSky.mist, mist);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.disable(gl.BLEND);
    }
    drawOver();

    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, this.sceneFbo);
    gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, this.resolveFbo);
    gl.blitFramebuffer(0, 0, this.w, this.h, 0, 0, this.w, this.h, gl.COLOR_BUFFER_BIT, gl.NEAREST);

    // 3. Bright parts for the glow, then tone curve, glow and grain
    gl.disable(gl.DEPTH_TEST);
    gl.useProgram(this.postProg);
    gl.bindVertexArray(this.emptyVao);
    gl.uniform1i(this.uPost.color, 0);
    gl.uniform1i(this.uPost.bright, 2);
    gl.uniform2f(this.uPost.texel, 1.0 / this.w, 1.0 / this.h);
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, null);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.sceneTex);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.brightFbo);
    gl.viewport(0, 0, this.bw, this.bh);
    gl.uniform1i(this.uPost.pick, 1);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this.brightTex);
    gl.generateMipmap(gl.TEXTURE_2D);

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, this.w, this.h);
    gl.uniform1i(this.uPost.pick, 0);
    gl.uniform1f(this.uPost.time, time);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
}
