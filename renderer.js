// Zero-copy WebGL2 PBR renderer for the monochrome "lab in heaven" humanoid sculpture.
// Pipeline:
//   1. 1024x1024 directional shadow depth pass, read back with soft 16-tap filters
//   2. Scene, 4x multisampled: backdrop, an etched floor that dissolves into it, the mirrored
//      figure, then the figure (Cook-Torrance GGX with a clearcoat; white shells reflect a studio
//      softbox, black parts a hall of arched windows; panel lines and print are drawn per pixel)
//   3. Monochrome ACES Filmic post pass (soft bloom on the brightest lights + anti-banding grain)

const MAT4_TMP = new Float32Array(16);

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
const ENCODE = `vec3 encode(vec3 c) { return sqrt(c / (1.0 + c)); }`;
const DECODE = `vec3 decode(vec3 e) { return e * e / max(1.0 - e * e, 1e-3); }`;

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

export function projectPoint(vp, p, w, h) {
  const x = vp[0] * p[0] + vp[4] * p[1] + vp[8] * p[2] + vp[12];
  const y = vp[1] * p[0] + vp[5] * p[1] + vp[9] * p[2] + vp[13];
  const z = vp[2] * p[0] + vp[6] * p[1] + vp[10] * p[2] + vp[14];
  const cw = vp[3] * p[0] + vp[7] * p[1] + vp[11] * p[2] + vp[15];
  if (cw <= 1e-4) return null;
  return [(x / cw * 0.5 + 0.5) * w, (0.5 - y / cw * 0.5) * h, z / cw];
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
uniform vec3 uCamPos;
uniform float uTime;
out vec4 outColor;
${ENCODE}

void main() {
  vec2 p = vUv * 2.0 - 1.0;
  float aspect = uResolution.x / max(uResolution.y, 1.0);
  vec2 pa = vec2(p.x * aspect, p.y);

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

  outColor = vec4(encode(bg), 1.0);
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

  if (uMirror < 0.0) {
    wp.y = -wp.y;
    wn.y = -wn.y;
  }

  vWorldPos = wp.xyz;
  vWorldN = wn;
  vLocalPos = aPos;
  vUv = aUv;
  vMat = aMat;
  vAo = aAo;
  vSeam = aSeam;
  vBone = aBone;
  vLightPos = uLightVP * wp;
  gl_Position = uVP * wp;
}`;

const PBR_FS = `#version 300 es
precision highp float;

in vec3 vWorldPos;
centroid in vec3 vWorldN;
in vec3 vLocalPos;
in vec2 vUv;
in float vMat;
in float vAo;
in float vSeam;
in float vBone;
in vec4 vLightPos;

uniform vec3 uCamPos;
uniform float uTime;
uniform float uMirror;
uniform float uTelemetryPulse;
${BONES_BLOCK}
uniform vec2 uFootL;
uniform vec2 uFootR;
uniform highp sampler2DShadow uShadowMap;

out vec4 outColor;
${ENCODE}

const float PI = 3.14159265359;

// Fast deterministic hash for subtle micro-roughness ceramic/metal grain
float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

float noise2(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  float a = hash21(i);
  float b = hash21(i + vec2(1.0, 0.0));
  float c = hash21(i + vec2(0.0, 1.0));
  float d = hash21(i + vec2(1.0, 1.0));
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

// Analytical "Lab in Heaven" monochrome studio softbox environment map.
// Includes deliberate DARK architectural negative-fill bands so glossy white porcelain
// catches dramatic sculptural reflections instead of washing out flat.
vec3 studioEnv(vec3 R, float rough) {
  vec3 r = normalize(R);
  float y = r.y;
  float sharpness = mix(24.0, 2.0, rough * rough);

  // High-contrast monochrome studio chamber with strong dark negative-fill flags
  vec3 base = mix(vec3(0.09), vec3(0.52), smoothstep(-0.22, 0.50, y));
  base = mix(base, vec3(0.94), smoothstep(0.46, 0.98, y));

  float neg1 = pow(max(0.0, dot(r, normalize(vec3(-0.90, 0.08, 0.36)))), sharpness * 0.34);
  float neg2 = pow(max(0.0, dot(r, normalize(vec3(0.88, -0.02, -0.44)))), sharpness * 0.34);
  float neg3 = pow(max(0.0, dot(r, normalize(vec3(-0.12, -0.14, -0.96)))), sharpness * 0.28);
  base *= (1.0 - 0.90 * clamp(neg1 + neg2 * 0.92 + neg3 * 0.80, 0.0, 1.0));

  // Crisp overhead skylight strip
  float topBox = smoothstep(mix(0.68, 0.08, rough), mix(0.88, 0.56, rough), y);
  vec3 col = base + vec3(1.38) * topBox;

  // Twin tall architectural studio windows (sharp bright bands on clearcoat ceramic & chrome!)
  float winL = pow(max(0.0, dot(r, normalize(vec3(-0.72, 0.36, 0.58)))), sharpness * 1.15);
  float winR = pow(max(0.0, dot(r, normalize(vec3(0.76, 0.44, 0.46)))), sharpness * 1.15);
  float rimBack = pow(max(0.0, dot(r, normalize(vec3(0.05, 0.52, -0.85)))), sharpness * 0.85);
  col += vec3(1.85) * winL + vec3(1.62) * winR + vec3(1.55) * rimBack;

  // Subtle floor bounce card under chin & cheekbones
  float bounce = smoothstep(-0.12, -0.82, y) * 0.36;
  col += vec3(0.68) * bounce * (1.0 - rough * 0.2);

  return col;
}

// The hall as polished black sees it: tall arched windows down both sides, an oculus overhead,
// and a pale floor. Dark in between, so the glass stays black. blur softens the edges, in radians.
vec3 hallEnv(vec3 r, float blur) {
  float az = abs(atan(r.x, r.z));
  float el = asin(clamp(r.y, -1.0, 1.0));
  float col = 0.05 + 0.30 * smoothstep(0.05, -0.80, el) + 0.22 * smoothstep(0.3, 1.4, el);

  // Windows 0.74 rad apart, the first pair at +-52 degrees: the middle of the visor stays clear.
  float x = mod(az - 0.54, 0.74) - 0.37;
  float d = el > 0.62 ? length(vec2(x, el - 0.62)) - 0.15 : max(abs(x) - 0.15, -0.06 - el);
  float win = smoothstep(blur, -blur, d) * smoothstep(0.50, 0.60, az);
  float bars = min(abs(x), abs(mod(el + 0.02, 0.24) - 0.12));
  win *= mix(1.0, smoothstep(0.004, 0.012 + blur, bars), exp(-blur * 14.0));
  col += 4.2 * win * smoothstep(-0.10, 0.55, el);

  float oculus = smoothstep(0.24 + blur, 0.24 - blur, 1.5708 - el);
  return vec3(col + 2.6 * oculus);
}

float DistributionGGX(float NdotH, float rough) {
  float a = rough * rough;
  float a2 = a * a;
  float d = NdotH * NdotH * (a2 - 1.0) + 1.0;
  return a2 / max(PI * d * d, 1e-5);
}

float GeometrySchlick(float NdotX, float rough) {
  float r = rough + 1.0;
  float k = (r * r) / 8.0;
  return NdotX / max(NdotX * (1.0 - k) + k, 1e-5);
}

// f90 = reflectance at grazing angles. Black parts stay low, or the white hall turns them silver.
vec3 fresnelSchlickRough(float cosT, vec3 F0, float f90, float rough) {
  return F0 + (max(vec3(f90 * (1.0 - rough)), F0) - F0) * pow(clamp(1.0 - cosT, 0.0, 1.0), 5.0);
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

// Upper hook of an S around the origin: a circle open to the lower right.
float hookLine(vec2 q) {
  float a = atan(q.y, q.x);
  return a > 0.45 || a < -1.5708
    ? abs(length(q) - 0.25)
    : min(length(q - vec2(0.225, 0.109)), length(q + vec2(0.0, 0.25)));
}

// The figure's own mark, "S.01", as strokes. p is in cap heights from its lower left corner.
float markLine(vec2 p) {
  float d = length(p - vec2(0.86, 0.03));
  d = min(d, min(hookLine(p - vec2(0.28, 0.75)), hookLine(vec2(0.28, 0.25) - p)));
  d = min(d, abs(length(vec2(p.x - 1.42, max(abs(p.y - 0.5) - 0.25, 0.0))) - 0.25));
  d = min(d, segLine(p, vec2(2.12, 0.0), vec2(2.12, 1.0)));
  return min(d, segLine(p, vec2(2.12, 1.0), vec2(1.93, 0.82)));
}

// Panel lines (x: cut into the shell) and print, lenses, and screws (y: flush and black), drawn per
// pixel in bone-local coordinates. aa = size of a pixel there.
vec2 evalPanels(vec3 p, float boneF, float aa) {
  int b = int(boneF + 0.5);
  float ax = abs(p.x);
  float cut = 1.0;  // distance to the nearest line
  float ink = 1.0;  // distance to the nearest printed or inset shape
  float print = 1.0;
  if (b == 7) {
    // Helmet side: mark, and two pin holes near the jaw.
    print = 0.0105 * markLine(vec2(sign(p.x) * (0.030 - p.z) + 0.0113, p.y - 0.106) / 0.0105);
    ink = min(length(p.yz - vec2(0.052, 0.050)), length(p.yz - vec2(0.040, 0.047))) - 0.0010;
    if (ax < 0.05) { print = 1.0; ink = 1.0; }
  } else if (b == 4 && p.z > 0.0) {
    // Chest: lens, sensor dots, mark; a line from each arm opening forward and down to the hem.
    ink = segLine(p.xy, vec2(0.0, 0.1125), vec2(0.0, 0.1225)) - 0.0038;
    ink = min(ink, length(vec2(ax - 0.022, abs(p.y - 0.1175) - 0.006)) - 0.0012);
    ink = min(ink, segLine(vec2(ax, p.y), vec2(0.035, 0.1140), vec2(0.035, 0.1210)) - 0.0011);
    ink = min(ink, length(vec2(ax, p.y) - vec2(0.085, 0.150)) - 0.0014);
    ink = min(ink, length(vec2(ax, p.y) - vec2(0.090, -0.092)) - 0.0014);
    print = 0.0100 * markLine((p.xy - vec2(-0.0106, 0.074)) / 0.0100);
    vec2 q = 0.052 - vec2(ax - 0.098, 0.036 - p.y);
    cut = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - 0.052;
    cut = min(abs(cut), abs(boxLine(p.xy - vec2(0.056, -0.078), vec2(0.0130, 0.0210), 0.005)));
  } else if (b == 4) {
    // Back: service hatch over a spine line.
    cut = abs(boxLine(p.xy - vec2(0.0, 0.082), vec2(0.064, 0.078), 0.024));
    cut = min(cut, segLine(p.xy, vec2(0.0, 0.004), vec2(0.0, -0.2)));
    ink = length(vec2(ax - 0.052, abs(p.y - 0.082) - 0.066)) - 0.0014;
  } else if (b == 12 || b == 15) {
    // Upper arm: a short split above the ring seam, screws above the elbow.
    if (p.z > 0.0) cut = segLine(vec2(ax, p.y), vec2(0.030, -0.1255), vec2(0.030, -0.106));
    if (b == 12 ? p.x > 0.0 : p.x < 0.0) cut = 1.0; // outer side only
    ink = length(vec2(abs(p.z) - 0.026, p.y + 0.214)) - 0.0013;
  } else if (b == 13 || b == 16) {
    // Forearm: shell split along the underside, screws at the wrist.
    if (p.z < 0.0) cut = segLine(p.xy, vec2(0.0, -0.122), vec2(0.0, -0.3));
    ink = length(vec2(ax - 0.016, p.y + 0.206)) - 0.0012;
  } else if (b == 18 || b == 23) {
    // Thigh: side seam below the hip ring.
    cut = segLine(p.zy, vec2(0.004, -0.136), vec2(0.004, -0.5));
    ink = length(vec2(abs(p.z - 0.004) - 0.010, p.y + 0.150)) - 0.0013;
  } else if (b == 20 || b == 25) {
    // Calf: side seam into an ankle ring.
    cut = min(segLine(p.zy, vec2(-0.004, -0.060), vec2(-0.004, -0.344)), abs(p.y + 0.344));
    ink = length(vec2(abs(p.z + 0.004) - 0.010, p.y + 0.356)) - 0.0012;
  } else if (b == 1) {
    // Hip block: end pods.
    cut = min(abs(ax - 0.112), 1.0);
  }
  float line = panelLine(cut, 0.0006, aa);
  // Print narrower than a pixel fades by its coverage instead of turning into a smear.
  float mark = panelLine(print, 0.00042, aa) * clamp(0.0011 / aa, 0.0, 1.0);
  float inset = (1.0 - smoothstep(-0.7 * aa, 0.7 * aa, ink)) * clamp(0.0026 / aa, 0.0, 1.0);
  return vec2(line, max(mark * 0.85, inset));
}

// Two soft lights that ride the eye bones 24 mm in front of their pivots, seen through the visor.
// The scale of those bones wakes and blinks them.
vec3 eyeLights(vec3 V) {
  float glow = 0.0;
  float px = max(length(fwidth(vWorldPos)), 0.0003);
  for (int i = 0; i < 2; i++) {
    mat4 E = uBones[8 + i];
    vec3 fwd = E[2].xyz;
    vec3 c = E[3].xyz + fwd * 0.024 - vWorldPos;
    float along = dot(-V, fwd);
    if (along > -0.05) continue; // seen from behind
    vec3 q = -V * (dot(c, fwd) / along) - c;
    // Dividing by the squared axis length undoes the bone scale that opens and blinks the light.
    vec2 e = vec2(dot(q, E[0].xyz) / dot(E[0].xyz, E[0].xyz), dot(q, E[1].xyz) / dot(E[1].xyz, E[1].xyz));
    float d = length(vec2(e.x, max(abs(e.y) - 0.0030, 0.0))) - 0.0056;
    glow += smoothstep(px + 0.0007, -px - 0.0007, d) * 1.7 + exp(-max(d, 0.0) * 200.0) * 0.13;
  }
  return vec3(glow * (0.35 + 1.25 * uTelemetryPulse));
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

    vec3 col = floorBase * (1.0 - etch) * mix(0.68, 1.0, shadow) * (1.0 - contact);
    // Far floor dissolves into the backdrop behind it: a cyclorama has no horizon line.
    outColor = vec4(encode(col), 1.0 - smoothstep(2.4, 9.8, dist));
    return;
  }

  // --- Physically-based Material Parameters (strictly monochrome!) ---
  vec3 albedo = vec3(0.84);
  float metallic = 0.0;
  float rough = 0.24;
  float clearcoat = 0.0;
  float clearcoatRough = 0.055;
  vec3 emissive = vec3(0.0);
  float ao = clamp(vAo, 0.06, 1.0);
  float F0d = 0.04; // dielectric base reflectance
  float f90 = mat <= 2 ? 1.0 : 0.16;

  // Evaluate screen-space derivatives in uniform control flow across all materials
  vec3 dpdx = dFdx(vWorldPos);
  vec3 dpdy = dFdy(vWorldPos);
  float seamPxAA = max(length(fwidth(vLocalPos)), 0.00018);
  vec2 panels = evalPanels(vLocalPos, vBone, seamPxAA);
  float seamAA = max(fwidth(vSeam), 0.02);
  float seamMask = clamp(max(smoothstep(0.32 - seamAA * 0.5, 0.78 + seamAA * 0.5, vSeam), panels.x), 0.0, 1.0);
  float dsdx = dFdx(seamMask);
  float dsdy = dFdy(seamMask);

  if (mat == 0) {
    // Glossy Clearcoat Porcelain Ceramic with razor-sharp procedural panel seams
    float micro = noise2(vUv * 120.0) * 0.022;
    // Screen-space bevel normal tilt so machined seam edges catch real specular glints
    vec3 r1 = cross(dpdy, N);
    vec3 r2 = cross(N, dpdx);
    float det = dot(dpdx, r1);
    if (abs(det) > 1e-8) {
      vec3 surfGrad = sign(det) * (dsdx * r1 + dsdy * r2) / max(abs(det), 1e-5);
      N = normalize(N - clamp(surfGrad * 0.00045, vec3(-0.24), vec3(0.24)));
      NdotV = max(dot(N, V), 0.001);
      R = reflect(-V, N);
    }
    albedo = mix(vec3(0.81, 0.82, 0.835), vec3(0.060, 0.065, 0.075), seamMask * 0.90);
    albedo = mix(albedo, vec3(0.020), panels.y);
    rough = clamp(0.36 + micro + seamMask * 0.50, 0.09, 0.90);
    clearcoat = 0.60 * (1.0 - seamMask);
    clearcoatRough = 0.15;
  } else if (mat == 1) {
    // Dark anodized titanium hinge barrel
    float micro = noise2(vUv * 128.0) * 0.055;
    albedo = vec3(0.105, 0.112, 0.125) * (1.0 - smoothstep(0.3, 0.7, vSeam) * 0.45);
    metallic = 0.88;
    rough = clamp(0.28 + micro, 0.16, 0.56);
  } else if (mat == 2) {
    // Satin steel bearing caps
    float brush = noise2(vec2(vUv.x * 20.0, vUv.y * 320.0)) * 0.085;
    float lathe = sin(vUv.y * 120.0 * PI) * 0.022;
    albedo = vec3(0.74, 0.76, 0.785) * (1.0 - smoothstep(0.35, 0.7, vSeam) * 0.42 + lathe);
    metallic = 0.96;
    rough = clamp(0.16 + brush, 0.09, 0.34);
  } else if (mat == 3) {
    // Matte black technical fabric; the neck has a stitched seam where it widens to the collar.
    float stitch = vBone > 57.5 && vBone < 61.5 ? panelLine(vUv.y - 0.735, 0.0022, fwidth(vUv.y)) : 0.0;
    albedo = vec3(0.0075, 0.0078, 0.0088) * (1.0 - 0.75 * stitch);
    rough = 0.72;
    F0d = 0.005;
  } else if (mat == 4) {
    // Smoked visor glass
    albedo = vec3(0.004);
    rough = 0.22;
    F0d = 0.0;
    clearcoat = 1.0;
    clearcoatRough = 0.025;
    emissive = eyeLights(V);
  } else if (mat == 5) {
    // Polished black polymer
    albedo = vec3(0.009, 0.0095, 0.011);
    rough = 0.45;
    F0d = 0.008;
    clearcoat = 0.75 * (1.0 - panels.x);
    clearcoatRough = 0.11;
  } else if (mat == 7) {
    // Matte black cores, soles, and palms
    albedo = vec3(0.012, 0.0125, 0.014);
    rough = 0.86;
    F0d = 0.006;
  }

  // Specular antialiasing (Tokuyoshi & Kaplanyan 2019): widen the lobe where the normal turns
  // within a pixel. Unfiltered, rims, bevels and fingertips break up into white specks.
  vec3 dNdx = dFdx(N);
  vec3 dNdy = dFdy(N);
  float normalVar = min(0.3183 * (dot(dNdx, dNdx) + dot(dNdy, dNdy)), 0.18);
  rough = pow(min(pow(rough, 4.0) + normalVar, 1.0), 0.25);
  clearcoatRough = pow(min(pow(clearcoatRough, 4.0) + normalVar, 1.0), 0.25);

  // --- Studio Lighting Rig (dramatic sculptural key + restrained cool fill + crisp rim) ---
  vec3 keyDir = normalize(vec3(0.50, 0.76, 0.42));
  vec3 fillDir = normalize(vec3(-0.78, 0.24, 0.54));
  vec3 rimDir = normalize(vec3(-0.18, 0.48, -0.86));

  float NdotL = max(dot(N, keyDir), 0.0);
  float shadow = shadowOnFigure(vLightPos.xyz * 0.5 + 0.5, NdotL);

  vec3 F0 = mix(vec3(F0d), albedo, metallic);
  vec3 Lo = vec3(0.0);

  vec3 lDirs[3] = vec3[3](keyDir, fillDir, rimDir);
  // The two soft lights are broad: they reach a crease only as far as the sky does.
  vec3 lCols[3] = vec3[3](vec3(2.85 * shadow), vec3(0.34 * ao), vec3(1.55 * ao));

  for (int i = 0; i < 3; i++) {
    vec3 L = lDirs[i];
    vec3 H = normalize(V + L);
    float nl = max(dot(N, L), 0.0);
    float nh = max(dot(N, H), 0.0);
    float hv = max(dot(H, V), 0.0);

    // The two unshadowed lights wrap a little; the key ends at its own shadow line.
    float wrap = (mat == 0 && i > 0) ? clamp((dot(N, L) + 0.14) / 1.14, 0.0, 1.0) : nl;

    float D = DistributionGGX(nh, rough);
    float G = GeometrySchlick(NdotV, rough) * GeometrySchlick(max(nl, 0.001), rough);
    vec3 F = fresnelSchlickRough(hv, F0, f90, rough);
    vec3 spec = (D * G * F) / max(4.0 * NdotV * max(nl, 0.001), 1e-4);
    vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
    Lo += (kD * albedo / PI * wrap + spec * nl) * lCols[i];

    // The visor mirrors the windows of hallEnv instead: a hot spot would read as a third eye.
    if (clearcoat > 0.01 && mat != 4) {
      float Dc = DistributionGGX(nh, clearcoatRough);
      float Gc = GeometrySchlick(NdotV, clearcoatRough) * GeometrySchlick(max(nl, 0.001), clearcoatRough);
      float Fc = mix(0.04, max(f90, 0.24), pow(1.0 - hv, 5.0));
      Lo += vec3((Dc * Gc * Fc) / max(4.0 * NdotV * max(nl, 0.001), 1e-4)) * clearcoat * nl * lCols[i] * 0.80;
    }
  }

  // --- Image-Based Studio Reflection + Ambient ---
  vec3 F_env = fresnelSchlickRough(NdotV, F0, f90, rough);
  vec3 kD_env = (1.0 - F_env) * (1.0 - metallic);
  vec3 irradiance = mix(vec3(0.24), vec3(0.95), N.y * 0.5 + 0.5);
  vec3 envSpec = studioEnv(R, rough);
  vec3 ambient = (kD_env * albedo * irradiance * 0.32 + envSpec * F_env) * ao;

  if (clearcoat > 0.01) {
    float FcEnv = mix(0.04, max(f90, 0.24), pow(1.0 - NdotV, 5.0));
    vec3 coat = mat == 0 ? studioEnv(R, clearcoatRough) * 0.62 : hallEnv(R, 0.012 + 1.6 * clearcoatRough);
    ambient += coat * FcEnv * clearcoat * mix(0.45, 1.0, ao);
  }

  float rimSheen = pow(1.0 - NdotV, 3.0);
  if (mat == 1) {
    ambient += vec3(0.32) * rimSheen * ao;
  } else if (mat == 3) {
    ambient += vec3(0.014) * pow(1.0 - NdotV, 1.5) * ao; // fibres catch the light at the edge
  } else if (mat == 0) {
    // Crisp dark Fresnel contour grounds white ceramic vividly against bright studio backdrop
    ambient *= mix(1.0, 0.62, pow(1.0 - NdotV, 2.0));
  }

  vec3 color = ambient + Lo + emissive;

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
uniform vec2 uTexel;
uniform float uTime;
out vec4 outColor;
${DECODE}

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

  // Smooth circular bloom, only on the lights behind the visor and the brightest glints
  vec3 bloom = vec3(0.0);
  float wSum = 0.0;
  for (int i = 0; i < 12; i++) {
    float fi = float(i) + 0.5;
    float r = sqrt(fi / 12.0) * 10.0;
    float a = fi * 2.3999632;
    vec2 off = vec2(cos(a), sin(a)) * uTexel * r;
    // Capped just above the brightest optic: one hot pixel used to print the 12-tap pattern.
    vec3 s = min(decode(texture(uColor, vUv + off).rgb), vec3(3.0));
    float bright = max(luma3(s) - 1.45, 0.0);
    float w = exp(-r * r * 0.028);
    bloom += s * bright * w;
    wSum += w;
  }
  c += (bloom / max(wSum, 1e-4)) * 0.18;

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

function compile(gl, type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
    throw new Error(`Shader error: ${gl.getShaderInfoLog(s)}`);
  }
  return s;
}

function link(gl, vsSrc, fsSrc) {
  const p = gl.createProgram();
  gl.attachShader(p, compile(gl, gl.VERTEX_SHADER, vsSrc));
  gl.attachShader(p, compile(gl, gl.FRAGMENT_SHADER, fsSrc));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
    throw new Error(`Link error: ${gl.getProgramInfoLog(p)}`);
  }
  return p;
}

export class HumanoidRenderer {
  constructor(canvas, verts, indices) {
    const gl = canvas.getContext("webgl2", {
      antialias: true,
      alpha: false,
      powerPreference: "high-performance",
      preserveDrawingBuffer: true,
    });
    if (!gl) throw new Error("WebGL2 required");
    this.gl = gl;
    this.canvas = canvas;
    // The floor leads the index buffer. Each pass draws only its own range, so no shader has to
    // discard and hidden surfaces are rejected before they are shaded.
    this.floorCount = 0;
    while (verts[indices[this.floorCount] * 12 + 8] > 7.5) this.floorCount++;
    this.indexCount = indices.length;

    // Shaders
    this.shadowProg = link(gl, SHADOW_VS, SHADOW_FS);
    this.skyProg = link(gl, SKY_VS, SKY_FS);
    this.pbrProg = link(gl, PBR_VS, PBR_FS);
    this.postProg = link(gl, SKY_VS, POST_FS);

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
      camPos: gl.getUniformLocation(this.skyProg, "uCamPos"),
      time: gl.getUniformLocation(this.skyProg, "uTime"),
    };
    this.uPbr = {
      vp: gl.getUniformLocation(this.pbrProg, "uVP"),
      lightVP: gl.getUniformLocation(this.pbrProg, "uLightVP"),
      mirror: gl.getUniformLocation(this.pbrProg, "uMirror"),
      camPos: gl.getUniformLocation(this.pbrProg, "uCamPos"),
      time: gl.getUniformLocation(this.pbrProg, "uTime"),
      pulse: gl.getUniformLocation(this.pbrProg, "uTelemetryPulse"),
      footL: gl.getUniformLocation(this.pbrProg, "uFootL"),
      footR: gl.getUniformLocation(this.pbrProg, "uFootR"),
      shadowMap: gl.getUniformLocation(this.pbrProg, "uShadowMap"),
    };
    this.uPost = {
      color: gl.getUniformLocation(this.postProg, "uColor"),
      texel: gl.getUniformLocation(this.postProg, "uTexel"),
      time: gl.getUniformLocation(this.postProg, "uTime"),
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

    // Light view-projection matrix (fixed architectural studio key light)
    const lView = mat4LookAt(new Float32Array(16), [1.85, 3.65, 1.95], [0, 0.92, 0], [0, 1, 0]);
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

  render(bones, hud, camPos, camTarget, fovDeg) {
    const gl = this.gl;
    const aspect = this.w / Math.max(this.h, 1);
    mat4Perspective(this.proj, fovDeg * Math.PI / 180, aspect, 0.08, 40.0);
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
    gl.uniform3fv(this.uSky.camPos, camPos);
    gl.uniform1f(this.uSky.time, hud[8]);
    gl.bindVertexArray(this.emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    // Bind PBR program & shadow map
    gl.useProgram(this.pbrProg);
    gl.uniformMatrix4fv(this.uPbr.vp, false, this.vp);
    gl.uniformMatrix4fv(this.uPbr.lightVP, false, this.lightVP);
    gl.uniform3fv(this.uPbr.camPos, camPos);
    gl.uniform1f(this.uPbr.time, hud[8]);
    gl.uniform1f(this.uPbr.pulse, hud[7]);
    gl.uniform2f(this.uPbr.footL, bones[21 * 16 + 12], bones[21 * 16 + 14]);
    gl.uniform2f(this.uPbr.footR, bones[26 * 16 + 12], bones[26 * 16 + 14]);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.shadowTex);
    gl.uniform1i(this.uPbr.shadowMap, 0);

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
    // Depth first: the blend must see only the nearest surface, not the parts inside it.
    gl.colorMask(false, false, false, false);
    drawFigure();
    gl.colorMask(true, true, true, true);
    gl.depthFunc(gl.LEQUAL);
    drawFigure();
    gl.depthFunc(gl.LESS);

    // 2c. Real humanoid (clear depth so real feet/legs always sit cleanly over reflection)
    gl.clear(gl.DEPTH_BUFFER_BIT);
    gl.disable(gl.STENCIL_TEST);
    gl.disable(gl.BLEND);
    gl.cullFace(gl.BACK);
    gl.uniform1f(this.uPbr.mirror, 1.0);
    drawFigure();

    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, this.sceneFbo);
    gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, this.resolveFbo);
    gl.blitFramebuffer(0, 0, this.w, this.h, 0, 0, this.w, this.h, gl.COLOR_BUFFER_BIT, gl.NEAREST);

    // 3. Monochrome ACES Filmic + bloom + grain post pass
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, this.w, this.h);
    gl.disable(gl.DEPTH_TEST);
    gl.useProgram(this.postProg);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.sceneTex);
    gl.uniform1i(this.uPost.color, 0);
    gl.uniform2f(this.uPost.texel, 1.0 / this.w, 1.0 / this.h);
    gl.uniform1f(this.uPost.time, hud[8]);
    gl.bindVertexArray(this.emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    return this.vp;
  }
}
