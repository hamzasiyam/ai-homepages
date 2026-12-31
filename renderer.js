// Zero-copy WebGL2 PBR renderer for the monochrome "lab in heaven" humanoid sculpture.
// Pipeline:
//   1. 2048x2048 directional soft shadow depth pass (16-tap Vogel disk PCF)
//   2. Planar mirrored floor reflection pass (Fresnel grazing fade across alabaster floor)
//   3. Main HDR PBR pass (Cook-Torrance GGX, clearcoat porcelain, studio softbox IBL with
//      negative-fill contrast bands, brushed satin aluminum, carbon twill weave, etched floor)
//   4. Monochrome ACES Filmic post pass (soft optical iris/slit bloom + fine anti-banding grain)

const MAT4_TMP = new Float32Array(16);

// Must equal MAX_BONES in rust/anatomy.rs. The palette lives in a std140 uniform block: 76 mat4
// would need 304 default-block vectors, past the WebGL2 minimum of 256 that some GPUs stop at.
export const BONE_COUNT = 76;
const BONES_BLOCK = `layout(std140) uniform Bones { mat4 uBones[${BONE_COUNT}]; };`;
const BONE_MAX = `${BONE_COUNT - 1}.0`;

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
layout(location = 3) in float aMat;
layout(location = 5) in float aBone;
uniform mat4 uLightVP;
${BONES_BLOCK}
out float vMat;
void main() {
  int b = int(clamp(aBone + 0.5, 0.0, ${BONE_MAX}));
  vec4 wp = uBones[b] * vec4(aPos, 1.0);
  vMat = aMat;
  if (aMat > 7.5) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0); // Floor does not cast shadows on itself
    return;
  }
  gl_Position = uLightVP * wp;
}`;

const SHADOW_FS = `#version 300 es
precision mediump float;
in float vMat;
void main() {
  if (vMat > 7.5) discard;
}`;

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

  outColor = vec4(bg, 1.0);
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
uniform float uMirror; // 1.0 = normal, -1.0 = planar floor reflection

out vec3 vWorldPos;
out vec3 vWorldN;
out vec3 vLocalPos;
out vec2 vUv;
out float vMat;
out float vAo;
out float vSeam;
out float vBone;
out vec4 vLightPos;

void main() {
  int b = int(clamp(aBone + 0.5, 0.0, ${BONE_MAX}));
  mat4 M = uBones[b];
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
in vec3 vWorldN;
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
uniform float uIrisAperture;
uniform float uTelemetryPulse;
uniform vec2 uFootL;
uniform vec2 uFootR;
uniform highp sampler2DShadow uShadowMap;

out vec4 outColor;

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

vec3 fresnelSchlickRough(float cosT, vec3 F0, float rough) {
  return F0 + (max(vec3(1.0 - rough), F0) - F0) * pow(clamp(1.0 - cosT, 0.0, 1.0), 5.0);
}

// 16-tap Vogel disk PCF soft shadow sampling
float sampleShadow(vec4 lightPos, float NdotL) {
  vec3 proj = lightPos.xyz / lightPos.w;
  proj = proj * 0.5 + 0.5;
  if (proj.x < 0.002 || proj.x > 0.998 || proj.y < 0.002 || proj.y > 0.998 || proj.z > 0.999) {
    return 1.0;
  }
  float bias = max(0.0016 * (1.0 - NdotL), 0.00055);
  vec2 texel = vec2(1.0 / 2048.0) * 2.4;
  float sum = 0.0;
  float golden = 2.3999632;
  for (int i = 0; i < 16; i++) {
    float fi = float(i) + 0.5;
    float rad = sqrt(fi / 16.0);
    float ang = fi * golden;
    vec2 off = vec2(cos(ang), sin(ang)) * rad * texel;
    // Hardware bilinear depth compare per tap: no shadow-texel stair-steps on grazing faces.
    sum += texture(uShadowMap, vec3(proj.xy + off, proj.z - bias));
  }
  return sum / 16.0;
}

// Crisp anti-aliased hairline distance-field panel line helper (uniform derivative safe).
float panelLine(float d, float halfW, float aa) {
  float w = max(aa * 0.9, halfW * 0.35);
  return 1.0 - smoothstep(halfW - w, halfW + w, abs(d));
}

// Analytical porcelain armor joinery matching the reference studies at infinite resolution.
float evalPanelSeam(vec3 p, float boneF, float aa) {
  int b = int(clamp(boneF + 0.5, 0.0, ${BONE_MAX}));
  float ax = abs(p.x);
  float s = 0.0;

  if (b == 7) {
    // Head: clean cranial dome arch, temple/cheek plate, mandibular plate, rear mastoid line
    float earR = length(vec2(p.y - 0.098, p.z + 0.014));
    float outEar = smoothstep(0.041, 0.044, earR);
    float browY = 0.168 - 0.025 * clamp(ax / 0.068, 0.0, 1.05);
    s = max(s, panelLine(p.y - browY, 0.00050, aa) * smoothstep(-0.048, -0.008, p.z) * outEar);
    if (p.y > 0.156 && p.z > -0.088 && p.z < 0.068) {
      s = max(s, panelLine(ax, 0.00046, aa) * smoothstep(0.156, 0.172, p.y));
    }
    if (ax > 0.024 && p.z > -0.018 && p.z < 0.056) {
      float jawY = 0.072 - (p.z - 0.020) * 0.62;
      s = max(s, panelLine(p.y - jawY, 0.00050, aa) * smoothstep(0.024, 0.032, ax) * smoothstep(0.056, 0.046, p.z) * outEar);
      float cheekY = 0.098 - (0.050 - p.z) * 0.18;
      s = max(s, panelLine(p.y - cheekY, 0.00046, aa) * smoothstep(0.034, 0.044, ax) * smoothstep(0.056, 0.046, p.z) * outEar);
    }
    // Mouth parting line: crisp analytic curve over the soft lip volumes, fading at the corners
    if (p.z > 0.05 && ax < 0.025) {
      float mouthY = 0.0430 - 0.0011 * (ax / 0.022) * (ax / 0.022);
      s = max(s, panelLine(p.y - mouthY, 0.00030, aa) * smoothstep(0.025, 0.015, ax));
    }
    if (p.z < -0.022) {
      float occY = 0.128 + (p.z + 0.022) * 0.34;
      s = max(s, panelLine(p.y - occY, 0.00050, aa) * smoothstep(-0.022, -0.036, p.z) * outEar);
      s = max(s, panelLine(ax - 0.030, 0.00046, aa) * smoothstep(0.052, 0.068, p.y) * smoothstep(0.152, 0.136, p.y));
    }
  } else if (b == 4) {
    // Thorax: sternum midline, pectoral lower arc, clavicle collar line, dorsal spine & side split
    if (p.z > 0.012) {
      s = max(s, panelLine(ax, 0.00060, aa) * smoothstep(0.02, 0.04, p.y) * smoothstep(0.22, 0.19, p.y));
      float pecY = 0.088 + 0.022 * clamp(ax / 0.12, 0.0, 1.0);
      s = max(s, panelLine(p.y - pecY, 0.00060, aa) * smoothstep(0.010, 0.035, p.z));
      float clavY = 0.190 - 0.020 * (1.0 - clamp(ax / 0.11, 0.0, 1.0));
      s = max(s, panelLine(p.y - clavY, 0.00060, aa) * smoothstep(0.010, 0.035, p.z));
    }
    if (p.z < -0.012) {
      s = max(s, panelLine(ax, 0.00060, aa) * smoothstep(0.02, 0.04, p.y) * smoothstep(0.22, 0.19, p.y));
      float scapY = 0.112 + 0.018 * clamp(ax / 0.12, 0.0, 1.0);
      s = max(s, panelLine(p.y - scapY, 0.00058, aa) * smoothstep(-0.010, -0.035, p.z));
    }
    s = max(s, panelLine(p.z - 0.008, 0.00062, aa) * smoothstep(0.08, 0.10, ax) * smoothstep(0.02, 0.04, p.y) * smoothstep(0.14, 0.12, p.y));
  } else if (b == 2 || b == 3) {
    // Abdomen plates: delicate chevron mid-divider & lateral oblique border
    float abMid = (b == 3) ? 0.046 : 0.042;
    if (b == 3) {
      s = max(s, panelLine(p.y - (abMid - 0.006 * clamp(p.z / 0.075, 0.0, 1.0)), 0.00058, aa) * smoothstep(-0.03, 0.01, p.z));
    }
    s = max(s, panelLine(abs(p.z) - 0.018, 0.00058, aa) * smoothstep(0.055, 0.072, ax));
    if (p.z > 0.02) {
      s = max(s, panelLine(ax, 0.00050, aa) * 0.45);
    }
  } else if (b == 1) {
    // Pelvis: crisp iliac crest line & center seam
    s = max(s, panelLine(p.y - 0.042, 0.00062, aa) * smoothstep(-0.08, 0.08, abs(p.z)));
    s = max(s, panelLine(ax, 0.00054, aa) * smoothstep(-0.08, -0.04, p.y));
    s = max(s, panelLine(abs(p.z) - 0.014, 0.00058, aa) * smoothstep(0.04, 0.06, ax));
  } else if (b == 27 || b == 30) {
    // Thigh: lateral split line, oblique upper hip cuff, lower pre-knee band
    s = max(s, panelLine(p.z - 0.004, 0.00060, aa) * smoothstep(0.03, 0.05, ax) * smoothstep(-0.04, -0.06, p.y) * smoothstep(-0.39, -0.37, p.y));
    s = max(s, panelLine(p.y - (-0.092 + p.z * 0.28), 0.00060, aa) * smoothstep(-0.04, -0.055, p.y));
    s = max(s, panelLine(p.y + 0.348, 0.00060, aa));
  } else if (b == 28 || b == 31) {
    // Shin: knee joint line (on the cradle rim, concentric with the knee axis), lateral split line,
    // ankle collar ring, rear calf midline
    float plate = smoothstep(0.044, 0.036, ax);
    s = max(s, panelLine(length(p.yz) - 0.0482 - 0.0004 * plate, 0.0010 + 0.0005 * plate, aa));
    s = max(s, panelLine(p.z - 0.002, 0.00058, aa) * smoothstep(0.022, 0.036, ax) * smoothstep(-0.04, -0.06, p.y) * smoothstep(-0.38, -0.36, p.y));
    s = max(s, panelLine(p.y + 0.336, 0.00058, aa));
    if (p.z < -0.018) {
      s = max(s, panelLine(ax, 0.00052, aa) * smoothstep(-0.05, -0.08, p.y) * smoothstep(-0.35, -0.32, p.y));
    }
  } else if (b == 29 || b == 32) {
    // Foot (origin at the ankle, floor at y = -0.072): midsole line + instep tongue split
    s = max(s, panelLine(p.y + 0.058, 0.00055, aa));
    s = max(s, panelLine(ax - 0.017, 0.00050, aa) * smoothstep(0.012, 0.030, p.z) * smoothstep(-0.052, -0.044, p.y));
  } else if (b == 74 || b == 75) {
    // Toe cap (origin at the toe hinge, 12 mm above the floor): midsole line continues
    s = max(s, panelLine(p.y - 0.002, 0.00055, aa));
  }
  return clamp(s, 0.0, 1.0);
}

void main() {
  if (uMirror > 1.5 && vMat < 7.5) discard;   // floor pass
  if (uMirror > 0.5 && uMirror < 1.5 && vMat > 7.5) discard; // humanoid pass
  if (uMirror < 0.0) {
    if (vMat > 7.5 || vWorldPos.y > 0.0) discard;
  }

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

    float shadow = sampleShadow(vLightPos, max(dot(N, normalize(vec3(0.50, 0.76, 0.42))), 0.0));
    // Live contact shadows tracking actual foot positions from Rust bone palette
    vec2 fL = uFootL + vec2(0.0, 0.045);
    vec2 fR = uFootR + vec2(0.0, 0.045);
    float footL = exp(-dot(vWorldPos.xz - fL, vWorldPos.xz - fL) * 20.0);
    float footR = exp(-dot(vWorldPos.xz - fR, vWorldPos.xz - fR) * 20.0);
    float bodyOcc = exp(-dot(vWorldPos.xz, vWorldPos.xz) * 1.8) * 0.17;
    float contact = clamp((footL + footR) * 0.52 + bodyOcc, 0.0, 0.68);

    vec3 col = floorBase * (1.0 - etch) * mix(0.68, 1.0, shadow) * (1.0 - contact);
    float fog = smoothstep(2.4, 9.8, dist);
    vec3 skyCol = vec3(0.935, 0.942, 0.952);
    col = mix(col, skyCol, fog);
    outColor = vec4(col, 1.0);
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

  // Evaluate screen-space derivatives in uniform control flow across all materials
  vec3 dpdx = dFdx(vWorldPos);
  vec3 dpdy = dFdy(vWorldPos);
  float seamPxAA = max(length(fwidth(vLocalPos)), 0.00018);
  float procSeam = evalPanelSeam(vLocalPos, vBone, seamPxAA);
  float seamAA = max(fwidth(vSeam), 0.02);
  float seamMask = clamp(max(smoothstep(0.32 - seamAA * 0.5, 0.78 + seamAA * 0.5, vSeam), procSeam), 0.0, 1.0);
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
    rough = clamp(0.22 + micro + seamMask * 0.56, 0.09, 0.90);
    clearcoat = 1.0 * (1.0 - seamMask * 0.94);
    clearcoatRough = 0.044;
  } else if (mat == 1) {
    // Dark Anodized Titanium endoskeleton frame
    float micro = noise2(vUv * 128.0) * 0.055;
    albedo = vec3(0.105, 0.112, 0.125) * (1.0 - smoothstep(0.3, 0.7, vSeam) * 0.45);
    metallic = 0.88;
    rough = clamp(0.28 + micro, 0.16, 0.56);
  } else if (mat == 2) {
    // Brushed Satin Aluminum / turned steel inner arms, pistons, ear hub drum with fine ticks
    float brush = noise2(vec2(vUv.x * 20.0, vUv.y * 320.0)) * 0.085;
    float lathe = sin(vUv.y * 120.0 * PI) * 0.022;
    float dialTick = smoothstep(0.42, 0.48, abs(fract(vUv.x * 60.0) - 0.5)) * step(0.88, vUv.y);
    albedo = vec3(0.74, 0.76, 0.785) * (1.0 - smoothstep(0.35, 0.7, vSeam) * 0.42 + lathe - dialTick * 0.25);
    metallic = 0.96;
    rough = clamp(0.16 + brush, 0.09, 0.34);
  } else if (mat == 3) {
    // Ribbed Woven Carbon Fiber / Graphite neck sleeve
    float twill = sin((vUv.x * 96.0 + vUv.y * 96.0) * PI) * 0.5 + 0.5;
    albedo = mix(vec3(0.048), vec3(0.125), twill * 0.55) * (1.0 - vSeam * 0.35);
    metallic = 0.22;
    rough = mix(0.56, 0.30, twill);
  } else if (mat == 4) {
    // Procedural Razor-Sharp Optical Eye (sclera + dark limbus + radial fibers + catchlights)
    float phi = vUv.y * PI; // 0 = optical front pole (+Z)
    float ang = vUv.x * 2.0 * PI;
    float pupilR = clamp(0.150 - (uIrisAperture - 1.0) * 0.06, 0.10, 0.19);
    float irisOuter = 0.420;
    float aa = max(fwidth(phi), 0.006);

    float inIris = 1.0 - smoothstep(irisOuter - aa, irisOuter + aa, phi);
    float inPupil = 1.0 - smoothstep(pupilR - aa, pupilR + aa, phi);
    float irisT = clamp((phi - pupilR) / max(irisOuter - pupilR, 0.05), 0.0, 1.0);

    // Fine monochrome radial stroma over a deep graphite iris
    float fiber = 0.5 + 0.5 * sin(ang * 48.0 + sin(ang * 7.0) * 1.2);
    float fiberFine = 0.5 + 0.5 * sin(ang * 131.0 + irisT * 5.0);
    float radial = mix(0.68, 1.0, fiber * 0.55 + fiberFine * 0.45);

    // Smoky silver inner iris -> deep graphite -> crisp obsidian limbal ring
    float limbus = smoothstep(0.80, 1.0, irisT);
    vec3 irisCol = mix(vec3(0.34, 0.35, 0.37), vec3(0.075, 0.08, 0.09), smoothstep(0.0, 0.80, irisT)) * radial;
    irisCol = mix(irisCol, vec3(0.018, 0.02, 0.024), limbus * 0.92);

    // Sclera gently shadowed near orbital corners so eyeballs sit deeply in socket
    float scleraShade = 1.0 - smoothstep(0.56, 1.12, phi) * 0.62;
    vec3 scleraCol = vec3(0.84, 0.855, 0.88) * scleraShade;

    albedo = mix(scleraCol, irisCol, inIris);
    albedo = mix(albedo, vec3(0.012, 0.014, 0.018), inPupil);
    rough = 0.032;
    clearcoat = 1.0;
    clearcoatRough = 0.014;

    // Thin luminous optical ring (monochrome take on the references' glowing irises). It brightens
    // with uTelemetryPulse, which jumps when the gaze locks onto a hovered menu item.
    float ringGlow = exp(-pow((irisT - 0.30) / 0.075, 2.0)) * inIris * (1.0 - inPupil);
    float haze = exp(-pow((irisT - 0.30) / 0.24, 2.0)) * inIris * (1.0 - inPupil);
    emissive = vec3(0.55 + 1.35 * uTelemetryPulse) * ringGlow * (0.78 + 0.22 * fiber)
      + vec3(0.10 + 0.16 * uTelemetryPulse) * haze;
  } else if (mat == 5) {
    float irisRing = sin((vUv.y * 22.0 - uIrisAperture * 1.6) * PI) * 0.5 + 0.5;
    albedo = vec3(0.92);
    rough = 0.08;
    clearcoat = 1.0;
    emissive = vec3(1.10 + 0.55 * uTelemetryPulse) * (0.65 + 0.35 * irisRing);
  } else if (mat == 6) {
    // Whisper-thin monochrome white telemetry indicator
    albedo = vec3(0.96);
    emissive = vec3(1.05 + 1.25 * uTelemetryPulse);
  } else if (mat == 7) {
    // Deep matte obsidian acoustic/fastener recesses & soles
    albedo = vec3(0.028, 0.032, 0.038);
    rough = 0.86;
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
  float shadow = sampleShadow(vLightPos, NdotL);

  vec3 F0 = mix(vec3(0.04), albedo, metallic);
  vec3 Lo = vec3(0.0);

  vec3 lDirs[3] = vec3[3](keyDir, fillDir, rimDir);
  vec3 lCols[3] = vec3[3](vec3(2.35 * shadow), vec3(0.48), vec3(1.95));

  for (int i = 0; i < 3; i++) {
    vec3 L = lDirs[i];
    vec3 H = normalize(V + L);
    float nl = max(dot(N, L), 0.0);
    float nh = max(dot(N, H), 0.0);
    float hv = max(dot(H, V), 0.0);

    float wrap = (mat == 0) ? clamp((dot(N, L) + 0.14) / 1.14, 0.0, 1.0) : nl;

    float D = DistributionGGX(nh, rough);
    float G = GeometrySchlick(NdotV, rough) * GeometrySchlick(max(nl, 0.001), rough);
    vec3 F = fresnelSchlickRough(hv, F0, rough);
    vec3 spec = (D * G * F) / max(4.0 * NdotV * max(nl, 0.001), 1e-4);
    vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
    Lo += (kD * albedo / PI * wrap + spec * nl) * lCols[i];

    if (clearcoat > 0.01) {
      float Dc = DistributionGGX(nh, clearcoatRough);
      float Gc = GeometrySchlick(NdotV, clearcoatRough) * GeometrySchlick(max(nl, 0.001), clearcoatRough);
      float Fc = 0.04 + 0.96 * pow(1.0 - hv, 5.0);
      Lo += vec3((Dc * Gc * Fc) / max(4.0 * NdotV * max(nl, 0.001), 1e-4)) * clearcoat * nl * lCols[i] * 0.80;
    }
  }

  // --- Image-Based Studio Reflection + Ambient ---
  vec3 F_env = fresnelSchlickRough(NdotV, F0, rough);
  vec3 kD_env = (1.0 - F_env) * (1.0 - metallic);
  vec3 irradiance = mix(vec3(0.28), vec3(0.92), N.y * 0.5 + 0.5);
  vec3 envSpec = studioEnv(R, rough);
  vec3 ambient = (kD_env * albedo * irradiance * 0.36 + envSpec * F_env) * ao;

  if (clearcoat > 0.01) {
    float FcEnv = 0.04 + 0.96 * pow(1.0 - NdotV, 5.0);
    ambient += studioEnv(R, clearcoatRough) * FcEnv * clearcoat * 0.62 * mix(0.45, 1.0, ao);
  }

  float rimSheen = pow(1.0 - NdotV, 3.0);
  if (mat == 1 || mat == 3) {
    ambient += vec3(0.32) * rimSheen * ao;
  } else if (mat == 0) {
    // Crisp dark Fresnel contour grounds white ceramic vividly against bright studio backdrop
    ambient *= mix(1.0, 0.62, pow(1.0 - NdotV, 2.0));
  }

  vec3 color = ambient + Lo + emissive;

  if (uMirror < 0.0) {
    float hFade = exp(vWorldPos.y * 1.38);
    float alpha = clamp(hFade * 0.27, 0.0, 0.27);
    outColor = vec4(color * 0.90, alpha);
    return;
  }

  outColor = vec4(color, 1.0);
}`;

const POST_FS = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uColor;
uniform vec2 uTexel;
uniform float uTime;
out vec4 outColor;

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

// Lightweight FXAA edge smoother eliminating jaggies across silhouettes, ear spokes & rings.
vec3 sampleFXAA(sampler2D tex, vec2 uv, vec2 texel) {
  vec3 rgbM = texture(tex, uv).rgb;
  vec3 rgbNW = texture(tex, uv + vec2(-1.0, -1.0) * texel).rgb;
  vec3 rgbNE = texture(tex, uv + vec2(1.0, -1.0) * texel).rgb;
  vec3 rgbSW = texture(tex, uv + vec2(-1.0, 1.0) * texel).rgb;
  vec3 rgbSE = texture(tex, uv + vec2(1.0, 1.0) * texel).rgb;

  float lM = luma3(rgbM);
  float lNW = luma3(rgbNW);
  float lNE = luma3(rgbNE);
  float lSW = luma3(rgbSW);
  float lSE = luma3(rgbSE);

  float lMin = min(lM, min(min(lNW, lNE), min(lSW, lSE)));
  float lMax = max(lM, max(max(lNW, lNE), max(lSW, lSE)));
  if (lMax - lMin < max(0.0312, lMax * 0.085)) return rgbM;

  vec2 dir = vec2(
    -((lNW + lNE) - (lSW + lSE)),
    ((lNW + lSW) - (lNE + lSE))
  );
  float dirReduce = max((lNW + lNE + lSW + lSE) * 0.03125, 1.0 / 128.0);
  float rcpDirMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + dirReduce);
  dir = clamp(dir * rcpDirMin, vec2(-8.0), vec2(8.0)) * texel;

  vec3 rgbA = 0.5 * (texture(tex, uv + dir * (1.0 / 3.0 - 0.5)).rgb + texture(tex, uv + dir * (2.0 / 3.0 - 0.5)).rgb);
  vec3 rgbB = rgbA * 0.5 + 0.25 * (texture(tex, uv + dir * -0.5).rgb + texture(tex, uv + dir * 0.5).rgb);
  float lB = luma3(rgbB);
  return (lB < lMin || lB > lMax) ? rgbA : rgbB;
}

void main() {
  vec3 c = sampleFXAA(uColor, vUv, uTexel);

  // Smooth circular radial HDR bloom strictly on bright optical glints & micro indicators
  vec3 bloom = vec3(0.0);
  float wSum = 0.0;
  for (int i = 0; i < 12; i++) {
    float fi = float(i) + 0.5;
    float r = sqrt(fi / 12.0) * 10.0;
    float a = fi * 2.3999632;
    vec2 off = vec2(cos(a), sin(a)) * uTexel * r;
    // Capped just above the brightest optic: one hot pixel used to print the 12-tap pattern.
    vec3 s = min(texture(uColor, vUv + off).rgb, vec3(3.0));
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
      iris: gl.getUniformLocation(this.pbrProg, "uIrisAperture"),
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

    // 2048x2048 shadow map
    this.shadowTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.shadowTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.DEPTH_COMPONENT24, 2048, 2048, 0, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, null);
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

    // HDR offscreen buffer
    this.hdrSupported = !!gl.getExtension("EXT_color_buffer_float");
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
      gl.deleteTexture(this.sceneTex);
      gl.deleteRenderbuffer(this.sceneDepth);
    }
    this.sceneTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.sceneTex);
    gl.texImage2D(
      gl.TEXTURE_2D, 0,
      this.hdrSupported ? gl.RGBA16F : gl.RGBA8,
      width, height, 0, gl.RGBA,
      this.hdrSupported ? gl.HALF_FLOAT : gl.UNSIGNED_BYTE,
      null
    );
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    this.sceneDepth = gl.createRenderbuffer();
    gl.bindRenderbuffer(gl.RENDERBUFFER, this.sceneDepth);
    gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH24_STENCIL8, width, height);

    this.sceneFbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.sceneFbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.sceneTex, 0);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_STENCIL_ATTACHMENT, gl.RENDERBUFFER, this.sceneDepth);
    this.fboStatus = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
    if (this.fboStatus !== gl.FRAMEBUFFER_COMPLETE && this.hdrSupported) {
      // Fallback to universally renderable RGBA8 FBO
      this.hdrSupported = false;
      gl.bindTexture(gl.TEXTURE_2D, this.sceneTex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      this.fboStatus = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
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
    gl.viewport(0, 0, 2048, 2048);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.CULL_FACE);
    gl.cullFace(gl.BACK);
    gl.useProgram(this.shadowProg);
    gl.uniformMatrix4fv(this.uShadow.lightVP, false, this.lightVP);
    gl.bindVertexArray(this.vao);
    gl.drawElements(gl.TRIANGLES, this.indexCount, gl.UNSIGNED_INT, 0);

    // 2. HDR Scene pass (exact stencil-masked planar floor reflection)
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.sceneFbo);
    gl.viewport(0, 0, this.w, this.h);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT | gl.STENCIL_BUFFER_BIT);

    // Sky cyclorama backdrop
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.STENCIL_TEST);
    gl.useProgram(this.skyProg);
    gl.uniform2f(this.uSky.res, this.w, this.h);
    gl.uniform3fv(this.uSky.camPos, camPos);
    gl.uniform1f(this.uSky.time, hud[10]);
    gl.bindVertexArray(this.emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    // Bind PBR program & shadow map
    gl.useProgram(this.pbrProg);
    gl.uniformMatrix4fv(this.uPbr.vp, false, this.vp);
    gl.uniformMatrix4fv(this.uPbr.lightVP, false, this.lightVP);
    gl.uniform3fv(this.uPbr.camPos, camPos);
    gl.uniform1f(this.uPbr.time, hud[10]);
    gl.uniform1f(this.uPbr.iris, hud[7]);
    gl.uniform1f(this.uPbr.pulse, hud[8]);
    gl.uniform2f(this.uPbr.footL, bones[29 * 16 + 12], bones[29 * 16 + 14]);
    gl.uniform2f(this.uPbr.footR, bones[32 * 16 + 12], bones[32 * 16 + 14]);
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
    gl.disable(gl.BLEND);
    gl.uniform1f(this.uPbr.mirror, 2.0); // 2.0 = floor only
    gl.cullFace(gl.BACK);
    gl.drawElements(gl.TRIANGLES, this.indexCount, gl.UNSIGNED_INT, 0);

    // 2b. Self-occluding mirrored humanoid reflection masked to floor pixels
    gl.enable(gl.DEPTH_TEST);
    gl.depthMask(true);
    gl.stencilFunc(gl.EQUAL, 1, 0xff);
    gl.stencilOp(gl.KEEP, gl.KEEP, gl.KEEP);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.cullFace(gl.FRONT);
    gl.uniform1f(this.uPbr.mirror, -1.0);
    gl.drawElements(gl.TRIANGLES, this.indexCount, gl.UNSIGNED_INT, 0);

    // 2c. Real humanoid (clear depth so real feet/legs always sit cleanly over reflection)
    gl.clear(gl.DEPTH_BUFFER_BIT);
    gl.disable(gl.STENCIL_TEST);
    gl.disable(gl.BLEND);
    gl.cullFace(gl.BACK);
    gl.uniform1f(this.uPbr.mirror, 1.0); // 1.0 = humanoid only
    gl.drawElements(gl.TRIANGLES, this.indexCount, gl.UNSIGNED_INT, 0);

    // 3. Monochrome ACES Filmic + bloom + grain post pass
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, this.w, this.h);
    gl.disable(gl.DEPTH_TEST);
    gl.useProgram(this.postProg);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.sceneTex);
    gl.uniform1i(this.uPost.color, 0);
    gl.uniform2f(this.uPost.texel, 1.0 / this.w, 1.0 / this.h);
    gl.uniform1f(this.uPost.time, hud[10]);
    gl.bindVertexArray(this.emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    return this.vp;
  }
}
