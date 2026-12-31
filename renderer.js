// Zero-copy WebGL2 PBR renderer for the monochrome "lab in heaven" humanoid sculpture.
// Pipeline:
//   1. 2048x2048 directional soft shadow depth pass (16-tap Vogel disk PCF)
//   2. Planar mirrored floor reflection pass (Fresnel grazing fade across alabaster floor)
//   3. Main HDR PBR pass (Cook-Torrance GGX, clearcoat porcelain, studio softbox IBL with
//      negative-fill contrast bands, brushed satin aluminum, carbon twill weave, etched floor)
//   4. Monochrome ACES Filmic post pass (soft optical iris/slit bloom + fine anti-banding grain)

const MAT4_TMP = new Float32Array(16);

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
uniform mat4 uBones[64];
out float vMat;
void main() {
  int b = int(clamp(aBone + 0.5, 0.0, 63.0));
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

  // Serene "lab in heaven" alabaster cyclorama backdrop:
  // soft cool overhead dome -> pure bright studio horizon -> gentle grey studio base.
  float h = smoothstep(-0.95, 0.25, p.y);
  float topFade = smoothstep(0.20, 1.15, p.y);
  vec3 bg = mix(vec3(0.84, 0.85, 0.87), vec3(0.965, 0.97, 0.976), h);
  bg = mix(bg, vec3(0.89, 0.90, 0.92), topFade * 0.55);

  // Subtle diffused overhead architectural skylight halo
  float halo = exp(-dot(pa - vec2(0.0, 0.42), pa - vec2(0.0, 0.42)) * 1.15);
  bg += vec3(0.095) * halo;

  // Whisper-thin vertical architectural light pillar framing the humanoid
  float pillar = exp(-pa.x * pa.x * 2.8) * smoothstep(-0.7, 0.35, p.y);
  bg += vec3(0.032) * pillar;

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
uniform mat4 uBones[64];
uniform float uMirror; // 1.0 = normal, -1.0 = planar floor reflection

out vec3 vWorldPos;
out vec3 vWorldN;
out vec2 vUv;
out float vMat;
out float vAo;
out float vSeam;
out vec4 vLightPos;

void main() {
  int b = int(clamp(aBone + 0.5, 0.0, 63.0));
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
  vUv = aUv;
  vMat = aMat;
  vAo = aAo;
  vSeam = aSeam;
  vLightPos = uLightVP * wp;
  gl_Position = uVP * wp;
}`;

const PBR_FS = `#version 300 es
precision highp float;

in vec3 vWorldPos;
in vec3 vWorldN;
in vec2 vUv;
in float vMat;
in float vAo;
in float vSeam;
in vec4 vLightPos;

uniform vec3 uCamPos;
uniform float uTime;
uniform float uMirror;
uniform float uIrisAperture;
uniform float uTelemetryPulse;
uniform sampler2D uShadowMap;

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
  float sharpness = mix(18.0, 1.8, rough * rough);

  // Base ambient chamber (cool light grey sky, brighter horizon, soft dark floor edge)
  vec3 base = mix(vec3(0.18), vec3(0.68), smoothstep(-0.25, 0.55, y));
  base = mix(base, vec3(0.95), smoothstep(0.45, 0.98, y));

  // Crucial dark negative-fill vertical studio flags for dramatic sculptural white-on-white modeling
  float neg1 = pow(max(0.0, dot(r, normalize(vec3(-0.92, 0.10, 0.34)))), sharpness * 0.42);
  float neg2 = pow(max(0.0, dot(r, normalize(vec3(0.88, -0.02, -0.45)))), sharpness * 0.42);
  float neg3 = pow(max(0.0, dot(r, normalize(vec3(-0.15, -0.18, -0.96)))), sharpness * 0.32);
  base *= (1.0 - 0.82 * clamp(neg1 + neg2 * 0.90 + neg3 * 0.72, 0.0, 1.0));

  // Bright overhead circular skylight softbox
  float topBox = smoothstep(mix(0.62, 0.05, rough), mix(0.88, 0.55, rough), y);
  vec3 col = base + vec3(1.18) * topBox;

  // Twin tall architectural studio window softboxes (image-4!)
  float winL = pow(max(0.0, dot(r, normalize(vec3(-0.74, 0.34, 0.58)))), sharpness * 0.9);
  float winR = pow(max(0.0, dot(r, normalize(vec3(0.78, 0.42, 0.46)))), sharpness * 0.9);
  float rimBack = pow(max(0.0, dot(r, normalize(vec3(0.05, 0.52, -0.85)))), sharpness * 0.7);
  col += vec3(1.65) * winL + vec3(1.45) * winR + vec3(1.30) * rimBack;

  // Soft low alabaster floor bounce card under chin & cheekbones
  float bounce = smoothstep(-0.15, -0.85, y) * 0.48;
  col += vec3(0.72) * bounce * (1.0 - rough * 0.2);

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
    float d = texture(uShadowMap, proj.xy + off).r;
    sum += (proj.z - bias <= d) ? 1.0 : 0.0;
  }
  return sum / 16.0;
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
    vec3 floorBase = vec3(0.955, 0.96, 0.966);

    // Subtle radial calibration hairline rings etched into the white plaster floor
    float ring = 0.0;
    float radii[4] = float[4](0.46, 0.88, 1.42, 2.25);
    for (int i = 0; i < 4; i++) {
      float dr = abs(dist - radii[i]);
      float w = fwidth(dist) * 1.15 + 0.0014;
      ring = max(ring, 1.0 - smoothstep(0.0, w, dr));
    }
    // Fine cardinal axis hairlines near center
    float axX = 1.0 - smoothstep(0.0, fwidth(vWorldPos.x) * 1.1 + 0.0012, abs(vWorldPos.x));
    float axZ = 1.0 - smoothstep(0.0, fwidth(vWorldPos.z) * 1.1 + 0.0012, abs(vWorldPos.z));
    float crossMask = max(axX, axZ) * smoothstep(0.18, 0.45, dist) * (1.0 - smoothstep(1.38, 1.55, dist));
    float etch = max(ring * 0.14, crossMask * 0.09) * (1.0 - smoothstep(1.8, 3.8, dist));

    float shadow = sampleShadow(vLightPos, max(dot(N, normalize(vec3(0.45, 0.85, 0.42))), 0.0));
    // Soft grounded radial ambient contact shadow right under both feet!
    float footL = exp(-dot(vWorldPos.xz - vec2(-0.105, 0.03), vWorldPos.xz - vec2(-0.105, 0.03)) * 18.0);
    float footR = exp(-dot(vWorldPos.xz - vec2(0.105, 0.03), vWorldPos.xz - vec2(0.105, 0.03)) * 18.0);
    float bodyOcc = exp(-dot(vWorldPos.xz, vWorldPos.xz) * 2.2) * 0.14;
    float contact = clamp((footL + footR) * 0.42 + bodyOcc, 0.0, 0.56);

    vec3 col = floorBase * (1.0 - etch) * mix(0.76, 1.0, shadow) * (1.0 - contact);
    // Distance fade into pure infinite sky backdrop (zero harsh horizon edge!)
    float fog = smoothstep(2.6, 10.5, dist);
    vec3 skyCol = vec3(0.952, 0.958, 0.964);
    col = mix(col, skyCol, fog);
    outColor = vec4(col, 1.0);
    return;
  }

  // --- Physically-based Material Parameters (strictly monochrome!) ---
  vec3 albedo = vec3(0.90);
  float metallic = 0.0;
  float rough = 0.24;
  float clearcoat = 0.0;
  float clearcoatRough = 0.07;
  vec3 emissive = vec3(0.0);
  float ao = clamp(vAo, 0.08, 1.0);

  if (mat == 0) {
    // Glossy Clearcoat Porcelain Ceramic with sculptural studio tonal separation (image-1..4!)
    float micro = noise2(vUv * 92.0) * 0.04;
    albedo = vec3(0.845, 0.852, 0.862) * (1.0 - vSeam * 0.82);
    rough = clamp(0.25 + micro + vSeam * 0.45, 0.10, 0.88);
    clearcoat = 0.94 * (1.0 - vSeam * 0.9);
    clearcoatRough = 0.068;
    // Crisp dark graphite seam groove bevel
    albedo = mix(vec3(0.085, 0.092, 0.105), albedo, 1.0 - smoothstep(0.42, 0.90, vSeam));
  } else if (mat == 1) {
    // Dark Anodized Titanium endoskeleton frame
    float micro = noise2(vUv * 120.0) * 0.06;
    albedo = vec3(0.135, 0.145, 0.160) * (1.0 - vSeam * 0.45);
    metallic = 0.86;
    rough = clamp(0.32 + micro, 0.18, 0.62);
  } else if (mat == 2) {
    // Brushed Satin Aluminum / Steel inner arms, pistons, ear hub cap
    float brush = noise2(vec2(vUv.x * 24.0, vUv.y * 280.0)) * 0.11;
    albedo = vec3(0.76, 0.78, 0.80) * (1.0 - vSeam * 0.4);
    metallic = 0.94;
    rough = clamp(0.20 + brush, 0.12, 0.44);
  } else if (mat == 3) {
    // Ribbed Woven Carbon Fiber / Graphite neck sleeve
    float twill = sin((vUv.x * 90.0 + vUv.y * 90.0) * PI) * 0.5 + 0.5;
    albedo = mix(vec3(0.065), vec3(0.145), twill * 0.55) * (1.0 - vSeam * 0.35);
    metallic = 0.18;
    rough = mix(0.58, 0.34, twill);
  } else if (mat == 4) {
    // Optical Glass Eye Sclera
    albedo = vec3(0.86, 0.88, 0.91);
    rough = 0.06;
    clearcoat = 1.0;
    clearcoatRough = 0.025;
  } else if (mat == 5) {
    // Luminous Monochrome Iris Aperture Ring (modulated live by Rust!)
    float irisRing = sin((vUv.y * 22.0 - uIrisAperture * 1.6) * PI) * 0.5 + 0.5;
    float radial = sin(vUv.x * 48.0 * PI) * 0.18 + 0.82;
    albedo = vec3(0.92);
    rough = 0.08;
    clearcoat = 1.0;
    emissive = vec3(1.15 + 0.55 * uTelemetryPulse) * (0.65 + 0.35 * irisRing) * radial;
  } else if (mat == 6) {
    // Whisper-thin monochrome white telemetry slit
    albedo = vec3(0.95);
    emissive = vec3(0.95 + 1.15 * uTelemetryPulse);
  } else if (mat == 7) {
    // Deep matte black acoustic recess / pupil / soles
    albedo = vec3(0.038, 0.042, 0.048);
    rough = 0.84;
  }

  // --- Studio Lighting Rig (3-point architectural softboxes + crisp rim!) ---
  vec3 keyDir = normalize(vec3(0.46, 0.82, 0.44));
  vec3 fillDir = normalize(vec3(-0.76, 0.28, 0.58));
  vec3 rimDir = normalize(vec3(-0.18, 0.46, -0.87));

  float NdotL = max(dot(N, keyDir), 0.0);
  float shadow = sampleShadow(vLightPos, NdotL);

  vec3 F0 = mix(vec3(0.04), albedo, metallic);
  vec3 Lo = vec3(0.0);

  // Direct lights
  vec3 lDirs[3] = vec3[3](keyDir, fillDir, rimDir);
  vec3 lCols[3] = vec3[3](vec3(2.15 * shadow), vec3(0.88), vec3(1.65));

  for (int i = 0; i < 3; i++) {
    vec3 L = lDirs[i];
    vec3 H = normalize(V + L);
    float nl = max(dot(N, L), 0.0);
    float nh = max(dot(N, H), 0.0);
    float hv = max(dot(H, V), 0.0);

    // Subtle wrap shading on matte porcelain for creamy alabaster transition (no harsh CG shadow line)
    float wrap = (mat == 0) ? clamp((dot(N, L) + 0.16) / 1.16, 0.0, 1.0) : nl;

    float D = DistributionGGX(nh, rough);
    float G = GeometrySchlick(NdotV, rough) * GeometrySchlick(max(nl, 0.001), rough);
    vec3 F = fresnelSchlickRough(hv, F0, rough);
    vec3 spec = (D * G * F) / max(4.0 * NdotV * max(nl, 0.001), 1e-4);
    vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
    Lo += (kD * albedo / PI * wrap + spec * nl) * lCols[i];

    // Second lobe: crisp porcelain clearcoat glaze!
    if (clearcoat > 0.01) {
      float Dc = DistributionGGX(nh, clearcoatRough);
      float Gc = GeometrySchlick(NdotV, clearcoatRough) * GeometrySchlick(max(nl, 0.001), clearcoatRough);
      float Fc = 0.04 + 0.96 * pow(1.0 - hv, 5.0);
      Lo += vec3((Dc * Gc * Fc) / max(4.0 * NdotV * max(nl, 0.001), 1e-4)) * clearcoat * nl * lCols[i] * 0.72;
    }
  }

  // --- Image-Based Studio Reflection + Ambient ---
  vec3 F_env = fresnelSchlickRough(NdotV, F0, rough);
  vec3 kD_env = (1.0 - F_env) * (1.0 - metallic);
  vec3 irradiance = mix(vec3(0.42), vec3(0.95), N.y * 0.5 + 0.5);
  vec3 envSpec = studioEnv(R, rough);
  vec3 ambient = (kD_env * albedo * irradiance * 0.58 + envSpec * F_env) * ao;

  if (clearcoat > 0.01) {
    float FcEnv = 0.04 + 0.96 * pow(1.0 - NdotV, 5.0);
    ambient += studioEnv(R, clearcoatRough) * FcEnv * clearcoat * 0.55 * mix(0.55, 1.0, ao);
  }

  // Sculpted silhouette rim sheen on dark anodized titanium & porcelain edge depth
  float rimSheen = pow(1.0 - NdotV, 3.2);
  if (mat == 1 || mat == 3) {
    ambient += vec3(0.28) * rimSheen * ao;
  } else if (mat == 0) {
    // Whisper-subtle dark Fresnel contour edge grounds white ceramic cleanly against white lab backdrop!
    ambient *= mix(1.0, 0.74, pow(1.0 - NdotV, 2.2));
  }

  vec3 color = ambient + Lo + emissive;

  // Mirrored floor reflection fades gracefully with height & fresnel
  if (uMirror < 0.0) {
    float hFade = exp(vWorldPos.y * 1.45);
    float alpha = clamp(hFade * 0.24, 0.0, 0.24);
    outColor = vec4(color * 0.92, alpha);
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

void main() {
  vec3 c = texture(uColor, vUv).rgb;

  // Lightweight single-pass soft radial bloom ONLY on crisp HDR glints / glowing irises
  vec3 bloom = vec3(0.0);
  float wSum = 0.0;
  for (int y = -2; y <= 2; y++) {
    for (int x = -2; x <= 2; x++) {
      vec2 off = vec2(float(x), float(y)) * uTexel * 3.8;
      vec3 s = texture(uColor, vUv + off).rgb;
      float lum = dot(s, vec3(0.299, 0.587, 0.114));
      float bright = max(lum - 1.18, 0.0);
      float w = exp(-float(x * x + y * y) * 0.18);
      bloom += s * bright * w;
      wSum += w;
    }
  }
  c += (bloom / max(wSum, 1e-4)) * 0.28;

  // Tone map + sRGB gamma
  c = aces(c * 0.96);
  // Enforce pure refined monochrome coolness (lab in heaven!)
  float g = dot(c, vec3(0.299, 0.587, 0.114));
  c = mix(vec3(g), c, 0.15);
  c = pow(c, vec3(1.0 / 2.2));

  // Whisper-subtle optical vignette
  vec2 d = vUv - 0.5;
  float vig = 1.0 - dot(d, d) * 0.18;
  c *= vig;

  // Ultra-fine film grain eliminates banding across white cyclorama gradients
  float grain = (hash(vUv * 1024.0 + fract(uTime)) - 0.5) * 0.008;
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
      bones: gl.getUniformLocation(this.shadowProg, "uBones"),
    };
    this.uSky = {
      res: gl.getUniformLocation(this.skyProg, "uResolution"),
      camPos: gl.getUniformLocation(this.skyProg, "uCamPos"),
      time: gl.getUniformLocation(this.skyProg, "uTime"),
    };
    this.uPbr = {
      vp: gl.getUniformLocation(this.pbrProg, "uVP"),
      lightVP: gl.getUniformLocation(this.pbrProg, "uLightVP"),
      bones: gl.getUniformLocation(this.pbrProg, "uBones"),
      mirror: gl.getUniformLocation(this.pbrProg, "uMirror"),
      camPos: gl.getUniformLocation(this.pbrProg, "uCamPos"),
      time: gl.getUniformLocation(this.pbrProg, "uTime"),
      iris: gl.getUniformLocation(this.pbrProg, "uIrisAperture"),
      pulse: gl.getUniformLocation(this.pbrProg, "uTelemetryPulse"),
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
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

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

    // 1. Shadow depth pass
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.shadowFbo);
    gl.viewport(0, 0, 2048, 2048);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.CULL_FACE);
    gl.cullFace(gl.BACK);
    gl.useProgram(this.shadowProg);
    gl.uniformMatrix4fv(this.uShadow.lightVP, false, this.lightVP);
    gl.uniformMatrix4fv(this.uShadow.bones, false, bones);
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
    gl.uniformMatrix4fv(this.uPbr.bones, false, bones);
    gl.uniform3fv(this.uPbr.camPos, camPos);
    gl.uniform1f(this.uPbr.time, hud[10]);
    gl.uniform1f(this.uPbr.iris, hud[7]);
    gl.uniform1f(this.uPbr.pulse, hud[8]);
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
