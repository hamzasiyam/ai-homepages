# SERAPH-01

Real-time monochrome humanoid sculpture built with **zero-dependency Rust / WebAssembly** and a custom **WebGL2 PBR renderer**.

## Highlights

- **Pure Rust -> `wasm32-unknown-unknown` core** (`~124 KB` release binary, zero external crates): procedural high-detail geometry (`143.3K` vertices / `244.3K` triangles, flush almond eyes set into a sculpted eyelid mesh) and a 64-bone hierarchical biomechanical kinematics solver streamed zero-copy to WebGL2.
- **Monochrome "Lab in Heaven" PBR pipeline**: Cook-Torrance GGX shading, clearcoat porcelain ceramic plates with analytical `fwidth`-anti-aliased panel seams and screen-space bevel normal tilting, procedural graphite iris with a luminous telemetry ring, brushed satin aluminum inner arms, twill-woven carbon neck sleeve, analytical studio softbox IBL with dark negative-fill contrast bands, 2048px Vogel-disk soft shadows with hardware depth-compare PCF, stencil-masked planar floor reflection, FXAA edge smoothing, monochrome ACES Filmic tone mapping, HDR bloom on luminous optical rings, and fine film grain.
- **Extensive hover gaze choreography**: 3 flanking menu items on the left and 3 on the right. Hovering any item triggers saccadic eye pre-lead, eyelid follow, iris dilation, counter-rotating ear gyro spin, distributed C1–C7 cervical articulation, live anchor-to-anchor hydraulic neck/waist pistons, delayed thoracic/abdominal counter-twist, poised arm lift, staggered 5-finger curl wave, and grounded 2-bone leg IK weight shift.

## Build & Run

```powershell
# Build Rust -> pkg/humanoid.wasm
cargo build --target wasm32-unknown-unknown --release
Copy-Item -Force target/wasm32-unknown-unknown/release/humanoid.wasm pkg/humanoid.wasm

# Run unit test
cargo test --lib

# Serve locally (pkg/humanoid.wasm is prebuilt so static hosting works out of the box)
python -m http.server 8000
```

Open `http://localhost:8000`. Drag to orbit, scroll to zoom in on the rotary ear hub and neck pistons, or press `1` / `2` / `3` for `FULL` / `BUST` / `PROFILE` views.
