# SERAPH-01

Real-time monochrome humanoid sculpture built with **zero-dependency Rust / WebAssembly** and a custom **WebGL2 PBR renderer**.

## Highlights

- **Pure Rust -> `wasm32-unknown-unknown` core** (`~171 KB` release binary, zero external crates): procedural geometry (`170.1K` vertices / `299.1K` triangles) of a full, rounded robot in white shells over a matte black frame. It has an egg-shaped helmet around a black glass visor, a one-piece torso with large oval arm openings, two-piece limbs with round covers on the elbows and knees, gloss black hands with 15 phalanges each, and shoes with hinged toe caps. Every plate ends in a rolled edge, so each panel gap is real geometry. A 66-bone kinematics solver streams zero-copy to a WebGL2 uniform block. Only the black neck and waist sleeves flex, each blended over four bones.
- **Monochrome "Lab in Heaven" PBR pipeline**: Cook-Torrance GGX shading, clearcoat ceramic shells under an analytical studio softbox, black glass and polymer that mirror a hall of tall arched windows, hairline panel lines and print drawn per pixel with `fwidth` antialiasing, specular antialiasing on rims and bevels, two gaze lights behind the visor, a 1024px shadow map read with soft 16-tap filters, a stencil-masked planar floor reflection, a floor that dissolves into the backdrop without a horizon, 4x multisampling in a 10-bit tone curve (no float-texture extension needed), monochrome ACES Filmic tone mapping, soft bloom, and fine film grain.
- **Extensive hover gaze choreography**: 3 flanking menu items on the left and 3 on the right. Hovering any item wakes the two lights, which dart ahead and blink. The helmet turns in to meet them, the neck and waist sleeves twist, and the near arm lifts with a curl wave through all 15 finger joints while the fingers fan open. The weight shifts too: the weighted hip rises while the free leg bends and peels its heel up about the planted toe cap (2-bone leg IK), and each kneecap turns by half the knee flexion.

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

Open `http://localhost:8000`. Drag to orbit, scroll to zoom in on the visor, or press `1` / `2` / `3` for `FULL` / `BUST` / `PROFILE` views.
