# SERAPH-01

Real-time monochrome humanoid sculpture built with **zero-dependency Rust / WebAssembly** and a custom **WebGL2 PBR renderer**.

## Highlights

- **Pure Rust -> `wasm32-unknown-unknown` core** (`~180 KB` release binary, zero external crates): procedural geometry (`178.2K` vertices / `302.7K` triangles) of a full, rounded robot in white shells over a matte black frame. It has an egg-shaped helmet around a black glass visor, a one-piece torso with large oval arm openings, shoulder caps with four engraved lines over drives with a fluted steel ring, two-piece limbs with round covers on the elbows and knees, gloss black hands with 15 phalanges each, and shoes with hinged toe caps. Every plate ends in a rolled or cut edge, so each panel gap is real geometry. A 66-bone kinematics solver streams zero-copy to a WebGL2 uniform block. Only the black neck and waist sleeves flex, each blended over four bones.
- **Monochrome "Lab in Heaven" PBR pipeline**: one hall of arched windows, ceiling lamps and a large key light lights the robot, and every part of it mirrors that hall. It is drawn once at the start into a cube map: sharp for the black glass, softer level by level for the polished joints, the steel trims and the white lacquer, down to the light on a matt surface. On top come hairline panel lines drawn per pixel with `fwidth` antialiasing, specular antialiasing on rims and bevels, six lines of light in the edge of the visor that run together on one side and fan out on the other, a 1024px shadow map read with soft 16-tap filters, a stencil-masked planar floor reflection, a floor that dissolves into the backdrop without a horizon, 4x multisampling in a 10-bit tone curve (no float-texture extension needed), monochrome ACES Filmic tone mapping, a soft glow around the lights, and fine film grain. If the graphics card cannot keep up, the page draws fewer pixels until the motion is smooth.
- **Menu words raised from the wall**: thin letters in the black of the visor, on a ring around the robot. Each word is turned as if it stood on a round wall, so the perspective slants it a little. A canvas draws each word once, an exact distance field is taken from that picture, and a shader ray-marches the extruded letters per pixel, with a soft shadow on the wall behind. A hovered word steps forward while the others turn white. A click flies it to the head of its text, and the robot moves aside. The transparent HTML text stays in place for the layout, the pointer, the keyboard, and screen readers.
- **Extensive hover gaze choreography**: 3 flanking menu items on the left and 3 on the right. Hovering any item wakes the lines of light, which run ahead of the turn and fan out on the side you see. The helmet follows, the neck and waist sleeves twist, and the near arm lifts with a curl wave through all 15 finger joints while the fingers fan open. The weight shifts too: the weighted hip rises while the free leg bends and peels its heel up about the planted toe cap (2-bone leg IK), and each kneecap turns by half the knee flexion.

## Build & Run

```powershell
# Build Rust -> pkg/humanoid.wasm
cargo build --target wasm32-unknown-unknown --release
Copy-Item -Force target/wasm32-unknown-unknown/release/humanoid.wasm pkg/humanoid.wasm

# Run unit test
cargo test --lib

# Test the page's JavaScript (Node 22.7 or later, no packages)
node --test

# Serve locally (pkg/humanoid.wasm is prebuilt so static hosting works out of the box).
# Browsers may keep old files with `python -m http.server`, even on a reload.
python tools/serve.py
```

Open `http://127.0.0.1:8000`. The page shows the bust view only, and a drag orbits around it. To bring back the other views, set `BUST_ONLY` to `false` at the top of `main.js`: then scroll or pinch to zoom, or press `1` / `2` / `3` for the full, bust, and profile views.

The typeface is Jost by the [Jost Project Authors](https://github.com/indestructible-type), under the SIL Open Font License in `fonts/OFL.txt`.
