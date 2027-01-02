# SERAPH-01

Real-time monochrome humanoid sculpture built with **zero-dependency Rust / WebAssembly** and a custom **WebGL2 PBR renderer**.

## Highlights

- **Pure Rust -> `wasm32-unknown-unknown` core** (`~206 KB` release binary, zero external crates): procedural geometry (`201.3K` vertices / `337.6K` triangles) of a full, rounded robot in white shells over a matte black frame. It has an egg-shaped helmet around a black glass visor, a one-piece torso with large oval arm openings, shoulder caps with four engraved lines over drives with a fluted steel ring, two-piece limbs with round covers on the elbows and knees, white hands with 15 phalanges each, and shoes with hinged toe caps. Every link of a finger turns in the socket of the one before, behind a fine steel lip, with a soft black pad on the palm side, and the wrist sits in a fluted steel ring like those of the shoulders. Every plate ends in a rolled or cut edge, so each panel gap is real geometry. A 66-bone kinematics solver streams zero-copy to a WebGL2 uniform block. Only the black neck and waist sleeves flex, each blended over four bones.
- **Monochrome "Lab in Heaven" PBR pipeline**: one hall of arched windows, ceiling lamps and a large key light lights the robot, and every part of it mirrors that hall. It is drawn once at the start into a cube map: sharp for the black glass, softer level by level for the polished joints, the steel trims and the white lacquer, down to the light on a matt surface. On top come hairline panel lines drawn per pixel with `fwidth` antialiasing, specular antialiasing on rims and bevels, six lines of light in the edge of the visor that run together on one side and fan out on the other, a 1024px shadow map read with soft 16-tap filters, a stencil-masked planar floor reflection, a floor that dissolves into the backdrop without a horizon, 4x multisampling in a 10-bit tone curve (no float-texture extension needed), monochrome ACES Filmic tone mapping, a soft glow around the lights, and fine film grain. If the graphics card cannot keep up, the page draws fewer pixels until the motion is smooth.
- **Menu on lacquer plates**: six capsules of white lacquer with four engraved lines, like those of the shoulder caps, on a ring around the robot. Each plate is turned as if it hung on a round wall, so the perspective slants it a little. A canvas draws each word once, an exact distance field is taken from that picture, and a shader ray-marches plates and letters per pixel. They mirror the same hall as the robot. Under the pointer a plate steps forward, and the black glass of the visor spreads over it from its middle while the letters turn white. The transparent HTML text stays in place for the layout, the pointer, the keyboard, and screen readers.
- **A hand that takes the plate between two fingers**: on a click the arm of the other side reaches across the chest, and thumb and index finger close on the long edges of the plate. If the robot is turned away, the view comes around gently first, the way the head looks already, and the hand sets out in the last part of that turn. The chest turns to the plate and carries the arm with it, and the hand crosses low and rises beside the head: the arm never touches the body, and the face stays in view. The robot then steps aside and holds the plate beside the text, while the letters fly from the plate to the head of the text. Going back hangs the plate in its place again before the fingers open, and the view turns back to where the page starts, unless the visitor has moved it. The page only names the place for the plate. The engine brings the hand there with springs and 2-bone IK, bends both fingers until their tips meet the edges, and reports where they are, and the plate is drawn there. The arms would meet in front of the chest, so a hand waits until the other one has hung up its plate. On a tall page the hand comes out of the mist below the chest and takes the plate back into it.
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

The menu and the titles are set in Michroma by the [Michroma Project Authors](https://github.com/googlefonts/Michroma-font), the texts in Jost by the [Jost Project Authors](https://github.com/indestructible-type). Both are under the SIL Open Font License in `fonts/OFL.txt`. `fonts/michroma.woff2` holds only signs, figures and capitals.
