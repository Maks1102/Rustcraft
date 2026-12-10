# Rustcraft

A Minecraft-like voxel game written in Rust, built in stages on raw
[`winit`](https://crates.io/crates/winit) + [`wgpu`](https://crates.io/crates/wgpu) (no engine).

See [ROADMAP.md](ROADMAP.md) for the staged plan and how work is organized.

## Build & run

Requires a recent stable Rust toolchain.

```sh
cargo run --release
```

## Checks

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

On Windows there's a convenience script that also sorts out toolchain quirks:

```powershell
powershell ./scripts/check.ps1
```

### Windows toolchain note

Prefer the **`x86_64-pc-windows-msvc`** toolchain with
[Visual Studio Build Tools](https://visualstudio.microsoft.com/downloads/) (C++ workload):

```powershell
rustup toolchain install stable-x86_64-pc-windows-msvc
rustup default stable-x86_64-pc-windows-msvc
```

If you use the **`x86_64-pc-windows-gnu`** toolchain instead, `dlltool` needs a GNU assembler
(`as.exe`) on `PATH`. With [MSYS2](https://www.msys2.org/) add `C:\msys64\mingw64\bin` to `PATH`.
`scripts/check.ps1` tries to do this for you.

## Status

- **Stage 0:** project skeleton ✅
- **Stage 1:** window + clear color ✅
- **Stage 2:** voxel world model ✅
- **Stage 3:** render one chunk ✅
- **Stage 4:** streaming procedural world ✅
- **Stage 5:** first-person player ✅
- **Stage 6:** block interaction (break/place, raycast, hotbar) ✅
- **Stage 7:** block variety + textures (procedural atlas, per-face, transparency) ✅
  - Visual revision: hand-patterned tiles — stone cracks, dirt clods, ragged grass sides, sand
    ripples, gravel pebbles, bark/log rings, leaf gaps, glass frame, water waves; world-axis UVs
    keep side textures upright; subtle per-block tint variation.
- **Stage 8:** world persistence (versioned, atomic, seed) ✅
- **Stage 9:** lighting & atmosphere (AO, sunlight, smooth, sky, fog, day/night) ✅
  - Visual revision: view-ray sky with sun/moon discs, stars and drifting clouds, smooth
    dawn/dusk palette, moonlight fill.
- **Stage 10:** inventory & crafting ✅
  - UI revision: Minecraft-like hotbar + inventory — textured isometric item icons, mouse
    drag/drop (LMB whole stack, RMB half/one, Shift quick-move), 2×2 crafting with result slot,
    aspect-correct pixel layout.
- **Stage 11:** survival basics (health, hunger, damage, drops, respawn) ✅
- **Stage 12:** liquids & swimming ✅
  - Flowing water with per-cell levels (sources, falling columns, 7-block lateral spread),
    sea-level worldgen, variable-height water meshing, and a version-2 save format that still
    reads v1. In water: slower movement, jump swims up, sneak dives, and fall damage is reset.


