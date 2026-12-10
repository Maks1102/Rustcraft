# Rustcraft — Staged Roadmap

A Minecraft-like voxel game in Rust. We build it in small, **verifiable stages**: every stage
ends with something you can `cargo run` and see, plus `cargo test` green. We don't move to the
next stage until the current one works.

## How we organize work

- **Commit after every stage.** Each stage ends with a commit once its definition of done is
  met. (Optional: also keep one stage per branch, `stage-N-short-name`, merged when done.)
- **Definition of done** for every stage:
  - `cargo fmt --check` clean
  - `cargo clippy -- -D warnings` clean
  - `cargo test` green
  - `cargo run --release` shows the new behavior; you wrote down (in the stage notes) what you
    manually verified
  - roadmap checkbox updated
- **Small commits inside a stage**, conventional style: `feat:`, `fix:`, `refactor:`, `test:`, `docs:`.
- **Keep systems decoupled.** World data must not depend on rendering; rendering reads world data.
  New blocks are data, not code branches. Prefer unit tests on pure logic (coordinates, meshing,
  collision, serialization) — they run fast and need no GPU.
- **No engine.** We build directly on `winit` (window/input) + `wgpu` (GPU). We own the voxel
  pipeline; that's the interesting part of a Minecraft-like.

## Architecture sketch (grows over time)

```
src/
  main.rs        binary entry point
  lib.rs         library root (game systems live here)
  app.rs         winit event loop + input state
  renderer/      wgpu setup, pipelines, shaders (WGSL)
  world/         blocks, chunks, world gen, streaming
  worldgen/      procedural terrain (noise)
  mesh/          chunk -> vertex meshing (face culling, later greedy)
  player/        camera, movement, collision
  save/          world persistence
assets/
  textures/      block textures, atlas
```

## Stages

### Phase A — Foundations

- [x] **Stage 0 — Skeleton.** Cargo project, `.gitignore`, README, this roadmap, `cargo check` green.
- [x] **Stage 1 — Window & clear.** `winit` window + `wgpu` device/surface; render a solid clear
      color every frame; handle resize; close cleanly. Goal: a reliable render loop.
- [x] **Stage 2 — Voxel world model.** `Block` registry, `Chunk` (16×16×16), chunk coordinates,
      `get_block`/`set_block`, air handling. No rendering. Heavy unit tests. 
- [x] **Stage 3 — Render one chunk.** Camera (view/proj), WGSL shader, vertex/index buffers,
      naive meshing with **face culling** (only emit faces between solid↔air). First visible blocks.
- [x] **Stage 4 — Streaming world.** Procedural terrain (noise heightmap), infinite chunks,
      load/unload around player, meshing off the main thread, chunk dirty-remeshing.

### Phase B — Playable

- [x] **Stage 5 — First-person player.** Mouse-look, WASD, gravity, voxel collision (axis-separated
      sweep), jump, sprint, creative fly toggle. Frame-rate-independent movement.
- [x] **Stage 6 — Block interaction.** Voxel raycast (DDA), break/place, remesh affected chunks,
      simple hotbar + block selection.
- [x] **Stage 7 — Block variety & textures.** Block registry data, texture atlas, per-face
      textures, transparency pass ordering for water/glass.
      Visual revision: hand-patterned procedural tiles (stone cracks, dirt clods, ragged grass
      sides, sand ripples, gravel pebbles, bark + log rings, leaf gaps, glass frame, water waves);
      world-axis UVs keep side textures upright; subtle per-block tint variation in the shader.

### Phase C — Game

- [x] **Stage 8 — Persistence.** World seed, save/load chunks to disk, versioned format, atomic writes.
- [x] **Stage 9 — Lighting & atmosphere.** Per-vertex ambient occlusion, directional sunlight,
      smooth lighting, skybox/gradient, distance fog, optional day/night cycle.
      Visual revision: view-ray sky with sun/moon discs, stars and drifting clouds; smooth
      dawn/dusk palette and moonlight fill (`src/sky.wgsl`, `src/lighting.rs`).
- [x] **Stage 10 — Inventory & crafting.** Item stacks, inventory screen, crafting recipes.
      UI revision: hotbar and inventory share slots; textured isometric icons, drag/drop,
      shift quick-move, 2×2 crafting + result, aspect-correct pixel layout (`src/ui.rs`).
- [x] **Stage 11 — Survival basics.** Health, damage, hunger, block drops, respawn.
- [x] **Stage 12 — Liquids & swimming.** Per-cell liquid levels, queue-driven water flow
      (down first, then decaying lateral spread), source/falling columns, variable-height water
      surfaces with cross-chunk face culling, sea-level worldgen, liquid-aware saves (format v2,
      v1 still readable). Swimming: reduced gravity/speed, jump = swim up, sneak = dive, water
      cancels fall damage.

### Phase D — Polish

- [ ] **Stage 13 — Performance.** Greedy meshing, frustum culling, chunk remesh debouncing,
      render stats/overlay, profiling.
- [ ] **Stage 14 — Audio.** Block sounds, ambient music.
- [ ] **Stage 15 — Multiplayer (stretch).** Server-authoritative, chunk sync, simple protocol.

## Non-goals (for now)

- No modding API, no scripting, no plugin system.
- No engine integration (Bevy/Fyrox) — raw `winit` + `wgpu`.
- Not pixel-perfect Minecraft parity; Minecraft-*like*.
