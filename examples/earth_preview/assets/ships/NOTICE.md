# Ship 3D Model Attribution & Licensing (CC-BY 4.0)

The ship `.glb` assets in `examples/earth_preview/assets/ships/high/` and
`examples/earth_preview/assets/ships/low/` are used exclusively by the
`earth_preview` example application (`publish = false`) and are **not**
embedded in the published `strata-earth` library crate.

All five 3D models are licensed under the **Creative Commons Attribution 4.0
International (CC-BY 4.0)** license:
<https://creativecommons.org/licenses/by/4.0/>

## Attributions

1. **`sailboat.glb`** (`high/sailboat.glb`, `low/sailboat.glb`)
   - **Original Title:** Sailboat
   - **Author:** [Sergei](https://sketchfab.com/sergeif)
   - **Source:** <https://sketchfab.com/3d-models/none-76d0b1e24be14d2f9a524bfce3001aeb>
   - **License:** [CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/)
   - **Modifications:** Normalized scale and base anchor (`Y = 0`), oriented bow to canonical glTF `-Z` (Earth North `+Y`), converted geometry to unindexed/16-bit indexed glTF 2.0 `.glb`, and re-encoded the PBR albedo texture to JPEG (`2048x2048` for `high/`, `512x512` for `low/`).

2. **`yacht.glb`** (`high/yacht.glb`, `low/yacht.glb`)
   - **Original Title:** Yacht
   - **Author:** [Sergei](https://sketchfab.com/sergeif)
   - **Source:** <https://sketchfab.com/3d-models/none-0dd451f295d049cea20c17d3ffa87ee3>
   - **License:** [CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/)
   - **Modifications:** Normalized scale and base anchor (`Y = 0`), oriented bow to canonical glTF `-Z` (Earth North `+Y`), exported single-mesh glTF 2.0 `.glb`, and re-encoded the PBR albedo texture to JPEG (`2048x2048` for `high/`, `512x512` for `low/`).

3. **`yacht_i.glb`** (`high/yacht_i.glb`, `low/yacht_i.glb`)
   - **Original Title:** Yatch I (second edition)
   - **Author:** [dannzjs](https://sketchfab.com/dannzjs)
   - **Source:** <https://sketchfab.com/3d-models/none-b826e1c52d604c599b893967bed8a254>
   - **License:** [CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/)
   - **Modifications:** Derived from the original `neolands_yacht.glb` source asset; baked multi-material colors and textures into a unified single-atlas PBR JPEG texture (`2048x2048` for `high/`, `1024x1024` for `low/`), normalized scale and base anchor (`Y = 0`), oriented bow to canonical glTF `-Z` (Earth North `+Y`), and simplified triangle count for the `low/` tier.

4. **`cargo_ship.glb`** (`high/cargo_ship.glb`, `low/cargo_ship.glb`)
   - **Original Title:** Cargo ship
   - **Author:** [hungry_drifter](https://sketchfab.com/hungry_drifter)
   - **Source:** <https://sketchfab.com/3d-models/none-b7c97df584824ca682d26daabf401f87>
   - **License:** [CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/)
   - **Modifications:** Packed multi-tile UDIM textures into a single-atlas PBR JPEG texture (`2048x2048` for `high/`, `1024x1024` for `low/`), normalized scale and base anchor (`Y = 0`), oriented bow to canonical glTF `-Z` (Earth North `+Y`), and decimated mesh geometry to real-time instancing budgets (`high/` and `low/` tiers).

5. **`container_ship.glb`** (`high/container_ship.glb`, `low/container_ship.glb`)
   - **Original Title:** Container Ship
   - **Author:** [RM02](https://sketchfab.com/RM02)
   - **Source:** <https://sketchfab.com/3d-models/none-aaa41cca946b4a08bc08cf692b7757be>
   - **License:** [CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/)
   - **Modifications:** Packed multi-material PBR textures into a single-atlas JPEG texture (`2048x2048` for `high/`, `1024x1024` for `low/`), normalized scale and base anchor (`Y = 0`), oriented bow to canonical glTF `-Z` (Earth North `+Y`), and decimated mesh geometry to real-time instancing budgets (`high/` and `low/` tiers).
