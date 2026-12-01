# Public Domain & CC0 Asset Provenance (`strata_earth/assets/`)

All bundled assets in `crates/strata_earth/assets/` except `base_world_map.pack` are Public Domain (US Government / CC0 1.0) with no copyright restrictions:

- `base_world_map.pack`: `SEBM0001` (`EPSG:3857`, `z=0..=4`, `4096x4096` world resolution) baked via `bake_assets` from ArcGIS `World_Imagery` (Esri / Maxar / Earthstar Geographics; matches live `z >= 5` imagery without `z=4 -> z=5` pop).
- `land_mask.png`: Rasterized from Natural Earth `ne_110m_land.geojson`, Public Domain (1.0).
- `night_lights.jpg`: Derived from NASA GIBS `VIIRS_CityLights_2012` Earth at Night (`Black Marble`), NASA Public Domain (17 U.S.C. § 105).
- `moon_albedo.jpg`: Derived from NASA Scientific Visualization Studio CGI Moon Kit (`lroc_color_poles_1k.jpg`, SVS #4720), NASA Public Domain.
- `bsc5_stars.bin`: Compiled from Yale Bright Star Catalog 5th Edition (`brettonw/YaleBrightStarCatalog`, 8,404 naked-eye stars `V <= 6.5` in J2000 ICRF), Public Domain / MIT data.
- `clouds_fallback.jpg`: Derived from EUMETSAT/NOAA global cloud composite (`matteason/live-cloud-maps`), MIT License.
- Orbital spacecraft GP elements (`satellites.rs` / CelesTrak GP JSON): US Government / USSPACECOM public-domain orbital elements.
- Space skybox (`skybox.rs`, fetched on demand via CDN/HiPS):
  - **ESA Gaia DR3 Colour Flux Map** (`ESAVO/P/GAIA/DR3-RGB`): Copyright ESA/Gaia/DPAC (DOI `10.5270/esa-qa4lep3`), scientific attribution.
  - **NASA/IPAC AllWISE Color** (`CDS/P/allWISE/color`): IPAC/NASA JPL/Caltech & UCLA acknowledgment.
  - **DSS2 Color** (`CDS/P/DSS2/color`, optional direct IRSA stream): Digitized Sky Survey — STScI/NASA Grant `NAG W-2166`, colored by CDS Strasbourg (`archive.stsci.edu/publishing/data-use`).

## Example Ship Assets (`examples/earth_preview/assets/ships/`, CC-BY 4.0)

The optional `ships` feature in `strata-earth` accepts caller-supplied `.glb` models and embeds no ship binaries in the library crate. The workspace `earth_preview` example includes repacked `high/` and `low/` resolution `.glb` assets derived from the following **Creative Commons Attribution 4.0 International (CC-BY 4.0)** (<https://creativecommons.org/licenses/by/4.0/>) models (see `examples/earth_preview/assets/ships/NOTICE.md` for full modification details):

- **Sailboat** (`sailboat.glb`) by [Sergei](https://sketchfab.com/sergeif) — <https://sketchfab.com/3d-models/none-76d0b1e24be14d2f9a524bfce3001aeb> (CC-BY 4.0; normalized, bow-aligned, single-atlas JPEG `high`/`low`).
- **Yacht** (`yacht.glb`) by [Sergei](https://sketchfab.com/sergeif) — <https://sketchfab.com/3d-models/none-0dd451f295d049cea20c17d3ffa87ee3> (CC-BY 4.0; normalized, bow-aligned, single-atlas JPEG `high`/`low`).
- **Yatch I (second edition)** (`yacht_i.glb`) by [dannzjs](https://sketchfab.com/dannzjs) — <https://sketchfab.com/3d-models/none-b826e1c52d604c599b893967bed8a254> (CC-BY 4.0; baked single-atlas JPEG, normalized, bow-aligned, simplified `low`).
- **Cargo ship** (`cargo_ship.glb`) by [hungry_drifter](https://sketchfab.com/hungry_drifter) — <https://sketchfab.com/3d-models/none-b7c97df584824ca682d26daabf401f87> (CC-BY 4.0; packed UDIM single-atlas JPEG, normalized, bow-aligned, decimated `high`/`low`).
- **Container Ship** (`container_ship.glb`) by [RM02](https://sketchfab.com/RM02) — <https://sketchfab.com/3d-models/none-aaa41cca946b4a08bc08cf692b7757be> (CC-BY 4.0; packed single-atlas JPEG, normalized, bow-aligned, decimated `high`/`low`).

