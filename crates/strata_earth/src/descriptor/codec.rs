use crate::geodesy::{EarthCamera, Geodetic, TileKey};
use crate::json::Json;
use crate::scene::{EarthInput, EarthScene, LayerToggles};
use strata_render::scene3d::{Background3D, CelestialBody3D};
use strata_style::types::Color;

use super::{
    color_channels, color_from_channels, numbers_from, patch_to_json, ring_to_json, round_f32,
    surface_from_json, surface_to_json, tile_from_descriptor_json, tile_from_json,
    tile_to_descriptor_json, uv_rect_from_json, DescriptorCamera, DescriptorCelestial,
    DescriptorClouds, DescriptorObject, DescriptorPatch, DescriptorRing, DescriptorSphere,
    DescriptorTile, FrameDescriptor, DESCRIPTOR_FORMAT, DESCRIPTOR_VERSION, DESCRIPTOR_VERSION_V1,
};

fn celestial_to_descriptor(body: CelestialBody3D) -> DescriptorCelestial {
    DescriptorCelestial {
        position: body.position,
        radius: body.radius,
        color: color_channels(body.color),
        glow: body.glow as f64,
        depth_test: body.depth_test,
    }
}

fn parse_descriptor_camera(value: &Json) -> Result<DescriptorCamera, String> {
    let camera = value
        .get("camera")
        .ok_or_else(|| "missing camera".to_string())?;
    let focus = numbers_from(
        camera
            .get("focus")
            .and_then(Json::as_array)
            .ok_or_else(|| "missing camera.focus".to_string())?,
        3,
        "camera.focus",
    )?;
    let aim = numbers_from(
        camera
            .get("aim_offset_m")
            .and_then(Json::as_array)
            .ok_or_else(|| "missing camera.aim_offset_m".to_string())?,
        3,
        "camera.aim_offset_m",
    )?;
    let eye = numbers_from(
        camera
            .get("eye_offset_m")
            .and_then(Json::as_array)
            .ok_or_else(|| "missing camera.eye_offset_m".to_string())?,
        3,
        "camera.eye_offset_m",
    )?;
    let number = |name: &str| -> Result<f64, String> {
        camera
            .get(name)
            .and_then(Json::as_f64)
            .ok_or_else(|| format!("missing camera.{name}"))
    };
    Ok(DescriptorCamera {
        focus: [focus[0], focus[1], focus[2]],
        aim_offset_m: [aim[0], aim[1], aim[2]],
        eye_offset_m: [eye[0], eye[1], eye[2]],
        fov_y_deg: number("fov_y_deg")?,
        near_m: number("near_m")?,
        far_m: number("far_m")?,
    })
}

fn parse_descriptor_patches(value: &Json) -> Result<Vec<DescriptorPatch>, String> {
    value
        .get("patches")
        .and_then(Json::as_array)
        .unwrap_or(&[])
        .iter()
        .map(|patch| {
            let bounds = numbers_from(
                patch
                    .get("bounds")
                    .and_then(Json::as_array)
                    .ok_or_else(|| "missing patch.bounds".to_string())?,
                4,
                "patch.bounds",
            )?;
            let uv_rect = uv_rect_from_json(patch.get("uv_rect"))?;
            Ok(DescriptorPatch {
                key: tile_from_json(
                    patch
                        .get("key")
                        .ok_or_else(|| "missing patch.key".to_string())?,
                )?,
                requested: tile_from_json(
                    patch
                        .get("requested")
                        .ok_or_else(|| "missing patch.requested".to_string())?,
                )?,
                bounds: [bounds[0], bounds[1], bounds[2], bounds[3]],
                uv_rect,
                exact: patch.get("exact").and_then(Json::as_bool).unwrap_or(false),
            })
        })
        .collect()
}

fn parse_descriptor_rings(value: &Json) -> Result<Vec<DescriptorRing>, String> {
    value
        .get("rings")
        .and_then(Json::as_array)
        .unwrap_or(&[])
        .iter()
        .map(|ring| {
            Ok(DescriptorRing {
                level: ring
                    .get("level")
                    .and_then(Json::as_f64)
                    .unwrap_or(0.0)
                    .clamp(0.0, 30.0) as u8,
                subdiv: ring
                    .get("subdiv")
                    .and_then(Json::as_f64)
                    .unwrap_or(1.0)
                    .max(1.0) as u32,
                tiles: ring
                    .get("tiles")
                    .and_then(Json::as_array)
                    .unwrap_or(&[])
                    .iter()
                    .map(tile_from_descriptor_json)
                    .collect::<Result<Vec<_>, String>>()?,
            })
        })
        .collect()
}

fn parse_descriptor_objects(value: &Json) -> Result<Vec<DescriptorObject>, String> {
    value
        .get("objects")
        .and_then(Json::as_array)
        .unwrap_or(&[])
        .iter()
        .map(|obj| {
            let position = numbers_from(
                obj.get("position")
                    .and_then(Json::as_array)
                    .ok_or_else(|| "missing object.position".to_string())?,
                3,
                "object.position",
            )?;
            let altitude_mode = match obj.get("altitude_mode").and_then(Json::as_str) {
                Some("sea_level") => crate::geodesy::AltitudeMode::SeaLevel,
                _ => crate::geodesy::AltitudeMode::Terrain,
            };
            let color = color_from_channels(
                obj.get("color")
                    .and_then(Json::as_array)
                    .ok_or_else(|| "missing object.color".to_string())?,
            )?;
            Ok(DescriptorObject {
                position: [position[0], position[1], position[2]],
                altitude_mode,
                label: obj.get("label").and_then(Json::as_str).map(str::to_string),
                color: color_channels(color),
            })
        })
        .collect()
}

fn parse_descriptor_celestial(value: &Json) -> Result<Vec<DescriptorCelestial>, String> {
    value
        .get("celestial")
        .and_then(Json::as_array)
        .unwrap_or(&[])
        .iter()
        .map(|body| {
            let position = numbers_from(
                body.get("position")
                    .and_then(Json::as_array)
                    .ok_or_else(|| "missing celestial.position".to_string())?,
                3,
                "celestial.position",
            )?;
            Ok(DescriptorCelestial {
                position: [position[0], position[1], position[2]],
                radius: body.get("radius").and_then(Json::as_f64).unwrap_or(0.0),
                color: color_from_channels(
                    body.get("color")
                        .and_then(Json::as_array)
                        .ok_or_else(|| "missing celestial.color".to_string())?,
                )
                .map(color_channels)?,
                glow: body.get("glow").and_then(Json::as_f64).unwrap_or(0.0),
                depth_test: body
                    .get("depth_test")
                    .and_then(Json::as_bool)
                    .unwrap_or(false),
            })
        })
        .collect()
}

fn parse_descriptor_clouds(value: &Json) -> Result<Option<DescriptorClouds>, String> {
    match value.get("clouds") {
        Some(Json::Null) | None => Ok(None),
        Some(cloud) => {
            let centre = numbers_from(
                cloud
                    .get("centre")
                    .and_then(Json::as_array)
                    .ok_or_else(|| "missing clouds.centre".to_string())?,
                3,
                "clouds.centre",
            )?;
            Ok(Some(DescriptorClouds {
                centre: [centre[0], centre[1], centre[2]],
                radius: cloud.get("radius").and_then(Json::as_f64).unwrap_or(0.0),
                color: color_from_channels(
                    cloud
                        .get("color")
                        .and_then(Json::as_array)
                        .ok_or_else(|| "missing clouds.color".to_string())?,
                )
                .map(color_channels)?,
                coverage: cloud.get("coverage").and_then(Json::as_f64).unwrap_or(0.0) as f32,
                opacity: cloud.get("opacity").and_then(Json::as_f64).unwrap_or(0.0) as f32,
            }))
        }
    }
}

impl FrameDescriptor {
    /// Captures the inputs and resolved patch state of the most recent build.
    pub fn capture(scene: &EarthScene, input: &EarthInput) -> Self {
        let placement = input.camera.placement();
        let sky = crate::scene::sky_gradient(input.daylight);
        let (sky_top, sky_bottom) = match sky {
            Background3D::VerticalGradient { top, bottom } => {
                (color_channels(top), color_channels(bottom))
            }
            Background3D::Solid(color) => (color_channels(color), color_channels(color)),
            Background3D::Transparent => ([0.0; 4], [0.0; 4]),
        };
        let celestial = if input.layers.celestial {
            crate::scene::celestial_bodies(input.sim_time_unix_s, input.daylight)
                .into_iter()
                .map(celestial_to_descriptor)
                .collect()
        } else {
            Vec::new()
        };
        let clouds = input.layers.clouds.then(|| DescriptorClouds {
            centre: [0.0; 3],
            radius: 6_378_137.0 + 12_000.0,
            color: color_channels(Color::rgba(255, 255, 255, 255)),
            coverage: input.cloud_cover,
            opacity: 0.85,
        });
        let resolved: Vec<(TileKey, crate::geodesy::TileTextureResolution)> =
            scene.tile_resolutions();
        let patches: Vec<DescriptorPatch> = scene
            .patches()
            .iter()
            .map(|patch| {
                let resolution = resolved
                    .iter()
                    .find(|(key, _)| *key == patch.key)
                    .map(|(_, resolution)| *resolution);
                DescriptorPatch {
                    key: patch.key,
                    requested: patch.requested,
                    bounds: [
                        patch.bounds.lon0,
                        patch.bounds.lon1,
                        patch.bounds.lat0,
                        patch.bounds.lat1,
                    ],
                    uv_rect: resolution
                        .map(|r| [r.uv_rect.0, r.uv_rect.1, r.uv_rect.2, r.uv_rect.3]),
                    exact: resolution.map(|r| r.exact).unwrap_or(false),
                }
            })
            .collect();
        let tiles: Vec<DescriptorTile> = patches
            .iter()
            .filter_map(|patch| {
                resolved
                    .iter()
                    .find(|(key, _)| *key == patch.key)
                    .map(|(_, resolution)| DescriptorTile {
                        level: patch.key.level,
                        key: patch.key,
                        source: resolution.source,
                        uv_rect: Some([
                            resolution.uv_rect.0,
                            resolution.uv_rect.1,
                            resolution.uv_rect.2,
                            resolution.uv_rect.3,
                        ]),
                        exact: resolution.source == patch.key,
                    })
            })
            .collect();
        Self {
            viewport: [input.viewport.width as f64, input.viewport.height as f64],
            camera: DescriptorCamera {
                focus: [
                    input.camera.focus.lat_deg,
                    input.camera.focus.lon_deg,
                    input.camera.focus.height_m,
                ],
                aim_offset_m: input.camera.aim_offset_m,
                eye_offset_m: input.camera.eye_offset_m,
                fov_y_deg: placement.fov_y_deg,
                near_m: placement.near_m,
                far_m: placement.far_m,
            },
            sim_time_unix_s: input.sim_time_unix_s,
            cloud_cover: input.cloud_cover,
            daylight: input.daylight,
            layers: [
                input.layers.terrain,
                input.layers.buildings,
                input.layers.graticule,
                input.layers.labels,
                input.layers.clouds,
                input.layers.celestial,
            ],
            graticule_step_deg: input.graticule_step_deg,
            max_tile_level: input.max_tile_level,
            tile_grid: input.tile_grid,
            patch_scale: input.patch_scale,
            surface: if input.surface_mode == crate::scene::SurfaceMode::SphericalGlobe {
                Some(DescriptorSphere {
                    centre: [0.0, 0.0, 0.0],
                    radius_m: crate::geodesy::wgs84::A,
                    segments: [input.tile_grid.max(2) * 16, input.tile_grid.max(2) * 8],
                })
            } else {
                None
            },
            rings: if input.surface_mode == crate::scene::SurfaceMode::SphericalGlobe {
                let level = crate::geodesy::level_for_altitude(input.camera.altitude_m(), 2);
                vec![DescriptorRing {
                    level,
                    subdiv: input.tile_grid,
                    tiles: tiles.clone(),
                }]
            } else {
                Vec::new()
            },
            patches: if input.surface_mode == crate::scene::SurfaceMode::SphericalGlobe {
                Vec::new()
            } else {
                patches
            },
            tiles,
            objects: scene.world(|w| {
                w.iter()
                    .map(|(_, obj)| DescriptorObject {
                        position: [
                            obj.position.lat_deg,
                            obj.position.lon_deg,
                            obj.position.altitude_m,
                        ],
                        altitude_mode: obj.position.altitude_mode,
                        label: obj.label.clone(),
                        color: color_channels(obj.material.color),
                    })
                    .collect()
            }),
            sky_top,
            sky_bottom,
            celestial,
            clouds,
        }
    }

    /// Rebuilds an [`EarthInput`] from the descriptor.
    pub fn earth_input(&self) -> EarthInput {
        EarthInput {
            camera: EarthCamera {
                focus: Geodetic::new(
                    self.camera.focus[0],
                    self.camera.focus[1],
                    self.camera.focus[2],
                ),
                aim_offset_m: self.camera.aim_offset_m,
                eye_offset_m: self.camera.eye_offset_m,
                fov_y_deg: self.camera.fov_y_deg,
                near_m: self.camera.near_m,
            },
            viewport: strata_layout::Rect::new(
                0.0,
                0.0,
                self.viewport[0] as f32,
                self.viewport[1] as f32,
            ),
            sim_time_unix_s: self.sim_time_unix_s,
            cloud_cover: self.cloud_cover,
            daylight: self.daylight,
            layers: LayerToggles {
                terrain: self.layers[0],
                buildings: self.layers[1],
                graticule: self.layers[2],
                labels: self.layers[3],
                clouds: self.layers[4],
                celestial: self.layers[5],
            },
            graticule_step_deg: self.graticule_step_deg,
            max_tile_level: self.max_tile_level,
            tile_grid: self.tile_grid,
            patch_scale: self.patch_scale,
            surface_mode: if self.surface.is_some() {
                crate::scene::SurfaceMode::SphericalGlobe
            } else {
                crate::scene::SurfaceMode::FlatPatches
            },
            sse_threshold: 4.0,
            terrain_skirts: None,
            fallback_tint: Color::rgba(128, 128, 128, 255),
            ..EarthInput::default()
        }
    }

    /// Populates `scene`'s [`crate::world::EarthWorld`] with the geodetic objects captured in this descriptor.
    pub fn populate_world(&self, scene: &mut EarthScene) {
        scene.world_mut(|w| {
            w.clear();
            for item in &self.objects {
                let color = color_from_channels(item.color.map(Json::Number).as_ref())
                    .unwrap_or(Color::WHITE);
                let mut obj = crate::world::EarthObject::new(
                    crate::geodesy::GeoPosition::new(
                        item.position[0],
                        item.position[1],
                        item.position[2],
                        item.altitude_mode,
                    ),
                    crate::world::EarthGeometry::beacon_pin(28.0, 7.0),
                )
                .with_color(color);
                if let Some(ref lbl) = item.label {
                    obj = obj.with_label(lbl.clone());
                }
                w.spawn(obj);
            }
        });
    }

    /// Serializes to canonical JSON.
    pub fn to_json(&self) -> Json {
        let mut entries: Vec<(&str, Json)> = vec![
            ("format", Json::string(DESCRIPTOR_FORMAT)),
            ("version", Json::number(DESCRIPTOR_VERSION as f64)),
            ("viewport", Json::numbers(&self.viewport)),
            (
                "camera",
                Json::object(vec![
                    ("focus", Json::numbers(&self.camera.focus)),
                    ("aim_offset_m", Json::numbers(&self.camera.aim_offset_m)),
                    ("eye_offset_m", Json::numbers(&self.camera.eye_offset_m)),
                    ("fov_y_deg", Json::number(self.camera.fov_y_deg)),
                    ("near_m", Json::number(self.camera.near_m)),
                    ("far_m", Json::number(self.camera.far_m)),
                ]),
            ),
            ("sim_time_unix_s", Json::number(self.sim_time_unix_s)),
            ("cloud_cover", Json::number(round_f32(self.cloud_cover))),
            ("daylight", Json::number(round_f32(self.daylight))),
            (
                "layers",
                Json::object(vec![
                    ("terrain", Json::Bool(self.layers[0])),
                    ("buildings", Json::Bool(self.layers[1])),
                    ("graticule", Json::Bool(self.layers[2])),
                    ("labels", Json::Bool(self.layers[3])),
                    ("clouds", Json::Bool(self.layers[4])),
                    ("celestial", Json::Bool(self.layers[5])),
                ]),
            ),
            ("graticule_step_deg", Json::number(self.graticule_step_deg)),
            ("max_tile_level", Json::number(self.max_tile_level as f64)),
            ("tile_grid", Json::number(self.tile_grid as f64)),
            ("patch_scale", Json::number(self.patch_scale)),
        ];
        // A sphere frame omits patches; a ground frame omits surface and rings.
        if self.surface.is_none() {
            entries.push((
                "patches",
                Json::array(self.patches.iter().map(patch_to_json).collect()),
            ));
        }
        entries.push((
            "tiles",
            Json::array(self.tiles.iter().map(tile_to_descriptor_json).collect()),
        ));
        if let Some(surface) = &self.surface {
            entries.push(("surface", surface_to_json(surface)));
            entries.push((
                "rings",
                Json::array(self.rings.iter().map(ring_to_json).collect()),
            ));
        }
        entries.extend([
            (
                "objects",
                Json::array(
                    self.objects
                        .iter()
                        .map(|obj| {
                            let mode_str = match obj.altitude_mode {
                                crate::geodesy::AltitudeMode::SeaLevel => "sea_level",
                                crate::geodesy::AltitudeMode::Terrain => "terrain",
                            };
                            Json::object(vec![
                                ("position", Json::numbers(&obj.position)),
                                ("altitude_mode", Json::string(mode_str)),
                                (
                                    "label",
                                    match &obj.label {
                                        Some(s) => Json::string(s.clone()),
                                        None => Json::Null,
                                    },
                                ),
                                ("color", Json::numbers(&obj.color)),
                            ])
                        })
                        .collect(),
                ),
            ),
            (
                "sky",
                Json::object(vec![
                    ("top", Json::numbers(&self.sky_top)),
                    ("bottom", Json::numbers(&self.sky_bottom)),
                ]),
            ),
            (
                "celestial",
                Json::array(
                    self.celestial
                        .iter()
                        .map(|body| {
                            Json::object(vec![
                                ("position", Json::numbers(&body.position)),
                                ("radius", Json::number(body.radius)),
                                ("color", Json::numbers(&body.color)),
                                ("glow", Json::number(body.glow)),
                                ("depth_test", Json::Bool(body.depth_test)),
                            ])
                        })
                        .collect(),
                ),
            ),
            (
                "clouds",
                match &self.clouds {
                    Some(cloud) => Json::object(vec![
                        ("centre", Json::numbers(&cloud.centre)),
                        ("radius", Json::number(cloud.radius)),
                        ("color", Json::numbers(&cloud.color)),
                        ("coverage", Json::number(round_f32(cloud.coverage))),
                        ("opacity", Json::number(round_f32(cloud.opacity))),
                    ]),
                    None => Json::Null,
                },
            ),
        ]);
        Json::object(entries)
    }

    /// Serializes to a JSON string.
    pub fn to_json_string(&self) -> String {
        self.to_json().to_string()
    }

    /// Parses and validates a descriptor.
    pub fn from_json(value: &Json) -> Result<Self, String> {
        let format = value
            .get("format")
            .and_then(Json::as_str)
            .ok_or_else(|| "missing format".to_string())?;
        if format != DESCRIPTOR_FORMAT {
            return Err(format!("unexpected format '{format}'"));
        }
        let version = value
            .get("version")
            .and_then(Json::as_f64)
            .ok_or_else(|| "missing version".to_string())?;
        let version = version as u32;
        if version != DESCRIPTOR_VERSION && version != DESCRIPTOR_VERSION_V1 {
            return Err(format!("unsupported version {version}"));
        }
        let viewport = numbers_from(
            value
                .get("viewport")
                .and_then(Json::as_array)
                .ok_or_else(|| "missing viewport".to_string())?,
            2,
            "viewport",
        )?;
        let camera = parse_descriptor_camera(value)?;
        let layers = value
            .get("layers")
            .ok_or_else(|| "missing layers".to_string())?;
        let layer =
            |name: &str| -> bool { layers.get(name).and_then(Json::as_bool).unwrap_or(false) };
        let patches = parse_descriptor_patches(value)?;
        let tiles = value
            .get("tiles")
            .and_then(Json::as_array)
            .unwrap_or(&[])
            .iter()
            .map(tile_from_descriptor_json)
            .collect::<Result<Vec<_>, String>>()?;
        let surface = match value.get("surface") {
            Some(Json::Null) | None => None,
            Some(value) => Some(surface_from_json(value)?),
        };
        let rings = parse_descriptor_rings(value)?;
        let objects = parse_descriptor_objects(value)?;
        let sky = value.get("sky").ok_or_else(|| "missing sky".to_string())?;
        let sky_top = numbers_from(
            sky.get("top")
                .and_then(Json::as_array)
                .ok_or_else(|| "missing sky.top".to_string())?,
            4,
            "sky.top",
        )?;
        let sky_bottom = numbers_from(
            sky.get("bottom")
                .and_then(Json::as_array)
                .ok_or_else(|| "missing sky.bottom".to_string())?,
            4,
            "sky.bottom",
        )?;
        let celestial = parse_descriptor_celestial(value)?;
        let clouds = parse_descriptor_clouds(value)?;

        Ok(Self {
            viewport: [viewport[0], viewport[1]],
            camera,
            sim_time_unix_s: value
                .get("sim_time_unix_s")
                .and_then(Json::as_f64)
                .unwrap_or(0.0),
            cloud_cover: value
                .get("cloud_cover")
                .and_then(Json::as_f64)
                .unwrap_or(0.0) as f32,
            daylight: value.get("daylight").and_then(Json::as_f64).unwrap_or(1.0) as f32,
            layers: [
                layer("terrain"),
                layer("buildings"),
                layer("graticule"),
                layer("labels"),
                layer("clouds"),
                layer("celestial"),
            ],
            graticule_step_deg: value
                .get("graticule_step_deg")
                .and_then(Json::as_f64)
                .unwrap_or(30.0),
            max_tile_level: value
                .get("max_tile_level")
                .and_then(Json::as_f64)
                .unwrap_or(18.0) as u8,
            tile_grid: value.get("tile_grid").and_then(Json::as_f64).unwrap_or(5.0) as u32,
            patch_scale: value
                .get("patch_scale")
                .and_then(Json::as_f64)
                .unwrap_or(0.25),
            patches,
            tiles,
            surface,
            rings,
            objects,
            sky_top: [sky_top[0], sky_top[1], sky_top[2], sky_top[3]],
            sky_bottom: [sky_bottom[0], sky_bottom[1], sky_bottom[2], sky_bottom[3]],
            celestial,
            clouds,
        })
    }

    /// Parses a descriptor from a JSON string.
    pub fn from_json_str(text: &str) -> Result<Self, String> {
        Self::from_json(&Json::parse(text)?)
    }

    /// Whether the most recent build reproduced this descriptor's tile keys and
    /// UV sub-rects.
    pub fn matches(&self, scene: &EarthScene) -> bool {
        // A spherical surface has no plugin geometry yet, so strict replay
        // cannot certify it.
        if self.surface.is_some() {
            return false;
        }
        let resolved = scene.tile_resolutions();
        if scene.patches().len() != self.patches.len() {
            return false;
        }
        for (actual, expected) in scene.patches().iter().zip(&self.patches) {
            if actual.key != expected.key || actual.requested != expected.requested {
                return false;
            }
            let actual_uv =
                resolved
                    .iter()
                    .find(|(key, _)| *key == actual.key)
                    .map(|(_, resolution)| {
                        [
                            resolution.uv_rect.0,
                            resolution.uv_rect.1,
                            resolution.uv_rect.2,
                            resolution.uv_rect.3,
                        ]
                    });
            match (actual_uv, expected.uv_rect) {
                (None, None) => {}
                (Some(a), Some(b)) => {
                    if a.iter().zip(b.iter()).any(|(a, b)| (a - b).abs() > 1e-9) {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        true
    }
}
