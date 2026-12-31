//! Deterministic golden-frame descriptor for Earth rendering parity and validation.
//!
//! The descriptor records every input that decides the rendered frame: camera
//! placement, resolved tile keys and UV sub-rects, terrain tessellation, layer
//! toggles, markers, sky ramp, and the celestial and cloud declarations. It is
//! written as canonical JSON so the same frame can be replayed on either side
//! and diffed byte for byte.
//!
//! It deliberately does *not* embed pixel data. Imagery and elevation still come
//! from a [`crate::tiles::TileSource`]; both sides key those from the tile
//! entries in the descriptor.

mod codec;
mod compare;

use crate::geodesy::TileKey;
use crate::json::Json;
use strata_style::types::Color;

pub use self::compare::{
    compare, declared_clouds, replay, CameraDelta, DeltaSummary, DescriptorDelta, PatchDelta,
    PatchMatch, TileDelta, TileSupply,
};

/// Format tag written into every descriptor.
pub const DESCRIPTOR_FORMAT: &str = "strata-earth-frame";
/// Descriptor schema version.
pub const DESCRIPTOR_VERSION: u32 = 2;
/// First schema version, still accepted by the reader.
pub const DESCRIPTOR_VERSION_V1: u32 = 1;

pub(super) fn round_f32(value: f32) -> f64 {
    // Keep f32-derived inputs readable and stable across languages instead of
    // emitting artefacts such as 0.550000011920929.
    ((value as f64) * 1_000_000.0).round() / 1_000_000.0
}

pub(super) fn color_channels(color: Color) -> [f64; 4] {
    let (r, g, b, a) = color.to_rgba8();
    [r as f64, g as f64, b as f64, a as f64]
}

pub(super) fn color_from_channels(channels: &[Json]) -> Result<Color, String> {
    let values = numbers_from(channels, 4, "color")?;
    Ok(color_from_f64([values[0], values[1], values[2], values[3]]))
}

pub(super) fn color_from_f64(values: [f64; 4]) -> Color {
    Color::rgba(
        values[0].clamp(0.0, 255.0).round() as u8,
        values[1].clamp(0.0, 255.0).round() as u8,
        values[2].clamp(0.0, 255.0).round() as u8,
        values[3].clamp(0.0, 255.0).round() as u8,
    )
}

pub(super) fn numbers_from(values: &[Json], count: usize, label: &str) -> Result<Vec<f64>, String> {
    if values.len() != count {
        return Err(format!(
            "{label} needs {count} numbers, got {}",
            values.len()
        ));
    }
    values
        .iter()
        .map(|value| {
            value
                .as_f64()
                .ok_or_else(|| format!("{label} contains a non-number"))
        })
        .collect()
}

pub(super) fn tile_from_json(value: &Json) -> Result<TileKey, String> {
    let values = value
        .as_array()
        .ok_or_else(|| "tile key must be an array".to_string())?;
    let values = numbers_from(values, 3, "tile key")?;
    Ok(TileKey::new(
        values[0].clamp(0.0, 30.0) as u8,
        values[1].max(0.0) as u32,
        values[2].max(0.0) as u32,
    ))
}

pub(super) fn tile_to_json(key: TileKey) -> Json {
    Json::numbers(&[key.level as f64, key.x as f64, key.y as f64])
}

pub(super) fn uv_rect_from_json(value: Option<&Json>) -> Result<Option<[f64; 4]>, String> {
    match value {
        Some(Json::Null) | None => Ok(None),
        Some(value) => {
            let values = numbers_from(
                value
                    .as_array()
                    .ok_or_else(|| "uv_rect must be an array".to_string())?,
                4,
                "uv_rect",
            )?;
            Ok(Some([values[0], values[1], values[2], values[3]]))
        }
    }
}

pub(super) fn tile_from_descriptor_json(value: &Json) -> Result<DescriptorTile, String> {
    let key = tile_from_json(
        value
            .get("key")
            .ok_or_else(|| "missing tile.key".to_string())?,
    )?;
    let level = value
        .get("level")
        .and_then(Json::as_f64)
        .map(|level| level.clamp(0.0, 30.0) as u8)
        .unwrap_or(key.level);
    Ok(DescriptorTile {
        level,
        key,
        source: tile_from_json(
            value
                .get("source")
                .ok_or_else(|| "missing tile.source".to_string())?,
        )?,
        uv_rect: uv_rect_from_json(value.get("uv_rect"))?,
        exact: value.get("exact").and_then(Json::as_bool).unwrap_or(false),
    })
}

pub(super) fn surface_from_json(value: &Json) -> Result<DescriptorSphere, String> {
    let kind = value
        .get("kind")
        .and_then(Json::as_str)
        .ok_or_else(|| "missing surface.kind".to_string())?;
    if kind != "sphere" {
        return Err(format!("unsupported surface kind '{kind}'"));
    }
    let centre = numbers_from(
        value
            .get("centre")
            .and_then(Json::as_array)
            .ok_or_else(|| "missing surface.centre".to_string())?,
        3,
        "surface.centre",
    )?;
    let segments = numbers_from(
        value
            .get("segments")
            .and_then(Json::as_array)
            .ok_or_else(|| "missing surface.segments".to_string())?,
        2,
        "surface.segments",
    )?;
    Ok(DescriptorSphere {
        centre: [centre[0], centre[1], centre[2]],
        radius_m: value
            .get("radius_m")
            .and_then(Json::as_f64)
            .ok_or_else(|| "missing surface.radius_m".to_string())?,
        segments: [segments[0].max(3.0) as u32, segments[1].max(2.0) as u32],
    })
}

/// Camera fields needed to rebuild the frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DescriptorCamera {
    /// `[lat_deg, lon_deg, height_m]`.
    pub focus: [f64; 3],
    pub aim_offset_m: [f64; 3],
    pub eye_offset_m: [f64; 3],
    pub fov_y_deg: f64,
    pub near_m: f64,
    pub far_m: f64,
}

/// One resolved terrain patch.
#[derive(Debug, Clone, PartialEq)]
pub struct DescriptorPatch {
    pub key: TileKey,
    pub requested: TileKey,
    /// `[lon0, lon1, lat0, lat1]` in degrees.
    pub bounds: [f64; 4],
    /// `[u_min, v_min, u_max, v_max]`, or `None` when no imagery resolved.
    pub uv_rect: Option<[f64; 4]>,
    /// True when the patch's own tile supplied the image.
    pub exact: bool,
}

/// One texture bound to visible geometry, at the patch's clipmap level.
#[derive(Debug, Clone, PartialEq)]
pub struct DescriptorTile {
    pub level: u8,
    pub key: TileKey,
    /// The tile actually sampled: `key` when exact, an ancestor otherwise.
    pub source: TileKey,
    /// `[u0, v0, u1, v1]`, or `None` when no imagery resolved.
    pub uv_rect: Option<[f64; 4]>,
    /// True only when `source == key`.
    pub exact: bool,
}

/// A spherical globe surface.
#[derive(Debug, Clone, PartialEq)]
pub struct DescriptorSphere {
    pub centre: [f64; 3],
    pub radius_m: f64,
    /// `[longitude_segments, latitude_segments]`.
    pub segments: [u32; 2],
}

/// One clipmap ring of a spherical surface.
#[derive(Debug, Clone, PartialEq)]
pub struct DescriptorRing {
    pub level: u8,
    pub subdiv: u32,
    pub tiles: Vec<DescriptorTile>,
}

/// One geodetic 3D object serialized from [`crate::world::EarthWorld`].
#[derive(Debug, Clone, PartialEq)]
pub struct DescriptorObject {
    pub position: [f64; 3],
    pub altitude_mode: crate::geodesy::AltitudeMode,
    pub label: Option<String>,
    pub color: [f64; 4],
}

/// One celestial body declaration.
#[derive(Debug, Clone, PartialEq)]
pub struct DescriptorCelestial {
    pub position: [f64; 3],
    pub radius: f64,
    pub color: [f64; 4],
    pub glow: f64,
    pub depth_test: bool,
}

/// The cloud-shell declaration.
#[derive(Debug, Clone, PartialEq)]
pub struct DescriptorClouds {
    pub centre: [f64; 3],
    pub radius: f64,
    pub color: [f64; 4],
    pub coverage: f32,
    pub opacity: f32,
}

/// Everything needed to rebuild and compare one Earth frame.
#[derive(Debug, Clone, PartialEq)]
pub struct FrameDescriptor {
    pub viewport: [f64; 2],
    pub camera: DescriptorCamera,
    pub sim_time_unix_s: f64,
    pub cloud_cover: f32,
    pub daylight: f32,
    pub layers: [bool; 6],
    pub graticule_step_deg: f64,
    pub max_tile_level: u8,
    pub tile_grid: u32,
    pub patch_scale: f64,
    pub patches: Vec<DescriptorPatch>,
    /// Every texture bound to visible geometry in this frame.
    pub tiles: Vec<DescriptorTile>,
    /// Present for a spherical globe frame; `patches` is empty in that case.
    pub surface: Option<DescriptorSphere>,
    /// Per-level tile supply for a spherical surface.
    pub rings: Vec<DescriptorRing>,
    pub objects: Vec<DescriptorObject>,
    pub sky_top: [f64; 4],
    pub sky_bottom: [f64; 4],
    pub celestial: Vec<DescriptorCelestial>,
    pub clouds: Option<DescriptorClouds>,
}

pub(super) fn patch_to_json(patch: &DescriptorPatch) -> Json {
    Json::object(vec![
        ("key", tile_to_json(patch.key)),
        ("requested", tile_to_json(patch.requested)),
        ("bounds", Json::numbers(&patch.bounds)),
        (
            "uv_rect",
            match patch.uv_rect {
                Some(rect) => Json::numbers(&rect),
                None => Json::Null,
            },
        ),
        ("exact", Json::Bool(patch.exact)),
    ])
}

pub(super) fn tile_to_descriptor_json(tile: &DescriptorTile) -> Json {
    Json::object(vec![
        ("level", Json::number(tile.level as f64)),
        ("key", tile_to_json(tile.key)),
        ("source", tile_to_json(tile.source)),
        (
            "uv_rect",
            match tile.uv_rect {
                Some(rect) => Json::numbers(&rect),
                None => Json::Null,
            },
        ),
        ("exact", Json::Bool(tile.exact)),
    ])
}

pub(super) fn surface_to_json(surface: &DescriptorSphere) -> Json {
    Json::object(vec![
        ("kind", Json::string("sphere")),
        ("centre", Json::numbers(&surface.centre)),
        ("radius_m", Json::number(surface.radius_m)),
        (
            "segments",
            Json::numbers(&[surface.segments[0] as f64, surface.segments[1] as f64]),
        ),
    ])
}

pub(super) fn ring_to_json(ring: &DescriptorRing) -> Json {
    Json::object(vec![
        ("level", Json::number(ring.level as f64)),
        ("subdiv", Json::number(ring.subdiv as f64)),
        (
            "tiles",
            Json::array(ring.tiles.iter().map(tile_to_descriptor_json).collect()),
        ),
    ])
}
