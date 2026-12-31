use crate::geodesy::{geodetic_to_ecef, TileKey};
use crate::scene::EarthScene;
use crate::tiles::TileSource;
use strata_render::scene3d::{Camera3D, CloudShell3D};

use super::{color_from_f64, DescriptorTile, FrameDescriptor};

/// Rebuilds a scene from a descriptor and checks the tile decisions round-trip.
pub fn replay(
    scene: &mut EarthScene,
    descriptor: &FrameDescriptor,
    source: &mut dyn TileSource,
) -> bool {
    let input = descriptor.earth_input();
    descriptor.populate_world(scene);
    scene.build(&input, source);
    descriptor.matches(scene)
}

/// Camera difference between a descriptor and the scene it is compared with.
///
/// The deltas are `scene - descriptor`. A near/far delta is the parity
/// measurement: the reference declares its own depth range, and the plugin's
/// policy may legitimately choose a different one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraDelta {
    /// Whether the scene carried a perspective camera.
    pub scene_camera_present: bool,
    pub near_m: f64,
    pub far_m: f64,
    pub fov_y_deg: f64,
    /// Scene eye minus the descriptor's resolved eye, relative to the focus.
    pub eye_m: [f64; 3],
}

impl Default for CameraDelta {
    fn default() -> Self {
        Self {
            scene_camera_present: false,
            near_m: 0.0,
            far_m: 0.0,
            fov_y_deg: 0.0,
            eye_m: [0.0; 3],
        }
    }
}

impl CameraDelta {
    /// Whether every compared field is within tolerance.
    pub fn matches(&self, tolerance: f64) -> bool {
        self.scene_camera_present
            && self.near_m.abs() <= tolerance
            && self.far_m.abs() <= tolerance
            && self.fov_y_deg.abs() <= tolerance
            && self.eye_m.iter().all(|delta| delta.abs() <= tolerance)
    }
}

/// How a reference patch matched the plugin's patch set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PatchMatch {
    /// Both sides use the same tile key.
    Key,
    /// Keys differ but the bounds overlap.
    Overlap,
    /// No plugin patch overlaps this reference patch.
    Uncovered,
    /// A plugin patch with no reference counterpart.
    Extra,
}

/// Difference for one reference patch, or one extra plugin patch.
#[derive(Debug, Clone, PartialEq)]
pub struct PatchDelta {
    /// The reference key, or the plugin key for an extra patch.
    pub key: TileKey,
    pub reference_key: Option<TileKey>,
    pub scene_key: Option<TileKey>,
    pub reference_requested: Option<TileKey>,
    pub scene_requested: Option<TileKey>,
    pub reference_bounds: Option<[f64; 4]>,
    pub scene_bounds: Option<[f64; 4]>,
    pub reference_uv_rect: Option<[f64; 4]>,
    pub scene_uv_rect: Option<[f64; 4]>,
    /// Per-component `scene - reference` UV delta, only for a key match.
    pub uv_delta: Option<[f64; 4]>,
    /// Bounds intersection as a fraction of the reference patch area.
    pub overlap_fraction: f64,
    /// `reference.level - scene.level`, zero for an extra patch.
    pub level_delta: i64,
    pub match_kind: PatchMatch,
}

impl PatchDelta {
    /// Whether both sides request the same tile.
    pub fn requested_mismatch(&self) -> bool {
        self.reference_requested != self.scene_requested
    }

    /// Whether a key-matched patch resolved imagery to a different UV sub-rect.
    pub fn uv_mismatch(&self) -> bool {
        match self.uv_delta {
            Some(delta) => delta.iter().any(|value| value.abs() > 1e-9),
            None => false,
        }
    }
}

/// Difference for one tile key in the supply list.
#[derive(Debug, Clone, PartialEq)]
pub struct TileDelta {
    pub key: TileKey,
    pub reference_source: Option<TileKey>,
    pub scene_source: Option<TileKey>,
    pub reference_uv_rect: Option<[f64; 4]>,
    pub scene_uv_rect: Option<[f64; 4]>,
    pub uv_delta: Option<[f64; 4]>,
}

/// Supply coverage of the reference tile list against the plugin's bound tiles.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TileSupply {
    pub matched: usize,
    pub reference_only: usize,
    pub plugin_only: usize,
    pub uv_mismatches: usize,
    pub tiles: Vec<TileDelta>,
}

/// Counts over a [`DescriptorDelta`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DeltaSummary {
    /// Number of reference patches (zero for a sphere frame).
    pub patches: usize,
    pub patches_key_matched: usize,
    pub patches_overlapping: usize,
    pub patches_uncovered: usize,
    pub patches_extra: usize,
    pub uv_mismatches: usize,
    pub requested_mismatches: usize,
    /// Largest absolute level difference among key and overlap matches.
    pub max_level_delta: i64,
    /// Smallest reference-patch overlap fraction; 1.0 when there are no patches.
    pub min_overlap_fraction: f64,
    pub camera_matches: bool,
}

/// Reporting form of a descriptor-versus-scene comparison.
///
/// Unlike [`replay`], this never fails: a reference descriptor may legitimately
/// resolve different tiles or UV rects, and that difference is the parity
/// measurement.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DescriptorDelta {
    pub patches: Vec<PatchDelta>,
    pub tiles: TileSupply,
    pub camera: CameraDelta,
    pub summary: DeltaSummary,
}

fn bounds_area(bounds: [f64; 4]) -> f64 {
    let width = (bounds[1] - bounds[0]).max(0.0);
    let height = (bounds[3] - bounds[2]).max(0.0);
    width * height
}

fn overlap_fraction(reference: [f64; 4], scene: [f64; 4]) -> f64 {
    let area = bounds_area(reference);
    if area <= 0.0 {
        return 0.0;
    }
    let lon = (reference[1].min(scene[1]) - reference[0].max(scene[0])).max(0.0);
    let lat = (reference[3].min(scene[3]) - reference[2].max(scene[2])).max(0.0);
    (lon * lat / area).clamp(0.0, 1.0)
}

fn uv_delta(reference: Option<[f64; 4]>, scene: Option<[f64; 4]>) -> Option<[f64; 4]> {
    match (reference, scene) {
        (Some(a), Some(b)) => Some([b[0] - a[0], b[1] - a[1], b[2] - a[2], b[3] - a[3]]),
        _ => None,
    }
}

fn patch_bounds(patch: &crate::scene::PatchFrame) -> [f64; 4] {
    [
        patch.bounds.lon0,
        patch.bounds.lon1,
        patch.bounds.lat0,
        patch.bounds.lat1,
    ]
}

fn scene_tiles(scene: &EarthScene) -> Vec<DescriptorTile> {
    let resolved = scene.tile_resolutions();
    scene
        .patches()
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
        .collect()
}

fn compare_patches(descriptor: &FrameDescriptor, scene: &EarthScene) -> Vec<PatchDelta> {
    let scene_patches = scene.patches();
    let mut used = vec![false; scene_patches.len()];
    let mut patches = Vec::with_capacity(descriptor.patches.len() + scene_patches.len());

    for expected in &descriptor.patches {
        let mut exact = None;
        let mut best: Option<(usize, f64)> = None;
        for (index, actual) in scene_patches.iter().enumerate() {
            if used[index] {
                continue;
            }
            if actual.key == expected.key {
                exact = Some(index);
                break;
            }
            let fraction = overlap_fraction(expected.bounds, patch_bounds(actual));
            if fraction > 0.0 && best.map(|(_, f)| fraction > f).unwrap_or(true) {
                best = Some((index, fraction));
            }
        }
        if let Some(index) = exact {
            used[index] = true;
            let actual = &scene_patches[index];
            let scene_uv = scene_tiles(scene)
                .into_iter()
                .find(|tile| tile.key == actual.key)
                .and_then(|tile| tile.uv_rect);
            patches.push(PatchDelta {
                key: expected.key,
                reference_key: Some(expected.key),
                scene_key: Some(actual.key),
                reference_requested: Some(expected.requested),
                scene_requested: Some(actual.requested),
                reference_bounds: Some(expected.bounds),
                scene_bounds: Some(patch_bounds(actual)),
                reference_uv_rect: expected.uv_rect,
                scene_uv_rect: scene_uv,
                uv_delta: uv_delta(expected.uv_rect, scene_uv),
                overlap_fraction: 1.0,
                level_delta: 0,
                match_kind: PatchMatch::Key,
            });
        } else if let Some((index, fraction)) = best {
            used[index] = true;
            let actual = &scene_patches[index];
            patches.push(PatchDelta {
                key: expected.key,
                reference_key: Some(expected.key),
                scene_key: Some(actual.key),
                reference_requested: Some(expected.requested),
                scene_requested: Some(actual.requested),
                reference_bounds: Some(expected.bounds),
                scene_bounds: Some(patch_bounds(actual)),
                reference_uv_rect: expected.uv_rect,
                scene_uv_rect: scene_tiles(scene)
                    .into_iter()
                    .find(|tile| tile.key == actual.key)
                    .and_then(|tile| tile.uv_rect),
                uv_delta: None,
                overlap_fraction: fraction,
                level_delta: expected.key.level as i64 - actual.key.level as i64,
                match_kind: PatchMatch::Overlap,
            });
        } else {
            patches.push(PatchDelta {
                key: expected.key,
                reference_key: Some(expected.key),
                scene_key: None,
                reference_requested: Some(expected.requested),
                scene_requested: None,
                reference_bounds: Some(expected.bounds),
                scene_bounds: None,
                reference_uv_rect: expected.uv_rect,
                scene_uv_rect: None,
                uv_delta: None,
                overlap_fraction: 0.0,
                level_delta: 0,
                match_kind: PatchMatch::Uncovered,
            });
        }
    }

    for (index, actual) in scene_patches.iter().enumerate() {
        if used[index] {
            continue;
        }
        patches.push(PatchDelta {
            key: actual.key,
            reference_key: None,
            scene_key: Some(actual.key),
            reference_requested: None,
            scene_requested: Some(actual.requested),
            reference_bounds: None,
            scene_bounds: Some(patch_bounds(actual)),
            reference_uv_rect: None,
            scene_uv_rect: scene_tiles(scene)
                .into_iter()
                .find(|tile| tile.key == actual.key)
                .and_then(|tile| tile.uv_rect),
            uv_delta: None,
            overlap_fraction: 0.0,
            level_delta: 0,
            match_kind: PatchMatch::Extra,
        });
    }
    patches
}

fn compare_camera(descriptor: &FrameDescriptor, scene: &EarthScene) -> CameraDelta {
    let input = descriptor.earth_input();
    let origin = geodetic_to_ecef(input.camera.focus);
    let placement = input.camera.placement();
    let descriptor_eye = placement.eye.sub(origin);
    let mut camera = CameraDelta {
        scene_camera_present: false,
        near_m: descriptor.camera.near_m,
        far_m: descriptor.camera.far_m,
        fov_y_deg: descriptor.camera.fov_y_deg,
        eye_m: [descriptor_eye.x, descriptor_eye.y, descriptor_eye.z],
    };
    if let Camera3D::Perspective {
        fov_horizontal_deg,
        near,
        far,
        position,
        ..
    } = scene.internal_scene().camera
    {
        let aspect = descriptor.viewport[0] / descriptor.viewport[1].max(1.0);
        camera.scene_camera_present = true;
        camera.near_m = near as f64 - descriptor.camera.near_m;
        camera.far_m = far as f64 - descriptor.camera.far_m;
        camera.fov_y_deg = crate::scene::vertical_fov_deg(fov_horizontal_deg as f64, aspect)
            - descriptor.camera.fov_y_deg;
        camera.eye_m = [
            position[0] as f64 - descriptor_eye.x,
            position[1] as f64 - descriptor_eye.y,
            position[2] as f64 - descriptor_eye.z,
        ];
    }
    camera
}

fn compare_tile_supply(descriptor: &FrameDescriptor, scene: &EarthScene) -> TileSupply {
    let mut tiles = TileSupply::default();
    let plugin_tiles = scene_tiles(scene);
    let mut tile_used = vec![false; plugin_tiles.len()];
    for reference in &descriptor.tiles {
        let index = plugin_tiles
            .iter()
            .enumerate()
            .position(|(index, tile)| !tile_used[index] && tile.key == reference.key);
        match index {
            Some(index) => {
                tile_used[index] = true;
                let plugin = &plugin_tiles[index];
                let delta = uv_delta(reference.uv_rect, plugin.uv_rect);
                if delta
                    .map(|delta| delta.iter().any(|value| value.abs() > 1e-9))
                    .unwrap_or(false)
                {
                    tiles.uv_mismatches += 1;
                }
                tiles.matched += 1;
                tiles.tiles.push(TileDelta {
                    key: reference.key,
                    reference_source: Some(reference.source),
                    scene_source: Some(plugin.source),
                    reference_uv_rect: reference.uv_rect,
                    scene_uv_rect: plugin.uv_rect,
                    uv_delta: delta,
                });
            }
            None => {
                tiles.reference_only += 1;
                tiles.tiles.push(TileDelta {
                    key: reference.key,
                    reference_source: Some(reference.source),
                    scene_source: None,
                    reference_uv_rect: reference.uv_rect,
                    scene_uv_rect: None,
                    uv_delta: None,
                });
            }
        }
    }
    for (index, plugin) in plugin_tiles.iter().enumerate() {
        if tile_used[index] {
            continue;
        }
        tiles.plugin_only += 1;
        tiles.tiles.push(TileDelta {
            key: plugin.key,
            reference_source: None,
            scene_source: Some(plugin.source),
            reference_uv_rect: None,
            scene_uv_rect: plugin.uv_rect,
            uv_delta: None,
        });
    }
    tiles
}

/// Compares a descriptor against a built scene without failing.
///
/// Patches match by key first, then by bounds overlap; a one-level difference
/// reads as a full-overlap match with a level delta, not a missing patch.
/// `replay` stays strict for tamper detection.
pub fn compare(descriptor: &FrameDescriptor, scene: &EarthScene) -> DescriptorDelta {
    let patches = compare_patches(descriptor, scene);
    let camera = compare_camera(descriptor, scene);
    let tiles = compare_tile_supply(descriptor, scene);

    let reference_patches: Vec<&PatchDelta> = patches
        .iter()
        .filter(|patch| patch.reference_key.is_some())
        .collect();
    let summary = DeltaSummary {
        patches: reference_patches.len(),
        patches_key_matched: patches
            .iter()
            .filter(|patch| patch.match_kind == PatchMatch::Key)
            .count(),
        patches_overlapping: patches
            .iter()
            .filter(|patch| patch.match_kind == PatchMatch::Overlap)
            .count(),
        patches_uncovered: patches
            .iter()
            .filter(|patch| patch.match_kind == PatchMatch::Uncovered)
            .count(),
        patches_extra: patches
            .iter()
            .filter(|patch| patch.match_kind == PatchMatch::Extra)
            .count(),
        uv_mismatches: patches.iter().filter(|patch| patch.uv_mismatch()).count(),
        requested_mismatches: patches
            .iter()
            .filter(|patch| patch.reference_key.is_some() && patch.requested_mismatch())
            .count(),
        max_level_delta: reference_patches
            .iter()
            .map(|patch| patch.level_delta.abs())
            .max()
            .unwrap_or(0),
        min_overlap_fraction: reference_patches
            .iter()
            .map(|patch| patch.overlap_fraction)
            .fold(1.0f64, f64::min),
        camera_matches: camera.matches(0.1),
    };

    DescriptorDelta {
        patches,
        tiles,
        camera,
        summary,
    }
}

/// Rebuilds the `Scene3D` declarations that come only from the descriptor.
///
/// Used by the descriptor test suite to prove the sky, celestial, and cloud
/// declarations survive a JSON round-trip, independently of a tile source.
pub fn declared_clouds(descriptor: &FrameDescriptor) -> Option<CloudShell3D> {
    descriptor.clouds.as_ref().map(|cloud| CloudShell3D {
        centre: cloud.centre,
        radius: cloud.radius,
        color: color_from_f64(cloud.color),
        coverage: cloud.coverage,
        opacity: cloud.opacity,
    })
}
