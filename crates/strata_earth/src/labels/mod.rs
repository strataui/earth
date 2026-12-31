//! Hierarchical Google Earth-style geographic labels, highway route shields,
//! light-green mountain peak markers, smooth zoom-range fade transitions,
//! horizon occlusion, and screen-space collision decluttering.
//!
//! Combines a built-in global public-domain gazetteer (oceans, continents,
//! countries, regions/states, cities, mountain peaks, parks, and major highway
//! shields) with optional non-blocking background OpenStreetMap Overpass queries
//! when zooming into any local region (< 150 km).

mod builtin;
mod builtin_cities;
mod builtin_features;
mod builtin_world;
mod live;
mod projection;

pub use builtin::builtin_world_labels;
pub use live::{parse_overpass_labels_json, LiveMapLabelStore};
pub use projection::{project_earth_labels, EarthScreenProjector};

/// Semantic category determining label color, typography, badge, and priority.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EarthLabelKind {
    Continent,
    Ocean,
    Country,
    Region,
    City,
    Mountain,
    Park,
    Highway,
}

/// Visual icon glyph optionally drawn alongside a geographic label.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EarthLabelIcon {
    None,
    CityDot,
    /// Rendered as a mountain silhouette on the right side of light-green mountain labels.
    MountainRight,
    ParkLeafRight,
    HighwayShield,
}

/// Geographic feature candidate in WGS84 coordinates with altitude visibility window.
#[derive(Debug, Clone, PartialEq)]
pub struct EarthMapLabel {
    pub id: u64,
    pub text: String,
    pub subtitle: Option<String>,
    pub kind: EarthLabelKind,
    pub lat_deg: f64,
    pub lon_deg: f64,
    pub elevation_m: f64,
    pub min_alt_m: f64,
    pub max_alt_m: f64,
    pub priority: u16,
}

/// Screen-space projected & collision-culled label ready for crisp UI overlay rendering.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectedEarthLabel {
    pub id: u64,
    pub text: String,
    pub subtitle: Option<String>,
    pub kind: EarthLabelKind,
    pub icon: EarthLabelIcon,
    pub screen_x: f32,
    pub screen_y: f32,
    pub alpha: f32,
    /// RGB `[0..=255]` text / badge accent color matching Google Earth categories.
    pub rgb: [u8; 3],
    pub font_px: f32,
}

#[inline]
fn smoothstep_f64(edge0: f64, edge1: f64, x: f64) -> f64 {
    if (edge1 - edge0).abs() < 1e-9 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn label_id_hash(kind: EarthLabelKind, text: &str, lat: f64, lon: f64) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ (kind as u64);
    for b in text.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h ^= (lat * 100.0).round() as i64 as u64;
    h = h.wrapping_mul(0x100_0000_01b3);
    h ^= (lon * 100.0).round() as i64 as u64;
    h.wrapping_mul(0x100_0000_01b3)
}

#[inline]
pub fn label_style(kind: EarthLabelKind) -> ([u8; 3], EarthLabelIcon, f32) {
    match kind {
        EarthLabelKind::Continent => ([232, 239, 248], EarthLabelIcon::None, 12.5),
        EarthLabelKind::Ocean => ([136, 182, 224], EarthLabelIcon::None, 11.5),
        EarthLabelKind::Country => ([224, 232, 244], EarthLabelIcon::None, 12.0),
        EarthLabelKind::Region => ([188, 203, 222], EarthLabelIcon::None, 11.0),
        EarthLabelKind::City => ([248, 250, 252], EarthLabelIcon::CityDot, 11.5),
        // Light green with mountain peak symbol on the right, matching Google Earth landmarks
        EarthLabelKind::Mountain => ([142, 234, 156], EarthLabelIcon::MountainRight, 11.0),
        EarthLabelKind::Park => ([122, 224, 146], EarthLabelIcon::ParkLeafRight, 10.5),
        EarthLabelKind::Highway => ([240, 253, 244], EarthLabelIcon::HighwayShield, 10.5),
    }
}
