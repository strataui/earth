use super::codec::template_requires_api_key;
use super::network::DEFAULT_NASA_BLACK_MARBLE_URL;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElevationEncoding {
    RawF32,
    TerrainRgb,
    Terrarium,
}

#[inline]
fn fnv1a_64_str(acc: &mut u64, s: &str) {
    for &b in s.as_bytes() {
        *acc ^= b as u64;
        *acc = acc.wrapping_mul(0x100_0000_01b3);
    }
    *acc ^= 0xff;
    *acc = acc.wrapping_mul(0x100_0000_01b3);
}

#[inline]
fn sanitize_slug(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(32));
    for ch in raw.chars() {
        if out.len() >= 32 {
            break;
        }
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            out.push(ch.to_ascii_lowercase());
        } else if !out.ends_with('_') {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        "custom".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Configured elevation DEM source paired with a [`TileProviderConfig`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TileElevationPreset {
    /// No elevation heightmap streaming.
    None,
    /// Public-domain AWS / Mapzen Terrarium elevation PNGs (`z=0..=15`).
    AwsTerrarium,
    /// Mapbox Terrain-RGB elevation tiles (`z=0..=15`, uses `{api_key}`).
    MapboxTerrainRgb,
    /// Custom XYZ / WMTS elevation endpoint.
    Custom {
        template: String,
        encoding: ElevationEncoding,
        max_level: u8,
    },
}

impl Default for TileElevationPreset {
    fn default() -> Self {
        Self::AwsTerrarium
    }
}

impl TileElevationPreset {
    pub(super) fn resolve(&self) -> Option<(String, ElevationEncoding, u8)> {
        match self {
            Self::None => None,
            Self::AwsTerrarium => Some((
                "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
                    .to_string(),
                ElevationEncoding::Terrarium,
                15,
            )),
            Self::MapboxTerrainRgb => Some((
                "https://api.mapbox.com/v4/mapbox.terrain-rgb/{z}/{x}/{y}.pngraw?access_token={api_key}"
                    .to_string(),
                ElevationEncoding::TerrainRgb,
                15,
            )),
            Self::Custom {
                template,
                encoding,
                max_level,
            } => Some((template.clone(), *encoding, *max_level)),
        }
    }
}

/// Built-in world imagery & map tile API presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TileProviderPreset {
    /// Esri ArcGIS World Imagery satellite mosaic (`z=0..=18`).
    #[default]
    ArcGisWorldImagery,
    /// Esri ArcGIS World Topographic map (`z=0..=18`).
    ArcGisWorldTopo,
    /// Esri ArcGIS World Street map (`z=0..=18`).
    ArcGisWorldStreet,
    /// Standard OpenStreetMap Slippy XYZ tiles (`z=0..=19`).
    OpenStreetMap,
    /// OpenTopoMap topographic contour tiles (`z=0..=17`).
    OpenTopoMap,
    /// Carto Voyager light street/terrain style (`z=0..=19`).
    CartoVoyager,
    /// Carto Dark Matter dark basemap (`z=0..=19`).
    CartoDarkMatter,
    /// Google Maps Satellite imagery (`z=0..=19`).
    GoogleSatellite,
    /// Google Maps Hybrid satellite + roads (`z=0..=19`).
    GoogleHybrid,
    /// Google Maps standard roadmap (`z=0..=19`).
    GoogleRoadmap,
    /// Microsoft Bing Aerial Maps via `{quadkey}` (`z=0..=19`).
    BingAerial,
    /// EOX Sentinel-2 Cloudless 2024 single-sensor satellite mosaic (`z=0..=14`, keyless, CC-BY 4.0).
    EoxSentinel2Cloudless,
    /// Mapbox Satellite imagery (requires `api_key`, `z=0..=19`).
    MapboxSatellite,
    /// Mapbox Streets raster tiles (requires `api_key`, `z=0..=19`).
    MapboxStreets,
    /// MapTiler Satellite v2 color-balanced mosaic (requires `api_key`, `z=0..=19`).
    MapTilerSatellite,
}

impl TileProviderPreset {
    /// Stable filesystem-safe identifier used in pack filenames and CLI flags.
    pub const fn id(self) -> &'static str {
        match self {
            Self::ArcGisWorldImagery => "arcgis_world_imagery",
            Self::ArcGisWorldTopo => "arcgis_world_topo",
            Self::ArcGisWorldStreet => "arcgis_world_street",
            Self::OpenStreetMap => "osm",
            Self::OpenTopoMap => "opentopomap",
            Self::CartoVoyager => "carto_voyager",
            Self::CartoDarkMatter => "carto_dark",
            Self::GoogleSatellite => "google_satellite",
            Self::GoogleHybrid => "google_hybrid",
            Self::GoogleRoadmap => "google_roadmap",
            Self::BingAerial => "bing_aerial",
            Self::EoxSentinel2Cloudless => "eox_sentinel2",
            Self::MapboxSatellite => "mapbox_satellite",
            Self::MapboxStreets => "mapbox_streets",
            Self::MapTilerSatellite => "maptiler_satellite",
        }
    }

    /// Human-readable short display name for UI switchers.
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::ArcGisWorldImagery => "ArcGIS Sat",
            Self::ArcGisWorldTopo => "Esri Topo",
            Self::ArcGisWorldStreet => "Esri Street",
            Self::OpenStreetMap => "OSM Street",
            Self::OpenTopoMap => "OpenTopo",
            Self::CartoVoyager => "Voyager",
            Self::CartoDarkMatter => "Dark Map",
            Self::GoogleSatellite => "Google Sat",
            Self::GoogleHybrid => "Google Hybrid",
            Self::GoogleRoadmap => "Google Road",
            Self::BingAerial => "Bing Aerial",
            Self::EoxSentinel2Cloudless => "Sentinel-2",
            Self::MapboxSatellite => "Mapbox Sat",
            Self::MapboxStreets => "Mapbox Road",
            Self::MapTilerSatellite => "MapTiler Sat",
        }
    }

    /// Returns `true` when this preset requires a user-supplied API key / access token.
    pub const fn requires_api_key(self) -> bool {
        matches!(
            self,
            Self::MapboxSatellite | Self::MapboxStreets | Self::MapTilerSatellite
        )
    }

    /// Helpful placeholder hint for UI API key input fields.
    pub const fn api_key_placeholder(self) -> &'static str {
        match self {
            Self::MapboxSatellite | Self::MapboxStreets => "Mapbox token (pk....)",
            Self::MapTilerSatellite => "MapTiler API key",
            _ => "API key",
        }
    }

    /// Standard pre-baked `z=0..=4` pack filename matching this preset.
    pub fn pack_filename(self) -> String {
        format!("base_world_map_{}.pack", self.id())
    }

    /// Parses a preset from CLI / config string aliases (case-insensitive).
    pub fn from_id(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "arcgis_world_imagery" | "arcgis" | "satellite" | "esri_imagery" | "world_imagery" => {
                Some(Self::ArcGisWorldImagery)
            }
            "arcgis_world_topo" | "esri_topo" | "topo" | "world_topo" => {
                Some(Self::ArcGisWorldTopo)
            }
            "arcgis_world_street" | "esri_street" | "world_street" => Some(Self::ArcGisWorldStreet),
            "osm" | "openstreetmap" | "street" => Some(Self::OpenStreetMap),
            "opentopomap" | "otm" => Some(Self::OpenTopoMap),
            "carto_voyager" | "voyager" => Some(Self::CartoVoyager),
            "carto_dark" | "dark" | "dark_matter" => Some(Self::CartoDarkMatter),
            "google_satellite" | "google_sat" | "google" => Some(Self::GoogleSatellite),
            "google_hybrid" => Some(Self::GoogleHybrid),
            "google_roadmap" | "google_road" => Some(Self::GoogleRoadmap),
            "bing_aerial" | "bing" => Some(Self::BingAerial),
            "eox_sentinel2" | "sentinel2" | "sentinel-2" | "s2cloudless" | "eox" => {
                Some(Self::EoxSentinel2Cloudless)
            }
            "mapbox_satellite" | "mapbox" => Some(Self::MapboxSatellite),
            "mapbox_streets" | "mapbox_road" => Some(Self::MapboxStreets),
            "maptiler_satellite" | "maptiler" | "maptiler_sat" => Some(Self::MapTilerSatellite),
            _ => None,
        }
    }

    /// Ordered list of public keyless presets usable without an external API token.
    pub const fn public_presets() -> &'static [Self] {
        &[
            Self::ArcGisWorldImagery,
            Self::GoogleSatellite,
            Self::GoogleHybrid,
            Self::BingAerial,
            Self::EoxSentinel2Cloudless,
            Self::OpenStreetMap,
            Self::ArcGisWorldTopo,
            Self::ArcGisWorldStreet,
            Self::OpenTopoMap,
            Self::CartoVoyager,
            Self::CartoDarkMatter,
            Self::GoogleRoadmap,
        ]
    }

    /// Ordered list of all built-in presets, including API-key providers.
    pub const fn all_presets() -> &'static [Self] {
        &[
            Self::ArcGisWorldImagery,
            Self::GoogleSatellite,
            Self::GoogleHybrid,
            Self::BingAerial,
            Self::EoxSentinel2Cloudless,
            Self::MapboxSatellite,
            Self::MapboxStreets,
            Self::MapTilerSatellite,
            Self::OpenStreetMap,
            Self::ArcGisWorldTopo,
            Self::ArcGisWorldStreet,
            Self::OpenTopoMap,
            Self::CartoVoyager,
            Self::CartoDarkMatter,
            Self::GoogleRoadmap,
        ]
    }

    /// Cycles to the next public keyless preset.
    pub fn next_public(self) -> Self {
        let list = Self::public_presets();
        let idx = list.iter().position(|&p| p == self).unwrap_or(0);
        list[(idx + 1) % list.len()]
    }

    /// Converts this preset into a full [`TileProviderConfig`].
    pub fn to_config(self) -> TileProviderConfig {
        TileProviderConfig::preset(self)
    }
}

/// Complete configuration for an imagery/elevation/night tile API endpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TileProviderConfig {
    pub id: String,
    pub display_name: String,
    pub imagery_url_template: String,
    pub subdomains: Vec<String>,
    pub max_imagery_level: u8,
    pub api_key: Option<String>,
    pub headers: Vec<(String, String)>,
    pub elevation: TileElevationPreset,
    pub night_lights_url_template: Option<String>,
    pub night_lights_max_level: u8,
    pub base_pack_id: Option<String>,
}

impl Default for TileProviderConfig {
    fn default() -> Self {
        Self::preset(TileProviderPreset::ArcGisWorldImagery)
    }
}

impl TileProviderConfig {
    /// Builds a configuration from a built-in [`TileProviderPreset`].
    pub fn preset(preset: TileProviderPreset) -> Self {
        let (tpl, subs, max_z, night) = match preset {
            TileProviderPreset::ArcGisWorldImagery => (
                "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                &[][..],
                18,
                Some(DEFAULT_NASA_BLACK_MARBLE_URL.to_string()),
            ),
            TileProviderPreset::ArcGisWorldTopo => (
                "https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}",
                &[][..],
                18,
                None,
            ),
            TileProviderPreset::ArcGisWorldStreet => (
                "https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
                &[][..],
                18,
                None,
            ),
            TileProviderPreset::OpenStreetMap => (
                "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
                &[][..],
                19,
                None,
            ),
            TileProviderPreset::OpenTopoMap => (
                "https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png",
                &["a", "b", "c"][..],
                17,
                None,
            ),
            TileProviderPreset::CartoVoyager => (
                "https://{s}.basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}.png",
                &["a", "b", "c", "d"][..],
                19,
                None,
            ),
            TileProviderPreset::CartoDarkMatter => (
                "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}.png",
                &["a", "b", "c", "d"][..],
                19,
                None,
            ),
            TileProviderPreset::GoogleSatellite => (
                "https://mt{s}.google.com/vt/lyrs=s&x={x}&y={y}&z={z}",
                &["0", "1", "2", "3"][..],
                19,
                Some(DEFAULT_NASA_BLACK_MARBLE_URL.to_string()),
            ),
            TileProviderPreset::GoogleHybrid => (
                "https://mt{s}.google.com/vt/lyrs=y&x={x}&y={y}&z={z}",
                &["0", "1", "2", "3"][..],
                19,
                None,
            ),
            TileProviderPreset::GoogleRoadmap => (
                "https://mt{s}.google.com/vt/lyrs=m&x={x}&y={y}&z={z}",
                &["0", "1", "2", "3"][..],
                19,
                None,
            ),
            TileProviderPreset::BingAerial => (
                "https://ecn.t{s}.tiles.virtualearth.net/tiles/a{quadkey}.jpeg?g=1",
                &["0", "1", "2", "3"][..],
                19,
                Some(DEFAULT_NASA_BLACK_MARBLE_URL.to_string()),
            ),
            TileProviderPreset::EoxSentinel2Cloudless => (
                "https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2024_3857/default/GoogleMapsCompatible/{z}/{y}/{x}.jpg",
                &[][..],
                14,
                Some(DEFAULT_NASA_BLACK_MARBLE_URL.to_string()),
            ),
            TileProviderPreset::MapboxSatellite => (
                "https://api.mapbox.com/v4/mapbox.satellite/{z}/{x}/{y}@2x.png?access_token={api_key}",
                &[][..],
                19,
                Some(DEFAULT_NASA_BLACK_MARBLE_URL.to_string()),
            ),
            TileProviderPreset::MapboxStreets => (
                "https://api.mapbox.com/styles/v1/mapbox/streets-v12/tiles/{z}/{x}/{y}?access_token={api_key}",
                &[][..],
                19,
                None,
            ),
            TileProviderPreset::MapTilerSatellite => (
                "https://api.maptiler.com/tiles/satellite-v2/{z}/{x}/{y}.jpg?key={api_key}",
                &[][..],
                19,
                Some(DEFAULT_NASA_BLACK_MARBLE_URL.to_string()),
            ),
        };
        Self {
            id: preset.id().to_string(),
            display_name: preset.display_name().to_string(),
            imagery_url_template: tpl.to_string(),
            subdomains: subs.iter().map(|s| (*s).to_string()).collect(),
            max_imagery_level: max_z,
            api_key: None,
            headers: Vec::new(),
            elevation: TileElevationPreset::AwsTerrarium,
            night_lights_url_template: night,
            night_lights_max_level: 8,
            base_pack_id: Some(preset.id().to_string()),
        }
    }

    /// Creates a custom provider configuration targeting any Slippy XYZ, TMS (`{-y}`),
    /// WMTS, or QuadKey (`{quadkey}`) URL template.
    pub fn custom(id: impl Into<String>, imagery_url_template: impl Into<String>) -> Self {
        let id_str = id.into();
        let slug = sanitize_slug(&id_str);
        Self {
            id: slug,
            display_name: id_str,
            imagery_url_template: imagery_url_template.into(),
            subdomains: vec!["a".to_string(), "b".to_string(), "c".to_string()],
            max_imagery_level: 19,
            api_key: None,
            headers: Vec::new(),
            elevation: TileElevationPreset::None,
            night_lights_url_template: None,
            night_lights_max_level: 8,
            base_pack_id: None,
        }
    }

    pub fn with_display_name(mut self, name: impl Into<String>) -> Self {
        self.display_name = name.into();
        self
    }

    pub fn with_api_key(mut self, key: impl Into<String>) -> Self {
        let raw = key.into();
        let trimmed = raw.trim();
        self.api_key = if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        };
        self
    }

    /// Returns `true` when the imagery URL template expects an API key / token placeholder.
    pub fn requires_api_key(&self) -> bool {
        template_requires_api_key(&self.imagery_url_template)
    }

    /// Returns `true` when a non-empty API key is configured.
    pub fn has_api_key(&self) -> bool {
        self.api_key
            .as_deref()
            .map(str::trim)
            .is_some_and(|k| !k.is_empty())
    }

    pub fn with_header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.push((name.into(), value.into()));
        self
    }

    pub fn with_headers<K, V>(mut self, headers: impl IntoIterator<Item = (K, V)>) -> Self
    where
        K: Into<String>,
        V: Into<String>,
    {
        self.headers = headers
            .into_iter()
            .map(|(k, v)| (k.into(), v.into()))
            .collect();
        self
    }

    pub fn with_subdomains(mut self, subdomains: &[&str]) -> Self {
        self.subdomains = subdomains.iter().map(|s| (*s).to_string()).collect();
        self
    }

    pub fn with_max_imagery_level(mut self, max_level: u8) -> Self {
        self.max_imagery_level = max_level;
        self
    }

    pub fn with_elevation(mut self, elevation: TileElevationPreset) -> Self {
        self.elevation = elevation;
        self
    }

    pub fn with_terrarium_elevation(mut self) -> Self {
        self.elevation = TileElevationPreset::AwsTerrarium;
        self
    }

    pub fn with_mapbox_elevation(mut self, token: impl Into<String>) -> Self {
        self.api_key = Some(token.into());
        self.elevation = TileElevationPreset::MapboxTerrainRgb;
        self
    }

    pub fn with_nasa_black_marble(mut self) -> Self {
        self.night_lights_url_template = Some(DEFAULT_NASA_BLACK_MARBLE_URL.to_string());
        self.night_lights_max_level = 8;
        self
    }

    pub fn with_base_pack_id(mut self, pack_id: Option<impl Into<String>>) -> Self {
        self.base_pack_id = pack_id.map(Into::into);
        self
    }

    /// Computes a collision-free cache namespace directory name keyed by provider ID + template + API key hash.
    pub fn imagery_cache_namespace(&self) -> String {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        fnv1a_64_str(&mut h, &self.id);
        fnv1a_64_str(&mut h, &self.imagery_url_template);
        if let Some(ref key) = self.api_key {
            fnv1a_64_str(&mut h, key);
        }
        format!("{}_{:016x}", sanitize_slug(&self.id), h)
    }

    /// Computes a stable cache namespace for the active elevation source, or `None` when disabled.
    pub fn elevation_cache_namespace(&self) -> Option<String> {
        let (tpl, enc, max_z) = self.elevation.resolve()?;
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        fnv1a_64_str(&mut h, &tpl);
        let enc_tag = match enc {
            ElevationEncoding::RawF32 => "raw",
            ElevationEncoding::TerrainRgb => "trgb",
            ElevationEncoding::Terrarium => "terrarium",
        };
        fnv1a_64_str(&mut h, enc_tag);
        h ^= max_z as u64;
        if let Some(ref key) = self.api_key {
            fnv1a_64_str(&mut h, key);
        }
        Some(format!("{enc_tag}_{h:016x}"))
    }

    /// Computes a stable cache namespace for the night lights layer.
    pub fn night_cache_namespace(&self) -> Option<String> {
        let tpl = self.night_lights_url_template.as_deref()?;
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        fnv1a_64_str(&mut h, tpl);
        Some(format!("night_{h:016x}"))
    }
}
