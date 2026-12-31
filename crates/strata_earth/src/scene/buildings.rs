use strata_render::camera64::DVec3;
use strata_render::terrain3d::MeshBuilder;

use crate::geodesy::{geodetic_to_ecef, Geodetic, PatchBounds, TileKey};

use super::patch::uv_in_tile;

/// One real-world building footprint, anchored at its centre.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BuildingFootprint {
    pub lat: f64,
    pub lon: f64,
    /// Footprint extent in metres as `(east-west, north-south)`.
    pub size_m: (f32, f32),
    /// Roof height above the terrain in metres.
    pub height_m: f32,
}

impl BuildingFootprint {
    pub fn new(lat: f64, lon: f64, size_m: (f32, f32), height_m: f32) -> Self {
        Self {
            lat,
            lon,
            size_m,
            height_m,
        }
    }
}

/// Supplies building footprints for a terrain patch.
///
/// The scene never invents buildings: with no source registered, or with
/// `layers.buildings` off, no building geometry is produced.
pub trait BuildingSource: std::fmt::Debug {
    fn buildings(&mut self, key: TileKey, bounds: PatchBounds) -> Vec<BuildingFootprint>;
}

/// In-memory [`BuildingSource`] that returns every stored footprint whose
/// centre lies inside the requested patch.
#[derive(Debug, Clone, Default)]
pub struct MemoryBuildingSource {
    footprints: Vec<BuildingFootprint>,
}

impl MemoryBuildingSource {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, footprint: BuildingFootprint) -> &mut Self {
        self.footprints.push(footprint);
        self
    }

    pub fn len(&self) -> usize {
        self.footprints.len()
    }

    pub fn is_empty(&self) -> bool {
        self.footprints.is_empty()
    }
}

impl BuildingSource for MemoryBuildingSource {
    fn buildings(&mut self, _key: TileKey, bounds: PatchBounds) -> Vec<BuildingFootprint> {
        let (lat_lo, lat_hi) = (bounds.lat0.min(bounds.lat1), bounds.lat0.max(bounds.lat1));
        let (lon_lo, lon_hi) = (bounds.lon0.min(bounds.lon1), bounds.lon0.max(bounds.lon1));
        self.footprints
            .iter()
            .copied()
            .filter(|f| f.lat >= lat_lo && f.lat < lat_hi && f.lon >= lon_lo && f.lon < lon_hi)
            .collect()
    }
}

/// Asynchronous non-blocking [`BuildingSource`] streaming real-world 3D building footprints
/// from OpenStreetMap Overpass JSON endpoints (with pluggable [`crate::tiles::HttpTransport`]).
pub struct NetworkBuildingSource {
    endpoint_url: String,
    min_fetch_level: u8,
    transport: std::sync::Arc<dyn crate::tiles::HttpTransport>,
    cache: std::collections::HashMap<TileKey, Vec<BuildingFootprint>>,
    pending: std::sync::Arc<std::sync::Mutex<std::collections::HashSet<TileKey>>>,
    results_rx: std::sync::mpsc::Receiver<(TileKey, Vec<BuildingFootprint>)>,
    task_tx: std::sync::mpsc::Sender<(TileKey, PatchBounds, String)>,
}

impl std::fmt::Debug for NetworkBuildingSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NetworkBuildingSource")
            .field("endpoint_url", &self.endpoint_url)
            .field("min_fetch_level", &self.min_fetch_level)
            .field("cached_tiles", &self.cache.len())
            .finish()
    }
}

impl Default for NetworkBuildingSource {
    fn default() -> Self {
        Self::overpass()
    }
}

impl NetworkBuildingSource {
    /// Creates a building streamer querying the public OpenStreetMap Overpass API.
    pub fn overpass() -> Self {
        Self::with_endpoint(
            "https://overpass-api.de/api/interpreter",
            std::sync::Arc::new(crate::tiles::StandardHttpTransport::new()),
        )
    }

    /// Creates a building streamer targeting a custom Overpass-compatible endpoint and transport.
    pub fn with_endpoint(
        endpoint_url: impl Into<String>,
        transport: std::sync::Arc<dyn crate::tiles::HttpTransport>,
    ) -> Self {
        let (task_tx, task_rx) = std::sync::mpsc::channel::<(TileKey, PatchBounds, String)>();
        let (results_tx, results_rx) =
            std::sync::mpsc::channel::<(TileKey, Vec<BuildingFootprint>)>();
        let worker_transport = std::sync::Arc::clone(&transport);
        std::thread::Builder::new()
            .name("strata-building-fetcher".to_string())
            .spawn(move || {
                while let Ok((key, bounds, endpoint)) = task_rx.recv() {
                    let buildings =
                        Self::fetch_for_bounds(worker_transport.as_ref(), &endpoint, bounds);
                    let _ = results_tx.send((key, buildings));
                }
            })
            .expect("failed to spawn strata-building-fetcher thread");

        Self {
            endpoint_url: endpoint_url.into(),
            min_fetch_level: 14,
            transport,
            cache: std::collections::HashMap::new(),
            pending: std::sync::Arc::new(std::sync::Mutex::new(std::collections::HashSet::new())),
            results_rx,
            task_tx,
        }
    }

    pub fn with_min_fetch_level(mut self, level: u8) -> Self {
        self.min_fetch_level = level;
        self
    }

    pub fn cached_tile_count(&self) -> usize {
        self.cache.len()
    }

    /// Synchronously fetches and caches building footprints for `key` / `bounds`.
    pub fn fetch_sync(&mut self, key: TileKey, bounds: PatchBounds) -> Vec<BuildingFootprint> {
        let list = Self::fetch_for_bounds(self.transport.as_ref(), &self.endpoint_url, bounds);
        self.cache.insert(key, list.clone());
        list
    }

    fn build_query_url(endpoint: &str, bounds: PatchBounds) -> String {
        let s = bounds.lat0.min(bounds.lat1);
        let n = bounds.lat0.max(bounds.lat1);
        let w = bounds.lon0.min(bounds.lon1);
        let e = bounds.lon0.max(bounds.lon1);
        let query = format!(
            "[out:json][timeout:10];(way[\"building\"]({s:.5},{w:.5},{n:.5},{e:.5}););out body;>;out skel qt;"
        );
        let mut encoded = String::with_capacity(query.len() * 2);
        for b in query.bytes() {
            match b {
                b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                    encoded.push(b as char);
                }
                _ => {
                    use std::fmt::Write;
                    let _ = write!(encoded, "%{b:02X}");
                }
            }
        }
        if endpoint.contains('?') {
            format!("{endpoint}&data={encoded}")
        } else {
            format!("{endpoint}?data={encoded}")
        }
    }

    fn fetch_for_bounds(
        transport: &dyn crate::tiles::HttpTransport,
        endpoint: &str,
        bounds: PatchBounds,
    ) -> Vec<BuildingFootprint> {
        let url = Self::build_query_url(endpoint, bounds);
        let Ok(bytes) = transport.fetch(&url) else {
            return Vec::new();
        };
        let Ok(text) = std::str::from_utf8(&bytes) else {
            return Vec::new();
        };
        parse_overpass_buildings(text)
    }

    fn poll_completed(&mut self) {
        while let Ok((key, buildings)) = self.results_rx.try_recv() {
            if let Ok(mut guard) = self.pending.lock() {
                guard.remove(&key);
            }
            if self.cache.len() > 256 {
                self.cache.clear();
            }
            self.cache.insert(key, buildings);
        }
    }
}

impl BuildingSource for NetworkBuildingSource {
    fn buildings(&mut self, key: TileKey, bounds: PatchBounds) -> Vec<BuildingFootprint> {
        self.poll_completed();
        if let Some(cached) = self.cache.get(&key) {
            return cached.clone();
        }
        if key.level < self.min_fetch_level {
            return Vec::new();
        }
        let mut enqueue = false;
        if let Ok(mut pending) = self.pending.lock() {
            if !pending.contains(&key) {
                pending.insert(key);
                enqueue = true;
            }
        }
        if enqueue {
            let _ = self.task_tx.send((key, bounds, self.endpoint_url.clone()));
        }
        Vec::new()
    }
}

/// Parses OpenStreetMap Overpass API JSON (`elements` array of nodes and building ways)
/// into extruded [`BuildingFootprint`] entries.
pub fn parse_overpass_buildings(json_text: &str) -> Vec<BuildingFootprint> {
    use crate::json::Json;
    let Ok(root) = Json::parse(json_text) else {
        return Vec::new();
    };
    let Json::Object(top) = root else {
        return Vec::new();
    };
    let Some(Json::Array(elements)) = top.iter().find(|(k, _)| k == "elements").map(|(_, v)| v)
    else {
        return Vec::new();
    };

    fn get_field<'a>(
        entries: &'a [(String, crate::json::Json)],
        key: &str,
    ) -> Option<&'a crate::json::Json> {
        entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }
    let as_f64 = |val: &Json| -> Option<f64> {
        match val {
            Json::Number(n) => Some(*n),
            Json::String(s) => s.trim().trim_end_matches('m').trim().parse::<f64>().ok(),
            _ => None,
        }
    };

    let mut nodes: std::collections::HashMap<i64, (f64, f64)> = std::collections::HashMap::new();
    for el in elements {
        let Json::Object(obj) = el else { continue };
        if matches!(get_field(obj, "type"), Some(Json::String(t)) if t == "node") {
            if let (Some(Json::Number(id)), Some(Json::Number(lat)), Some(Json::Number(lon))) = (
                get_field(obj, "id"),
                get_field(obj, "lat"),
                get_field(obj, "lon"),
            ) {
                nodes.insert(*id as i64, (*lat, *lon));
            }
        }
    }

    let mut out = Vec::new();
    for el in elements {
        let Json::Object(obj) = el else { continue };
        if !matches!(get_field(obj, "type"), Some(Json::String(t)) if t == "way") {
            continue;
        }
        let Some(Json::Object(tags)) = get_field(obj, "tags") else {
            continue;
        };
        if get_field(tags, "building").is_none() {
            continue;
        }
        let Some(Json::Array(node_refs)) = get_field(obj, "nodes") else {
            continue;
        };
        let mut lat_min = f64::INFINITY;
        let mut lat_max = f64::NEG_INFINITY;
        let mut lon_min = f64::INFINITY;
        let mut lon_max = f64::NEG_INFINITY;
        let mut count = 0usize;
        for nr in node_refs {
            if let Json::Number(nid) = nr {
                if let Some(&(lat, lon)) = nodes.get(&(*nid as i64)) {
                    lat_min = lat_min.min(lat);
                    lat_max = lat_max.max(lat);
                    lon_min = lon_min.min(lon);
                    lon_max = lon_max.max(lon);
                    count += 1;
                }
            }
        }
        if count < 3 || !lat_min.is_finite() || !lon_min.is_finite() {
            continue;
        }
        let center_lat = (lat_min + lat_max) * 0.5;
        let center_lon = (lon_min + lon_max) * 0.5;
        let meters_per_deg_lat = 111_320.0;
        let meters_per_deg_lon = 111_320.0 * center_lat.to_radians().cos().abs().max(0.2);
        let size_e_m = ((lon_max - lon_min) * meters_per_deg_lon).clamp(4.0, 250.0) as f32;
        let size_n_m = ((lat_max - lat_min) * meters_per_deg_lat).clamp(4.0, 250.0) as f32;
        let height_m = get_field(tags, "height")
            .and_then(as_f64)
            .or_else(|| {
                get_field(tags, "building:levels")
                    .and_then(as_f64)
                    .map(|lv| lv * 3.2)
            })
            .unwrap_or(12.0)
            .clamp(3.0, 600.0) as f32;
        out.push(BuildingFootprint::new(
            center_lat,
            center_lon,
            (size_e_m, size_n_m),
            height_m,
        ));
    }
    out
}

pub(super) fn push_footprints(
    builder: &mut MeshBuilder,
    source: Option<&mut Box<dyn BuildingSource>>,
    origin: DVec3,
    bounds: PatchBounds,
    elevation: Option<&crate::tiles::TileElevation>,
    elevation_tile: TileKey,
) {
    let Some(source) = source else {
        return;
    };
    for footprint in source.buildings(elevation_tile, bounds) {
        let ground = elevation
            .map(|grid| {
                let (tu, tv) = uv_in_tile(elevation_tile, footprint.lat, footprint.lon);
                grid.sample_bilinear(tu, tv) as f64
            })
            .unwrap_or(0.0);
        let base =
            geodetic_to_ecef(Geodetic::new(footprint.lat, footprint.lon, ground)).sub(origin);
        builder.push_building(
            base,
            (
                footprint.size_m.0 as f64 * 0.5,
                footprint.size_m.1 as f64 * 0.5,
            ),
            footprint.height_m as f64,
            (0.0, 0.0, 0.5, 0.5),
            (0.5, 0.0, 1.0, 1.0),
        );
    }
}
