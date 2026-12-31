use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::json::Json;

use super::atmosphere::{
    compute_precipitation_phase, isa_pressure_hpa, wet_bulb_temp_c, AtmosphereConfig,
    PrecipitationPhase, ISA_LAPSE_RATE_K_PER_KM, ISA_TROPOPAUSE_ALT_M,
};

// ---------------------------------------------------------------------------
// TemperatureProvider Trait + Static, Closure, and Live Open-Meteo Providers
// ---------------------------------------------------------------------------

/// Input coordinates passed to a [`TemperatureProvider`] for atmospheric column evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AtmosphereQuery {
    pub lat_deg: f64,
    pub lon_deg: f64,
    pub altitude_msl_m: f64,
    pub ground_elevation_m: f64,
}

/// Resolved physical atmospheric state at a queried geographic position and altitude.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AtmosphereSample {
    /// Dry-bulb air temperature at the queried altitude (°C).
    pub temperature_c: f64,
    /// Wet-bulb temperature (°C) — governs physical hydrometeor phase (rain vs sleet vs snow).
    pub wet_bulb_c: f64,
    /// Atmospheric barometric pressure (hPa / mbar).
    pub pressure_hpa: f64,
    /// Relative humidity (`0.05..=1.0`).
    pub relative_humidity: f64,
    /// Active local vertical lapse rate in `K/km` (positive = cooling with height).
    pub lapse_rate_k_per_km: f64,
    /// Computed `0°C` freezing level altitude in metres MSL.
    pub freezing_level_msl_m: f64,
    /// Active precipitating cloud ceiling altitude in metres MSL.
    pub cloud_ceiling_msl_m: f64,
    /// Smooth hydrometeor phase partition (`rain + sleet + snow == 1.0`).
    pub phase: PrecipitationPhase,
    /// Optional real-time wind override `[east_mps, north_mps]` from a live weather source.
    pub wind_mps: Option<[f32; 2]>,
    /// `true` when backed by a fetched live sounding rather than static analytical fallback.
    pub source_live: bool,
}

/// Pluggable atmospheric temperature & sounding provider for [`PrecipitationPlugin`].
pub trait TemperatureProvider: Send + Sync + 'static {
    /// Evaluates the atmospheric state at the queried `(lat, lon, altitude_msl_m, ground_elev_m)`.
    fn sample(&self, query: AtmosphereQuery, fallback: &AtmosphereConfig) -> AtmosphereSample;
}

/// Built-in zero-network physical atmosphere provider using [`AtmosphereConfig`].
#[derive(Debug, Default, Clone, Copy)]
pub struct StaticAtmosphereProvider;

impl TemperatureProvider for StaticAtmosphereProvider {
    fn sample(&self, query: AtmosphereQuery, fallback: &AtmosphereConfig) -> AtmosphereSample {
        fallback.evaluate(
            query.lat_deg,
            query.altitude_msl_m,
            query.ground_elevation_m,
        )
    }
}

/// Adapter turning any closure into a [`TemperatureProvider`].
pub struct FnTemperatureProvider<F>(pub F);

impl<F> TemperatureProvider for FnTemperatureProvider<F>
where
    F: Fn(AtmosphereQuery, &AtmosphereConfig) -> AtmosphereSample + Send + Sync + 'static,
{
    fn sample(&self, query: AtmosphereQuery, fallback: &AtmosphereConfig) -> AtmosphereSample {
        (self.0)(query, fallback)
    }
}

/// Parsed vertical atmospheric sounding fetched from Open-Meteo pressure levels.
#[derive(Debug, Clone, PartialEq)]
pub struct OpenMeteoSounding {
    /// Sorted ascending `(altitude_msl_m, temperature_c)` profile points.
    pub levels: Vec<(f64, f64)>,
    /// Surface relative humidity (`0.05..=1.0`).
    pub relative_humidity: f64,
    /// Reported `0°C` freezing level height in metres MSL (if present).
    pub freezing_level_msl_m: Option<f64>,
    /// Optional surface wind vector `[east_mps, north_mps]`.
    pub wind_mps: Option<[f32; 2]>,
}

impl OpenMeteoSounding {
    /// Piecewise-linearly interpolates temperature (°C) and local lapse rate (`K/km`) at `altitude_msl_m`,
    /// extrapolating cleanly with the standard ISA lapse rate below the lowest or above the highest level.
    pub fn sample_temperature_and_lapse(&self, altitude_msl_m: f64) -> Option<(f64, f64)> {
        if self.levels.is_empty() {
            return None;
        }
        if self.levels.len() == 1 {
            let (z0, t0) = self.levels[0];
            let z_eff = altitude_msl_m.min(ISA_TROPOPAUSE_ALT_M);
            let t = t0 - (ISA_LAPSE_RATE_K_PER_KM * 1e-3) * (z_eff - z0);
            return Some((t, ISA_LAPSE_RATE_K_PER_KM));
        }
        let first = self.levels[0];
        if altitude_msl_m <= first.0 {
            let dz = first.0 - altitude_msl_m;
            return Some((
                first.1 + (ISA_LAPSE_RATE_K_PER_KM * 1e-3) * dz,
                ISA_LAPSE_RATE_K_PER_KM,
            ));
        }
        let last = *self.levels.last().unwrap();
        if altitude_msl_m >= last.0 {
            let z_eff = altitude_msl_m.min(ISA_TROPOPAUSE_ALT_M);
            let dz = (z_eff - last.0).max(0.0);
            let lapse = if altitude_msl_m > ISA_TROPOPAUSE_ALT_M {
                0.0
            } else {
                ISA_LAPSE_RATE_K_PER_KM
            };
            return Some((last.1 - (ISA_LAPSE_RATE_K_PER_KM * 1e-3) * dz, lapse));
        }
        for pair in self.levels.windows(2) {
            let (z0, t0) = pair[0];
            let (z1, t1) = pair[1];
            if altitude_msl_m >= z0 && altitude_msl_m <= z1 && (z1 - z0).abs() > 1e-6 {
                let frac = (altitude_msl_m - z0) / (z1 - z0);
                let temp = t0 + (t1 - t0) * frac;
                let lapse = -((t1 - t0) / (z1 - z0)) * 1_000.0;
                return Some((temp, lapse));
            }
        }
        Some((last.1, ISA_LAPSE_RATE_K_PER_KM))
    }

    /// Evaluates a full [`AtmosphereSample`] from this vertical sounding.
    pub fn to_sample(&self, query: AtmosphereQuery, cfg: &AtmosphereConfig) -> AtmosphereSample {
        let (temp_c, lapse) = self
            .sample_temperature_and_lapse(query.altitude_msl_m)
            .unwrap_or_else(|| {
                let s = cfg.evaluate(
                    query.lat_deg,
                    query.altitude_msl_m,
                    query.ground_elevation_m,
                );
                (s.temperature_c, s.lapse_rate_k_per_km)
            });
        let rh = self.relative_humidity.clamp(0.05, 1.0);
        let wet_bulb = wet_bulb_temp_c(temp_c, rh);
        let phase = compute_precipitation_phase(wet_bulb);
        let freezing_level_msl_m = self.freezing_level_msl_m.unwrap_or_else(|| {
            // Find first 0°C crossing in sounding profile
            for pair in self.levels.windows(2) {
                let (z0, t0) = pair[0];
                let (z1, t1) = pair[1];
                if (t0 >= 0.0 && t1 <= 0.0) || (t0 <= 0.0 && t1 >= 0.0) {
                    let dt = t0 - t1;
                    if dt.abs() > 1e-6 {
                        return z0 + (t0 / dt).clamp(0.0, 1.0) * (z1 - z0);
                    }
                }
            }
            query.altitude_msl_m + temp_c / (ISA_LAPSE_RATE_K_PER_KM * 1e-3)
        });
        AtmosphereSample {
            temperature_c: temp_c,
            wet_bulb_c: wet_bulb,
            pressure_hpa: isa_pressure_hpa(query.altitude_msl_m),
            relative_humidity: rh,
            lapse_rate_k_per_km: lapse,
            freezing_level_msl_m,
            cloud_ceiling_msl_m: cfg.cloud_ceiling.resolve_msl_m(query.ground_elevation_m),
            phase,
            wind_mps: self.wind_mps,
            source_live: true,
        }
    }
}

fn json_obj_field<'a>(obj: &'a [(String, Json)], key: &str) -> Option<&'a Json> {
    obj.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn json_num(val: Option<&Json>) -> Option<f64> {
    match val? {
        Json::Number(n) if n.is_finite() => Some(*n),
        _ => None,
    }
}

fn json_first_array_num(obj: &[(String, Json)], key: &str) -> Option<f64> {
    let Json::Array(arr) = json_obj_field(obj, key)? else {
        return None;
    };
    arr.first().and_then(|v| json_num(Some(v)))
}

/// Parses an Open-Meteo `/v1/forecast` JSON response containing surface `current` weather and
/// `hourly` pressure-level vertical temperature/geopotential height soundings.
pub fn parse_open_meteo_sounding_json(json_text: &str) -> Result<OpenMeteoSounding, String> {
    let Json::Object(root) =
        Json::parse(json_text).map_err(|e| format!("open-meteo json parse error: {e}"))?
    else {
        return Err("open-meteo response root is not a JSON object".to_string());
    };

    let mut levels: Vec<(f64, f64)> = Vec::new();
    let elev_m = json_num(json_obj_field(&root, "elevation")).unwrap_or(0.0);
    let mut relative_humidity = 0.85f64;
    let mut wind_mps: Option<[f32; 2]> = None;

    if let Some(Json::Object(current)) = json_obj_field(&root, "current") {
        if let Some(t2m) = json_num(json_obj_field(current, "temperature_2m")) {
            levels.push((elev_m + 2.0, t2m));
        }
        if let Some(rh_pct) = json_num(json_obj_field(current, "relative_humidity_2m")) {
            relative_humidity = (rh_pct / 100.0).clamp(0.05, 1.0);
        }
        if let (Some(speed_kmh), Some(dir_from_deg)) = (
            json_num(json_obj_field(current, "wind_speed_10m")),
            json_num(json_obj_field(current, "wind_direction_10m")),
        ) {
            // Meteorological direction is where wind blows FROM (0°=N, 90°=E).
            // Velocity vector points TO `(dir_from + 180°)`.
            let speed_mps = (speed_kmh / 3.6).clamp(0.0, 60.0);
            let to_rad = (dir_from_deg + 180.0).to_radians();
            wind_mps = Some([
                (speed_mps * to_rad.sin()) as f32,
                (speed_mps * to_rad.cos()) as f32,
            ]);
        }
    }

    let mut freezing_level_msl_m: Option<f64> = None;
    if let Some(Json::Object(hourly)) = json_obj_field(&root, "hourly") {
        freezing_level_msl_m = json_first_array_num(hourly, "freezing_level_height");
        const PRESSURE_LEVELS: &[(&str, &str)] = &[
            ("temperature_1000hPa", "geopotential_height_1000hPa"),
            ("temperature_925hPa", "geopotential_height_925hPa"),
            ("temperature_850hPa", "geopotential_height_850hPa"),
            ("temperature_700hPa", "geopotential_height_700hPa"),
            ("temperature_500hPa", "geopotential_height_500hPa"),
        ];
        for &(t_key, z_key) in PRESSURE_LEVELS {
            if let (Some(t_c), Some(z_m)) = (
                json_first_array_num(hourly, t_key),
                json_first_array_num(hourly, z_key),
            ) {
                levels.push((z_m, t_c));
            }
        }
    }

    if levels.is_empty() {
        return Err("open-meteo response contained no temperature levels".to_string());
    }
    levels.sort_by(|a, b| a.0.total_cmp(&b.0));
    // Deduplicate levels within 15 m of each other (e.g., surface near 1000 hPa).
    let mut deduped: Vec<(f64, f64)> = Vec::with_capacity(levels.len());
    for (z, t) in levels {
        if let Some(last) = deduped.last_mut() {
            if (z - last.0).abs() < 15.0 {
                last.1 = 0.5 * (last.1 + t);
                continue;
            }
        }
        deduped.push((z, t));
    }

    Ok(OpenMeteoSounding {
        levels: deduped,
        relative_humidity,
        freezing_level_msl_m,
        wind_mps,
    })
}

struct CachedSoundingEntry {
    fetched_at: Instant,
    sounding: OpenMeteoSounding,
}

const OPEN_METEO_TEMP_MAX_IN_FLIGHT: usize = 4;
const OPEN_METEO_TEMP_BASE_BACKOFF_SECS: u64 = 30;
const OPEN_METEO_TEMP_MAX_BACKOFF_SECS: u64 = 300;

struct OpenMeteoCache {
    entries: HashMap<(i32, i32), CachedSoundingEntry>,
    in_flight: HashSet<(i32, i32)>,
    failed_until: HashMap<(i32, i32), (Instant, u32)>,
    global_backoff_until: Option<Instant>,
    consecutive_failures: u32,
}

impl OpenMeteoCache {
    fn record_failure(&mut self, key: (i32, i32), base_backoff: Duration) {
        self.in_flight.remove(&key);
        let cell_fails = self
            .failed_until
            .get(&key)
            .map(|(_, c)| c.saturating_add(1))
            .unwrap_or(1);
        let shift = (cell_fails - 1).min(4);
        let secs = (base_backoff.as_secs().max(1) << shift).min(OPEN_METEO_TEMP_MAX_BACKOFF_SECS);
        let backoff = Duration::from_secs(secs).max(base_backoff);
        self.failed_until
            .insert(key, (Instant::now() + backoff, cell_fails));
        self.consecutive_failures = self.consecutive_failures.saturating_add(1);
        let g_shift = (self.consecutive_failures - 1).min(4);
        let g_secs =
            (base_backoff.as_secs().max(1) << g_shift).min(OPEN_METEO_TEMP_MAX_BACKOFF_SECS);
        let g_backoff = Duration::from_secs(g_secs).max(base_backoff);
        self.global_backoff_until = Some(Instant::now() + g_backoff);
    }

    fn record_success(&mut self, key: (i32, i32), sounding: OpenMeteoSounding) {
        self.in_flight.remove(&key);
        self.failed_until.remove(&key);
        self.global_backoff_until = None;
        self.consecutive_failures = 0;
        self.entries.insert(
            key,
            CachedSoundingEntry {
                fetched_at: Instant::now(),
                sounding,
            },
        );
    }
}

/// Optional live real-world atmospheric sounding provider backed by Open-Meteo (`api.open-meteo.com`).
///
/// Quantizes geographic lookups to `0.25°` cells with a 10-minute TTL cache and non-blocking
/// background fetches (falling back cleanly to [`AtmosphereConfig`] while loading or whenever
/// `STRATA_EARTH_OFFLINE` is set).
#[derive(Clone)]
pub struct OpenMeteoTemperatureProvider {
    endpoint: String,
    ttl: Duration,
    base_backoff: Duration,
    transport: Option<Arc<dyn crate::tiles::HttpTransport>>,
    cache: Arc<Mutex<OpenMeteoCache>>,
}

impl Default for OpenMeteoTemperatureProvider {
    fn default() -> Self {
        Self::new()
    }
}

impl OpenMeteoTemperatureProvider {
    pub const DEFAULT_ENDPOINT: &'static str = "https://api.open-meteo.com/v1/forecast";

    pub fn new() -> Self {
        Self {
            endpoint: Self::DEFAULT_ENDPOINT.to_string(),
            ttl: Duration::from_secs(600),
            base_backoff: Duration::from_secs(OPEN_METEO_TEMP_BASE_BACKOFF_SECS),
            transport: None,
            cache: Arc::new(Mutex::new(OpenMeteoCache {
                entries: HashMap::new(),
                in_flight: HashSet::new(),
                failed_until: HashMap::new(),
                global_backoff_until: None,
                consecutive_failures: 0,
            })),
        }
    }

    pub fn with_transport(transport: Arc<dyn crate::tiles::HttpTransport>) -> Self {
        let mut p = Self::new();
        p.transport = Some(transport);
        p
    }

    pub fn with_endpoint(mut self, endpoint: impl Into<String>) -> Self {
        self.endpoint = endpoint.into();
        self
    }

    pub fn with_failure_backoff(mut self, backoff: Duration) -> Self {
        self.base_backoff = backoff.max(Duration::from_millis(50));
        self
    }

    fn quantize_cell(lat_deg: f64, lon_deg: f64) -> (i32, i32) {
        (
            (lat_deg.clamp(-89.75, 89.75) * 4.0).round() as i32,
            (((lon_deg + 180.0).rem_euclid(360.0) - 180.0) * 4.0).round() as i32,
        )
    }

    /// Inserts a pre-parsed sounding into the cell cache (useful for deterministic tests or preload).
    pub fn insert_cached_sounding(&self, lat_deg: f64, lon_deg: f64, sounding: OpenMeteoSounding) {
        let key = Self::quantize_cell(lat_deg, lon_deg);
        if let Ok(mut guard) = self.cache.lock() {
            guard.record_success(key, sounding);
        }
    }

    fn ensure_cell_fetched(&self, key: (i32, i32)) {
        if self.transport.is_none() && std::env::var_os("STRATA_EARTH_OFFLINE").is_some() {
            return;
        }
        let now = Instant::now();
        let should_spawn = if let Ok(mut guard) = self.cache.lock() {
            if let Some(entry) = guard.entries.get(&key) {
                if entry.fetched_at.elapsed() < self.ttl {
                    return;
                }
            }
            if guard.global_backoff_until.is_some_and(|until| now < until) {
                return;
            }
            if guard
                .failed_until
                .get(&key)
                .is_some_and(|(until, _)| now < *until)
            {
                return;
            }
            if guard.in_flight.len() >= OPEN_METEO_TEMP_MAX_IN_FLIGHT {
                return;
            }
            guard.in_flight.insert(key)
        } else {
            false
        };
        if !should_spawn {
            return;
        }

        let lat = (key.0 as f64) * 0.25;
        let lon = (key.1 as f64) * 0.25;
        let url = format!(
            "{}?latitude={:.2}&longitude={:.2}&current=temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m&hourly=temperature_1000hPa,temperature_925hPa,temperature_850hPa,temperature_700hPa,temperature_500hPa,geopotential_height_1000hPa,geopotential_height_925hPa,geopotential_height_850hPa,geopotential_height_700hPa,geopotential_height_500hPa,freezing_level_height&forecast_hours=1",
            self.endpoint, lat, lon
        );
        let cache = Arc::clone(&self.cache);
        let base_backoff = self.base_backoff;
        let custom_transport = self.transport.clone();
        let spawn_res = std::thread::Builder::new()
            .name("strata-earth-meteo".to_string())
            .spawn(move || {
                let parsed = if let Some(transport) = custom_transport {
                    transport
                        .fetch(&url)
                        .ok()
                        .and_then(|bytes| String::from_utf8(bytes).ok())
                        .and_then(|body| parse_open_meteo_sounding_json(&body).ok())
                } else {
                    #[cfg(feature = "network")]
                    {
                        let agent = ureq::AgentBuilder::new()
                            .timeout_connect(Duration::from_secs(5))
                            .timeout_read(Duration::from_secs(8))
                            .build();
                        agent
                            .get(&url)
                            .set("User-Agent", "strata-earth/0.1 (atmospheric-sounding)")
                            .call()
                            .ok()
                            .and_then(|resp| resp.into_string().ok())
                            .and_then(|body| parse_open_meteo_sounding_json(&body).ok())
                    }
                    #[cfg(not(feature = "network"))]
                    {
                        let _ = &url;
                        None
                    }
                };
                if let Ok(mut guard) = cache.lock() {
                    if let Some(sounding) = parsed {
                        guard.record_success(key, sounding);
                    } else {
                        guard.record_failure(key, base_backoff);
                    }
                }
            });
        if spawn_res.is_err() {
            if let Ok(mut guard) = self.cache.lock() {
                guard.record_failure(key, base_backoff);
            }
        }
    }
}

impl TemperatureProvider for OpenMeteoTemperatureProvider {
    fn sample(&self, query: AtmosphereQuery, fallback: &AtmosphereConfig) -> AtmosphereSample {
        let key = Self::quantize_cell(query.lat_deg, query.lon_deg);
        let cached = self
            .cache
            .lock()
            .ok()
            .and_then(|g| g.entries.get(&key).map(|e| e.sounding.clone()));
        self.ensure_cell_fetched(key);
        if let Some(sounding) = cached {
            sounding.to_sample(query, fallback)
        } else {
            fallback.evaluate(
                query.lat_deg,
                query.altitude_msl_m,
                query.ground_elevation_m,
            )
        }
    }
}
