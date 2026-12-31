use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use super::{label_id_hash, EarthLabelKind, EarthMapLabel};

/// Optional live OpenStreetMap Overpass enricher for zoomed local peaks (`natural=peak`),
/// town/suburb names (`place`), and highway route codes (`highway` `ref`, e.g. `CT05`, `US-101`).
pub struct LiveMapLabelStore {
    inner: Arc<Mutex<LiveLabelState>>,
    revision: Arc<std::sync::atomic::AtomicU64>,
    wakeup: Option<Arc<dyn Fn() + Send + Sync>>,
}

struct LiveLabelState {
    sectors: HashMap<(i32, i32), Vec<EarthMapLabel>>,
    in_flight: HashMap<(i32, i32), bool>,
}

impl LiveMapLabelStore {
    pub fn new(wakeup: Option<Arc<dyn Fn() + Send + Sync>>) -> Self {
        Self {
            inner: Arc::new(Mutex::new(LiveLabelState {
                sectors: HashMap::new(),
                in_flight: HashMap::new(),
            })),
            revision: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            wakeup,
        }
    }

    #[inline]
    pub fn revision(&self) -> u64 {
        self.revision.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Triggers a background Overpass fetch for the `0.5 deg` sector around `(lat_deg, lon_deg)`
    /// when altitude `< 180 km` and offline mode is not enabled. Never blocks.
    pub fn ensure_local_sector(&self, lat_deg: f64, lon_deg: f64, altitude_m: f64) {
        if altitude_m > 180_000.0 || std::env::var_os("STRATA_EARTH_OFFLINE").is_some() {
            return;
        }
        let sector = (
            (lat_deg * 2.0).floor() as i32,
            (lon_deg * 2.0).floor() as i32,
        );
        {
            let Ok(mut guard) = self.inner.lock() else {
                return;
            };
            if guard.sectors.contains_key(&sector) || guard.in_flight.contains_key(&sector) {
                return;
            }
            guard.in_flight.insert(sector, true);
        }

        let s_lat = sector.0 as f64 * 0.5;
        let w_lon = sector.1 as f64 * 0.5;
        let n_lat = s_lat + 0.5;
        let e_lon = w_lon + 0.5;
        let query = format!(
            "[out:json][timeout:8];(\
            node[\"natural\"=\"peak\"][\"name\"]({s_lat},{w_lon},{n_lat},{e_lon});\
            node[\"place\"~\"city|town|suburb\"][\"name\"]({s_lat},{w_lon},{n_lat},{e_lon});\
            way[\"highway\"~\"motorway|trunk|primary\"][\"ref\"]({s_lat},{w_lon},{n_lat},{e_lon});\
            );out center 40;"
        );
        let url = format!(
            "https://overpass-api.de/api/interpreter?data={}",
            url_encode_minimal(&query)
        );
        let inner = Arc::clone(&self.inner);
        let rev = Arc::clone(&self.revision);
        let wake = self.wakeup.clone();
        std::thread::Builder::new()
            .name("strata-earth-labels".to_string())
            .spawn(move || {
                #[allow(unused_mut)]
                let mut labels = Vec::new();
                #[cfg(feature = "network")]
                if let Ok(resp) = ureq::get(&url)
                    .timeout(std::time::Duration::from_secs(10))
                    .set("User-Agent", "strata-earth/0.1")
                    .call()
                {
                    if let Ok(text) = resp.into_string() {
                        labels = parse_overpass_labels_json(&text);
                    }
                }
                #[cfg(not(feature = "network"))]
                {
                    let _ = &url;
                }
                let added = !labels.is_empty();
                if let Ok(mut guard) = inner.lock() {
                    guard.in_flight.remove(&sector);
                    guard.sectors.insert(sector, labels);
                }
                if added {
                    rev.fetch_add(1, std::sync::atomic::Ordering::Release);
                    if let Some(w) = wake {
                        w();
                    }
                }
            })
            .ok();
    }

    pub fn collect_nearby(&self, lat_deg: f64, lon_deg: f64) -> Vec<EarthMapLabel> {
        let sector = (
            (lat_deg * 2.0).floor() as i32,
            (lon_deg * 2.0).floor() as i32,
        );
        let Ok(guard) = self.inner.lock() else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for dy in -1..=1 {
            for dx in -1..=1 {
                if let Some(list) = guard.sectors.get(&(sector.0 + dy, sector.1 + dx)) {
                    out.extend(list.iter().cloned());
                }
            }
        }
        out
    }
}

fn url_encode_minimal(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 2);
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

fn find_json_str(obj: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\"");
    let pos = obj.find(&pat)?;
    let rest = obj[pos + pat.len()..].trim_start();
    let after = rest.strip_prefix(':')?.trim_start();
    let inner = after.strip_prefix('"')?;
    let end = inner.find('"')?;
    Some(inner[..end].to_string())
}

fn find_json_f64(obj: &str, key: &str) -> Option<f64> {
    let pat = format!("\"{key}\"");
    let pos = obj.find(&pat)?;
    let rest = obj[pos + pat.len()..].trim_start();
    let after = rest.strip_prefix(':')?.trim_start();
    let end = after
        .find(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-' || c == '+'))
        .unwrap_or(after.len());
    after[..end].parse().ok()
}

/// Parses Overpass JSON nodes/ways into peak (`Mountain`), `place` (`City`/`Region`), and `ref` (`Highway`) labels.
pub fn parse_overpass_labels_json(json: &str) -> Vec<EarthMapLabel> {
    let mut out = Vec::new();
    let mut seen_names = HashMap::new();
    let Some(el_pos) = json.find("\"elements\"") else {
        return out;
    };
    let slice = &json[el_pos..];
    let mut depth = 0i32;
    let mut obj_start = None;
    let mut in_str = false;
    let mut esc = false;
    for (idx, ch) in slice.char_indices() {
        if esc {
            esc = false;
            continue;
        }
        if in_str {
            if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '{' => {
                if depth == 0 {
                    obj_start = Some(idx);
                }
                depth += 1;
            }
            '}' => {
                depth -= 1;
                if depth == 0 {
                    if let Some(st) = obj_start.take() {
                        let obj = &slice[st..=idx];
                        let lat = find_json_f64(obj, "lat");
                        let lon = find_json_f64(obj, "lon");
                        if let (Some(lat_deg), Some(lon_deg)) = (lat, lon) {
                            if let Some(ref_code) = find_json_str(obj, "ref") {
                                if find_json_str(obj, "highway").is_some()
                                    && ref_code.len() <= 10
                                    && !seen_names.contains_key(&ref_code)
                                {
                                    seen_names.insert(ref_code.clone(), true);
                                    out.push(EarthMapLabel {
                                        id: label_id_hash(
                                            EarthLabelKind::Highway,
                                            &ref_code,
                                            lat_deg,
                                            lon_deg,
                                        ),
                                        text: ref_code,
                                        subtitle: None,
                                        kind: EarthLabelKind::Highway,
                                        lat_deg,
                                        lon_deg,
                                        elevation_m: 10.0,
                                        min_alt_m: 800.0,
                                        max_alt_m: 220_000.0,
                                        priority: 69,
                                    });
                                    continue;
                                }
                            }
                            if let Some(name) = find_json_str(obj, "name") {
                                let natural = find_json_str(obj, "natural");
                                if natural.as_deref() == Some("peak")
                                    && !seen_names.contains_key(&name)
                                {
                                    seen_names.insert(name.clone(), true);
                                    let ele_m = find_json_str(obj, "ele")
                                        .and_then(|e| e.parse::<f64>().ok())
                                        .unwrap_or(400.0);
                                    out.push(EarthMapLabel {
                                        id: label_id_hash(
                                            EarthLabelKind::Mountain,
                                            &name,
                                            lat_deg,
                                            lon_deg,
                                        ),
                                        text: name,
                                        subtitle: Some(format!("{} m", ele_m.round() as i32)),
                                        kind: EarthLabelKind::Mountain,
                                        lat_deg,
                                        lon_deg,
                                        elevation_m: ele_m,
                                        min_alt_m: 800.0,
                                        max_alt_m: 180_000.0,
                                        priority: 72,
                                    });
                                } else if find_json_str(obj, "place").is_some()
                                    && !seen_names.contains_key(&name)
                                {
                                    seen_names.insert(name.clone(), true);
                                    out.push(EarthMapLabel {
                                        id: label_id_hash(
                                            EarthLabelKind::City,
                                            &name,
                                            lat_deg,
                                            lon_deg,
                                        ),
                                        text: name,
                                        subtitle: None,
                                        kind: EarthLabelKind::City,
                                        lat_deg,
                                        lon_deg,
                                        elevation_m: 0.0,
                                        min_alt_m: 800.0,
                                        max_alt_m: 160_000.0,
                                        priority: 66,
                                    });
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    out
}
