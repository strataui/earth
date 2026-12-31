use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use strata_render::camera64::DVec3;
use strata_render::scene3d::{RetainedDynamicMesh, RteTileVertex};

use super::{
    embedded_satellite_elements, parse_celestrak_gp_json, propagate_satellite_ecef_core,
    SatelliteElement, DEFAULT_CELESTRAK_STATIONS_URL, DEFAULT_CELESTRAK_VISUAL_URL,
};

/// Non-blocking store holding public-domain satellite elements + live CelesTrak GP refresh.
pub struct SatelliteCatalogStore {
    inner: Arc<Mutex<SatelliteCatalogState>>,
    wakeup: Option<Arc<dyn Fn() + Send + Sync>>,
}

struct SatelliteCatalogState {
    revision: u64,
    elements: Arc<Vec<SatelliteElement>>,
    fetch_started: bool,
    cache_dir: Option<std::path::PathBuf>,
}

impl SatelliteCatalogStore {
    pub fn new(
        cache_dir: Option<std::path::PathBuf>,
        wakeup: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> Self {
        let mut elements = embedded_satellite_elements();
        if let Some(ref dir) = cache_dir {
            let p = dir.join("celestrak_gp_stations.json");
            if let Ok(text) = std::fs::read_to_string(&p) {
                let parsed = parse_celestrak_gp_json(&text, true);
                if !parsed.is_empty() {
                    elements = parsed;
                }
            }
        }
        Self {
            inner: Arc::new(Mutex::new(SatelliteCatalogState {
                revision: 1,
                elements: Arc::new(elements),
                fetch_started: false,
                cache_dir,
            })),
            wakeup,
        }
    }

    pub fn ensure_fetched(&self) {
        if std::env::var_os("STRATA_EARTH_OFFLINE").is_some() {
            return;
        }
        let cache_dir = {
            let mut guard = self.inner.lock().unwrap();
            if guard.fetch_started {
                return;
            }
            guard.fetch_started = true;
            guard.cache_dir.clone()
        };
        let inner = Arc::clone(&self.inner);
        let wake = self.wakeup.clone();
        std::thread::Builder::new()
            .name("strata-earth-celestrak".to_string())
            .spawn(move || {
                #[allow(unused_mut)]
                let mut combined = Vec::new();
                #[allow(unused_variables)]
                for (url, mark_station, cache_name) in [
                    (
                        DEFAULT_CELESTRAK_STATIONS_URL,
                        true,
                        "celestrak_gp_stations.json",
                    ),
                    (
                        DEFAULT_CELESTRAK_VISUAL_URL,
                        false,
                        "celestrak_gp_visual.json",
                    ),
                ] {
                    #[cfg(feature = "network")]
                    if let Ok(resp) = ureq::get(url)
                        .timeout(std::time::Duration::from_secs(10))
                        .set("User-Agent", "strata-earth/0.1")
                        .call()
                    {
                        if let Ok(text) = resp.into_string() {
                            let mut parsed = parse_celestrak_gp_json(&text, mark_station);
                            if !parsed.is_empty() {
                                if let Some(ref dir) = cache_dir {
                                    let _ = std::fs::create_dir_all(dir);
                                    let _ = std::fs::write(dir.join(cache_name), text.as_bytes());
                                }
                                if parsed.len() > 80 {
                                    parsed.truncate(80);
                                }
                                combined.extend(parsed);
                            }
                        }
                    }
                    #[cfg(not(feature = "network"))]
                    {
                        let _ = (url, mark_station, cache_name, &cache_dir);
                    }
                }
                if !combined.is_empty() {
                    let shared = Arc::new(combined);
                    if let Ok(mut guard) = inner.lock() {
                        guard.elements = shared;
                        guard.revision += 1;
                    }
                    if let Some(w) = wake {
                        w();
                    }
                }
            })
            .ok();
    }

    pub fn snapshot(&self) -> (u64, Arc<Vec<SatelliteElement>>) {
        let guard = self.inner.lock().unwrap();
        (guard.revision, Arc::clone(&guard.elements))
    }
}

#[inline]
fn append_octahedron(
    center: DVec3,
    half_size: f64,
    verts: &mut Vec<RteTileVertex>,
    inds: &mut Vec<u32>,
) {
    let base = verts.len() as u32;
    let pts = [
        [
            center.x as f32 + half_size as f32,
            center.y as f32,
            center.z as f32,
        ],
        [
            center.x as f32 - half_size as f32,
            center.y as f32,
            center.z as f32,
        ],
        [
            center.x as f32,
            center.y as f32 + half_size as f32,
            center.z as f32,
        ],
        [
            center.x as f32,
            center.y as f32 - half_size as f32,
            center.z as f32,
        ],
        [
            center.x as f32,
            center.y as f32,
            center.z as f32 + half_size as f32,
        ],
        [
            center.x as f32,
            center.y as f32,
            center.z as f32 - half_size as f32,
        ],
    ];
    for p in pts {
        verts.push(RteTileVertex::new(p, [0.0, 0.0, 1.0], [0.5, 0.5]));
    }
    let tris: &[[u32; 3]] = &[
        [4, 0, 2],
        [4, 2, 1],
        [4, 1, 3],
        [4, 3, 0],
        [5, 2, 0],
        [5, 1, 2],
        [5, 3, 1],
        [5, 0, 3],
    ];
    for t in tris {
        inds.push(base + t[0]);
        inds.push(base + t[1]);
        inds.push(base + t[2]);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct OrbitRingCacheKey {
    elem_count: usize,
    catalog_hash: u64,
    first_epoch_bits: u64,
    time_bucket: i64,
    ribbon_bucket: i64,
}

struct OrbitRingCacheEntry {
    key: OrbitRingCacheKey,
    revision: u64,
    vertices: Arc<Vec<RteTileVertex>>,
    indices: Arc<Vec<u32>>,
}

thread_local! {
    static ORBIT_RING_CACHE: std::cell::RefCell<Option<OrbitRingCacheEntry>> =
        const { std::cell::RefCell::new(None) };
}

fn hash_satellite_catalog(elements: &[SatelliteElement]) -> u64 {
    let mut catalog_hash: u64 = 0xcbf29ce484222325;
    for el in elements {
        for b in el.epoch_unix_s.to_le_bytes() {
            catalog_hash ^= u64::from(b);
            catalog_hash = catalog_hash.wrapping_mul(0x100000001b3);
        }
        for b in el.mean_motion_rev_day.to_le_bytes() {
            catalog_hash ^= u64::from(b);
            catalog_hash = catalog_hash.wrapping_mul(0x100000001b3);
        }
        for b in el.inclination_deg.to_le_bytes() {
            catalog_hash ^= u64::from(b);
            catalog_hash = catalog_hash.wrapping_mul(0x100000001b3);
        }
        for b in el.raan_deg.to_le_bytes() {
            catalog_hash ^= u64::from(b);
            catalog_hash = catalog_hash.wrapping_mul(0x100000001b3);
        }
        catalog_hash ^= u64::from(u8::from(el.is_station));
        catalog_hash = catalog_hash.wrapping_mul(0x100000001b3);
    }
    catalog_hash
}

fn build_or_get_orbit_rings(
    elements: &[SatelliteElement],
    cap: usize,
    eff_t: f64,
    sun_dir_ecef: [f32; 3],
    ribbon_half: f64,
    revision: u64,
) -> (u64, Arc<Vec<RteTileVertex>>, Arc<Vec<u32>>) {
    let key = OrbitRingCacheKey {
        elem_count: cap,
        catalog_hash: hash_satellite_catalog(&elements[..cap]),
        first_epoch_bits: elements[0].epoch_unix_s.to_bits(),
        time_bucket: (eff_t / 2.0).floor() as i64,
        ribbon_bucket: (ribbon_half / 500.0).round() as i64,
    };
    ORBIT_RING_CACHE.with(|cell| {
        let mut slot = cell.borrow_mut();
        if let Some(ref entry) = *slot {
            if entry.key == key {
                let rev = if revision <= 2 {
                    revision
                } else {
                    entry.revision
                };
                return (rev, Arc::clone(&entry.vertices), Arc::clone(&entry.indices));
            }
        }
        let segs = 48usize;
        let mut orbit_verts = Vec::with_capacity(12 * segs * 4);
        let mut orbit_inds = Vec::with_capacity(12 * segs * 6);
        let mut ring_pts = Vec::with_capacity(segs);
        for (idx, elem) in elements.iter().take(120).enumerate() {
            if !elem.is_station && idx >= 4 {
                continue;
            }
            let period_s = 86_400.0 / elem.mean_motion_rev_day.max(0.1);
            ring_pts.clear();
            for s in 0..segs {
                let sample_t = eff_t + (s as f64 / segs as f64) * period_s;
                let (p_s, _, _) = propagate_satellite_ecef_core(elem, sample_t, sun_dir_ecef);
                ring_pts.push(DVec3::new(p_s[0], p_s[1], p_s[2]));
            }
            for i in 0..segs {
                let p0 = ring_pts[i];
                let p1 = ring_pts[(i + 1) % segs];
                let radial = p0.normalize().scale(ribbon_half);
                let a = p0.sub(radial);
                let b = p0.add(radial);
                let c = p1.add(radial);
                let d = p1.sub(radial);
                let v0 = orbit_verts.len() as u32;
                for v in [a, b, c, d] {
                    orbit_verts.push(RteTileVertex::new(
                        [v.x as f32, v.y as f32, v.z as f32],
                        [0.0, 0.0, 1.0],
                        [0.5, 0.5],
                    ));
                }
                orbit_inds.extend_from_slice(&[v0, v0 + 1, v0 + 2, v0, v0 + 2, v0 + 3]);
            }
        }
        let v_arc = Arc::new(orbit_verts);
        let i_arc = Arc::new(orbit_inds);
        *slot = Some(OrbitRingCacheEntry {
            key,
            revision,
            vertices: Arc::clone(&v_arc),
            indices: Arc::clone(&i_arc),
        });
        (revision, v_arc, i_arc)
    })
}

/// Builds 3D dynamic meshes for real orbital satellites & station orbit tracks around Earth.
///
/// Automatically fades away via `local_25d_blend` and produces zero meshes once entered into 2.5D.
#[allow(clippy::too_many_arguments)]
pub fn build_3d_satellites_meshes(
    unix_utc_s: f64,
    sun_dir_ecef: [f32; 3],
    camera_range_m: f64,
    local_25d_blend: f32,
    satellites_visible: bool,
    orbits_visible: bool,
    satellite_scale_m: f32,
    elements: &[SatelliteElement],
    revision: u64,
) -> Vec<RetainedDynamicMesh> {
    if !satellites_visible || elements.is_empty() {
        return Vec::new();
    }
    let t = (local_25d_blend / 0.85).clamp(0.0, 1.0);
    let space_fade = 1.0 - t * t * (3.0 - 2.0 * t);
    if space_fade <= 0.01 {
        return Vec::new();
    }
    let eff_t = if unix_utc_s.abs() > 1_000_000.0 {
        unix_utc_s
    } else {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(1_767_225_600.0)
    };

    let beacon_r = (satellite_scale_m as f64) * (camera_range_m / 11_000_000.0).clamp(0.18, 2.2);
    let cap = elements.len().min(120);
    let mut sunlit_verts = Vec::with_capacity(cap * 6);
    let mut sunlit_inds = Vec::with_capacity(cap * 24);
    let mut eclipse_verts = Vec::new();
    let mut eclipse_inds = Vec::new();

    for elem in elements.iter().take(120) {
        let (ecef_m, _, sunlit) = propagate_satellite_ecef_core(elem, eff_t, sun_dir_ecef);
        let pos = DVec3::new(ecef_m[0], ecef_m[1], ecef_m[2]);
        let r_scale = if elem.is_station {
            beacon_r * 1.45
        } else {
            beacon_r
        };
        if sunlit {
            append_octahedron(pos, r_scale, &mut sunlit_verts, &mut sunlit_inds);
        } else {
            append_octahedron(pos, r_scale * 0.85, &mut eclipse_verts, &mut eclipse_inds);
        }
    }

    let mut out = Vec::with_capacity(3);
    if orbits_visible {
        let ribbon_half = (beacon_r * 0.12).max(4_000.0);
        let (orb_rev, orb_verts, orb_inds) =
            build_or_get_orbit_rings(elements, cap, eff_t, sun_dir_ecef, ribbon_half, revision);
        if !orb_verts.is_empty() {
            out.push(RetainedDynamicMesh {
                id: 0x9E47_1003,
                revision: orb_rev,
                anchor_ecef: [0.0, 0.0, 0.0],
                vertices: orb_verts,
                indices: orb_inds,
                color: [0.36, 0.78, 0.98, 0.16 * space_fade],
                unlit: true,
            });
        }
    }
    if !sunlit_verts.is_empty() {
        out.push(RetainedDynamicMesh {
            id: 0x9E47_1001,
            revision,
            anchor_ecef: [0.0, 0.0, 0.0],
            vertices: Arc::new(sunlit_verts),
            indices: Arc::new(sunlit_inds),
            color: [0.46, 0.92, 1.0, 0.96 * space_fade],
            unlit: true,
        });
    }
    if !eclipse_verts.is_empty() {
        out.push(RetainedDynamicMesh {
            id: 0x9E47_1002,
            revision,
            anchor_ecef: [0.0, 0.0, 0.0],
            vertices: Arc::new(eclipse_verts),
            indices: Arc::new(eclipse_inds),
            color: [1.0, 0.68, 0.34, 0.85 * space_fade],
            unlit: true,
        });
    }
    out
}
