//! Real-time orbital satellite catalog, Keplerian + J2 secular propagator,
//! asynchronous CelesTrak GP JSON feed updater, and 3D dynamic mesh builder.
//!
//! Orbital parameters originate from US Government / USSPACECOM public-domain
//! General Perturbations (GP) elements (embedded snapshot + live CelesTrak feed).

mod catalog_data;
mod store_mesh;

use strata_render::camera64::EARTH_RADIUS_M;

use crate::astro::greenwich_mean_sidereal_time_rad as gmst_rad;

pub use self::catalog_data::embedded_satellite_elements;
pub use self::store_mesh::{build_3d_satellites_meshes, SatelliteCatalogStore};

/// Public CelesTrak General Perturbations JSON feed for crewed stations & bright satellites.
pub const DEFAULT_CELESTRAK_STATIONS_URL: &str =
    "https://celestrak.org/NORAD/elements/gp.php?GROUP=stations&FORMAT=json";
/// Secondary public CelesTrak GP feed of ~150 brightest naked-eye/benchmark satellites.
pub const DEFAULT_CELESTRAK_VISUAL_URL: &str =
    "https://celestrak.org/NORAD/elements/gp.php?GROUP=visual&FORMAT=json";

const MU_EARTH_M3_S2: f64 = 3.986_004_418e14;
const J2_EARTH: f64 = 1.082_626_68e-3;

/// One spacecraft's mean Keplerian / General Perturbations orbital elements.
#[derive(Debug, Clone, PartialEq)]
pub struct SatelliteElement {
    pub name: String,
    pub epoch_unix_s: f64,
    /// Mean motion in revolutions per solar day.
    pub mean_motion_rev_day: f64,
    pub eccentricity: f64,
    pub inclination_deg: f64,
    pub raan_deg: f64,
    pub arg_perigee_deg: f64,
    pub mean_anomaly_deg: f64,
    pub is_station: bool,
}

/// Propagated spacecraft state in ECEF coordinates (WGS84 metres).
#[derive(Debug, Clone, PartialEq)]
pub struct PropagatedSatellite {
    pub name: String,
    pub ecef_m: [f64; 3],
    pub altitude_m: f64,
    pub sunlit: bool,
    pub is_station: bool,
}

/// Converts a UTC civil date-time to UNIX epoch seconds (Howard Hinnant algorithm).
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = y - if m <= 2 { 1 } else { 0 };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Parses an ISO-8601 CelesTrak GP `EPOCH` (`YYYY-MM-DDTHH:MM:SS.ffffff`) into UNIX UTC seconds.
pub fn parse_gp_epoch_unix_s(iso: &str) -> Option<f64> {
    let s = iso.trim();
    let (date_part, time_part) = s.split_once('T')?;
    let mut dp = date_part.split('-');
    let y: i64 = dp.next()?.parse().ok()?;
    let m: i64 = dp.next()?.parse().ok()?;
    let d: i64 = dp.next()?.parse().ok()?;
    let time_clean = time_part.trim_end_matches('Z');
    let mut tp = time_clean.split(':');
    let hh: f64 = tp.next()?.parse().ok()?;
    let mm: f64 = tp.next()?.parse().ok()?;
    let ss: f64 = tp.next()?.parse().ok()?;
    let days = days_from_civil(y, m, d) as f64;
    Some(days * 86_400.0 + hh * 3_600.0 + mm * 60.0 + ss)
}

fn extract_json_str(obj: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\"");
    let pos = obj.find(&pat)?;
    let rest = &obj[pos + pat.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    let inner = after.strip_prefix('"')?;
    let end = inner.find('"')?;
    Some(inner[..end].to_string())
}

fn extract_json_f64(obj: &str, key: &str) -> Option<f64> {
    let pat = format!("\"{key}\"");
    let pos = obj.find(&pat)?;
    let rest = &obj[pos + pat.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    let end = after
        .find(|c: char| {
            !(c.is_ascii_digit() || c == '.' || c == '-' || c == '+' || c == 'e' || c == 'E')
        })
        .unwrap_or(after.len());
    after[..end].parse::<f64>().ok()
}

/// Parses CelesTrak OMM GP JSON text into [`SatelliteElement`] records without external crates.
pub fn parse_celestrak_gp_json(json: &str, mark_stations: bool) -> Vec<SatelliteElement> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut start_idx = None;
    let mut in_str = false;
    let mut escape = false;
    for (idx, ch) in json.char_indices() {
        if escape {
            escape = false;
            continue;
        }
        if in_str {
            if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '{' => {
                if depth == 0 {
                    start_idx = Some(idx);
                }
                depth += 1;
            }
            '}' => {
                depth -= 1;
                if depth == 0 {
                    if let Some(st) = start_idx.take() {
                        let obj = &json[st..=idx];
                        if let (
                            Some(name),
                            Some(epoch_s),
                            Some(mm),
                            Some(ecc),
                            Some(inc),
                            Some(raan),
                            Some(argp),
                            Some(ma),
                        ) = (
                            extract_json_str(obj, "OBJECT_NAME"),
                            extract_json_str(obj, "EPOCH").and_then(|s| parse_gp_epoch_unix_s(&s)),
                            extract_json_f64(obj, "MEAN_MOTION"),
                            extract_json_f64(obj, "ECCENTRICITY"),
                            extract_json_f64(obj, "INCLINATION"),
                            extract_json_f64(obj, "RA_OF_ASC_NODE"),
                            extract_json_f64(obj, "ARG_OF_PERICENTER"),
                            extract_json_f64(obj, "MEAN_ANOMALY"),
                        ) {
                            if mm > 0.1 && mm < 18.0 && (0.0..0.9).contains(&ecc) {
                                let upper = name.to_ascii_uppercase();
                                let is_station = mark_stations
                                    || upper.contains("ISS")
                                    || upper.contains("TIANGONG")
                                    || upper.contains("HST")
                                    || upper.contains("NOAA-20")
                                    || upper.contains("GOES-16");
                                out.push(SatelliteElement {
                                    name,
                                    epoch_unix_s: epoch_s,
                                    mean_motion_rev_day: mm,
                                    eccentricity: ecc,
                                    inclination_deg: inc,
                                    raan_deg: raan,
                                    arg_perigee_deg: argp,
                                    mean_anomaly_deg: ma,
                                    is_station,
                                });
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

/// Propagates `elem` with J2 secular perturbations at `unix_utc_s` and returns
/// `(ecef_m, altitude_m, sunlit)` without heap allocations.
pub(crate) fn propagate_satellite_ecef_core(
    elem: &SatelliteElement,
    unix_utc_s: f64,
    sun_dir_ecef: [f32; 3],
) -> ([f64; 3], f64, bool) {
    let n_rad_s = (elem.mean_motion_rev_day * std::f64::consts::TAU) / 86_400.0;
    let a_m = (MU_EARTH_M3_S2 / (n_rad_s * n_rad_s))
        .cbrt()
        .max(EARTH_RADIUS_M + 160_000.0);
    let e = elem.eccentricity.clamp(0.0, 0.85);
    let inc = elem.inclination_deg.to_radians();
    let p_m = a_m * (1.0 - e * e);

    // J2 secular nodal regression and apsidal precession rates
    let re = EARTH_RADIUS_M;
    let j2_factor = 1.5 * J2_EARTH * (re / p_m).powi(2) * n_rad_s;
    let domega_dt = -j2_factor * inc.cos();
    let dw_dt = j2_factor * (2.0 - 2.5 * inc.sin().powi(2));

    let dt_s = unix_utc_s - elem.epoch_unix_s;
    let raan = elem.raan_deg.to_radians() + domega_dt * dt_s;
    let argp = elem.arg_perigee_deg.to_radians() + dw_dt * dt_s;
    let mean_anom =
        (elem.mean_anomaly_deg.to_radians() + n_rad_s * dt_s).rem_euclid(std::f64::consts::TAU);

    // Solve Kepler's equation E - e sin(E) = M via Newton-Raphson
    let mut e_anom = mean_anom + e * mean_anom.sin();
    for _ in 0..6 {
        let f = e_anom - e * e_anom.sin() - mean_anom;
        let fp = 1.0 - e * e_anom.cos();
        e_anom -= f / fp.max(1e-8);
    }

    let cos_e = e_anom.cos();
    let sin_e = e_anom.sin();
    let sqrt_1_e2 = (1.0 - e * e).max(1e-6).sqrt();
    let r = a_m * (1.0 - e * cos_e);
    let nu = (sqrt_1_e2 * sin_e).atan2(cos_e - e);
    let u_orb = argp + nu;

    let (sin_o, cos_o) = raan.sin_cos();
    let (sin_i, cos_i) = inc.sin_cos();
    let (sin_u, cos_u) = u_orb.sin_cos();

    // ECI position
    let x_eci = r * (cos_o * cos_u - sin_o * sin_u * cos_i);
    let y_eci = r * (sin_o * cos_u + cos_o * sin_u * cos_i);
    let z_eci = r * (sin_u * sin_i);

    // Rotate ECI -> ECEF around Z by +GMST
    let theta = gmst_rad(unix_utc_s);
    let (sin_g, cos_g) = theta.sin_cos();
    let x = cos_g * x_eci + sin_g * y_eci;
    let y = -sin_g * x_eci + cos_g * y_eci;
    let z = z_eci;

    // Cylindrical Earth shadow test for sunlit illumination color
    let s_dot_r =
        x * sun_dir_ecef[0] as f64 + y * sun_dir_ecef[1] as f64 + z * sun_dir_ecef[2] as f64;
    let r_perp_sq = (x * x + y * y + z * z) - s_dot_r * s_dot_r;
    let sunlit = s_dot_r >= 0.0 || r_perp_sq >= re * re * 0.99;

    ([x, y, z], r - EARTH_RADIUS_M, sunlit)
}

/// Propagates `elem` with J2 secular perturbations at `unix_utc_s` and transforms ECI -> ECEF.
pub fn propagate_satellite_ecef(
    elem: &SatelliteElement,
    unix_utc_s: f64,
    sun_dir_ecef: [f32; 3],
) -> PropagatedSatellite {
    let (ecef_m, altitude_m, sunlit) =
        propagate_satellite_ecef_core(elem, unix_utc_s, sun_dir_ecef);
    PropagatedSatellite {
        name: elem.name.clone(),
        ecef_m,
        altitude_m,
        sunlit,
        is_station: elem.is_station,
    }
}
