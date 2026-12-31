use super::builtin_cities::BUILTIN_CITY_LABELS;
use super::builtin_features::BUILTIN_FEATURE_LABELS;
use super::builtin_world::BUILTIN_WORLD_LABELS;
use super::{label_id_hash, EarthLabelKind, EarthMapLabel};

pub(super) type LabelTuple = (
    &'static str,
    Option<&'static str>,
    EarthLabelKind,
    f64,
    f64,
    f64,
    f64,
    f64,
    u16,
);

/// Returns the built-in public-domain world label gazetteer.
pub fn builtin_world_labels() -> Vec<EarthMapLabel> {
    BUILTIN_WORLD_LABELS
        .iter()
        .chain(BUILTIN_CITY_LABELS.iter())
        .chain(BUILTIN_FEATURE_LABELS.iter())
        .map(
            |&(
                text,
                subtitle,
                kind,
                lat_deg,
                lon_deg,
                elevation_m,
                min_alt_m,
                max_alt_m,
                priority,
            )| {
                EarthMapLabel {
                    id: label_id_hash(kind, text, lat_deg, lon_deg),
                    text: text.to_string(),
                    subtitle: subtitle.map(ToString::to_string),
                    kind,
                    lat_deg,
                    lon_deg,
                    elevation_m,
                    min_alt_m,
                    max_alt_m,
                    priority,
                }
            },
        )
        .collect()
}
