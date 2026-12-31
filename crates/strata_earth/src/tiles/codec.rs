use super::data::TileElevation;
use super::source::TileError;
use crate::geodesy::TileKey;

/// Converts a slippy/quadtree [`TileKey`] into a Bing Maps QuadKey string (`'0'..='3'` digits).
pub fn tile_key_to_quadkey(key: TileKey) -> String {
    if key.level == 0 {
        return String::new();
    }
    let mut qk = String::with_capacity(key.level as usize);
    for i in (0..key.level).rev() {
        let mask = 1u32 << i;
        let mut digit = 0u8;
        if (key.x & mask) != 0 {
            digit |= 1;
        }
        if (key.y & mask) != 0 {
            digit |= 2;
        }
        qk.push((b'0' + digit) as char);
    }
    qk
}

#[inline]
pub(crate) fn template_requires_api_key(template: &str) -> bool {
    template.contains("{api_key}")
        || template.contains("{apikey}")
        || template.contains("{access_token}")
        || template.contains("{token}")
}

/// Formats a Slippy Map XYZ, TMS (`{-y}`), WMTS, QuadKey (`{quadkey}`), or API-key template URL.
///
/// Supported tokens:
/// - `{z}` / `{TileMatrix}`: tile zoom level
/// - `{x}` / `{TileCol}`: tile column index
/// - `{y}` / `{TileRow}`: tile row index (XYZ top-to-bottom)
/// - `{-y}`: TMS inverted row index `(1 << z) - 1 - y`
/// - `{quadkey}` / `{q}`: Bing Maps QuadKey string
/// - `{s}`: subdomain round-robin
/// - `{api_key}` / `{apikey}` / `{access_token}` / `{token}`: API key substitution
pub fn format_tile_url(
    template: &str,
    key: TileKey,
    subdomains: &[String],
    subdomain_counter: &mut usize,
    api_key: Option<&str>,
) -> String {
    let per_axis = 1u32 << key.level.min(31);
    let tms_y = per_axis.saturating_sub(1).saturating_sub(key.y);
    let quadkey = if template.contains("{quadkey}") || template.contains("{q}") {
        tile_key_to_quadkey(key)
    } else {
        String::new()
    };

    let mut url = template
        .replace("{z}", &key.level.to_string())
        .replace("{x}", &key.x.to_string())
        .replace("{y}", &key.y.to_string())
        .replace("{-y}", &tms_y.to_string())
        .replace("{TileMatrix}", &key.level.to_string())
        .replace("{TileCol}", &key.x.to_string())
        .replace("{TileRow}", &key.y.to_string())
        .replace("{quadkey}", &quadkey)
        .replace("{q}", &quadkey);

    if let Some(k) = api_key {
        url = url
            .replace("{api_key}", k)
            .replace("{apikey}", k)
            .replace("{access_token}", k)
            .replace("{token}", k);
    }

    if url.contains("{s}") {
        if !subdomains.is_empty() {
            let sub = &subdomains[*subdomain_counter % subdomains.len()];
            *subdomain_counter += 1;
            url = url.replace("{s}", sub);
        } else {
            url = url.replace("{s}", "a");
        }
    }
    url
}

/// Formats a Slippy Map XYZ or WMTS URL template with a given TileKey.
pub fn format_slippy_url(
    template: &str,
    key: TileKey,
    subdomains: &[String],
    subdomain_counter: &mut usize,
) -> String {
    format_tile_url(template, key, subdomains, subdomain_counter, None)
}

/// Decodes standard 8-bit PNG byte streams into raw 32-bit RGBA pixels.
///
/// Implements RFC 2083 PNG decompression and reconstruction across Grayscale (0),
/// RGB (2), Indexed (3), Grayscale+Alpha (4), and RGBA (6) color types with standard
/// scanline filters (None, Sub, Up, Average, Paeth).
pub fn decode_png_to_rgba(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), TileError> {
    const PNG_SIG: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
    if bytes.len() < 8 || &bytes[0..8] != PNG_SIG {
        return Err(TileError::Decode("invalid PNG signature".to_string()));
    }

    let mut pos = 8;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut bit_depth = 8u8;
    let mut color_type = 6u8;
    let mut palette = Vec::new();
    let mut idat_data = Vec::new();

    while pos + 8 <= bytes.len() {
        let chunk_len =
            u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
                as usize;
        let chunk_type = &bytes[pos + 4..pos + 8];
        pos += 8;
        if pos + chunk_len > bytes.len() {
            return Err(TileError::Decode("truncated PNG chunk".to_string()));
        }
        let data = &bytes[pos..pos + chunk_len];
        pos += chunk_len + 4; // Skip chunk data + 4-byte CRC

        match chunk_type {
            b"IHDR" => {
                if data.len() < 13 {
                    return Err(TileError::Decode("invalid IHDR chunk length".to_string()));
                }
                width = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
                height = u32::from_be_bytes([data[4], data[5], data[6], data[7]]);
                bit_depth = data[8];
                color_type = data[9];
                let compression = data[10];
                let filter = data[11];
                let interlace = data[12];
                if compression != 0 || filter != 0 || interlace != 0 {
                    return Err(TileError::Decode(
                        "unsupported PNG compression/filter/interlace mode".to_string(),
                    ));
                }
            }
            b"PLTE" => {
                palette.extend_from_slice(data);
            }
            b"IDAT" => {
                idat_data.extend_from_slice(data);
            }
            b"IEND" => break,
            _ => {}
        }
    }

    if width == 0 || height == 0 || idat_data.is_empty() {
        return Err(TileError::Decode(
            "missing IHDR or IDAT in PNG data".to_string(),
        ));
    }

    if bit_depth != 8 {
        return Err(TileError::Decode(format!(
            "unsupported bit depth {bit_depth}, only 8-bit PNGs are supported"
        )));
    }

    let channels: usize = match color_type {
        0 => 1, // Grayscale
        2 => 3, // RGB
        3 => 1, // Indexed
        4 => 2, // Grayscale + Alpha
        6 => 4, // RGBA
        _ => {
            return Err(TileError::Decode(format!(
                "unsupported PNG color type {color_type}"
            )))
        }
    };

    use std::io::Read;
    let mut decoder = flate2::read::ZlibDecoder::new(&idat_data[..]);
    let mut decompressed = Vec::new();
    decoder
        .read_to_end(&mut decompressed)
        .map_err(|e| TileError::Decode(format!("zlib decompression failed: {e}")))?;

    let stride = width as usize * channels;
    let expected_len = height as usize * (stride + 1);
    if decompressed.len() < expected_len {
        return Err(TileError::Decode(format!(
            "incomplete scanline data: expected {expected_len}, got {}",
            decompressed.len()
        )));
    }

    let raw_scanlines = unfilter_png_scanlines(&decompressed, height as usize, stride, channels)?;
    let rgba = expand_png_to_rgba(
        &raw_scanlines,
        width as usize * height as usize,
        color_type,
        &palette,
    );

    Ok((width, height, rgba))
}

fn unfilter_png_scanlines(
    decompressed: &[u8],
    height: usize,
    stride: usize,
    channels: usize,
) -> Result<Vec<u8>, TileError> {
    let mut raw_scanlines = vec![0u8; height * stride];
    let mut prev_row = vec![0u8; stride];

    for y in 0..height {
        let src_row_start = y * (stride + 1);
        let filter_type = decompressed[src_row_start];
        let src_row = &decompressed[src_row_start + 1..src_row_start + 1 + stride];
        let dst_row_start = y * stride;

        for x in 0..stride {
            let a = if x >= channels {
                raw_scanlines[dst_row_start + x - channels]
            } else {
                0
            };
            let b = prev_row[x];
            let c = if x >= channels {
                prev_row[x - channels]
            } else {
                0
            };

            let filtered = src_row[x];
            let reconstructed = match filter_type {
                0 => filtered,
                1 => filtered.wrapping_add(a),
                2 => filtered.wrapping_add(b),
                3 => filtered.wrapping_add(((a as u16 + b as u16) / 2) as u8),
                4 => {
                    let p = a as i16 + b as i16 - c as i16;
                    let pa = (p - a as i16).abs();
                    let pb = (p - b as i16).abs();
                    let pc = (p - c as i16).abs();
                    let pr = if pa <= pb && pa <= pc {
                        a
                    } else if pb <= pc {
                        b
                    } else {
                        c
                    };
                    filtered.wrapping_add(pr)
                }
                _ => {
                    return Err(TileError::Decode(format!(
                        "unknown PNG filter {filter_type}"
                    )))
                }
            };
            raw_scanlines[dst_row_start + x] = reconstructed;
        }
        prev_row.copy_from_slice(&raw_scanlines[dst_row_start..dst_row_start + stride]);
    }
    Ok(raw_scanlines)
}

fn expand_png_to_rgba(
    raw_scanlines: &[u8],
    pixel_count: usize,
    color_type: u8,
    palette: &[u8],
) -> Vec<u8> {
    let mut rgba = vec![255u8; pixel_count * 4];

    match color_type {
        0 => {
            // Grayscale
            for i in 0..pixel_count {
                let g = raw_scanlines[i];
                rgba[i * 4] = g;
                rgba[i * 4 + 1] = g;
                rgba[i * 4 + 2] = g;
                rgba[i * 4 + 3] = 255;
            }
        }
        2 => {
            // RGB
            for i in 0..pixel_count {
                rgba[i * 4] = raw_scanlines[i * 3];
                rgba[i * 4 + 1] = raw_scanlines[i * 3 + 1];
                rgba[i * 4 + 2] = raw_scanlines[i * 3 + 2];
                rgba[i * 4 + 3] = 255;
            }
        }
        3 => {
            // Indexed
            for i in 0..pixel_count {
                let idx = raw_scanlines[i] as usize;
                if idx * 3 + 2 < palette.len() {
                    rgba[i * 4] = palette[idx * 3];
                    rgba[i * 4 + 1] = palette[idx * 3 + 1];
                    rgba[i * 4 + 2] = palette[idx * 3 + 2];
                }
                rgba[i * 4 + 3] = 255;
            }
        }
        4 => {
            // Grayscale + Alpha
            for i in 0..pixel_count {
                let g = raw_scanlines[i * 2];
                let a = raw_scanlines[i * 2 + 1];
                rgba[i * 4] = g;
                rgba[i * 4 + 1] = g;
                rgba[i * 4 + 2] = g;
                rgba[i * 4 + 3] = a;
            }
        }
        6 => {
            // RGBA
            rgba.copy_from_slice(&raw_scanlines[..pixel_count * 4]);
        }
        _ => unreachable!(),
    }
    rgba
}

/// Decodes Mapbox Terrain-RGB pixels into metric elevations.
///
/// Uses the standard Terrain-RGB equation:
/// `height = -10000.0 + (R * 65536.0 + G * 256.0 + B) * 0.1`
pub fn decode_terrain_rgb(width: u32, height: u32, rgba_pixels: &[u8]) -> TileElevation {
    let count = width as usize * height as usize;
    let mut heights_m = Vec::with_capacity(count);
    for i in 0..count {
        let r = rgba_pixels[i * 4] as f32;
        let g = rgba_pixels[i * 4 + 1] as f32;
        let b = rgba_pixels[i * 4 + 2] as f32;
        let h = -10000.0 + (r * 65536.0 + g * 256.0 + b) * 0.1;
        heights_m.push(h);
    }
    TileElevation {
        width,
        height,
        heights_m,
    }
}

/// Decodes Mapzen/AWS Terrarium PNG pixels into metric elevations.
///
/// Uses the standard Terrarium equation:
/// `height = (R * 256.0 + G + B / 256.0) - 32768.0`
pub fn decode_terrarium(width: u32, height: u32, rgba_pixels: &[u8]) -> TileElevation {
    let count = width as usize * height as usize;
    let mut heights_m = Vec::with_capacity(count);
    for i in 0..count {
        let r = rgba_pixels[i * 4] as f32;
        let g = rgba_pixels[i * 4 + 1] as f32;
        let b = rgba_pixels[i * 4 + 2] as f32;
        let h = (r * 256.0 + g + b / 256.0) - 32768.0;
        heights_m.push(h);
    }
    TileElevation {
        width,
        height,
        heights_m,
    }
}


/// Detects provider placeholder tiles such as ArcGIS `"Map data not yet available"` /
/// `"Map data not available"` responses (returned with HTTP 200 and a uniform neutral-grey
/// background with optional centered greyscale text) so they are treated as missing
/// tiles and cleanly fall back to lower-zoom ancestor imagery.
pub fn is_unavailable_placeholder_tile(width: u32, height: u32, rgba: &[u8]) -> bool {
    let w = width as usize;
    let h = height as usize;
    if w < 64 || h < 64 || rgba.len() < w * h * 4 {
        return false;
    }

    let border_rows = (h / 5).max(8);
    let mut border_sum = 0u64;
    let mut border_count = 0u64;
    let mut border_min = 255u8;
    let mut border_max = 0u8;

    for y in (0..border_rows).chain((h - border_rows)..h) {
        let row_off = y * w * 4;
        for x in (0..w).step_by(2) {
            let idx = row_off + x * 4;
            let r = rgba[idx];
            let g = rgba[idx + 1];
            let b = rgba[idx + 2];
            let a = rgba[idx + 3];
            if a < 240 {
                return false;
            }
            let cmax = r.max(g).max(b);
            let cmin = r.min(g).min(b);
            if cmax - cmin > 4 {
                return false;
            }
            let luma = ((r as u16 + g as u16 + b as u16) / 3) as u8;
            border_sum += luma as u64;
            border_count += 1;
            border_min = border_min.min(luma);
            border_max = border_max.max(luma);
        }
    }

    if border_count == 0 {
        return false;
    }
    let bg_mean = (border_sum as f32) / (border_count as f32);
    if !(125.0..=246.0).contains(&bg_mean) {
        return false;
    }
    if border_max.saturating_sub(border_min) > 6 {
        return false;
    }

    let mut border_abs_diff = 0.0f32;
    let mut mad_count = 0u32;
    for y in (0..border_rows).chain((h - border_rows)..h) {
        let row_off = y * w * 4;
        for x in (0..w).step_by(4) {
            let idx = row_off + x * 4;
            let luma =
                (rgba[idx] as f32 + rgba[idx + 1] as f32 + rgba[idx + 2] as f32) * (1.0 / 3.0);
            border_abs_diff += (luma - bg_mean).abs();
            mad_count += 1;
        }
    }
    let border_mad = border_abs_diff / (mad_count.max(1) as f32);
    if border_mad > 1.0 {
        return false;
    }

    let mut total_samples = 0u32;
    let mut achromatic_samples = 0u32;
    let mut bg_matching_samples = 0u32;
    let mut text_contrast_samples = 0u32;

    let mid_y0 = h / 4;
    let mid_y1 = h - h / 4;
    for y in (0..h).step_by(2) {
        let row_off = y * w * 4;
        let in_mid = y >= mid_y0 && y < mid_y1;
        for x in (0..w).step_by(2) {
            let idx = row_off + x * 4;
            let r = rgba[idx];
            let g = rgba[idx + 1];
            let b = rgba[idx + 2];
            let cmax = r.max(g).max(b);
            let cmin = r.min(g).min(b);
            total_samples += 1;
            if cmax - cmin <= 6 {
                achromatic_samples += 1;
            }
            let luma = (r as f32 + g as f32 + b as f32) * (1.0 / 3.0);
            let diff = (luma - bg_mean).abs();
            if diff <= 3.5 {
                bg_matching_samples += 1;
            } else if in_mid && diff >= 10.0 {
                text_contrast_samples += 1;
            }
        }
    }

    if total_samples == 0 {
        return false;
    }
    let achromatic_ratio = (achromatic_samples as f32) / (total_samples as f32);
    let bg_ratio = (bg_matching_samples as f32) / (total_samples as f32);

    achromatic_ratio >= 0.975
        && bg_ratio >= 0.86
        && (text_contrast_samples >= 8 || bg_ratio >= 0.995)
}
