//! Local-space AABB Bounding Volume Hierarchy (`MeshBvh`) and analytical primitive
//! intersection helpers for exact, O(log N) raycasting against 3D meshes and assemblies.

use strata_render::scene3d::RteTileVertex;

/// Maximum triangles stored directly in a leaf node before splitting.
const BVH_LEAF_MAX_TRIS: usize = 4;
/// Maximum iterative traversal stack depth.
const BVH_MAX_STACK: usize = 64;

/// Compact flat node in a [`MeshBvh`].
#[derive(Debug, Clone, Copy)]
struct BvhNode {
    min: [f32; 3],
    max: [f32; 3],
    /// When `count > 0`: first index into `MeshBvh::tri_indices`.
    /// When `count == 0`: index of left child (`right = left + 1`).
    left_or_first: u32,
    count: u32,
}

/// Analytical local-space primitive shape metadata for exact O(1) intersection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AnalyticalShape {
    Box {
        min: [f64; 3],
        max: [f64; 3],
    },
    Ellipsoid {
        center: [f64; 3],
        radii: [f64; 3],
    },
    Cylinder {
        radius_top: f64,
        radius_bottom: f64,
        z_min: f64,
        z_max: f64,
    },
    Capsule {
        radius: f64,
        z_a: f64,
        z_b: f64,
    },
    Plane {
        half_w: f64,
        half_d: f64,
    },
}

/// Local-space triangle BVH built once per registered mesh asset.
#[derive(Debug, Clone, Default)]
pub struct MeshBvh {
    nodes: Vec<BvhNode>,
    /// Permutation of triangle indices (each entry `t` corresponds to `indices[3*t..3*t+3]`).
    tri_indices: Vec<u32>,
    /// Optional exact analytical intersection shape for built-in primitives.
    pub analytical: Option<AnalyticalShape>,
}

impl MeshBvh {
    /// Builds a [`MeshBvh`] from canonical vertex and triangle index buffers.
    pub fn build(
        vertices: &[RteTileVertex],
        indices: &[u32],
        analytical: Option<AnalyticalShape>,
    ) -> Self {
        let tri_count = indices.len() / 3;
        if tri_count == 0 || vertices.is_empty() {
            return Self {
                nodes: Vec::new(),
                tri_indices: Vec::new(),
                analytical,
            };
        }

        let mut tri_bounds: Vec<([f32; 3], [f32; 3], [f32; 3])> = Vec::with_capacity(tri_count);
        let mut tri_indices: Vec<u32> = Vec::with_capacity(tri_count);

        for t in 0..tri_count {
            let i0 = indices[t * 3] as usize;
            let i1 = indices[t * 3 + 1] as usize;
            let i2 = indices[t * 3 + 2] as usize;
            if i0 >= vertices.len() || i1 >= vertices.len() || i2 >= vertices.len() {
                continue;
            }
            let p0 = vertices[i0].position();
            let p1 = vertices[i1].position();
            let p2 = vertices[i2].position();
            let mn = [
                p0[0].min(p1[0]).min(p2[0]),
                p0[1].min(p1[1]).min(p2[1]),
                p0[2].min(p1[2]).min(p2[2]),
            ];
            let mx = [
                p0[0].max(p1[0]).max(p2[0]),
                p0[1].max(p1[1]).max(p2[1]),
                p0[2].max(p1[2]).max(p2[2]),
            ];
            let c = [
                (p0[0] + p1[0] + p2[0]) * (1.0 / 3.0),
                (p0[1] + p1[1] + p2[1]) * (1.0 / 3.0),
                (p0[2] + p1[2] + p2[2]) * (1.0 / 3.0),
            ];
            tri_bounds.push((mn, mx, c));
            tri_indices.push(t as u32);
        }

        if tri_indices.is_empty() {
            return Self {
                nodes: Vec::new(),
                tri_indices: Vec::new(),
                analytical,
            };
        }

        // Map original triangle id -> compact index in tri_bounds
        let mut compact_ids: Vec<usize> = (0..tri_bounds.len()).collect();
        let mut nodes = Vec::with_capacity((tri_bounds.len() * 2).min(131_072));
        nodes.push(BvhNode {
            min: [0.0; 3],
            max: [0.0; 3],
            left_or_first: 0,
            count: compact_ids.len() as u32,
        });

        Self::subdivide(
            0,
            0,
            compact_ids.len(),
            0,
            &tri_bounds,
            &mut compact_ids,
            &mut nodes,
        );

        let ordered_tris: Vec<u32> = compact_ids.iter().map(|&ci| tri_indices[ci]).collect();
        Self {
            nodes,
            tri_indices: ordered_tris,
            analytical,
        }
    }

    #[inline]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub fn triangle_count(&self) -> usize {
        self.tri_indices.len()
    }

    fn subdivide(
        node_idx: usize,
        start: usize,
        count: usize,
        depth: usize,
        tri_bounds: &[([f32; 3], [f32; 3], [f32; 3])],
        compact_ids: &mut [usize],
        nodes: &mut Vec<BvhNode>,
    ) {
        let mut min_b = [f32::INFINITY; 3];
        let mut max_b = [f32::NEG_INFINITY; 3];
        let mut c_min = [f32::INFINITY; 3];
        let mut c_max = [f32::NEG_INFINITY; 3];

        for &ci in &compact_ids[start..start + count] {
            let (mn, mx, c) = tri_bounds[ci];
            for k in 0..3 {
                min_b[k] = min_b[k].min(mn[k]);
                max_b[k] = max_b[k].max(mx[k]);
                c_min[k] = c_min[k].min(c[k]);
                c_max[k] = c_max[k].max(c[k]);
            }
        }
        nodes[node_idx].min = min_b;
        nodes[node_idx].max = max_b;

        if count <= BVH_LEAF_MAX_TRIS || depth + 2 >= BVH_MAX_STACK {
            nodes[node_idx].left_or_first = start as u32;
            nodes[node_idx].count = count as u32;
            return;
        }

        let extent = [
            c_max[0] - c_min[0],
            c_max[1] - c_min[1],
            c_max[2] - c_min[2],
        ];
        let mut axis = 0usize;
        if extent[1] > extent[axis] {
            axis = 1;
        }
        if extent[2] > extent[axis] {
            axis = 2;
        }

        if extent[axis] <= 1e-6 {
            nodes[node_idx].left_or_first = start as u32;
            nodes[node_idx].count = count as u32;
            return;
        }

        let split_pos = 0.5 * (c_min[axis] + c_max[axis]);
        let mut left = start;
        let mut right = start + count;
        while left < right {
            if tri_bounds[compact_ids[left]].2[axis] < split_pos {
                left += 1;
            } else {
                right -= 1;
                compact_ids.swap(left, right);
            }
        }
        let mut left_count = left - start;
        if left_count == 0 || left_count == count {
            // Fall back to median nth-element split when centroids are skewed.
            let mid = count / 2;
            compact_ids[start..start + count].select_nth_unstable_by(mid, |&a, &b| {
                tri_bounds[a].2[axis]
                    .partial_cmp(&tri_bounds[b].2[axis])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            left_count = mid;
        }

        let left_child = nodes.len();
        nodes.push(BvhNode {
            min: [0.0; 3],
            max: [0.0; 3],
            left_or_first: start as u32,
            count: left_count as u32,
        });
        nodes.push(BvhNode {
            min: [0.0; 3],
            max: [0.0; 3],
            left_or_first: (start + left_count) as u32,
            count: (count - left_count) as u32,
        });
        nodes[node_idx].left_or_first = left_child as u32;
        nodes[node_idx].count = 0;

        Self::subdivide(
            left_child,
            start,
            left_count,
            depth + 1,
            tri_bounds,
            compact_ids,
            nodes,
        );
        Self::subdivide(
            left_child + 1,
            start + left_count,
            count - left_count,
            depth + 1,
            tri_bounds,
            compact_ids,
            nodes,
        );
    }

    /// Intersects a local-space ray `(lo, ld)` (NOT required to be unit length — `t` is in
    /// the same parameter units as the caller's world ray) against this mesh, returning the
    /// closest `(t, local_normal)` within `(1e-5, max_t)`.
    pub fn intersect_ray(
        &self,
        lo: [f64; 3],
        ld: [f64; 3],
        vertices: &[RteTileVertex],
        indices: &[u32],
        max_t: f64,
    ) -> Option<(f64, [f64; 3])> {
        if let Some(shape) = self.analytical {
            return intersect_analytical(lo, ld, shape, max_t);
        }
        if self.nodes.is_empty() {
            return None;
        }
        if ray_aabb_entry(lo, ld, self.nodes[0].min, self.nodes[0].max, max_t).is_none() {
            return None;
        }

        let mut best_t = max_t;
        let mut best_n: Option<[f64; 3]> = None;
        let mut stack = [0usize; BVH_MAX_STACK];
        let mut sp = 1usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let node = self.nodes[stack[sp]];
            if node.count > 0 {
                let first = node.left_or_first as usize;
                let end = first + node.count as usize;
                for &tri_id in &self.tri_indices[first..end] {
                    let base = (tri_id as usize) * 3;
                    let (Some(&i0), Some(&i1), Some(&i2)) =
                        (indices.get(base), indices.get(base + 1), indices.get(base + 2))
                    else {
                        continue;
                    };
                    let (Some(v0), Some(v1), Some(v2)) = (
                        vertices.get(i0 as usize),
                        vertices.get(i1 as usize),
                        vertices.get(i2 as usize),
                    ) else {
                        continue;
                    };
                    if let Some((t, n)) =
                        ray_triangle_mt(lo, ld, v0.position(), v1.position(), v2.position())
                    {
                        if t > 1e-5 && t < best_t {
                            best_t = t;
                            best_n = Some(n);
                        }
                    }
                }
            } else {
                let left_idx = node.left_or_first as usize;
                let right_idx = left_idx + 1;
                let left_t = ray_aabb_entry(
                    lo,
                    ld,
                    self.nodes[left_idx].min,
                    self.nodes[left_idx].max,
                    best_t,
                );
                let right_t = ray_aabb_entry(
                    lo,
                    ld,
                    self.nodes[right_idx].min,
                    self.nodes[right_idx].max,
                    best_t,
                );
                match (left_t, right_t) {
                    (Some(tl), Some(tr)) => {
                        if tl <= tr {
                            if sp + 2 <= BVH_MAX_STACK {
                                stack[sp] = right_idx;
                                stack[sp + 1] = left_idx;
                                sp += 2;
                            }
                        } else if sp + 2 <= BVH_MAX_STACK {
                            stack[sp] = left_idx;
                            stack[sp + 1] = right_idx;
                            sp += 2;
                        }
                    }
                    (Some(_), None) => {
                        if sp < BVH_MAX_STACK {
                            stack[sp] = left_idx;
                            sp += 1;
                        }
                    }
                    (None, Some(_)) => {
                        if sp < BVH_MAX_STACK {
                            stack[sp] = right_idx;
                            sp += 1;
                        }
                    }
                    (None, None) => {}
                }
            }
        }

        best_n.map(|n| (best_t, n))
    }
}

#[inline]
fn ray_aabb_entry(
    lo: [f64; 3],
    ld: [f64; 3],
    min_b: [f32; 3],
    max_b: [f32; 3],
    max_t: f64,
) -> Option<f64> {
    let mut t_min = 0.0_f64;
    let mut t_max = max_t;
    for k in 0..3 {
        let b0 = min_b[k] as f64 - 1e-4;
        let b1 = max_b[k] as f64 + 1e-4;
        if ld[k].abs() < 1e-12 {
            if lo[k] < b0 || lo[k] > b1 {
                return None;
            }
        } else {
            let inv = 1.0 / ld[k];
            let mut t1 = (b0 - lo[k]) * inv;
            let mut t2 = (b1 - lo[k]) * inv;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            t_min = t_min.max(t1);
            t_max = t_max.min(t2);
            if t_min > t_max {
                return None;
            }
        }
    }
    if t_max > 1e-5 {
        Some(t_min)
    } else {
        None
    }
}

#[inline]
pub(crate) fn ray_triangle_mt(
    lo: [f64; 3],
    ld: [f64; 3],
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
) -> Option<(f64, [f64; 3])> {
    let v0 = [p0[0] as f64, p0[1] as f64, p0[2] as f64];
    let e1 = [
        p1[0] as f64 - v0[0],
        p1[1] as f64 - v0[1],
        p1[2] as f64 - v0[2],
    ];
    let e2 = [
        p2[0] as f64 - v0[0],
        p2[1] as f64 - v0[1],
        p2[2] as f64 - v0[2],
    ];
    let h = [
        ld[1] * e2[2] - ld[2] * e2[1],
        ld[2] * e2[0] - ld[0] * e2[2],
        ld[0] * e2[1] - ld[1] * e2[0],
    ];
    let a = e1[0] * h[0] + e1[1] * h[1] + e1[2] * h[2];
    if a.abs() < 1e-12 {
        return None;
    }
    let f = 1.0 / a;
    let s = [lo[0] - v0[0], lo[1] - v0[1], lo[2] - v0[2]];
    let u = f * (s[0] * h[0] + s[1] * h[1] + s[2] * h[2]);
    if !(-1e-5..=1.00001).contains(&u) {
        return None;
    }
    let q = [
        s[1] * e1[2] - s[2] * e1[1],
        s[2] * e1[0] - s[0] * e1[2],
        s[0] * e1[1] - s[1] * e1[0],
    ];
    let v = f * (ld[0] * q[0] + ld[1] * q[1] + ld[2] * q[2]);
    if v < -1e-5 || u + v > 1.00001 {
        return None;
    }
    let t = f * (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]);
    let n = [
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0],
    ];
    Some((t, n))
}

fn intersect_analytical(
    lo: [f64; 3],
    ld: [f64; 3],
    shape: AnalyticalShape,
    max_t: f64,
) -> Option<(f64, [f64; 3])> {
    match shape {
        AnalyticalShape::Box { min, max } => intersect_box(lo, ld, min, max, max_t),
        AnalyticalShape::Ellipsoid { center, radii } => {
            intersect_ellipsoid(lo, ld, center, radii, max_t)
        }
        AnalyticalShape::Cylinder {
            radius_top,
            radius_bottom,
            z_min,
            z_max,
        } => intersect_frustum(lo, ld, radius_top, radius_bottom, z_min, z_max, max_t),
        AnalyticalShape::Capsule { radius, z_a, z_b } => {
            intersect_capsule(lo, ld, radius, z_a, z_b, max_t)
        }
        AnalyticalShape::Plane { half_w, half_d } => {
            if ld[2].abs() < 1e-12 {
                return None;
            }
            let t = -lo[2] / ld[2];
            if t <= 1e-5 || t >= max_t {
                return None;
            }
            let hx = lo[0] + ld[0] * t;
            let hy = lo[1] + ld[1] * t;
            if hx.abs() <= half_w + 1e-6 && hy.abs() <= half_d + 1e-6 {
                let nz = if ld[2] < 0.0 { 1.0 } else { -1.0 };
                Some((t, [0.0, 0.0, nz]))
            } else {
                None
            }
        }
    }
}

fn intersect_box(
    lo: [f64; 3],
    ld: [f64; 3],
    min_b: [f64; 3],
    max_b: [f64; 3],
    max_t: f64,
) -> Option<(f64, [f64; 3])> {
    let mut t_near = f64::NEG_INFINITY;
    let mut t_far = max_t;
    let mut near_axis = 0usize;
    let mut near_sign = -1.0_f64;
    let mut far_axis = 0usize;
    let mut far_sign = 1.0_f64;

    for k in 0..3 {
        if ld[k].abs() < 1e-12 {
            if lo[k] < min_b[k] || lo[k] > max_b[k] {
                return None;
            }
        } else {
            let inv = 1.0 / ld[k];
            let mut t1 = (min_b[k] - lo[k]) * inv;
            let mut t2 = (max_b[k] - lo[k]) * inv;
            let mut s1 = -1.0;
            let mut s2 = 1.0;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
                std::mem::swap(&mut s1, &mut s2);
            }
            if t1 > t_near {
                t_near = t1;
                near_axis = k;
                near_sign = s1;
            }
            if t2 < t_far {
                t_far = t2;
                far_axis = k;
                far_sign = s2;
            }
            if t_near > t_far {
                return None;
            }
        }
    }

    if t_near > 1e-5 && t_near < max_t {
        let mut n = [0.0; 3];
        n[near_axis] = near_sign;
        Some((t_near, n))
    } else if t_far > 1e-5 && t_far < max_t {
        let mut n = [0.0; 3];
        n[far_axis] = far_sign;
        Some((t_far, n))
    } else {
        None
    }
}

fn intersect_ellipsoid(
    lo: [f64; 3],
    ld: [f64; 3],
    center: [f64; 3],
    radii: [f64; 3],
    max_t: f64,
) -> Option<(f64, [f64; 3])> {
    let inv_r = [
        1.0 / radii[0].max(1e-6),
        1.0 / radii[1].max(1e-6),
        1.0 / radii[2].max(1e-6),
    ];
    let o = [
        (lo[0] - center[0]) * inv_r[0],
        (lo[1] - center[1]) * inv_r[1],
        (lo[2] - center[2]) * inv_r[2],
    ];
    let d = [ld[0] * inv_r[0], ld[1] * inv_r[1], ld[2] * inv_r[2]];
    let a = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    if a < 1e-18 {
        return None;
    }
    let b = 2.0 * (o[0] * d[0] + o[1] * d[1] + o[2] * d[2]);
    let c = o[0] * o[0] + o[1] * o[1] + o[2] * o[2] - 1.0;
    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 {
        return None;
    }
    let sq = disc.sqrt();
    let t1 = (-b - sq) / (2.0 * a);
    let t2 = (-b + sq) / (2.0 * a);
    let t = if t1 > 1e-5 && t1 < max_t {
        t1
    } else if t2 > 1e-5 && t2 < max_t {
        t2
    } else {
        return None;
    };
    let hp = [
        lo[0] + ld[0] * t - center[0],
        lo[1] + ld[1] * t - center[1],
        lo[2] + ld[2] * t - center[2],
    ];
    let n = [
        hp[0] * inv_r[0] * inv_r[0],
        hp[1] * inv_r[1] * inv_r[1],
        hp[2] * inv_r[2] * inv_r[2],
    ];
    Some((t, normalize3_f64(n)))
}

fn intersect_frustum(
    lo: [f64; 3],
    ld: [f64; 3],
    r_top: f64,
    r_bot: f64,
    z0: f64,
    z1: f64,
    max_t: f64,
) -> Option<(f64, [f64; 3])> {
    let h = (z1 - z0).max(1e-6);
    let slope = (r_top - r_bot) / h;
    let mut best_t = max_t;
    let mut best_n: Option<[f64; 3]> = None;

    // Side surface: x^2 + y^2 = (r_bot + slope * (z - z0))^2
    let rz0 = r_bot + slope * (lo[2] - z0);
    let rzd = slope * ld[2];
    let a = ld[0] * ld[0] + ld[1] * ld[1] - rzd * rzd;
    let b = 2.0 * (lo[0] * ld[0] + lo[1] * ld[1] - rz0 * rzd);
    let c = lo[0] * lo[0] + lo[1] * lo[1] - rz0 * rz0;
    if a.abs() > 1e-12 {
        let disc = b * b - 4.0 * a * c;
        if disc >= 0.0 {
            let sq = disc.sqrt();
            for t in [(-b - sq) / (2.0 * a), (-b + sq) / (2.0 * a)] {
                if t > 1e-5 && t < best_t {
                    let pz = lo[2] + ld[2] * t;
                    if pz >= z0 - 1e-6 && pz <= z1 + 1e-6 {
                        let px = lo[0] + ld[0] * t;
                        let py = lo[1] + ld[1] * t;
                        let r_at = (r_bot + slope * (pz - z0)).max(1e-6);
                        let n = normalize3_f64([px, py, -slope * r_at]);
                        best_t = t;
                        best_n = Some(n);
                    }
                }
            }
        }
    }

    // Top cap (z = z1)
    if r_top > 1e-6 && ld[2].abs() > 1e-12 {
        let t = (z1 - lo[2]) / ld[2];
        if t > 1e-5 && t < best_t {
            let px = lo[0] + ld[0] * t;
            let py = lo[1] + ld[1] * t;
            if px * px + py * py <= r_top * r_top + 1e-6 {
                best_t = t;
                best_n = Some([0.0, 0.0, 1.0]);
            }
        }
    }

    // Bottom cap (z = z0)
    if r_bot > 1e-6 && ld[2].abs() > 1e-12 {
        let t = (z0 - lo[2]) / ld[2];
        if t > 1e-5 && t < best_t {
            let px = lo[0] + ld[0] * t;
            let py = lo[1] + ld[1] * t;
            if px * px + py * py <= r_bot * r_bot + 1e-6 {
                best_t = t;
                best_n = Some([0.0, 0.0, -1.0]);
            }
        }
    }

    best_n.map(|n| (best_t, n))
}

fn intersect_capsule(
    lo: [f64; 3],
    ld: [f64; 3],
    radius: f64,
    z_a: f64,
    z_b: f64,
    max_t: f64,
) -> Option<(f64, [f64; 3])> {
    let mut best_t = max_t;
    let mut best_n: Option<[f64; 3]> = None;

    // Cylinder body between z_a and z_b
    let a = ld[0] * ld[0] + ld[1] * ld[1];
    let b = 2.0 * (lo[0] * ld[0] + lo[1] * ld[1]);
    let c = lo[0] * lo[0] + lo[1] * lo[1] - radius * radius;
    if a > 1e-12 {
        let disc = b * b - 4.0 * a * c;
        if disc >= 0.0 {
            let sq = disc.sqrt();
            for t in [(-b - sq) / (2.0 * a), (-b + sq) / (2.0 * a)] {
                if t > 1e-5 && t < best_t {
                    let pz = lo[2] + ld[2] * t;
                    if pz >= z_a && pz <= z_b {
                        let px = lo[0] + ld[0] * t;
                        let py = lo[1] + ld[1] * t;
                        best_t = t;
                        best_n = Some(normalize3_f64([px, py, 0.0]));
                    }
                }
            }
        }
    }

    // Hemisphere caps at z_a and z_b
    for cz in [z_a, z_b] {
        if let Some((t, n)) =
            intersect_ellipsoid(lo, ld, [0.0, 0.0, cz], [radius, radius, radius], best_t)
        {
            if t < best_t {
                best_t = t;
                best_n = Some(n);
            }
        }
    }

    best_n.map(|n| (best_t, n))
}

#[inline]
fn normalize3_f64(v: [f64; 3]) -> [f64; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 1e-12 {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        [0.0, 0.0, 1.0]
    }
}
