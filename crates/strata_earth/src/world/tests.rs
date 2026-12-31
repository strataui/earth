use strata_render::camera64::DVec3;

use crate::geodesy::{AltitudeMode, GeoPosition, SurfaceMorphParams};

use super::*;

fn vec_approx_eq(a: [f64; 3], b: [f64; 3], eps: f64) -> bool {
    (a[0] - b[0]).abs() < eps && (a[1] - b[1]).abs() < eps && (a[2] - b[2]).abs() < eps
}

fn det3(c0: [f64; 3], c1: [f64; 3], c2: [f64; 3]) -> f64 {
    c0[0] * (c1[1] * c2[2] - c1[2] * c2[1]) - c1[0] * (c0[1] * c2[2] - c0[2] * c2[1])
        + c2[0] * (c0[1] * c1[2] - c0[2] * c1[1])
}

#[test]
fn euler_to_quat_matches_local_basis_enu_across_angles() {
    let cases = [
        GeoOrientation::new(0.0, 0.0, 0.0),
        GeoOrientation::new(90.0, 0.0, 0.0),
        GeoOrientation::new(135.0, 25.0, -40.0),
        GeoOrientation::new(-45.0, -60.0, 120.0),
        GeoOrientation::new(270.0, 89.0, 15.0),
    ];
    for euler in cases {
        let (er, ef, eu) = euler.local_basis_enu();
        let q = euler.to_quat();
        let (qr, qf, qu) = quat_to_local_basis_enu(q);
        assert!(
            vec_approx_eq(er, qr, 1e-5)
                && vec_approx_eq(ef, qf, 1e-5)
                && vec_approx_eq(eu, qu, 1e-5),
            "Quaternion basis mismatch for {euler:?}: euler=({er:?},{ef:?},{eu:?}) quat=({qr:?},{qf:?},{qu:?})"
        );
        assert!((det3(qr, qf, qu) - 1.0).abs() < 1e-5);
    }
}

#[test]
fn set_orientation_quat_rotates_smoothly_through_vertical_pitch_without_gimbal_lock() {
    let mut world = EarthWorld::new();
    let pos = GeoPosition::new(37.7749, -122.4194, 500.0, AltitudeMode::SeaLevel);
    let id = world.spawn(EarthObject::new(
        pos,
        EarthGeometry::Box {
            width_m: 10.0,
            depth_m: 10.0,
            height_m: 10.0,
            anchor: ObjectAnchor::Center,
        },
    ));

    let morph = SurfaceMorphParams::default();
    let mut prev_fwd: Option<[f64; 3]> = None;
    for deg in [80.0_f32, 85.0, 90.0, 95.0, 100.0] {
        let half = (deg.to_radians()) * 0.5;
        // Pure pitch around local +X (East): passes smoothly straight over zenith (+90°)!
        let q = [half.sin(), 0.0, 0.0, half.cos()];
        assert!(world.set_orientation_quat(id, q));
        let resolved = world
            .resolve_object_transform(id, DVec3::ZERO, 600.0, 60.0, false, morph, &|_, _| 0.0)
            .expect("object transform must resolve");
        let cols = resolved.model_cols;
        assert!((det3(cols[0], cols[1], cols[2]) - 1.0).abs() < 1e-4);
        if let Some(pf) = prev_fwd {
            let dot = pf[0] * cols[1][0] + pf[1] * cols[1][1] + pf[2] * cols[1][2];
            // 5-degree step => cos(5°) ~ 0.9962 (no sudden 180° flip!)
            assert!(
                dot > 0.99,
                "Pitch step to {deg}° must be smooth without gimbal flip (dot={dot})"
            );
        }
        prev_fwd = Some(cols[1]);
    }
}

#[test]
fn non_unit_and_degenerate_quaternions_normalize_safely_and_pose_switches_cleanly() {
    let mut world = EarthWorld::new();
    let pos0 = GeoPosition::new(10.0, 20.0, 100.0, AltitudeMode::SeaLevel);
    let pos1 = GeoPosition::new(11.0, 21.0, 250.0, AltitudeMode::SeaLevel);
    let q_unnorm = [0.0, 0.0, -2.0, 2.0]; // unnormalized -90° around +Z (90° East heading)
    let id = world.spawn(
        EarthObject::new(
            pos0,
            EarthGeometry::Sphere {
                radius_m: 5.0,
                segments: 8,
                rings: 6,
                anchor: ObjectAnchor::Center,
            },
        )
        .with_orientation_quat(q_unnorm),
    );

    let obj = world.get(id).unwrap();
    let stored_q = obj
        .orientation_quat
        .expect("orientation_quat must be stored");
    let len = (stored_q[0] * stored_q[0]
        + stored_q[1] * stored_q[1]
        + stored_q[2] * stored_q[2]
        + stored_q[3] * stored_q[3])
        .sqrt();
    assert!((len - 1.0).abs() < 1e-5);

    // Degenerate zero quaternion falls back cleanly to identity [0, 0, 0, 1]
    assert_eq!(
        normalize_local_quat([0.0, 0.0, 0.0, 0.0]),
        [0.0, 0.0, 0.0, 1.0]
    );
    assert_eq!(
        normalize_local_quat([f32::NAN, 0.0, 0.0, 1.0]),
        [0.0, 0.0, 0.0, 1.0]
    );

    // set_pose_quat updates position + quaternion atomically
    assert!(world.set_pose_quat(id, pos1, [0.0, 0.0, 0.0, 1.0]));
    assert_eq!(world.get(id).unwrap().position, pos1);
    assert_eq!(
        world.get(id).unwrap().orientation_quat,
        Some([0.0, 0.0, 0.0, 1.0])
    );

    // Switching back to Euler set_orientation clears orientation_quat
    assert!(world.set_orientation(id, GeoOrientation::heading(45.0)));
    assert_eq!(world.get(id).unwrap().orientation_quat, None);
}
