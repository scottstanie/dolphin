use dolphin_core::{Network, velocity};

#[test]
fn connected_graph_recovers_unwrapped_phases() {
    // 0->1, 1->2, 0->2. Include a partial final SIMD batch.
    let net = Network::new(&[1., 0., -1., 1., 0., 1.], [3, 2]).unwrap();
    let data: Vec<_> = [3., -1., 2.]
        .into_iter()
        .flat_map(|x| std::iter::repeat_n(x, 19))
        .collect();
    let fit = net.invert_l1(&data, 20).unwrap();
    assert_eq!(&fit.phase[..19], &[3.; 19]);
    assert_eq!(&fit.phase[19..], &[2.; 19]);
    assert!(
        fit.total
            .iter()
            .chain(&fit.residuals)
            .all(|x| x.abs() < 1e-6)
    );
    assert!(net.invert_l1(&data, 0).is_err());
    assert!(net.invert_l1(&data[1..], 20).is_err());
}

#[test]
fn l1_rejects_an_outlier_and_keeps_the_reference_fixed() {
    let net = Network::new(&[-1., -1., -1.], [3, 1]).unwrap();
    let obs = [-2., -2., -2., -2., -15., f32::NAN];
    let fit = net.invert_l1(&obs, 100).unwrap();
    assert!((fit.phase[0] - 2.).abs() < 1e-5);
    assert!((fit.total[0] - 13.).abs() < 1e-5);
    assert_eq!(fit.total[0], fit.residuals[0]);
    assert!(fit.phase[1].is_nan() && fit.total[1].is_nan());
}

#[test]
fn malformed_or_disconnected_networks_fail() {
    assert!(Network::new(&[0., 1., 0., 1.], [2, 2]).is_err());
    assert!(Network::new(&[-1., 1., 1., -1.], [2, 2]).is_err());
    assert!(Network::new(&[1., 1., 0., 1.], [2, 2]).is_err());
    assert!(Network::new(&[0.], [1, 1]).is_err());
    assert!(Network::new(&[1.], [2, 1]).is_err());
}

#[test]
fn weighted_fit_uses_elapsed_days_and_detects_rank_loss() {
    let t = [1000., 1002., 1005.];
    let y = [3., 0., 5., 123., 8., 10.];
    let w = [0., 1., 0., 0., 1., 1.];
    let out = velocity(&t, &y, Some(&w)).unwrap();
    assert!(out[0].is_nan());
    assert_eq!(out[1], 730.5);
    assert_eq!(velocity(&t, &y, None).unwrap()[0], 365.25);
    assert!(velocity(&[0.; 3], &y, None).is_err());
    assert!(velocity(&t, &y, Some(&w[..2])).is_err());
}

#[test]
fn l2_returns_squared_cost_and_per_date_absolute_residuals() {
    let net = Network::new(&[1., 0., -1., 1., 0., 1.], [3, 2]).unwrap();
    let data = [1., 1., 4., 10., 2., 2.];
    let plain = net.invert_l2(&data, None).unwrap();
    assert!(plain.phase[0].abs() < 1e-6);
    assert_eq!(plain.phase[2], 3.);
    assert_eq!(plain.total, [3., 27.]);
    assert_eq!(plain.residuals, [2., 6., 2., 6.]);
    let w = [1., 1., 1., 0., 1., 1.];
    let weighted = net.invert_l2(&data, Some(&w)).unwrap();
    assert_eq!(weighted.total, [3., 0.]);
    assert_eq!(weighted.phase[1], 1.);
    assert_eq!(weighted.phase[3], 2.);
    assert_eq!(weighted.residuals, [2., 9., 2., 9.]);
    assert!(net.invert_l2(&data, Some(&w[..3])).is_err());
    for bad in [-1., f32::NAN, f32::INFINITY] {
        assert!(net.invert_l2(&data, Some(&[bad; 6])).is_err());
    }
}

#[test]
fn lost_anchor_gives_a_minimum_norm_solution() {
    let net = Network::new(&[1., 0., -1., 1., 0., 1.], [3, 2]).unwrap();
    let data = [1., 1., 8., 10., 2., 2.];
    let w = [0., 0., 0.5, 0., 0., 0.];
    let result = net.invert_l2(&data, Some(&w)).unwrap();
    assert_eq!(result.phase, [-4., 0., 4., 0.]);
    assert!(result.total.iter().all(|s| s.abs() < 1e-10));
}

#[test]
fn unanchored_edge_across_an_isolated_date_fits_exactly() {
    // Keep only 1->3. Date 2 is isolated and neither endpoint of the
    // remaining edge has a path to the original reference.
    let rows = [
        [1., 0., 0.],
        [0., 1., 0.],
        [-1., 1., 0.],
        [-1., 0., 1.],
        [0., -1., 1.],
    ];
    let net = Network::new(rows.as_flattened(), [5, 3]).unwrap();
    let fit = net
        .invert_l2(&[1., 2., 1., 2., 1.], Some(&[0., 0., 0., 1., 0.]))
        .unwrap();
    assert_eq!(fit.phase, [-1., 0., 1.]);
    assert!(fit.total[0] < 1e-12);
}

#[test]
fn weak_anchor_survives_a_large_weight_ratio_and_a_missing_date() {
    // The first weight is smaller than the precision of the normal
    // matrix diagonal. A solve on the scaled incidence matrix recovers it.
    let rows = [[1., 0., 0.], [-1., 1., 0.], [0., -1., 1.]];
    let net = Network::new(rows.as_flattened(), [3, 3]).unwrap();
    let fit = net
        .invert_l2(&[2., 3., 5.], Some(&[1e-16, 1., 0.]))
        .unwrap();
    assert!((fit.phase[0] - 2.).abs() < 1e-5);
    assert!((fit.phase[1] - 5.).abs() < 1e-5);
    assert_eq!(fit.phase[2], 0.);
    assert!(fit.total[0] < 1e-12);
}
