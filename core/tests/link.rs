use dolphin_core::{Backend, Error, Options, compress, link};
use num_complex::Complex32 as C;

#[test]
fn power_update_limit_resolves_a_small_eigenvalue_gap() {
    // The two-date weighted coherence has diagonal 1 and off-diagonal
    // magnitude 0.01. Its dominant eigenvector has a quarter-cycle lag.
    let stack = [
        C::ONE,
        C::ZERO,
        C::ZERO,
        C::new(0., 0.1),
        C::new(0.99_f32.sqrt(), 0.),
        C::ZERO,
    ];
    let options = Options {
        half_window: [0, 1],
        strides: [1, 3],
        use_evd: true,
        ..Options::default()
    };
    let phase = |opt| {
        let result = link(&stack, [2, 1, 3], None, opt, Backend::Cpu).unwrap();
        let [re, im] = result.pixels().next().unwrap().phase[1];
        im.atan2(re)
    };
    let once = Options {
        evd_max_updates: 1,
        ..options
    };
    assert!((phase(once) - 2. * 0.01_f32.atan()).abs() < 1e-6);
    assert_eq!(
        phase(once),
        phase(Options {
            evd_tolerance: 0.5,
            ..options
        })
    );
    let target = std::f32::consts::FRAC_PI_2;
    assert!((phase(options) - target).abs() > 0.5);
    let refined = Options {
        evd_max_updates: 1000,
        evd_tolerance: 1e-7,
        ..options
    };
    assert!((phase(refined) - target).abs() < 2e-5);
    for opt in [
        Options {
            evd_max_updates: 0,
            ..options
        },
        Options {
            evd_max_updates: u32::MAX,
            ..options
        },
        Options {
            evd_tolerance: f64::NAN,
            ..options
        },
        Options {
            evd_tolerance: -1.,
            ..options
        },
        Options {
            evd_tolerance: 1.,
            ..options
        },
    ] {
        assert!(matches!(
            link(&stack, [2, 1, 3], None, opt, Backend::Cpu),
            Err(Error::Invalid(_))
        ));
    }
}

#[test]
fn rank_one_phase_and_diagnostics() {
    let phases: [f32; 4] = [-0.75, 0.1, 1.3, 2.1];
    let stack: Vec<_> = phases
        .iter()
        .flat_map(|&phi| (0..11 * 13).map(move |i| C::from_polar(1. + (i % 11) as f32, phi)))
        .collect();
    for use_evd in [true, false] {
        let opt = Options {
            half_window: [2, 3],
            strides: [3, 2],
            reference: 1,
            use_evd,
            nearest: 2,
            beta: 0.15,
            crlb_looks: Some(7.),
            ..Options::default()
        };
        let result = link(&stack, [4, 11, 13], None, opt, Backend::Cpu).unwrap();
        assert_eq!(result.shape, [3, 6]);
        assert_eq!(result.pixels().count(), 18);
        for pix in result.pixels() {
            assert_eq!(pix.used_emi, !use_evd);
            assert_eq!(pix.crlb[1], 0.);
            assert!(pix.crlb.iter().all(|v| v.is_finite()));
            assert!((pix.temporal_coherence - 1.).abs() < 1e-5);
            assert!((pix.closure_coherence - 1.).abs() < 1e-5);
            assert_eq!(pix.nearest.len(), 5);
            assert!(pix.nearest.iter().all(|v| (v - 1.).abs() < 1e-5));
            assert_eq!(pix.closure_phases.len(), 2);
            for (&[a, b], phi) in pix.phase.iter().zip(phases) {
                let value = C::new(a, b);
                let expect = C::from_polar(if use_evd { 0.5 } else { 1. }, phi - phases[1]);
                assert!((value - expect).norm() < 1e-5);
            }
        }
    }
}

#[test]
fn fisher_two_date_closed_form() {
    // Two orthogonal samples plus a shared one give coherence 0.5.
    let z = [1., 1., 0., 1., 0., 1.].map(|v| C::new(v, 0.));
    let opt = Options {
        half_window: [0, 1],
        strides: [1, 3],
        reference: 1,
        crlb_looks: Some(3.),
        ..Options::default()
    };
    let out = link(&z, [2, 1, 3], None, opt, Backend::Cpu).unwrap();
    let p = out.pixels().next().unwrap();
    assert_eq!(p.crlb[1], 0.);
    assert!((p.crlb[0] - (0.5f32).sqrt()).abs() < 1e-5);
    assert!(p.closure_phases.is_empty());
    assert_eq!(p.closure_coherence, 0.);
}

#[test]
fn missing_and_disconnected_observations() {
    let mut z = vec![C::ONE; 3 * 25];
    let opt = Options {
        half_window: [2, 2],
        strides: [5, 5],
        use_evd: true,
        crlb_looks: Some(5.),
        ..Options::default()
    };
    let isolated = Options {
        lag: Some(1),
        ..opt
    };
    let a = link(&z, [3, 5, 5], None, isolated, Backend::Cpu).unwrap();
    let p = a.pixels().next().unwrap();
    assert!(p.crlb.iter().all(|v| v.is_nan()));
    z[25..50].fill(C::new(f32::NAN, 0.));
    let a = link(&z, [3, 5, 5], None, opt, Backend::Cpu).unwrap();
    let p = a.pixels().next().unwrap();
    assert!(p.temporal_coherence.is_nan());
    assert!(p.phase.as_flattened().iter().all(|v| v.is_nan()));
}

#[test]
fn compression_distinguishes_cancellation_from_missing_phase() {
    // The middle residual vanishes in the f32 sum 1 + 2^-25 - 1.
    // The adjacent pixels contain a genuine zero angle and a missing stack.
    let eps = 2_f32.powi(-25);
    let missing = C::new(f32::NAN, f32::NAN);
    let first = C::new(1., 1.);
    let last = first.conj();
    let slcs = [
        [C::I; 3],
        [first, first, missing],
        [C::new(1., eps), C::ONE, missing],
        [last, last, missing],
    ];
    for (phase, reference) in [(C::ONE, None), (C::I, Some(0))] {
        let result = compress(
            slcs.as_flattened(),
            [4, 1, 3],
            &[phase; 4],
            [1, 1],
            1,
            reference,
        )
        .unwrap();
        assert!((result.slc[0].arg() - eps / 3.).abs() < 1e-14);
        for sample in &result.slc[1..] {
            assert!(sample.re.is_nan() && sample.im.is_nan());
        }
    }
}

#[test]
fn compression_skips_synthetic_layers_after_referencing() {
    let z = [C::new(1e3, 0.), C::ONE, C::new(0., 2.)];
    let v = [C::I, C::ONE, C::I];
    let compressed = compress(&z, [3, 1, 1], &v, [1, 1], 1, Some(0)).unwrap();
    assert_eq!(compressed.slc, [C::new(0., 1.5)]);
    assert!((compressed.amplitude_dispersion[0] - 1. / 3.).abs() < 1e-6);
}

#[test]
fn compression_uses_each_look_once_and_keeps_dispersion_on_ragged_edges() {
    // Each real date points along its own linked phase. The projection
    // therefore points along the reference with mean magnitude two.
    let [rows, cols] = [5, 11];
    let pixels = rows * cols;
    let mut slcs = vec![C::new(1000., 0.); 3 * pixels];
    slcs[pixels..2 * pixels].fill(C::ONE);
    slcs[2 * pixels..].fill(3. * C::I);
    slcs[pixels + 1].im = f32::NAN;
    let reference = [C::I, -C::I, -C::ONE, -C::I, C::I, -C::ONE];
    let mut linked = [reference, [C::ONE; 6], [C::I; 6]];
    linked[1][5].re = f32::NAN;
    let result = compress(
        &slcs,
        [3, rows, cols],
        linked.as_flattened(),
        [2, 3],
        1,
        Some(0),
    )
    .unwrap();
    for y in 0..rows {
        for x in 0..cols {
            let p = y * cols + x;
            let missing = p == 1;
            assert_eq!(
                result.amplitude_dispersion[p],
                if missing { 0. } else { 0.5 }
            );
            if y < 4 && x < 9 {
                let amplitude = if missing { 3. } else { 2. };
                assert_eq!(result.slc[p], reference[(y / 2) * 3 + x / 3] * amplitude);
            } else {
                assert!(result.slc[p].re.is_nan() && result.slc[p].im.is_nan());
            }
        }
    }
}

#[test]
fn invalid_inputs_are_errors() {
    let opt = Options {
        half_window: [0, 1],
        ..Options::default()
    };
    let z = [C::ONE; 6];
    assert!(matches!(
        link(&z, [2, 1, 4], None, opt, Backend::Cpu),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        link(&z, [2, 1, 3], Some(&[-1.; 9]), opt, Backend::Cpu),
        Err(Error::Invalid(_))
    ));
    #[cfg(not(feature = "gpu"))]
    assert!(matches!(
        link(&z, [2, 1, 3], None, opt, Backend::CubeCl { device: 0 }),
        Err(Error::Device(_))
    ));
}

#[test]
fn clustered_two_date_influence() {
    use dolphin_core::{Observations, sandwich};
    // Cross-products i, 1, -i sum to one. Their phase derivatives are
    // the individual imaginary parts, since d arg(z) = Im(dz / z).
    let slcs = [C::ONE, C::ONE, C::ONE, C::I, C::ONE, -C::I];
    let options = Options {
        half_window: [0, 1],
        strides: [1, 3],
        use_evd: true,
        ..Options::default()
    };
    let observed = Observations {
        phase: &[0., 0.],
        estimator: &[0],
        excluded: &[false],
    };
    let out = sandwich(&slcs, [2, 1, 3], None, options, observed, [1, 3]).unwrap();
    assert_eq!(out.count, [3]);
    let linked = link(&slcs, [2, 1, 3], None, options, Backend::Cpu).unwrap();
    let from_link = linked
        .sampling_factors(&slcs, None, &[false], [1, 3])
        .unwrap();
    assert_eq!(from_link.count, out.count);
    assert_eq!(from_link.factor, out.factor);
    let masked = linked
        .sampling_factors(&slcs, None, &[true], [1, 3])
        .unwrap();
    assert!(masked.factor.iter().all(|v| v.is_nan()));
    assert!(linked.sampling_factors(&slcs, None, &[], [1, 3]).is_err());
    let s = 1.5f32.sqrt();
    for (value, expected) in out.factor.iter().zip([0., 0., 0., s, 0., -s]) {
        assert!((value - expected).abs() < 1e-6);
    }
}

#[test]
fn spatial_operations_without_python() {
    use dolphin_core::spatial::{brightest, glrt, ks, similarity};
    let scale = [1.; 9];
    let neighbors = glrt(&scale, [3, 3], [1, 1], [3, 3], 0.03).unwrap();
    let distances = ks(&[0., 1.].repeat(9), [3, 3, 2], [1, 1], [3, 3], 0.5).unwrap();
    assert_eq!(neighbors, distances);
    assert_eq!(neighbors.iter().filter(|&&v| v).count(), 8);
    assert!(!neighbors[4]);
    let (r, c) = brightest(&[1., 1., f32::NAN, 2.], [2, 2], [2, 2]).unwrap();
    assert_eq!((r, c), (vec![1], vec![1]));
    let values = similarity(
        &[C::ONE, C::I, C::ONE, C::I],
        [2, 1, 2],
        &[true, true],
        &[[0, -1], [0, 1]],
        true,
        0,
        Backend::Cpu,
    )
    .unwrap();
    assert_eq!(values, [0., 0.]);
    assert!(similarity(&[C::ONE], [0, 1, 1], &[true], &[], true, 0, Backend::Cpu).is_err());
}

#[test]
fn spatial_correlation_masks_and_constant_phase() {
    let mut ifg = vec![C::new(0., 2.); 19 * 771];
    let a = dolphin_core::phase_correlation(&ifg, [771, 19], [21, 11]).unwrap();
    assert!(a.iter().all(|&v| (1. - v).abs() < 1e-6));
    ifg[256 * 19] = C::ZERO;
    ifg[512 * 19] = C::new(0., f32::NAN);
    let b = dolphin_core::phase_correlation(&ifg, [771, 19], [11, 11]).unwrap();
    assert_eq!(b[256 * 19], 0.);
    assert!(b[512 * 19].is_nan());
    assert_eq!(b[256 * 19 - 19], b[512 * 19 - 19]);
    assert!(b[256 * 19 - 19] < 1.);
    assert!(dolphin_core::phase_correlation(&ifg, [700, 19], [11, 11]).is_err());
}

#[test]
fn glrt_resolves_close_thresholds_without_subtracting_logs() {
    use dolphin_core::spatial::glrt;
    // Two observed look windows. Rounding the three logs separately
    // changes the classification on opposite sides of the cutoff.
    for (a, b, dates, expected) in [
        (5528.537_f32, 2032.1509_f32, 45., true),
        (969.542, 2476.855, 51., false),
    ] {
        for factor in [1.0_f32, 2.0_f32.powi(-80), 2.0_f32.powi(80)] {
            let mut scale = [b * factor; 9];
            scale[4] = a * factor;
            let cutoff = 10.827_566_170_662_733 / dates;
            let mask = glrt(&scale, [3, 3], [1, 1], [3, 3], cutoff).unwrap();
            assert!(!mask[4]);
            assert_eq!(mask[0], expected);
        }
    }
}

#[test]
fn glrt_excludes_invalid_scales_and_uses_a_strict_cutoff() {
    use dolphin_core::spatial::glrt;
    let scales = [0., f32::NAN, -1., f32::INFINITY, 1., 1., 0., 0., 0.];
    let run = |threshold| glrt(&scales, [3, 3], [1, 1], [3, 3], threshold).unwrap();
    assert_eq!(run(0.), vec![false; 9]);
    assert_eq!(
        run(1.),
        [false, false, false, false, false, true, false, false, false]
    );
}

#[test]
fn glrt_wraps_the_slice_and_clips_the_mask_independently() {
    use dolphin_core::spatial::glrt;
    let [rows, cols] = [9, 31];
    // Only samples from the same population should pass this threshold.
    let scale: Vec<_> = (0..rows * cols)
        .map(|i| if (3 * i + i / 11) % 7 < 4 { 1. } else { 10. })
        .collect();
    for [hy, hx] in [[0, 0], [3, 11], [4, 15]] {
        let (h, w) = (2 * hy + 1, 2 * hx + 1);
        for [sy, sx] in [[1, 1], [2, 6], [9, 31]] {
            let out = glrt(&scale, [rows, cols], [hy, hx], [sy, sx], 0.05).unwrap();
            for (p, window) in out.chunks_exact(h * w).enumerate() {
                let y = p / (cols / sx) * sy + sy / 2;
                let x = p % (cols / sx) * sx + sx / 2;
                let top = ((y + rows - hy) % rows).min(rows - h);
                let left = ((x + cols - hx) % cols).min(cols - w);
                for (i, &selected) in window.iter().enumerate() {
                    let (r, c) = (i / w, i % w);
                    let inside =
                        (hy..rows + hy).contains(&(y + r)) && (hx..cols + hx).contains(&(x + c));
                    let same = scale[(top + r) * cols + left + c] == scale[y * cols + x];
                    assert_eq!(selected, inside && same && (r, c) != (hy, hx));
                }
            }
        }
    }
}

#[test]
fn blank_windows_keep_mixed_missing_values() {
    use dolphin_core::is_blank;
    let nan = C::new(f32::NAN, 1.);
    assert!(is_blank(&[C::ZERO, C::new(-0., 0.)]));
    assert!(is_blank(&[nan, C::new(1., f32::NAN)]));
    assert!(!is_blank(&[C::ZERO, nan]));
    assert!(!is_blank(&[nan, C::ZERO]));
    assert!(!is_blank(&[C::new(0., 1.)]));
}
