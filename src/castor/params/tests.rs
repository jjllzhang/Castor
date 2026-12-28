use super::*;

#[test]
fn strict_johnson_radius_and_list_bound() {
    // n = 16, d = 12: n(n-d) = 64, (16-7)^2 = 81 > 64, (16-8)^2 = 64 (not strict)
    assert_eq!(johnson_max_radius(16, 12), 7);
    assert!(johnson_list_bound(16, 12, 8).is_err());
    assert_eq!(johnson_list_bound(16, 12, 7).unwrap(), (16 * 5) / (81 - 64));

    // d = n (K = 1): e = n - 1, L = min(2n, n / 1) = n
    assert_eq!(johnson_max_radius(8, 8), 7);
    assert_eq!(johnson_list_bound(8, 8, 7).unwrap(), 8);

    // e = 0 -> L = 1
    assert_eq!(johnson_list_bound(16, 4, 0).unwrap(), 1);
}

#[test]
fn outer_100bit_rbr_passes_across_full_benchmark_range_n20_to_n30() {
    for ell in 16usize..=30 {
        let log_rows = 5;
        let log_cols = ell - log_rows;
        for inv_rate in [2usize, 4] {
            let b = ProximityBudget::derive(
                log_rows,
                log_cols,
                inv_rate,
                JohnsonRadiusMode::Endpoint,
                100,
                None,
            )
            .unwrap_or_else(|e| panic!("failed ell={ell} c={inv_rate}: {e}"));
            assert!(b.distance_failure_bits() > 100.0);
            assert!(
                b.ood_bits() >= 100.0,
                "ood ell={ell} c={inv_rate}: {}",
                b.ood_bits()
            );
            assert!(
                b.outer_rbr_bits() >= 100.0,
                "rbr ell={ell} c={inv_rate}: {}",
                b.outer_rbr_bits()
            );
            assert_eq!(b.outer_tags(), 2);
            assert_eq!(b.outer_fold_tags(), 4);
        }
    }
}

#[test]
fn castor_config_derive_enforces_security_and_formats_summary() {
    let cfg = CastorConfig::derive(Params {
        num_variables: 16,
        log_rows: 4,
        inv_rate: 2,
        security_bits: 100,
        schedule: InnerSchedulePreset::Balanced,
        radius_mode: JohnsonRadiusMode::Endpoint,
        ..Params::default()
    })
    .unwrap();
    assert!(cfg.budget().setup_bits >= 100.0);
    assert!(cfg.budget().commit_ood_bits >= 100.0);
    assert!(cfg.budget().rbr_bits >= 100.0);
    let summary = cfg.to_string();
    assert!(summary.contains("outer"));
    assert!(summary.contains("inner"));
    assert!(summary.contains("security"));

    // Invalid row/variable split must be rejected.
    assert!(
        CastorConfig::derive(Params {
            num_variables: 6,
            log_rows: 5,
            ..Params::default()
        })
        .is_err()
    );
}
