use castor::{CastorConfig, CastorError, InnerSchedulePreset, JohnsonRadiusMode, Params};

#[test]
fn derive_valid_configs_across_presets_rates_and_sizes() {
    for schedule in [
        InnerSchedulePreset::Balanced,
        InnerSchedulePreset::Fast,
        InnerSchedulePreset::Asymptotic,
        InnerSchedulePreset::FixedRate8,
    ] {
        for num_variables in [12usize, 16, 20, 24, 28, 30] {
            for inv_rate in [2usize, 4] {
                let config = CastorConfig::derive(Params {
                    num_variables,
                    log_rows: 5,
                    inv_rate,
                    security_bits: 100,
                    schedule,
                    radius_mode: JohnsonRadiusMode::Endpoint,
                    ..Params::default()
                })
                .unwrap_or_else(|e| {
                    panic!(
                        "derive failed for schedule={schedule:?} m={num_variables} c={inv_rate}: {e}"
                    )
                });

                let b = config.budget();
                assert!(b.setup_bits >= 100.0);
                assert!(b.commit_ood_bits >= 100.0);
                assert!(b.rbr_bits >= 100.0);
                assert_eq!(config.pcs().ell(), num_variables);
                assert_eq!(config.pcs().inv_rate(), inv_rate);
            }
        }
    }
}

#[test]
fn derive_supports_interior_radius_mode_and_caps() {
    let config = CastorConfig::derive(Params {
        num_variables: 16,
        log_rows: 4,
        inv_rate: 4,
        security_bits: 100,
        schedule: InnerSchedulePreset::Balanced,
        radius_mode: JohnsonRadiusMode::Interior,
        main_cap_log: 2,
        inner_cap_log: 2,
        ..Params::default()
    })
    .unwrap();
    assert_eq!(config.pcs().cap_log(), 2);
    assert_eq!(config.inner().cap_log, 2);
    assert!(config.budget().rbr_bits >= 100.0);
}

#[test]
fn derive_rejects_invalid_requests() {
    assert!(matches!(
        CastorConfig::derive(Params {
            num_variables: 6,
            log_rows: 5,
            ..Params::default()
        }),
        Err(CastorError::InvalidParameters(_))
    ));
    assert!(matches!(
        CastorConfig::derive(Params {
            inv_rate: 3,
            ..Params::default()
        }),
        Err(CastorError::InvalidParameters(_))
    ));
    assert!(matches!(
        CastorConfig::derive(Params {
            explicit_distance: Some(0.99),
            ..Params::default()
        }),
        Err(CastorError::InvalidParameters(_))
    ));
}
