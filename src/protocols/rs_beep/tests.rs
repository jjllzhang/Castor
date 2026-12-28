use rand::{SeedableRng, rngs::StdRng};

use super::*;
use crate::{
    ChallengeField as F, Transcript,
    algebra::{
        fields::BinaryField,
        multilinear::{dot, eq_table, eval_mle_points},
    },
    hash::{Blake3Hash, HashSpec, Sha256Hash},
};

#[test]
fn rate_reducing_presets_meet_100bit_rbr_across_n20_to_n30() {
    for preset in [
        InnerSchedulePreset::Balanced,
        InnerSchedulePreset::Fast,
        InnerSchedulePreset::Asymptotic,
        InnerSchedulePreset::FixedRate8,
    ] {
        for ell in [20usize, 24, 28, 30] {
            let log_cols = ell - 5;
            for log_inv_rate in [1usize, 2] {
                let sched =
                    RsBeepSchedule::from_preset(preset, ell, log_cols, log_inv_rate, 100, 0)
                        .unwrap_or_else(|e| {
                            panic!("preset={preset:?} ell={ell} nu={log_inv_rate}: {e}")
                        });
                let budget = sched.budget(log_cols, log_inv_rate).unwrap();
                assert!(
                    budget.rbr_bits >= 100.0,
                    "preset={preset:?} ell={ell} nu={log_inv_rate} rbr={}",
                    budget.rbr_bits
                );
            }
        }
    }
}

fn run_roundtrip<H: HashSpec>(log_cols: usize, log_inv_rate: usize, preset: InnerSchedulePreset) {
    let mut rng =
        StdRng::seed_from_u64(0x5253_4245 ^ ((log_cols as u64) << 8) ^ log_inv_rate as u64);
    let sched =
        RsBeepSchedule::from_preset(preset, log_cols + 5, log_cols, log_inv_rate, 100, 0).unwrap();
    let k = 1usize << log_cols;
    let inv_rate = 1usize << log_inv_rate;
    let spectrum: Vec<F> = (0..k).map(|_| F::random(&mut rng)).collect();
    let spectra: Vec<F> = (0..(inv_rate - 1) * k)
        .map(|_| F::random(&mut rng))
        .collect();

    let backend =
        RsBeepBackend::<H>::setup(sched.clone(), log_cols, log_inv_rate, &spectra).unwrap();
    let dyn_table = backend.commit(&spectrum);

    let r: Vec<F> = (0..log_cols).map(|_| F::random(&mut rng)).collect();
    let beta = F::random(&mut rng);
    let prelock_points: Vec<Vec<F>> = (0..sched.prelock_points)
        .map(|_| {
            (0..log_cols + log_inv_rate)
                .map(|_| F::random(&mut rng))
                .collect()
        })
        .collect();
    let sigmas: Vec<F> = (0..=sched.prelock_points)
        .map(|_| F::random(&mut rng))
        .collect();

    let eq_r = eq_table(&r);
    let mut y_beta = dot(&eq_r, &spectrum);
    let mut beta_pow = beta;
    for chunk in spectra.chunks_exact(k) {
        y_beta += beta_pow * dot(&eq_r, chunk);
        beta_pow *= beta;
    }
    let mut joint = Vec::with_capacity(inv_rate * k);
    joint.extend_from_slice(&spectrum);
    joint.extend_from_slice(&spectra);
    let prelock_refs: Vec<&[F]> = prelock_points.iter().map(Vec::as_slice).collect();
    let prelocks = eval_mle_points(&joint, &prelock_refs);
    let mu_lin = sigmas[0] * y_beta + dot(&sigmas[1..], &prelocks);

    let mut pt = Transcript::<H>::new(b"rs-beep/v4");
    let proof = backend.prove(
        &dyn_table,
        &spectrum,
        &spectra,
        &r,
        beta,
        &prelock_points,
        &sigmas,
        mu_lin,
        &mut pt,
    );
    let mut wire = Vec::new();
    proof.write_bytes(&mut wire);
    assert_eq!(wire.len(), proof.size_bytes());

    let mut vt = Transcript::<H>::new(b"rs-beep/v4");
    backend
        .verifier
        .verify(
            &dyn_table.root(),
            &r,
            beta,
            &prelock_points,
            &sigmas,
            mu_lin,
            &proof,
            &mut vt,
        )
        .unwrap();

    let mut vt_bad = Transcript::<H>::new(b"rs-beep/v4");
    assert!(
        backend
            .verifier
            .verify(
                &dyn_table.root(),
                &r,
                beta,
                &prelock_points,
                &sigmas,
                mu_lin + F::ONE,
                &proof,
                &mut vt_bad,
            )
            .is_err()
    );
}

#[test]
fn rate_reducing_roundtrips_blake3_and_sha256() {
    run_roundtrip::<Blake3Hash>(11, 1, InnerSchedulePreset::Balanced);
    run_roundtrip::<Blake3Hash>(11, 2, InnerSchedulePreset::Fast);
    run_roundtrip::<Sha256Hash>(10, 1, InnerSchedulePreset::Asymptotic);
    run_roundtrip::<Sha256Hash>(9, 2, InnerSchedulePreset::Balanced);
}
