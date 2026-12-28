use castor::{
    BinaryField, Blake3Hash, CastorConfig, ChallengeField as F, HashSpec, InnerSchedulePreset,
    Params, Sha256Hash, Transcript,
};
use rand::{SeedableRng, rngs::StdRng};

fn assert_deterministic_and_multi_opening<H: HashSpec>(schedule: InnerSchedulePreset) {
    let config = CastorConfig::derive(Params {
        num_variables: 11,
        log_rows: 3,
        inv_rate: 4,
        security_bits: 100,
        schedule,
        main_cap_log: 1,
        inner_cap_log: 1,
        ..Params::default()
    })
    .unwrap();

    let mut rng = StdRng::seed_from_u64(203);
    let witness: Vec<F> = (0..config.pcs().num_values())
        .map(|_| F::random(&mut rng))
        .collect();
    let point1: Vec<F> = (0..config.pcs().ell())
        .map(|_| F::random(&mut rng))
        .collect();
    let point2: Vec<F> = (0..config.pcs().ell())
        .map(|_| F::random(&mut rng))
        .collect();
    let transcript = |tag: &[u8]| Transcript::<H>::new(tag);

    let pcs = config
        .setup::<H>(&mut StdRng::seed_from_u64(0x00cb ^ 1))
        .unwrap();
    let verifier = pcs.verifier();

    let (commitment, data) = pcs.commit(witness.clone()).unwrap();
    assert_eq!(commitment.to_bytes().len(), commitment.size_bytes());

    let (y1, proof1, _) = pcs
        .eval(&data, &point1, &mut transcript(b"castor/v4-p1"))
        .unwrap();
    verifier
        .verify(
            &commitment,
            &point1,
            y1,
            &proof1,
            &mut transcript(b"castor/v4-p1"),
        )
        .unwrap();

    // Reuse the same commitment (`cm = (rt, U)`) at a second evaluation point.
    let (y2, proof2, _) = pcs
        .eval(&data, &point2, &mut transcript(b"castor/v4-p2"))
        .unwrap();
    verifier
        .verify(
            &commitment,
            &point2,
            y2,
            &proof2,
            &mut transcript(b"castor/v4-p2"),
        )
        .unwrap();

    // Repeating commit/eval is bit-for-bit deterministic.
    let (commitment_again, data_again) = pcs.commit(witness).unwrap();
    let (y1_again, proof1_again, _) = pcs
        .eval(&data_again, &point1, &mut transcript(b"castor/v4-p1"))
        .unwrap();
    assert_eq!(commitment_again, commitment);
    assert_eq!(y1_again, y1);
    assert_eq!(proof1_again.to_bytes(), proof1.to_bytes());
}

#[test]
fn deterministic_multi_opening_across_hashes_and_presets() {
    assert_deterministic_and_multi_opening::<Blake3Hash>(InnerSchedulePreset::Balanced);
    assert_deterministic_and_multi_opening::<Blake3Hash>(InnerSchedulePreset::Fast);
    assert_deterministic_and_multi_opening::<Sha256Hash>(InnerSchedulePreset::Asymptotic);
}
