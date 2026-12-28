use castor::{
    BinaryField, Blake3Hash, CastorPcs, ChallengeField as F, HashSpec, InnerSchedulePreset,
    JohnsonRadiusMode, ProximityBudget, RsBeepSchedule, Sha256Hash, Transcript,
};
use rand::{SeedableRng, rngs::StdRng};

fn assert_deterministic_and_multi_opening<H: HashSpec>(preset: InnerSchedulePreset) {
    let mut rng = StdRng::seed_from_u64(203);
    let ell = 11;
    let log_rows = 3;
    let log_cols = ell - log_rows;
    let inv_rate = 4;
    let outer = ProximityBudget::derive(
        log_rows,
        log_cols,
        inv_rate,
        JohnsonRadiusMode::Endpoint,
        100,
        None,
    )
    .unwrap();
    let params = outer.to_pcs_params(1).unwrap();
    let inner = RsBeepSchedule::from_preset(preset, ell, log_cols, 2, 100, 1).unwrap();

    let witness: Vec<F> = (0..params.num_values())
        .map(|_| F::random(&mut rng))
        .collect();
    let point1: Vec<F> = (0..params.ell()).map(|_| F::random(&mut rng)).collect();
    let point2: Vec<F> = (0..params.ell()).map(|_| F::random(&mut rng)).collect();
    let transcript = |tag: &[u8]| Transcript::<H>::new(tag);

    let pcs = CastorPcs::<H>::setup(params, inner, &mut StdRng::seed_from_u64(203 ^ 1)).unwrap();

    let (commitment, data) = pcs.commit(witness.clone()).unwrap();
    assert_eq!(commitment.to_bytes().len(), commitment.size_bytes());

    let (y1, proof1, _) = pcs
        .eval(&data, &point1, &mut transcript(b"castor/v4-p1"))
        .unwrap();
    pcs.verify(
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
    pcs.verify(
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
    assert_deterministic_and_multi_opening::<Sha256Hash>(InnerSchedulePreset::Thm53);
}
