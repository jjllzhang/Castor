use castor::{
    BinaryField, CastorPcs, ChallengeField as F, EmbedInto, F4Poly16, F4Poly32, F4Poly64,
    PcsParams, RsBeepConfig, Transcript,
};
use rand::{SeedableRng, rngs::StdRng};

fn assert_deterministic_and_consistent<W: EmbedInto<F>>(params: PcsParams, inner: RsBeepConfig) {
    let mut rng = StdRng::seed_from_u64(203);
    let witness: Vec<W> = (0..params.num_values())
        .map(|_| W::random(&mut rng))
        .collect();
    let point1: Vec<F> = (0..params.ell()).map(|_| F::random(&mut rng)).collect();
    let point2: Vec<F> = (0..params.ell()).map(|_| F::random(&mut rng)).collect();
    let transcript = |tag: &[u8]| Transcript::new(tag);

    let pcs = CastorPcs::setup(params, inner, &mut StdRng::seed_from_u64(203 ^ 1)).unwrap();

    let (commitment, data) = pcs.commit(witness.clone()).unwrap();
    assert_eq!(commitment.to_bytes().len(), commitment.size_bytes());

    let (y1, proof1, _) = pcs
        .eval(&data, &point1, &mut transcript(b"castor/v3-p1"))
        .unwrap();
    pcs.verify(&commitment, &point1, y1, &proof1, &mut transcript(b"castor/v3-p1"))
        .unwrap();

    // Reuse the same commitment (with its commit-phase B_0 row tags) at a second point.
    let (y2, proof2, _) = pcs
        .eval(&data, &point2, &mut transcript(b"castor/v3-p2"))
        .unwrap();
    pcs.verify(&commitment, &point2, y2, &proof2, &mut transcript(b"castor/v3-p2"))
        .unwrap();

    // Promoted full-width witness agrees on evaluation and verifies independently.
    let (full_commitment, full_data) = pcs
        .commit_full(witness.iter().copied().map(EmbedInto::embed).collect())
        .unwrap();
    let (full_y1, full_proof1, _) = pcs
        .eval(&full_data, &point1, &mut transcript(b"castor/v3-p1"))
        .unwrap();
    assert_eq!(full_y1, y1);
    pcs.verify(
        &full_commitment,
        &point1,
        full_y1,
        &full_proof1,
        &mut transcript(b"castor/v3-p1"),
    )
    .unwrap();

    // Repeating commit/eval is bit-for-bit deterministic.
    let (commitment_again, data_again) = pcs.commit(witness).unwrap();
    let (y1_again, proof1_again, _) = pcs
        .eval(&data_again, &point1, &mut transcript(b"castor/v3-p1"))
        .unwrap();
    assert_eq!(commitment_again, commitment);
    assert_eq!(y1_again, y1);
    assert_eq!(proof1_again.to_bytes(), proof1.to_bytes());
}

#[test]
fn mixed_and_full_width_witnesses_are_consistent_and_deterministic() {
    let params = PcsParams::new(9, 2, 2, 20, 4, 1).unwrap();
    let inner = RsBeepConfig {
        log_blowup: 2,
        log_interleave: 2,
        max_final_log_size: 3,
        prelock_points: 2,
        step_tags: 3,
        queries: 6,
        cap_log: 1,
    };
    assert_deterministic_and_consistent::<F4Poly16>(params, inner);
    assert_deterministic_and_consistent::<F4Poly32>(params, inner);
    assert_deterministic_and_consistent::<F4Poly64>(params, inner);
    assert_deterministic_and_consistent::<F>(params, inner);
}
