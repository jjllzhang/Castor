use castor::{
    BinaryField, ChallengeField as F, EmbedInto, F4Poly16, F4Poly32, F4Poly64, FriConfig,
    PcsParams, QuasarQaPcs, Transcript,
};
use rand::{SeedableRng, rngs::StdRng};

fn assert_deterministic_and_consistent<W: EmbedInto<F>>(params: PcsParams, fri: FriConfig) {
    let mut rng = StdRng::seed_from_u64(203);
    let witness: Vec<W> = (0..params.num_values())
        .map(|_| W::random(&mut rng))
        .collect();
    let point: Vec<F> = (0..params.ell()).map(|_| F::random(&mut rng)).collect();
    let transcript = || Transcript::new(b"castor/v2-consistency");

    let pcs = QuasarQaPcs::setup(params, fri, &mut StdRng::seed_from_u64(203 ^ 1)).unwrap();

    let (root, data) = pcs.commit(witness.clone()).unwrap();
    let (y, proof, _) = pcs.eval(&data, &point, &mut transcript()).unwrap();
    pcs.verify(&root, &point, y, &proof, &mut transcript())
        .unwrap();

    // Promoted full-width witness agrees on evaluation and verifies independently.
    let (full_root, full_data) = pcs
        .commit_full(witness.iter().copied().map(EmbedInto::embed).collect())
        .unwrap();
    let (full_y, full_proof, _) = pcs.eval(&full_data, &point, &mut transcript()).unwrap();
    assert_eq!(full_y, y);
    pcs.verify(&full_root, &point, full_y, &full_proof, &mut transcript())
        .unwrap();

    // Repeating commit/eval is bit-for-bit deterministic.
    let (root2, data2) = pcs.commit(witness).unwrap();
    let (y2, proof2, _) = pcs.eval(&data2, &point, &mut transcript()).unwrap();
    assert_eq!(root2, root);
    assert_eq!(y2, y);
    assert_eq!(proof2.to_bytes(), proof.to_bytes());
}

#[test]
fn mixed_and_full_width_witnesses_are_consistent_and_deterministic() {
    let params = PcsParams::new(7, 2, 2, 20, 4, 1).unwrap();
    let fri = FriConfig {
        log_blowup: 2,
        fold_step: 2,
        queries: 4,
        cap_log: 1,
    };
    assert_deterministic_and_consistent::<F4Poly16>(params, fri);
    assert_deterministic_and_consistent::<F4Poly32>(params, fri);
    assert_deterministic_and_consistent::<F4Poly64>(params, fri);
    assert_deterministic_and_consistent::<F>(params, fri);
}
