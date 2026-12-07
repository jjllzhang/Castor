use castor::{
    BinaryField, BrakedownQaPcs, ChallengeField as F, EmbedInto, F4Poly16, F4Poly32, F4Poly64,
    FriConfig, PcsParams, QuasarQaPcs, Transcript,
};
use rand::{SeedableRng, rngs::StdRng};

fn assert_deterministic_and_consistent<E, W>(params: PcsParams, fri: FriConfig)
where
    E: EmbedInto<F>,
    W: EmbedInto<E> + EmbedInto<F>,
{
    let mut rng = StdRng::seed_from_u64(203);
    let witness: Vec<W> = (0..params.num_values())
        .map(|_| W::random(&mut rng))
        .collect();
    let point: Vec<F> = (0..params.ell()).map(|_| F::random(&mut rng)).collect();
    let transcript = || Transcript::new(b"castor/v2-consistency");

    let brakedown =
        BrakedownQaPcs::<E>::setup(params, &mut StdRng::seed_from_u64(203 ^ 1)).unwrap();
    let quasar = QuasarQaPcs::<E>::setup(params, fri, &mut StdRng::seed_from_u64(203 ^ 1)).unwrap();

    let (bd_root, bd_data) = brakedown.commit(witness.clone()).unwrap();
    let bd_y = brakedown.evaluate(&bd_data, &point).unwrap();
    let (bd_proof, _) = brakedown
        .eval(&bd_data, &point, bd_y, &mut transcript())
        .unwrap();
    brakedown
        .verify(&bd_root, &point, bd_y, &bd_proof, &mut transcript())
        .unwrap();

    let (q_root, q_data) = quasar.commit(witness.clone()).unwrap();
    let (q_y, q_proof, _) = quasar.eval(&q_data, &point, &mut transcript()).unwrap();
    quasar
        .verify(&q_root, &point, q_y, &q_proof, &mut transcript())
        .unwrap();

    // Brakedown and Quasar share the exact same QA commitment root and evaluation value!
    assert_eq!(bd_root, q_root);
    assert_eq!(bd_y, q_y);

    // Repeating commit/eval is bit-for-bit deterministic.
    let (q_root2, q_data2) = quasar.commit(witness).unwrap();
    let (q_y2, q_proof2, _) = quasar.eval(&q_data2, &point, &mut transcript()).unwrap();
    assert_eq!(q_root2, q_root);
    assert_eq!(q_y2, q_y);
    assert_eq!(q_proof2.to_bytes(), q_proof.to_bytes());
}

#[test]
fn brakedown_and_quasar_share_roots_evaluations_and_determinism() {
    let params = PcsParams::new(7, 2, 2, 20, 1).unwrap();
    let fri = FriConfig {
        log_blowup: 2,
        fold_step: 2,
        queries: 4,
        cap_log: 1,
    };
    assert_deterministic_and_consistent::<F4Poly64, F4Poly64>(params, fri);
    assert_deterministic_and_consistent::<F4Poly64, F4Poly16>(params, fri);
    assert_deterministic_and_consistent::<F, F>(params, fri);
    assert_deterministic_and_consistent::<F, F4Poly32>(params, fri);
}
