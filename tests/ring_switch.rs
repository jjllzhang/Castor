use castor::{
    BinaryField, Blake3Hash, CastorConfig, ChallengeField as F, HashSpec, InnerSchedulePreset,
    LOG_PACKING, Params, PrefixWeightedClaim, Sha256Hash, Transcript, derive_ood_points,
    pack_bits_batch_major, ring_switch_prove, ring_switch_verify,
};
use rand::{RngExt, SeedableRng, rngs::StdRng};

fn eval_boolean_mle(bits: &[bool], point: &[F]) -> F {
    let mut cur: Vec<F> = bits
        .iter()
        .map(|&b| if b { F::ONE } else { F::ZERO })
        .collect();
    for &r in point {
        let half = cur.len() / 2;
        let mut next = Vec::with_capacity(half);
        for i in 0..half {
            let a = cur[2 * i];
            let b = cur[2 * i + 1];
            next.push(a + r * (a + b));
        }
        cur = next;
    }
    cur[0]
}

fn run_ring_switch_roundtrip<H: HashSpec>() {
    let mu = 16usize;
    let m = mu - LOG_PACKING;
    let mut rng = StdRng::seed_from_u64(0x5249_4E47);
    let bits: Vec<bool> = (0..1 << mu).map(|_| rng.random_bool(0.5)).collect();
    let packed = pack_bits_batch_major(&bits);

    let config = CastorConfig::derive(Params {
        num_variables: m,
        log_rows: 3,
        inv_rate: 2,
        security_bits: 100,
        schedule: InnerSchedulePreset::Balanced,
        ..Params::default()
    })
    .unwrap();
    let pcs = config.setup::<H>(&mut rng).unwrap();
    let verifier = pcs.verifier();
    let (commitment, data) = pcs.commit(packed.clone()).unwrap();
    let cm_bytes = commitment.to_bytes();
    let param_id = pcs.param_id();
    let (_, ell_0) = derive_ood_points::<H>(
        &param_id,
        &commitment.root,
        pcs.params().num_outer_tags(),
        pcs.params().log_cols(),
    );

    let pt1: Vec<F> = (0..mu).map(|_| F::random(&mut rng)).collect();
    let pt2: Vec<F> = (0..mu).map(|_| F::random(&mut rng)).collect();
    let claims = vec![
        PrefixWeightedClaim::from_mle_point(&pt1, eval_boolean_mle(&bits, &pt1)).unwrap(),
        PrefixWeightedClaim::from_mle_point(&pt2, eval_boolean_mle(&bits, &pt2)).unwrap(),
    ];

    let mut pt = Transcript::<H>::new(b"castor/ring-switch-it");
    let (rs_proof, reduced) = ring_switch_prove(
        &packed,
        &param_id,
        &cm_bytes,
        &ell_0,
        b"frontend",
        &claims,
        &mut pt,
    )
    .unwrap();
    assert_eq!(rs_proof.to_bytes().len(), rs_proof.size_bytes());
    let (dense_y, dense_proof, _) = pcs.eval(&data, &reduced.point, &mut pt).unwrap();
    assert_eq!(dense_y, reduced.value);

    let mut vt = Transcript::<H>::new(b"castor/ring-switch-it");
    let verified_reduced = ring_switch_verify(
        &param_id,
        &cm_bytes,
        &ell_0,
        b"frontend",
        &claims,
        &rs_proof,
        &mut vt,
    )
    .unwrap();
    assert_eq!(verified_reduced, reduced);
    verifier
        .verify(
            &commitment,
            &verified_reduced.point,
            verified_reduced.value,
            &dense_proof,
            &mut vt,
        )
        .unwrap();

    // Tampering one claim must fail verification.
    let mut bad_claims = claims;
    bad_claims[1].value += F::ONE;
    let mut vt_bad = Transcript::<H>::new(b"castor/ring-switch-it");
    assert!(
        ring_switch_verify(
            &param_id,
            &cm_bytes,
            &ell_0,
            b"frontend",
            &bad_claims,
            &rs_proof,
            &mut vt_bad,
        )
        .is_err()
    );
}

#[test]
fn ring_switch_end_to_end_blake3_and_sha256() {
    run_ring_switch_roundtrip::<Blake3Hash>();
    run_ring_switch_roundtrip::<Sha256Hash>();
}
