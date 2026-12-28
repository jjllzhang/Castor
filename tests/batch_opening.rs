use castor::{
    BinaryField, Blake3Hash, CastorCommitment, CastorConfig, ChallengeField as F, CommitmentData,
    EvalClaim, HashSpec, InnerSchedulePreset, Params, Sha256Hash, Transcript,
};
use rand::{SeedableRng, rngs::StdRng};

fn eval_mle(table: &[F], point: &[F]) -> F {
    let mut cur = table.to_vec();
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

fn run_batch_opening_suite<H: HashSpec>(num_tables: usize, num_claims: usize) {
    let config = CastorConfig::derive(Params {
        num_variables: 10,
        log_rows: 3,
        inv_rate: 2,
        security_bits: 100,
        schedule: InnerSchedulePreset::Balanced,
        ..Params::default()
    })
    .unwrap();
    let mut rng = StdRng::seed_from_u64(0xB47C_0000 + num_tables as u64);
    let pcs = config.setup::<H>(&mut rng).unwrap();
    let verifier = pcs.verifier();
    let radius = config.budget().outer.radius();

    let witnesses: Vec<Vec<F>> = (0..num_tables)
        .map(|_| {
            (0..config.pcs().num_values())
                .map(|_| F::random(&mut rng))
                .collect()
        })
        .collect();
    let points: Vec<Vec<F>> = (0..num_claims)
        .map(|_| {
            (0..config.pcs().ell())
                .map(|_| F::random(&mut rng))
                .collect()
        })
        .collect();
    let claims: Vec<EvalClaim<'_>> = (0..num_claims)
        .map(|j| {
            let b = j % num_tables;
            EvalClaim {
                table_idx: b,
                point: &points[j],
                value: eval_mle(&witnesses[b], &points[j]),
            }
        })
        .collect();

    // Independent commitments mode
    let mut cms = Vec::with_capacity(num_tables);
    let mut table_data = Vec::with_capacity(num_tables);
    for w in &witnesses {
        let (cm, d) = pcs.commit(w.clone()).unwrap();
        cms.push(cm);
        table_data.push(d);
    }
    let cm_refs: Vec<&CastorCommitment> = cms.iter().collect();
    let data_refs: Vec<&CommitmentData<H>> = table_data.iter().collect();

    let mut pt = Transcript::<H>::new(b"castor/batch-indep");
    let (proof_indep, _) = pcs
        .batch_eval_independent(&data_refs, &claims, &mut pt)
        .unwrap();
    assert_eq!(
        proof_indep.to_bytes().len(),
        proof_indep.size().total_bytes()
    );
    let mut vt = Transcript::<H>::new(b"castor/batch-indep");
    verifier
        .verify_batch_independent(&cm_refs, &claims, &proof_indep, &mut vt)
        .unwrap();

    // Single-tree joint commitment mode
    let (jcm, jdata) = pcs.commit_joint(witnesses.clone()).unwrap();
    let jaux = jdata.open_full_aux();
    for (b, w) in witnesses.iter().enumerate() {
        pcs.open_verify_joint(&jcm, b, w, &jaux, radius).unwrap();
    }

    let mut pt_j = Transcript::<H>::new(b"castor/batch-joint");
    let (proof_joint, _) = pcs.batch_eval_joint(&jdata, &claims, &mut pt_j).unwrap();
    assert_eq!(
        proof_joint.to_bytes().len(),
        proof_joint.size().total_bytes()
    );
    if num_tables > 1 {
        assert!(proof_joint.size().main_multiproof < proof_indep.size().main_multiproof);
    }

    let mut vt_j = Transcript::<H>::new(b"castor/batch-joint");
    verifier
        .verify_batch_joint(&jcm, &claims, &proof_joint, &mut vt_j)
        .unwrap();

    let mut bad_claims = claims.clone();
    bad_claims[0].value += F::ONE;
    let mut vt_bad = Transcript::<H>::new(b"castor/batch-joint");
    assert!(
        verifier
            .verify_batch_joint(&jcm, &bad_claims, &proof_joint, &mut vt_bad)
            .is_err()
    );
}

#[test]
fn batch_opening_independent_and_joint_blake3_and_sha256() {
    run_batch_opening_suite::<Blake3Hash>(3, 5);
    run_batch_opening_suite::<Sha256Hash>(2, 4);
}
