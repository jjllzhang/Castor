use rand::{SeedableRng, rngs::StdRng};

use super::*;
use crate::{
    algebra::{fields::BinaryField, multilinear::eq_index},
    castor::params::JohnsonRadiusMode,
    hash::{Blake3Hash, Sha256Hash},
    protocols::rs_beep::{InnerSchedulePreset, RsBeepSchedule},
};

fn make_pcs<H: HashSpec>(
    ell: usize,
    log_rows: usize,
    inv_rate: usize,
    preset: InnerSchedulePreset,
    seed: u64,
) -> (CastorPcs<H>, ProximityBudget) {
    let log_cols = ell - log_rows;
    let outer = ProximityBudget::derive(
        log_rows,
        log_cols,
        inv_rate,
        JohnsonRadiusMode::Endpoint,
        100,
        None,
    )
    .unwrap();
    let params = outer.to_pcs_params(0).unwrap();
    let sched =
        RsBeepSchedule::from_preset(preset, ell, log_cols, inv_rate.ilog2() as usize, 100, 0)
            .unwrap();
    let budget = CastorSecurityBudget::compute(params, outer, &sched).unwrap();
    assert!(budget.rbr_bits >= 100.0, "rbr={}", budget.rbr_bits);
    let pcs = CastorPcs::<H>::setup(params, sched, &mut StdRng::seed_from_u64(seed)).unwrap();
    (pcs, outer)
}

fn direct_mle(table: &[F], pt: &[F]) -> F {
    table
        .iter()
        .enumerate()
        .map(|(idx, &val)| val * eq_index(pt, idx))
        .sum()
}

#[test]
fn single_eval_roundtrip_open_and_sizes_blake3_and_sha256() {
    for (ell, log_rows, inv_rate, preset) in [
        (10, 3, 2, InnerSchedulePreset::Balanced),
        (11, 3, 4, InnerSchedulePreset::Fast),
        (12, 4, 2, InnerSchedulePreset::Asymptotic),
        (8, 0, 2, InnerSchedulePreset::Balanced), // edge case log_rows == 0 (a == 0)
    ] {
        let (pcs_b3, outer) = make_pcs::<Blake3Hash>(ell, log_rows, inv_rate, preset, 1001);
        let mut rng = StdRng::seed_from_u64(2002 + ell as u64);
        let witness: Vec<F> = (0..1 << ell).map(|_| F::random(&mut rng)).collect();
        let point: Vec<F> = (0..ell).map(|_| F::random(&mut rng)).collect();
        let expected_y = direct_mle(&witness, &point);

        let (cm, data, _) = pcs_b3.commit_with_timings(witness.clone()).unwrap();
        assert_eq!(cm.size_bytes(), 32 + 32 * (1 << log_rows));
        assert_eq!(cm.to_bytes().len(), cm.size_bytes());

        // Full Open & partial Open (exact n - e columns)
        let full_aux = data.open_full_aux();
        pcs_b3
            .open_verify(&cm, &witness, &full_aux, outer.radius())
            .unwrap();
        let min_agree = pcs_b3.params().encoded_cols() - outer.radius();
        let partial_indices: Vec<usize> = (0..min_agree).collect();
        let partial_aux = data.open_partial_aux(&partial_indices);
        pcs_b3
            .open_verify(&cm, &witness, &partial_aux, outer.radius())
            .unwrap();
        // One column fewer than n - e must fail Open
        if min_agree > 1 {
            let short_aux = data.open_partial_aux(&partial_indices[..min_agree - 1]);
            assert!(
                pcs_b3
                    .open_verify(&cm, &witness, &short_aux, outer.radius())
                    .is_err()
            );
        }

        let mut pt = Transcript::<Blake3Hash>::new(b"single/test");
        let (y, proof, _) = pcs_b3.eval(&data, &point, &mut pt).unwrap();
        assert_eq!(y, expected_y);
        assert_eq!(proof.to_bytes().len(), proof.size().total_bytes());

        let mut vt = Transcript::<Blake3Hash>::new(b"single/test");
        pcs_b3.verify(&cm, &point, y, &proof, &mut vt).unwrap();

        let mut vt_bad = Transcript::<Blake3Hash>::new(b"single/test");
        assert!(
            pcs_b3
                .verify(&cm, &point, y + F::ONE, &proof, &mut vt_bad)
                .is_err()
        );

        // Also verify SHA-256 instantiation!
        let (pcs_sha, _) = make_pcs::<Sha256Hash>(ell, log_rows, inv_rate, preset, 3003);
        let (cm_s, data_s) = pcs_sha.commit(witness).unwrap();
        let mut pt_s = Transcript::<Sha256Hash>::new(b"single/sha");
        let (y_s, proof_s, _) = pcs_sha.eval(&data_s, &point, &mut pt_s).unwrap();
        assert_eq!(y_s, expected_y);
        let mut vt_s = Transcript::<Sha256Hash>::new(b"single/sha");
        pcs_sha
            .verify(&cm_s, &point, y_s, &proof_s, &mut vt_s)
            .unwrap();
    }
}

#[test]
fn batch_eval_independent_and_joint_roundtrip() {
    let ell = 10;
    let log_rows = 3;
    let (pcs, outer) = make_pcs::<Blake3Hash>(ell, log_rows, 2, InnerSchedulePreset::Balanced, 777);
    let mut rng = StdRng::seed_from_u64(888);

    // Non-power-of-two B = 3 tables (tests zero-padding to H_0 = 4 * h!) and p = 5 claims.
    let witnesses: Vec<Vec<F>> = (0..3)
        .map(|_| (0..1 << ell).map(|_| F::random(&mut rng)).collect())
        .collect();
    let points: Vec<Vec<F>> = (0..5)
        .map(|_| (0..ell).map(|_| F::random(&mut rng)).collect())
        .collect();
    let table_idxs = [0usize, 1, 2, 0, 2];
    let claims: Vec<EvalClaim<'_>> = (0..5)
        .map(|j| {
            let b = table_idxs[j];
            EvalClaim {
                table_idx: b,
                point: &points[j],
                value: direct_mle(&witnesses[b], &points[j]),
            }
        })
        .collect();

    // 1) Independent commitments mode
    let mut cms = Vec::new();
    let mut table_data = Vec::new();
    for w in &witnesses {
        let (cm, d) = pcs.commit(w.clone()).unwrap();
        cms.push(cm);
        table_data.push(d);
    }
    let data_refs: Vec<&CommitmentData<Blake3Hash>> = table_data.iter().collect();
    let cm_refs: Vec<&CastorCommitment> = cms.iter().collect();

    let mut pt = Transcript::<Blake3Hash>::new(b"batch/indep");
    let (proof_indep, _) = pcs
        .batch_eval_independent(&data_refs, &claims, &mut pt)
        .unwrap();
    assert_eq!(
        proof_indep.to_bytes().len(),
        proof_indep.size().total_bytes()
    );

    let mut vt = Transcript::<Blake3Hash>::new(b"batch/indep");
    pcs.verify_batch_independent(&cm_refs, &claims, &proof_indep, &mut vt)
        .unwrap();

    // 2) Single-tree joint commitment mode
    let (jcm, jdata) = pcs.commit_joint(witnesses.clone()).unwrap();
    assert_eq!(jcm.to_bytes().len(), jcm.size_bytes());
    let jaux = jdata.open_full_aux();
    for (b, w) in witnesses.iter().enumerate() {
        pcs.open_verify_joint(&jcm, b, w, &jaux, outer.radius())
            .unwrap();
    }

    let mut pt_j = Transcript::<Blake3Hash>::new(b"batch/joint");
    let (proof_joint, _) = pcs.batch_eval_joint(&jdata, &claims, &mut pt_j).unwrap();
    assert_eq!(
        proof_joint.to_bytes().len(),
        proof_joint.size().total_bytes()
    );
    // Single-tree joint mode must have strictly smaller outer Merkle multiproof than independent!
    assert!(
        proof_joint.size().main_multiproof < proof_indep.size().main_multiproof,
        "joint auth={} indep auth={}",
        proof_joint.size().main_multiproof,
        proof_indep.size().main_multiproof
    );

    let mut vt_j = Transcript::<Blake3Hash>::new(b"batch/joint");
    pcs.verify_batch_joint(&jcm, &claims, &proof_joint, &mut vt_j)
        .unwrap();

    // Tampering any claim value must reject!
    let mut bad_claims = claims.clone();
    bad_claims[3].value += F::ONE;
    let mut vt_bad = Transcript::<Blake3Hash>::new(b"batch/joint");
    assert!(
        pcs.verify_batch_joint(&jcm, &bad_claims, &proof_joint, &mut vt_bad)
            .is_err()
    );
}
