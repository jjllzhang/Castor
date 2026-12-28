use castor::{
    BeepFoldStep, BinaryField, Blake3Hash, CastorCommitment, CastorError, CastorPcs, CastorProof,
    ChallengeField as F, Digest, HashSpec, MainOpening, MultiOpening, PcsParams, RsBeepSchedule,
    RsBeepStageConfig, Sha256Hash, Transcript, VerifyTimings,
};
use rand::{SeedableRng, rngs::StdRng};

const EMPTY_DIGESTS: &[Digest] = &[];

struct ByteFlip(Option<usize>);

impl ByteFlip {
    fn offset_in(&mut self, len: usize) -> Option<usize> {
        let offset = self.0?;
        self.0 = offset.checked_sub(len);
        self.0.is_none().then_some(offset)
    }

    fn bytes(&mut self, bytes: &mut [u8]) {
        if let Some(offset) = self.offset_in(bytes.len()) {
            bytes[offset] ^= 1;
        }
    }

    fn fields<T: BinaryField>(&mut self, fields: &mut [T]) {
        self.bytes(T::as_bytes_mut(fields));
    }

    fn main_opening(&mut self, opening: &mut MainOpening<F>) {
        self.fields(&mut opening.values);
        self.bytes(opening.siblings.as_flattened_mut());
        self.bytes(opening.cap.as_flattened_mut());
    }

    fn opening<T: BinaryField>(&mut self, opening: &mut MultiOpening<T>) {
        self.fields(&mut opening.values);
        self.bytes(opening.siblings.as_flattened_mut());
        self.bytes(opening.cap.as_flattened_mut());
    }

    fn fold_steps(&mut self, steps: &mut [BeepFoldStep]) {
        for step in steps {
            self.fields(step.half_tags.as_flattened_mut());
            self.fields(&mut step.sumcheck);
        }
    }
}

fn assert_rejects_each_serialized_byte<T: Clone>(
    item: &T,
    serialize: impl Fn(&T) -> Vec<u8>,
    flip: impl Fn(&mut T, &mut ByteFlip),
    verify: impl Fn(&T) -> Result<VerifyTimings, CastorError>,
) {
    verify(item).unwrap();
    let mut expected = serialize(item);
    assert_ne!(expected, []);
    for offset in 0..expected.len() {
        let mut changed = item.clone();
        flip(&mut changed, &mut ByteFlip(Some(offset)));
        expected[offset] ^= 1;
        assert_eq!(serialize(&changed), expected, "wire byte {offset}");
        assert!(
            matches!(verify(&changed), Err(CastorError::InvalidProof(_))),
            "expected verification to reject the flip at wire byte {offset}"
        );
        expected[offset] ^= 1;
    }
}

fn fixture_inputs(params: PcsParams) -> (Vec<F>, Vec<F>) {
    let witness = (0..params.num_values() as u128)
        .map(|i| F::from_repr((131u128).wrapping_mul(i).wrapping_add(7) ^ (i << 64)))
        .collect();
    let point = (0..params.ell() as u128)
        .map(|i| F::from_repr(((89 * i + 45).wrapping_pow(3) << 57) | (i + 2)))
        .collect();
    (witness, point)
}

fn assert_siblings_and_cap<T>(opening: &MultiOpening<T>) {
    assert_ne!(opening.siblings, EMPTY_DIGESTS);
    assert_ne!(opening.cap, EMPTY_DIGESTS);
}

fn run_tampering_suite<H: HashSpec>() {
    let params = PcsParams::new(8, 2, 2, 8, 2, 4, 1).unwrap();
    // 2-stage rate-reducing schedule (log_cols = 6 -> 4 -> 2, blowup 2 -> 3) with siblings and cap.
    let inner = RsBeepSchedule {
        stages: vec![
            RsBeepStageConfig {
                log_interleave: 2,
                log_blowup: 2,
                queries: 3,
                radius: None,
            },
            RsBeepStageConfig {
                log_interleave: 2,
                log_blowup: 3,
                queries: 3,
                radius: None,
            },
        ],
        prelock_points: 2,
        fold_tags: 4,
        cap_log: 1,
    };
    let pcs = CastorPcs::<H>::setup(params, inner, &mut StdRng::seed_from_u64(39)).unwrap();
    let (witness, point) = fixture_inputs(params);
    let (commitment, data) = pcs.commit(witness).unwrap();
    let transcript = || Transcript::<H>::new(b"castor/byte-tampering");
    let (y, proof, _) = pcs.eval(&data, &point, &mut transcript()).unwrap();
    let verifier = pcs.verifier();

    assert_ne!(commitment.row_tags, []);
    assert_ne!(proof.outer_folds, []);
    assert_ne!(proof.inner_prelocks, []);
    assert_ne!(proof.columns.values, []);
    assert_ne!(proof.columns.siblings, EMPTY_DIGESTS);
    assert_ne!(proof.columns.cap, EMPTY_DIGESTS);
    assert_siblings_and_cap(&proof.inner.stage0_dyn_opening);
    assert_siblings_and_cap(&proof.inner.stage0_param_opening);
    assert_eq!(proof.inner.stages.len(), 1);
    for stage in &proof.inner.stages {
        assert_ne!(stage.prelocks, []);
        assert_ne!(stage.folds, []);
        assert_siblings_and_cap(&stage.opening);
    }

    assert_rejects_each_serialized_byte(
        &commitment,
        CastorCommitment::to_bytes,
        |cm, flip| {
            flip.bytes(&mut cm.root);
            flip.fields(&mut cm.row_tags);
        },
        |cm| verifier.verify(cm, &point, y, &proof, &mut transcript()),
    );

    assert_rejects_each_serialized_byte(
        &proof,
        CastorProof::to_bytes,
        |proof, flip| {
            flip.fold_steps(&mut proof.outer_folds);
            flip.bytes(&mut proof.spectrum_root);
            flip.fields(&mut proof.inner_prelocks);
            flip.main_opening(&mut proof.columns);
            for round in &mut proof.sumcheck {
                flip.fields(std::slice::from_mut(&mut round.at_zero));
                flip.fields(std::slice::from_mut(&mut round.at_omega));
                flip.fields(std::slice::from_mut(&mut round.leading));
            }
            flip.fields(&mut proof.endpoints);
            flip.fold_steps(&mut proof.inner.stage0_folds);
            if let Some(first) = proof.inner.stages.first_mut() {
                flip.bytes(&mut first.root);
                flip.fields(&mut first.prelocks);
                flip.opening(&mut proof.inner.stage0_dyn_opening);
                flip.opening(&mut proof.inner.stage0_param_opening);
                flip.fold_steps(&mut first.folds);
                for idx in 1..proof.inner.stages.len() {
                    let (prev_slice, next_slice) = proof.inner.stages.split_at_mut(idx);
                    let prev = &mut prev_slice[idx - 1];
                    let next = &mut next_slice[0];
                    flip.bytes(&mut next.root);
                    flip.fields(&mut next.prelocks);
                    flip.opening(&mut prev.opening);
                    flip.fold_steps(&mut next.folds);
                }
                flip.fields(&mut proof.inner.final_message);
                flip.opening(&mut proof.inner.stages.last_mut().unwrap().opening);
            } else {
                flip.fields(&mut proof.inner.final_message);
                flip.opening(&mut proof.inner.stage0_dyn_opening);
                flip.opening(&mut proof.inner.stage0_param_opening);
            }
        },
        |proof| verifier.verify(&commitment, &point, y, proof, &mut transcript()),
    );
}

#[test]
fn castor_rejects_every_byte_flip_for_blake3_and_sha256() {
    run_tampering_suite::<Blake3Hash>();
    run_tampering_suite::<Sha256Hash>();
}
