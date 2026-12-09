//! Column-interleaved QA outer commitment with natural-order Merkle trees and commit-phase BEEP tags.

use std::time::Instant;

use rand::Rng;

use crate::alloc_util::AlignedBuf;
use crate::field::{BinaryField, EmbedInto};
use crate::merkle::{MainOpening, MerkleTree, update_fields, verify_split, write_fields};
use crate::poly::evaluate_rows_at_points;
use crate::qa_encode::QaEncoder;
use crate::{CastorError, ChallengeField as F, CommitTimings, Digest, PcsParams, Transcript};

/// Outer QA commitment produced at `Commit` time: Merkle root plus flat outer row evaluation tags `B_0`.
///
/// Reused across multiple openings of the same committed polynomial without recomputing or retransmitting `B_0`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CastorCommitment {
    pub root: Digest,
    /// Tag-major matrix `B_0` of length `u * m`: tag `ell` across all `m` rows sits at `[ell*m..(ell+1)*m]`.
    pub row_tags: Vec<F>,
}

impl CastorCommitment {
    pub fn tags_bytes(&self) -> usize {
        self.row_tags.len() * F::NUM_BYTES
    }

    pub fn size_bytes(&self) -> usize {
        size_of::<Digest>() + self.tags_bytes()
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.size_bytes());
        out.extend_from_slice(&self.root);
        write_fields(&self.row_tags, &mut out);
        out
    }
}

#[derive(Clone, Copy)]
pub(crate) struct ColumnVerifier {
    pub(crate) params: PcsParams,
    pub(crate) code_id: Digest,
}

pub(crate) struct Code {
    pub(crate) verifier: ColumnVerifier,
    rows: QaEncoder<F, F>,
}

impl Code {
    pub(crate) fn new(params: PcsParams, spectra: Vec<F>) -> Result<Self, CastorError> {
        if spectra.len() != params.encoded_cols() - params.cols() {
            return Err(CastorError::InvalidParameters(
                "spectra have the wrong length",
            ));
        }
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"castor/spectra/v3");
        hasher.update(&(F::NUM_BYTES as u64).to_le_bytes());
        update_fields(&mut hasher, &spectra);
        let id = *hasher.finalize().as_bytes();
        let rows = QaEncoder::new(params.log_cols(), params.log_inv_rate(), spectra);
        Ok(Self {
            verifier: ColumnVerifier {
                params,
                code_id: id,
            },
            rows,
        })
    }

    pub(crate) fn spectra(&self) -> &[F] {
        self.rows.spectra()
    }

    pub(crate) fn commit_with_timings<W: EmbedInto<F>>(
        &self,
        witness: Vec<W>,
    ) -> Result<(CastorCommitment, CommitmentData<W>, CommitTimings), CastorError> {
        self.check_witness(&witness)?;
        let rows = self.verifier.params.rows();

        let start = Instant::now();
        let (parity, tree) = self.rows.encode_and_commit(&witness, rows);
        let root = tree.root();
        let encode_and_merkle = start.elapsed();

        let start = Instant::now();
        let zetas = self.verifier.outer_tag_points::<W>(&root);
        let row_tags = evaluate_rows_at_points(&witness, rows, &zetas);
        let outer_tags = start.elapsed();

        let commitment = CastorCommitment {
            root,
            row_tags: row_tags.clone(),
        };
        Ok((
            commitment,
            CommitmentData {
                witness,
                parity,
                tree,
                row_tags,
                params: self.verifier.params,
                code_id: self.verifier.code_id,
            },
            CommitTimings {
                encode_and_merkle,
                outer_tags,
            },
        ))
    }

    pub(crate) fn commit<W: EmbedInto<F>>(
        &self,
        witness: Vec<W>,
    ) -> Result<(CastorCommitment, CommitmentData<W>), CastorError> {
        let (commitment, data, _) = self.commit_with_timings(witness)?;
        Ok((commitment, data))
    }

    pub(crate) fn commit_full(
        &self,
        witness: Vec<F>,
    ) -> Result<(CastorCommitment, CommitmentData<F>), CastorError> {
        self.commit::<F>(witness)
    }

    fn check_witness<W: BinaryField>(&self, witness: &[W]) -> Result<(), CastorError> {
        if witness.len() != self.verifier.params.num_values() {
            return Err(CastorError::InvalidInput("witness has the wrong length"));
        }
        Ok(())
    }

    pub(crate) fn check_input<W>(
        &self,
        data: &CommitmentData<W>,
        point: &[F],
    ) -> Result<(), CastorError> {
        if data.params != self.verifier.params
            || data.code_id != self.verifier.code_id
            || point.len() != self.verifier.params.ell()
        {
            return Err(CastorError::InvalidInput(
                "commitment data or point does not match setup",
            ));
        }
        Ok(())
    }
}

impl ColumnVerifier {
    fn absorb_shape<W: BinaryField>(&self, transcript: &mut Transcript) {
        let p = self.params;
        let shape = [
            p.ell(),
            p.log_rows(),
            p.log_inv_rate(),
            p.num_queries(),
            p.num_outer_tags(),
            p.cap_log(),
            F::NUM_BYTES,
        ];
        transcript.absorb(
            b"shape",
            &shape.map(|v| v as u64).map(u64::to_le_bytes).concat(),
        );
        if W::NUM_BYTES != F::NUM_BYTES {
            transcript.absorb(b"systematic-width", &(W::NUM_BYTES as u64).to_le_bytes());
        }
        transcript.absorb(b"spectra", &self.code_id);
    }

    /// Deterministically derive the `u` commit-phase tag points `zeta_1..zeta_u in F^mu2`
    /// strictly from the fixed outer root and public parameters (independent of any evaluation point).
    pub(crate) fn outer_tag_points<W: BinaryField>(&self, root: &Digest) -> Vec<Vec<F>> {
        let u = self.params.num_outer_tags();
        if u == 0 {
            return Vec::new();
        }
        let mu2 = self.params.log_cols();
        let mut commit_tr = Transcript::new(b"castor/commit-tags/v3");
        self.absorb_shape::<W>(&mut commit_tr);
        commit_tr.absorb(b"main-root", root);
        let flat = commit_tr.fields(b"outer-zeta", u * mu2);
        flat.chunks_exact(mu2).map(<[F]>::to_vec).collect()
    }

    pub(crate) fn begin<W: BinaryField>(
        &self,
        transcript: &mut Transcript,
        scheme: &[u8],
        commitment: &CastorCommitment,
        point: &[F],
        y: F,
    ) {
        transcript.absorb(b"scheme", scheme);
        self.absorb_shape::<W>(transcript);
        transcript.absorb(b"main-root", &commitment.root);
        transcript.absorb_fields(b"outer-row-tags", &commitment.row_tags);
        transcript.absorb_fields(b"point", point);
        transcript.absorb_fields(b"value", &[y]);
    }

    pub(crate) fn verify_columns<W: BinaryField>(
        &self,
        root: &Digest,
        indices: &[usize],
        opening: &MainOpening<W, F>,
    ) -> Result<(), CastorError> {
        if verify_split(
            root,
            indices,
            opening,
            self.params.rows(),
            self.params.cols(),
            self.params.log_encoded_cols(),
            self.params.cap_log(),
        ) {
            Ok(())
        } else {
            Err(CastorError::InvalidProof("main column authentication"))
        }
    }
}

pub(crate) fn sample_spectra(params: PcsParams, rng: &mut impl Rng) -> Vec<F> {
    (params.cols()..params.encoded_cols())
        .map(|_| F::random(rng))
        .collect()
}

/// Retained witness, natural-order encoded parity columns, Merkle tree, and commit-phase row tags.
pub struct CommitmentData<W = F> {
    pub(crate) witness: Vec<W>,
    /// Parity blocks only (`(inv_rate - 1) * cols * rows`) in natural column order `K..cK`.
    parity: AlignedBuf<F>,
    tree: MerkleTree,
    pub(crate) row_tags: Vec<F>,
    params: PcsParams,
    code_id: Digest,
}

impl<W: BinaryField> CommitmentData<W> {
    pub fn root(&self) -> Digest {
        self.tree.root()
    }

    pub fn commitment(&self) -> CastorCommitment {
        CastorCommitment {
            root: self.tree.root(),
            row_tags: self.row_tags.clone(),
        }
    }

    pub(crate) fn open_columns(&self, indices: &[usize]) -> MainOpening<W, F> {
        self.tree.open_split(
            &self.witness,
            &self.parity,
            self.params.rows(),
            indices,
            self.params.cap_log(),
        )
    }
}
