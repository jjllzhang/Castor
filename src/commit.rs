//! Shared column-interleaved QA commitment with natural-order Merkle trees.

use rand::Rng;

use crate::alloc_util::AlignedBuf;
use crate::field::{BinaryField, EmbedInto};
use crate::merkle::{MainOpening, MerkleTree, update_fields, verify_split};
use crate::qa_encode::QaEncoder;
use crate::{CastorError, ChallengeField as F, Digest, PcsParams, Transcript};

#[derive(Clone, Copy)]
pub(crate) struct ColumnVerifier {
    pub(crate) params: PcsParams,
    pub(crate) code_id: Digest,
}

pub(crate) struct Code<E, M> {
    pub(crate) verifier: ColumnVerifier,
    rows: QaEncoder<E, M>,
}

impl<E, M> Code<E, M>
where
    E: BinaryField,
    M: EmbedInto<E>,
{
    pub(crate) fn new(params: PcsParams, spectra: Vec<M>) -> Result<Self, CastorError> {
        if spectra.len() != params.encoded_cols() - params.cols() {
            return Err(CastorError::InvalidParameters(
                "spectra have the wrong length",
            ));
        }
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"castor/spectra/v2");
        hasher.update(&(M::NUM_BYTES as u64).to_le_bytes());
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

    pub(crate) fn commit<W: EmbedInto<E>>(
        &self,
        witness: Vec<W>,
    ) -> Result<(Digest, CommitmentData<W, E>), CastorError> {
        self.check_witness(&witness)?;
        let rows = self.verifier.params.rows();
        let (parity, tree) = self.rows.encode_and_commit(&witness, rows);
        let root = tree.root();
        Ok((
            root,
            CommitmentData {
                witness,
                parity,
                tree,
                params: self.verifier.params,
                code_id: self.verifier.code_id,
            },
        ))
    }

    pub(crate) fn commit_full(
        &self,
        witness: Vec<E>,
    ) -> Result<(Digest, CommitmentData<E, E>), CastorError> {
        self.commit::<E>(witness)
    }

    fn check_witness<W: BinaryField>(&self, witness: &[W]) -> Result<(), CastorError> {
        if witness.len() != self.verifier.params.num_values() {
            return Err(CastorError::InvalidInput("witness has the wrong length"));
        }
        if E::NUM_BYTES != W::NUM_BYTES.max(M::NUM_BYTES) {
            return Err(CastorError::InvalidInput(
                "codeword field must match the wider of witness and multiplier",
            ));
        }
        Ok(())
    }

    pub(crate) fn check_input<W>(
        &self,
        data: &CommitmentData<W, E>,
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
    pub(crate) fn begin<W: BinaryField, E: BinaryField>(
        &self,
        transcript: &mut Transcript,
        scheme: &[u8],
        root: &Digest,
        point: &[F],
        y: F,
    ) {
        transcript.absorb(b"scheme", scheme);
        let p = self.params;
        let shape = [
            p.ell(),
            p.log_rows(),
            p.log_inv_rate(),
            p.num_queries(),
            p.cap_log(),
            E::NUM_BYTES,
        ];
        transcript.absorb(
            b"shape",
            &shape.map(|v| v as u64).map(u64::to_le_bytes).concat(),
        );
        if W::NUM_BYTES != E::NUM_BYTES {
            transcript.absorb(b"systematic-width", &(W::NUM_BYTES as u64).to_le_bytes());
        }
        transcript.absorb(b"spectra", &self.code_id);
        transcript.absorb(b"main-root", root);
        transcript.absorb_fields(b"point", point);
        transcript.absorb_fields(b"value", &[y]);
    }

    pub(crate) fn verify_columns<W: BinaryField, E: BinaryField>(
        &self,
        root: &Digest,
        indices: &[usize],
        opening: &MainOpening<W, E>,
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

pub(crate) fn sample_spectra<M: BinaryField>(params: PcsParams, rng: &mut impl Rng) -> Vec<M> {
    (params.cols()..params.encoded_cols())
        .map(|_| M::random(rng))
        .collect()
}

/// Retained witness, natural-order encoded parity columns, and Merkle tree required to open a commitment.
pub struct CommitmentData<W, E> {
    pub(crate) witness: Vec<W>,
    /// Parity blocks only (`(inv_rate - 1) * cols * rows`) in natural column order `K..cK`.
    parity: AlignedBuf<E>,
    tree: MerkleTree,
    params: PcsParams,
    code_id: Digest,
}

impl<W: BinaryField, E: BinaryField> CommitmentData<W, E> {
    pub fn root(&self) -> Digest {
        self.tree.root()
    }

    pub(crate) fn open_columns(&self, indices: &[usize]) -> MainOpening<W, E> {
        self.tree.open_split(
            &self.witness,
            &self.parity,
            self.params.rows(),
            indices,
            self.params.cap_log(),
        )
    }
}
