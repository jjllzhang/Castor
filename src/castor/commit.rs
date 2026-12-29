//! Outer binary QA commitment (single-table and single-tree joint mode), commit-phase OOD
//! derivation `H_ood` / `H_ood^joint`, and `Open` verification.

use std::time::Instant;

use p3_maybe_rayon::prelude::*;
use rand::Rng;

use crate::{
    CastorError, ChallengeField as F, CommitTimings, PcsParams,
    algebra::{fields::BinaryField, multilinear::evaluate_rows_at_points, qa::QaEncoder},
    buffer::{AlignedBuf, assume_init_vec, huge_uninit_vec},
    hash::{Blake3Hash, Digest, HashSpec, StreamingHasher, TreeDomain},
    protocols::merkle::{MainOpening, MerkleTree, verify_main, write_fields},
    transcript::{derive_joint_ood_points, derive_ood_points},
};

/// Single-table outer QA commitment `cm = (rt, U)`.
///
/// With default `t = 2` commit-phase OOD row points, `size_bytes() = 32 + 32 * h`
/// (`1,056 B` at `h = 32`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CastorCommitment {
    pub root: Digest,
    /// Tag-major matrix `U = M P` of length `t * h`: tag `l` across all `h` rows is `[l*h..(l+1)*h]`.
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

/// Single-tree joint commitment `cm_joint = (rt, U_1, ..., U_B)` for `B` polynomials.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct JointCommitment {
    pub root: Digest,
    pub num_tables: usize,
    /// Per-table tag-major matrices `U_b` (each of length `t * h`).
    pub row_tags: Vec<Vec<F>>,
}

impl JointCommitment {
    pub fn size_bytes(&self) -> usize {
        size_of::<Digest>()
            + self
                .row_tags
                .iter()
                .map(|u| u.len() * F::NUM_BYTES)
                .sum::<usize>()
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.size_bytes());
        out.extend_from_slice(&self.root);
        for tags in &self.row_tags {
            write_fields(tags, &mut out);
        }
        out
    }
}

/// Opening auxiliary proof for `Open(pp, cm; f, aux)`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OpenAux {
    /// Strictly increasing column indices in `0..n` whose columns are authenticated.
    pub indices: Vec<usize>,
    /// Pruned Merkle authentication proof for `indices`.
    pub opening: MainOpening<F>,
}

#[derive(Clone, Copy)]
pub(crate) struct ColumnVerifier {
    pub(crate) params: PcsParams,
    pub(crate) param_id: Digest,
}

pub(crate) struct Code {
    pub(crate) verifier: ColumnVerifier,
    pub(crate) encoder: QaEncoder,
}

impl Code {
    pub(crate) fn new(
        params: PcsParams,
        spectra: Vec<F>,
        param_id: Digest,
    ) -> Result<Self, CastorError> {
        if spectra.len() != params.encoded_cols() - params.cols() {
            return Err(CastorError::InvalidParameters(
                "spectra have the wrong length",
            ));
        }
        let encoder = QaEncoder::new(params.log_cols(), params.log_inv_rate(), spectra);
        Ok(Self {
            verifier: ColumnVerifier { params, param_id },
            encoder,
        })
    }

    pub(crate) fn spectra(&self) -> &[F] {
        self.encoder.spectra()
    }

    /// Pure online parity encoding (no Merkle hashing, no OOD tags) for code encoding benchmarks.
    pub(crate) fn encode_parity_only(&self, witness: &[F]) -> Result<AlignedBuf<F>, CastorError> {
        self.check_witness(witness)?;
        Ok(self
            .encoder
            .encode_parity(witness, self.verifier.params.rows()))
    }

    pub(crate) fn commit_detached_with_timings<H: HashSpec>(
        &self,
        witness: &[F],
    ) -> Result<(CastorCommitment, DetachedCommitmentData<H>, CommitTimings), CastorError> {
        self.check_witness(witness)?;
        let rows = self.verifier.params.rows();
        let domain = TreeDomain::outer_main(F::NUM_BYTES, rows);

        let start = Instant::now();
        let (parity, tree) = self.encoder.encode_and_commit::<H>(witness, rows, domain);
        let root = tree.root();
        let encode_and_merkle = start.elapsed();

        let start = Instant::now();
        let (zetas, ell_0) = self.verifier.outer_ood::<H>(&root);
        let zeta_refs: Vec<&[F]> = zetas.iter().map(Vec::as_slice).collect();
        let row_tags = evaluate_rows_at_points(witness, rows, &zeta_refs);
        let outer_tags = start.elapsed();

        let commitment = CastorCommitment {
            root,
            row_tags: row_tags.clone(),
        };
        Ok((
            commitment,
            DetachedCommitmentData {
                parity,
                tree,
                row_tags,
                ell_0,
                params: self.verifier.params,
                param_id: self.verifier.param_id,
            },
            CommitTimings {
                encode_and_merkle,
                outer_tags,
            },
        ))
    }

    pub(crate) fn commit_with_timings<H: HashSpec>(
        &self,
        witness: Vec<F>,
    ) -> Result<(CastorCommitment, CommitmentData<H>, CommitTimings), CastorError> {
        let (commitment, detached, timings) = self.commit_detached_with_timings::<H>(&witness)?;
        Ok((
            commitment,
            CommitmentData {
                witness,
                parity: detached.parity,
                tree: detached.tree,
                row_tags: detached.row_tags,
                ell_0: detached.ell_0,
                params: detached.params,
                param_id: detached.param_id,
            },
            timings,
        ))
    }

    /// Single-tree joint commitment for `B >= 1` polynomials.
    pub(crate) fn commit_joint_with_timings<H: HashSpec>(
        &self,
        witnesses: Vec<Vec<F>>,
    ) -> Result<(JointCommitment, JointCommitmentData<H>, CommitTimings), CastorError> {
        let num_tables = witnesses.len();
        if num_tables == 0 {
            return Err(CastorError::InvalidInput(
                "joint commitment requires at least one table",
            ));
        }
        for w in &witnesses {
            self.check_witness(w)?;
        }
        let rows = self.verifier.params.rows();
        let cols = self.verifier.params.cols();
        let n_cols = self.verifier.params.encoded_cols();
        let joint_width = num_tables * rows;
        let domain = TreeDomain::outer_joint(F::NUM_BYTES, rows, num_tables);

        let start = Instant::now();
        // Encode each table's parity via the systematic binary QA encoder.
        let parities: Vec<AlignedBuf<F>> = witnesses
            .iter()
            .map(|w| self.encoder.encode_parity(w, rows))
            .collect();
        // Pack all `B` tables column-interleaved `[col][table][row]` into one flat table for single-tree hashing.
        let total_elems = n_cols * joint_width;
        let mut packed_uninit = huge_uninit_vec::<F>(total_elems);
        let chunk_cols = n_cols.min(256);
        let par_cols = n_cols - cols;
        let write_chunk = |(cid, dst_chunk): (usize, &mut [core::mem::MaybeUninit<F>])| {
            let col_base = cid * chunk_cols;
            let count = dst_chunk.len() / joint_width;
            for local_c in 0..count {
                let col = col_base + local_c;
                let col_dst = &mut dst_chunk[local_c * joint_width..(local_c + 1) * joint_width];
                if col < cols {
                    for (b, w) in witnesses.iter().enumerate() {
                        let src = &w[col * rows..(col + 1) * rows];
                        for (d, &v) in col_dst[b * rows..(b + 1) * rows].iter_mut().zip(src) {
                            d.write(v);
                        }
                    }
                } else {
                    let pcol = col - cols;
                    debug_assert!(pcol < par_cols);
                    for (b, p) in parities.iter().enumerate() {
                        let src = &p[pcol * rows..(pcol + 1) * rows];
                        for (d, &v) in col_dst[b * rows..(b + 1) * rows].iter_mut().zip(src) {
                            d.write(v);
                        }
                    }
                }
            }
        };
        if total_elems >= 32768 {
            packed_uninit
                .par_chunks_mut(chunk_cols * joint_width)
                .enumerate()
                .for_each(write_chunk);
        } else {
            packed_uninit
                .chunks_mut(chunk_cols * joint_width)
                .enumerate()
                .for_each(write_chunk);
        }
        drop(parities);
        let packed = unsafe { assume_init_vec(packed_uninit) };
        let tree = MerkleTree::<H>::new(&packed, joint_width, domain);
        let root = tree.root();
        let encode_and_merkle = start.elapsed();

        let start = Instant::now();
        let mut row_tags = Vec::with_capacity(num_tables);
        let mut ell_0s = Vec::with_capacity(num_tables);
        for (b, w) in witnesses.iter().enumerate() {
            let (zetas, ell_0) = self.verifier.joint_ood::<H>(num_tables, &root, b);
            let zeta_refs: Vec<&[F]> = zetas.iter().map(Vec::as_slice).collect();
            row_tags.push(evaluate_rows_at_points(w, rows, &zeta_refs));
            ell_0s.push(ell_0);
        }
        let outer_tags = start.elapsed();

        let commitment = JointCommitment {
            root,
            num_tables,
            row_tags: row_tags.clone(),
        };
        Ok((
            commitment,
            JointCommitmentData {
                witnesses,
                packed,
                tree,
                row_tags,
                ell_0s,
                params: self.verifier.params,
                param_id: self.verifier.param_id,
            },
            CommitTimings {
                encode_and_merkle,
                outer_tags,
            },
        ))
    }

    /// Verify `Open(pp, cm; f, aux)`: authenticates `aux.indices` against
    /// `cm.root`, verifies `M P == U` at `H_ood(id, rt)`, and checks that at least `n - radius`
    /// authenticated columns match `Enc(M)`.
    pub(crate) fn verify_open<H: HashSpec>(
        &self,
        commitment: &CastorCommitment,
        witness: &[F],
        aux: &OpenAux,
        radius: usize,
    ) -> Result<(), CastorError> {
        use CastorError::InvalidProof;
        self.check_witness(witness)
            .map_err(|_| InvalidProof("open witness length mismatch"))?;
        let p = self.verifier.params;
        let rows = p.rows();
        let cols = p.cols();
        let n = p.encoded_cols();
        if radius >= n {
            return Err(InvalidProof("open radius must be below code length"));
        }
        let min_agree = n - radius;

        if commitment.row_tags.len() != p.num_outer_tags() * rows {
            return Err(InvalidProof("open commitment row_tags length"));
        }
        if aux.indices.len() < min_agree {
            return Err(InvalidProof("open has fewer than n - e columns"));
        }
        self.verifier
            .verify_columns::<H>(&commitment.root, &aux.indices, &aux.opening)?;

        let (zetas, _) = self.verifier.outer_ood::<H>(&commitment.root);
        let zeta_refs: Vec<&[F]> = zetas.iter().map(Vec::as_slice).collect();
        let expected_tags = evaluate_rows_at_points(witness, rows, &zeta_refs);
        if expected_tags != commitment.row_tags {
            return Err(InvalidProof("open OOD row tags mismatch"));
        }

        let parity = self.encoder.encode_parity(witness, rows);
        let mut agree = 0usize;
        for (&col_idx, opened_col) in aux
            .indices
            .iter()
            .zip(aux.opening.values.chunks_exact(rows))
        {
            let expected_col = if col_idx < cols {
                &witness[col_idx * rows..(col_idx + 1) * rows]
            } else {
                let pcol = col_idx - cols;
                &parity[pcol * rows..(pcol + 1) * rows]
            };
            if opened_col == expected_col {
                agree += 1;
            }
        }
        if agree < min_agree {
            return Err(InvalidProof("open agreeing columns below n - e"));
        }
        Ok(())
    }

    /// Verify block `block_idx` of a single-tree joint commitment `Open`.
    pub(crate) fn verify_open_joint<H: HashSpec>(
        &self,
        commitment: &JointCommitment,
        block_idx: usize,
        witness: &[F],
        aux: &OpenAux,
        radius: usize,
    ) -> Result<(), CastorError> {
        use CastorError::InvalidProof;
        self.check_witness(witness)
            .map_err(|_| InvalidProof("open witness length mismatch"))?;
        if block_idx >= commitment.num_tables || commitment.row_tags.len() != commitment.num_tables
        {
            return Err(InvalidProof("invalid joint block index"));
        }
        let p = self.verifier.params;
        let rows = p.rows();
        let cols = p.cols();
        let n = p.encoded_cols();
        let joint_width = commitment.num_tables * rows;
        if radius >= n {
            return Err(InvalidProof("open radius must be below code length"));
        }
        let min_agree = n - radius;

        if commitment.row_tags[block_idx].len() != p.num_outer_tags() * rows {
            return Err(InvalidProof("open joint commitment row_tags length"));
        }
        if aux.indices.len() < min_agree {
            return Err(InvalidProof("open joint has fewer than n - e columns"));
        }
        self.verifier.verify_joint_columns::<H>(
            &commitment.root,
            commitment.num_tables,
            &aux.indices,
            &aux.opening,
        )?;

        let (zetas, _) =
            self.verifier
                .joint_ood::<H>(commitment.num_tables, &commitment.root, block_idx);
        let zeta_refs: Vec<&[F]> = zetas.iter().map(Vec::as_slice).collect();
        let expected_tags = evaluate_rows_at_points(witness, rows, &zeta_refs);
        if expected_tags != commitment.row_tags[block_idx] {
            return Err(InvalidProof("open joint OOD row tags mismatch"));
        }

        let parity = self.encoder.encode_parity(witness, rows);
        let mut agree = 0usize;
        for (&col_idx, joint_col) in aux
            .indices
            .iter()
            .zip(aux.opening.values.chunks_exact(joint_width))
        {
            let opened_col = &joint_col[block_idx * rows..(block_idx + 1) * rows];
            let expected_col = if col_idx < cols {
                &witness[col_idx * rows..(col_idx + 1) * rows]
            } else {
                let pcol = col_idx - cols;
                &parity[pcol * rows..(pcol + 1) * rows]
            };
            if opened_col == expected_col {
                agree += 1;
            }
        }
        if agree < min_agree {
            return Err(InvalidProof("open joint agreeing columns below n - e"));
        }
        Ok(())
    }

    pub(crate) fn check_witness(&self, witness: &[F]) -> Result<(), CastorError> {
        if witness.len() != self.verifier.params.num_values() {
            return Err(CastorError::InvalidInput("witness has the wrong length"));
        }
        Ok(())
    }

    pub(crate) fn check_data<H: HashSpec>(
        &self,
        data: &CommitmentData<H>,
    ) -> Result<(), CastorError> {
        if data.params != self.verifier.params || data.param_id != self.verifier.param_id {
            return Err(CastorError::InvalidInput(
                "commitment data does not match setup",
            ));
        }
        Ok(())
    }

    pub(crate) fn check_detached_data<H: HashSpec>(
        &self,
        data: &DetachedCommitmentData<H>,
    ) -> Result<(), CastorError> {
        if data.params != self.verifier.params || data.param_id != self.verifier.param_id {
            return Err(CastorError::InvalidInput(
                "commitment data does not match setup",
            ));
        }
        Ok(())
    }

    pub(crate) fn check_joint_data<H: HashSpec>(
        &self,
        data: &JointCommitmentData<H>,
    ) -> Result<(), CastorError> {
        if data.params != self.verifier.params || data.param_id != self.verifier.param_id {
            return Err(CastorError::InvalidInput(
                "joint commitment data does not match setup",
            ));
        }
        Ok(())
    }
}

impl ColumnVerifier {
    /// Commit-phase OOD oracle `H_ood(id, rt) -> ((zeta_1..t), ell_0)`.
    pub(crate) fn outer_ood<H: HashSpec>(&self, root: &Digest) -> (Vec<Vec<F>>, Digest) {
        derive_ood_points::<H>(
            &self.param_id,
            root,
            self.params.num_outer_tags(),
            self.params.log_cols(),
        )
    }

    /// Single-tree joint commitment OOD oracle `H_ood^joint(id, B, rt, b)`.
    pub(crate) fn joint_ood<H: HashSpec>(
        &self,
        num_tables: usize,
        root: &Digest,
        block_idx: usize,
    ) -> (Vec<Vec<F>>, Digest) {
        derive_joint_ood_points::<H>(
            &self.param_id,
            num_tables,
            root,
            block_idx,
            self.params.num_outer_tags(),
            self.params.log_cols(),
        )
    }

    pub(crate) fn verify_columns<H: HashSpec>(
        &self,
        root: &Digest,
        indices: &[usize],
        opening: &MainOpening<F>,
    ) -> Result<(), CastorError> {
        let domain = TreeDomain::outer_main(F::NUM_BYTES, self.params.rows());
        if verify_main::<F, H>(
            root,
            indices,
            opening,
            self.params.rows(),
            self.params.log_encoded_cols(),
            self.params.cap_log(),
            domain,
        ) {
            Ok(())
        } else {
            Err(CastorError::InvalidProof("main column authentication"))
        }
    }

    pub(crate) fn verify_joint_columns<H: HashSpec>(
        &self,
        root: &Digest,
        num_tables: usize,
        indices: &[usize],
        opening: &MainOpening<F>,
    ) -> Result<(), CastorError> {
        let joint_width = num_tables * self.params.rows();
        let domain = TreeDomain::outer_joint(F::NUM_BYTES, self.params.rows(), num_tables);
        if verify_main::<F, H>(
            root,
            indices,
            opening,
            joint_width,
            self.params.log_encoded_cols(),
            self.params.cap_log(),
            domain,
        ) {
            Ok(())
        } else {
            Err(CastorError::InvalidProof(
                "joint main column authentication",
            ))
        }
    }
}

/// Compute public parameter digest `id` binding geometry, field/hash, schedule, spectra, and
/// static Stage-1 RS Merkle root `rt_stat`.
pub(crate) fn compute_param_id<H: HashSpec>(
    params: PcsParams,
    schedule: &crate::protocols::rs_beep::RsBeepSchedule,
    spectra: &[F],
    param_root: &Digest,
) -> Digest {
    let mut h = H::Hasher::new();
    h.update(b"castor/param-id/v4/");
    h.update(H::NAME.as_bytes());
    h.update(b"/poly128-x128+x7+x2+x+1/");
    for v in [
        params.ell(),
        params.log_rows(),
        params.log_inv_rate(),
        params.num_queries(),
        params.num_outer_tags(),
        params.outer_fold_tags(),
        params.cap_log(),
        F::NUM_BYTES,
    ] {
        h.update(&(v as u64).to_le_bytes());
    }
    schedule.hash_into::<H>(&mut h);
    h.update(param_root);
    h.update(&(spectra.len() as u64).to_le_bytes());
    h.update(F::as_bytes(spectra));
    h.finalize_digest()
}

pub(crate) fn sample_spectra(params: PcsParams, rng: &mut impl Rng) -> Vec<F> {
    (params.cols()..params.encoded_cols())
        .map(|_| F::random(rng))
        .collect()
}

/// Single-table commitment prover state without owning a duplicate witness buffer.
///
/// Use with [`CastorPcs::commit_detached_with_timings`] and [`CastorPcs::eval_detached`] when
/// the caller already owns `&[F]` and wants zero-copy commitment/evaluation.
pub struct DetachedCommitmentData<H: HashSpec = Blake3Hash> {
    parity: AlignedBuf<F>,
    tree: MerkleTree<H>,
    pub(crate) row_tags: Vec<F>,
    pub(crate) ell_0: Digest,
    params: PcsParams,
    param_id: Digest,
}

impl<H: HashSpec> DetachedCommitmentData<H> {
    pub fn root(&self) -> Digest {
        self.tree.root()
    }

    pub fn ell_0(&self) -> Digest {
        self.ell_0
    }

    pub fn commitment(&self) -> CastorCommitment {
        CastorCommitment {
            root: self.tree.root(),
            row_tags: self.row_tags.clone(),
        }
    }

    pub(crate) fn open_columns(&self, witness: &[F], indices: &[usize]) -> MainOpening<F> {
        self.tree.open_split(
            witness,
            &self.parity,
            self.params.rows(),
            indices,
            self.params.cap_log(),
        )
    }
}

/// Retained single-table witness, parity columns, Merkle tree, commit OOD tags, and `ell_0`.
pub struct CommitmentData<H: HashSpec = Blake3Hash> {
    pub(crate) witness: Vec<F>,
    parity: AlignedBuf<F>,
    tree: MerkleTree<H>,
    pub(crate) row_tags: Vec<F>,
    pub(crate) ell_0: Digest,
    params: PcsParams,
    param_id: Digest,
}

impl<H: HashSpec> CommitmentData<H> {
    pub fn root(&self) -> Digest {
        self.tree.root()
    }

    pub fn ell_0(&self) -> Digest {
        self.ell_0
    }

    pub fn commitment(&self) -> CastorCommitment {
        CastorCommitment {
            root: self.tree.root(),
            row_tags: self.row_tags.clone(),
        }
    }

    pub fn witness(&self) -> &[F] {
        &self.witness
    }

    /// Produce full opening auxiliary data `aux` containing all `n` columns for `Open`.
    pub fn open_full_aux(&self) -> OpenAux {
        let indices: Vec<usize> = (0..self.params.encoded_cols()).collect();
        let opening = self.open_columns(&indices);
        OpenAux { indices, opening }
    }

    /// Produce partial opening auxiliary data `aux` on strictly increasing `indices` for `Open`.
    pub fn open_partial_aux(&self, indices: &[usize]) -> OpenAux {
        let opening = self.open_columns(indices);
        OpenAux {
            indices: indices.to_vec(),
            opening,
        }
    }

    pub(crate) fn open_columns(&self, indices: &[usize]) -> MainOpening<F> {
        self.tree.open_split(
            &self.witness,
            &self.parity,
            self.params.rows(),
            indices,
            self.params.cap_log(),
        )
    }
}

/// Retained single-tree joint commitment data for `B` tables.
pub struct JointCommitmentData<H: HashSpec = Blake3Hash> {
    pub(crate) witnesses: Vec<Vec<F>>,
    packed: Vec<F>,
    tree: MerkleTree<H>,
    pub(crate) row_tags: Vec<Vec<F>>,
    pub(crate) ell_0s: Vec<Digest>,
    params: PcsParams,
    param_id: Digest,
}

impl<H: HashSpec> JointCommitmentData<H> {
    pub fn root(&self) -> Digest {
        self.tree.root()
    }

    pub fn ell_0s(&self) -> &[Digest] {
        &self.ell_0s
    }

    pub fn num_tables(&self) -> usize {
        self.witnesses.len()
    }

    pub fn commitment(&self) -> JointCommitment {
        JointCommitment {
            root: self.tree.root(),
            num_tables: self.witnesses.len(),
            row_tags: self.row_tags.clone(),
        }
    }

    pub fn open_full_aux(&self) -> OpenAux {
        let indices: Vec<usize> = (0..self.params.encoded_cols()).collect();
        let opening = self.open_columns(&indices);
        OpenAux { indices, opening }
    }

    pub(crate) fn open_columns(&self, indices: &[usize]) -> MainOpening<F> {
        let joint_width = self.witnesses.len() * self.params.rows();
        let multi = self
            .tree
            .open(&self.packed, joint_width, indices, self.params.cap_log());
        MainOpening {
            values: multi.values,
            siblings: multi.siblings,
            cap: multi.cap,
        }
    }
}
