//! Binius `[DP25]` square-root additive-RS multilinear PCS over `Poly128 = GF(2^128)`.
//!
//! Uses proof-size-optimal rectangular matrix dimensions `h × k` (`k / h ≈ q`, balancing the
//! `k`-element combined message row against `q` opened `h`-element columns), rate-1/2 additive
//! subspace RS encoding via `flock_core::ntt::AdditiveNttF128`, domain-separated Merkle trees
//! (`castor::protocols::merkle::MerkleTree<H>`, supporting both `BLAKE3` and `SHA-256`), and exact 100-bit
//! pure-RBR unique-decoding query count (`q = ceil(lambda / log2(4/3)) = 241`, 0-bit PoW).

use std::time::Instant;

use castor::{
    Transcript,
    algebra::fields::{BinaryField, Poly128},
    hash::{Blake3Hash, HashSpec, Sha256Hash, TreeDomain},
    protocols::merkle::{self, Digest, MerkleTree, MultiOpening},
};
use flock_core::ntt::AdditiveNttF128;
use rayon::prelude::*;

use crate::{
    common::{HashChoice, poly128_slice_as_f128, poly128_slice_as_f128_mut},
    pcs::{
        CastorInternalBreakdown, CommittedHandle, DensePcs, PcsBackendConfig, PcsProofBlob,
        PcsScheme, PcsSecurityAudit, PreparedWitness,
    },
};

fn binius_sqrt_shape(log_n: usize, target_bits: usize) -> (usize, usize, usize) {
    // Unique-decoding radius for rate 1/2 RS: e/n = 1/4, per-query miss prob = 3/4.
    let q = ((target_bits as f64) / (4.0f64 / 3.0).log2()).ceil() as usize;
    let q_log = (q.next_power_of_two().ilog2() as usize).min(log_n.saturating_sub(2));
    // Balance `k` explicit message elements against `q * h` opened column elements => k/h ≈ q.
    let log_h = log_n.saturating_sub(q_log) / 2;
    let log_h = log_h.max(1).min(log_n - 1);
    let log_k = log_n - log_h;
    (log_h, log_k, q)
}

pub fn audit_binius_sqrt(log_n: usize, cfg: PcsBackendConfig) -> PcsSecurityAudit {
    let (log_h, log_k, q) = binius_sqrt_shape(log_n, cfg.target_security_bits);
    let h = 1usize << log_h;
    let k = 1usize << log_k;
    let achieved_q = (q as f64) * (4.0f64 / 3.0).log2();
    let fold_bits = 128.0 - (log_h as f64 + (k as f64).log2());
    PcsSecurityAudit {
        scheme: PcsScheme::Binius.id().to_string(),
        display_name: PcsScheme::Binius.display_name().to_string(),
        hash: cfg.hash.as_str().to_string(),
        log_n,
        available: true,
        na_reason: None,
        code_rate: "1/2".to_string(),
        rows: h,
        cols: k,
        codeword_cols: 2 * k,
        pow_bits: 0,
        target_bits: cfg.target_security_bits,
        achieved_rbr_bits: achieved_q.min(fold_bits),
        setup_failure_bits: None,
        commit_ood_bits: None,
        commit_binding_list_size: "1 (unique decoding)".to_string(),
        soundness_regime: "Square-root additive RS (unique decoding, e/n = 1/4, 0-bit PoW)"
            .to_string(),
        query_counts: vec![q],
        notes: format!(
            "optimal rectangular aspect h=2^{log_h}, k=2^{log_k} (k/h = {}); q={q} queries ({achieved_q:.2}b)",
            k / h
        ),
    }
}

fn eq_table_poly128(point: &[Poly128]) -> Vec<Poly128> {
    let n = 1usize << point.len();
    let mut w = Poly128::zero_vec(n);
    w[0] = Poly128::ONE;
    for (axis, &r) in point.iter().enumerate() {
        let half = 1usize << axis;
        let (lo, hi) = w[..2 * half].split_at_mut(half);
        for (a, b) in lo.iter_mut().zip(hi.iter_mut()) {
            let t = *a * r;
            *b = t;
            *a += t;
        }
    }
    w
}

#[inline]
fn dot_poly128(a: &[Poly128], b: &[Poly128]) -> Poly128 {
    let mut acc = Poly128::ZERO;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += x * y;
    }
    acc
}

enum BiniusTree {
    Blake3(MerkleTree<Blake3Hash>),
    Sha256(MerkleTree<Sha256Hash>),
}

impl BiniusTree {
    fn root(&self) -> Digest {
        match self {
            Self::Blake3(t) => t.root(),
            Self::Sha256(t) => t.root(),
        }
    }
}

struct BiniusSqrtCommitted {
    codeword: Vec<Poly128>,
    tree: BiniusTree,
}

#[derive(Clone, Debug)]
struct BiniusSqrtProof {
    combined_row: Vec<Poly128>,
    opened_columns: MultiOpening<Poly128>,
}

impl BiniusSqrtProof {
    fn pi_bytes(&self) -> usize {
        self.combined_row.len() * Poly128::NUM_BYTES
            + self.opened_columns.values_bytes()
            + self.opened_columns.authentication_bytes()
    }
}

pub struct BiniusSqrtPcs {
    log_n: usize,
    log_h: usize,
    log_k: usize,
    queries: usize,
    cfg: PcsBackendConfig,
    ntt: AdditiveNttF128,
    domain: TreeDomain,
    audit: PcsSecurityAudit,
}

impl BiniusSqrtPcs {
    pub fn new(log_n: usize, cfg: PcsBackendConfig) -> Self {
        let (log_h, log_k, queries) = binius_sqrt_shape(log_n, cfg.target_security_bits);
        let h = 1usize << log_h;
        let ntt = AdditiveNttF128::standard(log_k + 1);
        let domain = TreeDomain::outer_main(Poly128::NUM_BYTES, h);
        let audit = audit_binius_sqrt(log_n, cfg);
        Self {
            log_n,
            log_h,
            log_k,
            queries,
            cfg,
            ntt,
            domain,
            audit,
        }
    }

    fn sample_query_indices<H: HashSpec>(
        &self,
        root: Digest,
        point: &[Poly128],
        value: Poly128,
        combined_row: &[Poly128],
        prefix_transcript: &[u8],
    ) -> Vec<usize> {
        let mut tr = Transcript::<H>::new(b"castor-bench-binius-sqrt-v1");
        if !prefix_transcript.is_empty() {
            tr.absorb(b"prefix", prefix_transcript);
        }
        tr.absorb(b"root", &root);
        tr.absorb_fields(b"point", point);
        tr.absorb_fields(b"value", &[value]);
        tr.absorb_fields(b"combined_row", combined_row);
        let n_cols = 1usize << (self.log_k + 1);
        tr.columns_with_replacement(b"queries", self.queries, n_cols)
    }
}

impl DensePcs for BiniusSqrtPcs {
    fn scheme(&self) -> PcsScheme {
        PcsScheme::Binius
    }

    fn log_n(&self) -> usize {
        self.log_n
    }

    fn audit(&self) -> PcsSecurityAudit {
        self.audit.clone()
    }

    fn commit(
        &self,
        evals: &[Poly128],
        _prepared: &PreparedWitness,
    ) -> Result<(CommittedHandle, f64, Option<(f64, f64)>), String> {
        let h = 1usize << self.log_h;
        let k = 1usize << self.log_k;
        assert_eq!(evals.len(), h * k);

        let t0 = Instant::now();
        let mut codeword = Poly128::zero_vec(h * k * 2);
        let src_f = poly128_slice_as_f128(evals);
        let dst_f = poly128_slice_as_f128_mut(&mut codeword);
        self.ntt
            .forward_transform_interleaved_from_message(dst_f, src_f, h);

        let (tree, cm_digest) = match self.cfg.hash {
            HashChoice::Blake3 => {
                let t = MerkleTree::<Blake3Hash>::new(&codeword, h, self.domain);
                let root = t.root();
                (BiniusTree::Blake3(t), root)
            }
            HashChoice::Sha256 => {
                let t = MerkleTree::<Sha256Hash>::new(&codeword, h, self.domain);
                let root = t.root();
                (BiniusTree::Sha256(t), root)
            }
        };
        let commit_ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok((
            CommittedHandle {
                inner: Box::new(BiniusSqrtCommitted { codeword, tree }),
                cm_bytes: 32,
                cm_digest,
                cm_ell0: [0u8; 32],
            },
            commit_ms,
            None,
        ))
    }

    fn eval(
        &self,
        committed: &CommittedHandle,
        evals: &[Poly128],
        _prepared: &PreparedWitness,
        point: &[Poly128],
        prefix_transcript: &[u8],
    ) -> Result<(Poly128, PcsProofBlob, f64, Option<CastorInternalBreakdown>), String> {
        let c = committed
            .inner
            .downcast_ref::<BiniusSqrtCommitted>()
            .ok_or("BiniusSqrt handle mismatch")?;
        let h = 1usize << self.log_h;
        let k = 1usize << self.log_k;
        assert_eq!(point.len(), self.log_n);

        let t0 = Instant::now();
        let (r_row, r_col) = point.split_at(self.log_h);
        let w_row = eq_table_poly128(r_row);
        let w_col = eq_table_poly128(r_col);

        // Compute combined row `u[j] = sum_{i=0..h} w_row[i] * M[j*h + i]` in parallel over cols.
        let combined_row: Vec<Poly128> = evals
            .par_chunks_exact(h)
            .map(|col| dot_poly128(&w_row, col))
            .collect();
        let value = dot_poly128(&w_col, &combined_row);

        let root = c.tree.root();
        let raw_queries = match self.cfg.hash {
            HashChoice::Blake3 => self.sample_query_indices::<Blake3Hash>(
                root,
                point,
                value,
                &combined_row,
                prefix_transcript,
            ),
            HashChoice::Sha256 => self.sample_query_indices::<Sha256Hash>(
                root,
                point,
                value,
                &combined_row,
                prefix_transcript,
            ),
        };
        // Deduplicate & sort for minimal Merkle multiproof size.
        let mut unique_queries = raw_queries;
        unique_queries.sort_unstable();
        unique_queries.dedup();

        let opened_columns = match &c.tree {
            BiniusTree::Blake3(t) => t.open(&c.codeword, h, &unique_queries, 0),
            BiniusTree::Sha256(t) => t.open(&c.codeword, h, &unique_queries, 0),
        };
        let eval_ms = t0.elapsed().as_secs_f64() * 1e3;

        let proof = BiniusSqrtProof {
            combined_row,
            opened_columns,
        };
        let pi_bytes = proof.pi_bytes();
        let _ = k;
        Ok((
            value,
            PcsProofBlob {
                inner: Box::new(proof),
                pi_bytes,
            },
            eval_ms,
            None,
        ))
    }

    fn verify(
        &self,
        committed: &CommittedHandle,
        point: &[Poly128],
        value: Poly128,
        proof: &PcsProofBlob,
        prefix_transcript: &[u8],
    ) -> Result<f64, String> {
        let c = committed
            .inner
            .downcast_ref::<BiniusSqrtCommitted>()
            .ok_or("BiniusSqrt handle mismatch")?;
        let p = proof
            .inner
            .downcast_ref::<BiniusSqrtProof>()
            .ok_or("BiniusSqrt proof mismatch")?;
        let h = 1usize << self.log_h;
        let k = 1usize << self.log_k;
        let n_cols = 2 * k;
        if p.combined_row.len() != k {
            return Err("BiniusSqrt combined_row wrong length".to_string());
        }

        let t0 = Instant::now();
        let (r_row, r_col) = point.split_at(self.log_h);
        let w_row = eq_table_poly128(r_row);
        let w_col = eq_table_poly128(r_col);
        if dot_poly128(&w_col, &p.combined_row) != value {
            return Err("BiniusSqrt evaluation inner product mismatch".to_string());
        }

        let root = c.tree.root();
        let mut unique_queries = match self.cfg.hash {
            HashChoice::Blake3 => self.sample_query_indices::<Blake3Hash>(
                root,
                point,
                value,
                &p.combined_row,
                prefix_transcript,
            ),
            HashChoice::Sha256 => self.sample_query_indices::<Sha256Hash>(
                root,
                point,
                value,
                &p.combined_row,
                prefix_transcript,
            ),
        };
        unique_queries.sort_unstable();
        unique_queries.dedup();

        // Verify Merkle multiproof.
        let ok = match self.cfg.hash {
            HashChoice::Blake3 => merkle::verify::<Poly128, Blake3Hash>(
                &root,
                &unique_queries,
                &p.opened_columns,
                h,
                self.log_k + 1,
                0,
                self.domain,
            ),
            HashChoice::Sha256 => merkle::verify::<Poly128, Sha256Hash>(
                &root,
                &unique_queries,
                &p.opened_columns,
                h,
                self.log_k + 1,
                0,
                self.domain,
            ),
        };
        if !ok {
            return Err("BiniusSqrt Merkle verify failed".to_string());
        }

        // Re-encode combined row `u` under the additive RS code and verify consistency at all queried columns.
        let mut encoded_u = Poly128::zero_vec(n_cols);
        encoded_u[..k].copy_from_slice(&p.combined_row);
        self.ntt
            .forward_transform_scalar(poly128_slice_as_f128_mut(&mut encoded_u));

        for (slot, &col_idx) in unique_queries.iter().enumerate() {
            let col_slice = &p.opened_columns.values[slot * h..(slot + 1) * h];
            let expected = dot_poly128(&w_row, col_slice);
            if expected != encoded_u[col_idx] {
                return Err(format!(
                    "BiniusSqrt consistency check failed at column {col_idx}"
                ));
            }
        }

        Ok(t0.elapsed().as_secs_f64() * 1e3)
    }
}
