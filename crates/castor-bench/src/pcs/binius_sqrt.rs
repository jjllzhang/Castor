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
    common::{HashChoice, f128_to_poly128, poly128_slice_as_f128, poly128_slice_as_f128_mut},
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
    // Unique-decoding proximity-gap error per folding round over GF(2^128) is <= n / |F| = 2k / 2^128
    // ([BCIKS20, Thm 4.1]); conservatively union-bounded across all `log_h` tensor-folding rounds:
    let fold_bits = 128.0 - ((log_k + 1) as f64) - (log_h as f64).log2();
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
            "Construction 3.7 (random-point); optimal rectangular aspect h=2^{log_h}, k=2^{log_k} (k/h = {}); q={q} queries ({achieved_q:.2}b)",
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
        let codeword = if h > 512 && self.log_k >= 6 {
            // `flock-core`'s `AdditiveNttF128::forward_transform_interleaved_from_message` serializes
            // across `num_blocks` and falls back to 1T scalar `fused3` once `h >= 1024` pushes
            // `block_size / radix < 256`. Encode wide-row Binius matrices with block-parallel
            // fused 2-layer AVX-512 butterflies (bit-identical to `AdditiveNttF128`).
            encode_interleaved_rate_half_wide(&self.ntt, evals, h)
        } else {
            let mut cw = Poly128::zero_vec(h * k * 2);
            let src_f = poly128_slice_as_f128(evals);
            let dst_f = poly128_slice_as_f128_mut(&mut cw);
            self.ntt
                .forward_transform_interleaved_from_message(dst_f, src_f, h);
            cw
        };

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

// ============================================================================
// Block-Parallel Fused-2 Wide-Row Additive RS Encoder (Bit-Identical to flock-core)
// ============================================================================

#[inline(always)]
fn add_ntt_butterfly_slice(lo: &mut [Poly128], hi: &mut [Poly128], tw: Poly128) {
    debug_assert_eq!(lo.len(), hi.len());
    if tw == Poly128::ZERO {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
        if lo.len() >= 4 {
            use core::arch::x86_64::*;
            let n_vec = lo.len() & !3;
            unsafe {
                let lp = lo.as_ptr();
                let hp = hi.as_mut_ptr();
                let mut i = 0;
                while i < n_vec {
                    let u = _mm512_loadu_si512(lp.add(i).cast());
                    let v = _mm512_loadu_si512(hp.add(i).cast());
                    _mm512_storeu_si512(hp.add(i).cast(), _mm512_xor_si512(u, v));
                    i += 4;
                }
            }
            for i in n_vec..lo.len() {
                hi[i] += lo[i];
            }
            return;
        }
        for (u, v) in lo.iter().zip(hi.iter_mut()) {
            *v += *u;
        }
        return;
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq"
    ))]
    if lo.len() >= 4 {
        unsafe {
            add_ntt_butterfly_avx512(lo, hi, tw);
        }
        return;
    }

    for (u, v) in lo.iter_mut().zip(hi.iter_mut()) {
        let new_u = *u + *v * tw;
        *u = new_u;
        *v += new_u;
    }
}

#[inline(always)]
fn add_ntt_fused2_slices(
    q0: &mut [Poly128],
    q1: &mut [Poly128],
    q2: &mut [Poly128],
    q3: &mut [Poly128],
    t_out: Poly128,
    t_lo: Poly128,
    t_hi: Poly128,
) {
    let len = q0.len();
    debug_assert_eq!(q1.len(), len);
    debug_assert_eq!(q2.len(), len);
    debug_assert_eq!(q3.len(), len);

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "vpclmulqdq"
    ))]
    if len >= 4 {
        unsafe {
            add_ntt_fused2_avx512(q0, q1, q2, q3, t_out, t_lo, t_hi);
        }
        return;
    }

    for i in 0..len {
        let mut a = q0[i];
        let mut b = q1[i];
        let mut c = q2[i];
        let mut d = q3[i];
        if t_out != Poly128::ZERO {
            a += c * t_out;
            c += a;
            b += d * t_out;
            d += b;
        } else {
            c += a;
            d += b;
        }
        if t_lo != Poly128::ZERO {
            a += b * t_lo;
            b += a;
        } else {
            b += a;
        }
        if t_hi != Poly128::ZERO {
            c += d * t_hi;
            d += c;
        } else {
            d += c;
        }
        q0[i] = a;
        q1[i] = b;
        q2[i] = c;
        q3[i] = d;
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "vpclmulqdq"
))]
#[inline(always)]
unsafe fn poly128_mul_128x4_prepped(
    left: core::arch::x86_64::__m512i,
    right: core::arch::x86_64::__m512i,
    right_sum: core::arch::x86_64::__m512i,
) -> core::arch::x86_64::__m512i {
    use core::arch::x86_64::*;
    unsafe {
        let poly = _mm512_set_epi64(0, 0x87, 0, 0x87, 0, 0x87, 0, 0x87);
        let p0 = _mm512_clmulepi64_epi128::<0x00>(left, right);
        let p2 = _mm512_clmulepi64_epi128::<0x11>(left, right);
        let left_sum = _mm512_xor_si512(left, _mm512_bsrli_epi128::<8>(left));
        let pm = _mm512_clmulepi64_epi128::<0x00>(left_sum, right_sum);
        let mid = _mm512_ternarylogic_epi64::<0x96>(p0, p2, pm);
        let t1 = _mm512_ternarylogic_epi64::<0x96>(
            mid,
            _mm512_bslli_epi128::<8>(p2),
            _mm512_clmulepi64_epi128::<0x01>(p2, poly),
        );
        _mm512_ternarylogic_epi64::<0x96>(
            p0,
            _mm512_bslli_epi128::<8>(t1),
            _mm512_clmulepi64_epi128::<0x01>(t1, poly),
        )
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "vpclmulqdq"
))]
unsafe fn add_ntt_butterfly_avx512(lo: &mut [Poly128], hi: &mut [Poly128], tw: Poly128) {
    use core::{arch::x86_64::*, mem::transmute};
    let len = lo.len();
    let n_vec = len & !3;
    unsafe {
        let rv = _mm512_broadcast_i32x4(transmute::<u128, __m128i>(tw.to_repr()));
        let rs = _mm512_xor_si512(rv, _mm512_bsrli_epi128::<8>(rv));
        let lp = lo.as_mut_ptr();
        let hp = hi.as_mut_ptr();
        let mut i = 0;
        while i < n_vec {
            let u = _mm512_loadu_si512(lp.add(i).cast());
            let v = _mm512_loadu_si512(hp.add(i).cast());
            let new_u = _mm512_xor_si512(u, poly128_mul_128x4_prepped(v, rv, rs));
            let new_v = _mm512_xor_si512(v, new_u);
            _mm512_storeu_si512(lp.add(i).cast(), new_u);
            _mm512_storeu_si512(hp.add(i).cast(), new_v);
            i += 4;
        }
    }
    for i in n_vec..len {
        let new_u = lo[i] + hi[i] * tw;
        lo[i] = new_u;
        hi[i] += new_u;
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "vpclmulqdq"
))]
unsafe fn add_ntt_fused2_avx512(
    q0: &mut [Poly128],
    q1: &mut [Poly128],
    q2: &mut [Poly128],
    q3: &mut [Poly128],
    t_out: Poly128,
    t_lo: Poly128,
    t_hi: Poly128,
) {
    use core::{arch::x86_64::*, mem::transmute};
    let len = q0.len();
    let n_vec = len & !3;
    let has_out = t_out != Poly128::ZERO;
    let has_lo = t_lo != Poly128::ZERO;
    let has_hi = t_hi != Poly128::ZERO;
    unsafe {
        let v_out = _mm512_broadcast_i32x4(transmute::<u128, __m128i>(t_out.to_repr()));
        let s_out = _mm512_xor_si512(v_out, _mm512_bsrli_epi128::<8>(v_out));
        let v_lo = _mm512_broadcast_i32x4(transmute::<u128, __m128i>(t_lo.to_repr()));
        let s_lo = _mm512_xor_si512(v_lo, _mm512_bsrli_epi128::<8>(v_lo));
        let v_hi = _mm512_broadcast_i32x4(transmute::<u128, __m128i>(t_hi.to_repr()));
        let s_hi = _mm512_xor_si512(v_hi, _mm512_bsrli_epi128::<8>(v_hi));

        let p0 = q0.as_mut_ptr();
        let p1 = q1.as_mut_ptr();
        let p2 = q2.as_mut_ptr();
        let p3 = q3.as_mut_ptr();
        let mut i = 0;
        while i < n_vec {
            let mut a = _mm512_loadu_si512(p0.add(i).cast());
            let mut b = _mm512_loadu_si512(p1.add(i).cast());
            let mut c = _mm512_loadu_si512(p2.add(i).cast());
            let mut d = _mm512_loadu_si512(p3.add(i).cast());
            if has_out {
                a = _mm512_xor_si512(a, poly128_mul_128x4_prepped(c, v_out, s_out));
                c = _mm512_xor_si512(c, a);
                b = _mm512_xor_si512(b, poly128_mul_128x4_prepped(d, v_out, s_out));
                d = _mm512_xor_si512(d, b);
            } else {
                c = _mm512_xor_si512(c, a);
                d = _mm512_xor_si512(d, b);
            }
            if has_lo {
                a = _mm512_xor_si512(a, poly128_mul_128x4_prepped(b, v_lo, s_lo));
                b = _mm512_xor_si512(b, a);
            } else {
                b = _mm512_xor_si512(b, a);
            }
            if has_hi {
                c = _mm512_xor_si512(c, poly128_mul_128x4_prepped(d, v_hi, s_hi));
                d = _mm512_xor_si512(d, c);
            } else {
                d = _mm512_xor_si512(d, c);
            }
            _mm512_storeu_si512(p0.add(i).cast(), a);
            _mm512_storeu_si512(p1.add(i).cast(), b);
            _mm512_storeu_si512(p2.add(i).cast(), c);
            _mm512_storeu_si512(p3.add(i).cast(), d);
            i += 4;
        }
    }
    for i in n_vec..len {
        let mut a = q0[i];
        let mut b = q1[i];
        let mut c = q2[i];
        let mut d = q3[i];
        if has_out {
            a += c * t_out;
            c += a;
            b += d * t_out;
            d += b;
        } else {
            c += a;
            d += b;
        }
        if has_lo {
            a += b * t_lo;
            b += a;
        } else {
            b += a;
        }
        if has_hi {
            c += d * t_hi;
            d += c;
        } else {
            d += c;
        }
        q0[i] = a;
        q1[i] = b;
        q2[i] = c;
        q3[i] = d;
    }
}

/// Rate-1/2 interleaved additive RS encoder over wide-row (`h >= 1024`) matrices, bit-identical to
/// `AdditiveNttF128::forward_transform_interleaved_from_message`.
///
/// Uses hugepage-advised uninit allocation, fuses message replication with layers `(1, 2)`,
/// parallelizes across blocks whenever `num_blocks >= num_threads` (eliminating `flock-core`'s
/// single-threaded `num_blocks` loop for `h >= 1024`), and runs deep layers inside L2-resident
/// sub-groups.
fn encode_interleaved_rate_half_wide(
    ntt: &AdditiveNttF128,
    msg: &[Poly128],
    h: usize,
) -> Vec<Poly128> {
    assert_eq!(msg.len() % h, 0);
    let k = msg.len() / h;
    assert!(k.is_power_of_two() && k >= 8);
    let log_d = (2 * k).ilog2() as usize;
    let total_elems = 2 * msg.len();
    let mut dst_u = Vec::<core::mem::MaybeUninit<Poly128>>::with_capacity(total_elems);
    #[cfg(target_os = "linux")]
    {
        let bytes = total_elems * Poly128::NUM_BYTES;
        if bytes >= 32 * 1024 * 1024 {
            let ptr = dst_u.as_mut_ptr() as usize;
            let start = ptr.next_multiple_of(4096);
            let end = (ptr + bytes) & !4095usize;
            if end > start {
                unsafe {
                    let _ = libc::madvise(
                        start as *mut core::ffi::c_void,
                        end - start,
                        libc::MADV_HUGEPAGE,
                    );
                }
            }
        }
    }
    unsafe {
        dst_u.set_len(total_elems);
    }
    // Pre-fault backing pages across at most 8 disjoint 2 MiB ranges to avoid THP PMD lock contention.
    #[cfg(target_os = "linux")]
    {
        let bytes = total_elems * Poly128::NUM_BYTES;
        if bytes >= 32 * 1024 * 1024 {
            const HUGE_PAGE: usize = 2 * 1024 * 1024;
            const PAGE: usize = 4096;
            let base = dst_u.as_mut_ptr() as usize;
            let end_addr = base + bytes;
            let aligned = base.next_multiple_of(HUGE_PAGE).min(end_addr);
            let mut addr = base;
            while addr < aligned {
                unsafe { core::ptr::write_volatile(addr as *mut u8, 0) };
                addr += PAGE;
            }
            if aligned < end_addr {
                let rem = end_addr - aligned;
                let num_hp = rem.div_ceil(HUGE_PAGE);
                let workers = rayon::current_num_threads().clamp(1, 8);
                let chunk_bytes = num_hp.div_ceil(workers).max(1) * HUGE_PAGE;
                let num_chunks = rem.div_ceil(chunk_bytes);
                (0..num_chunks).into_par_iter().for_each(|cid| {
                    let start = aligned + cid * chunk_bytes;
                    let stop = (start + chunk_bytes).min(end_addr);
                    let mut p = start;
                    while p < stop {
                        unsafe { core::ptr::write_volatile(p as *mut u8, 0) };
                        p += PAGE;
                    }
                });
            }
        }
    }

    // Target ~1 MiB L2-resident sub-groups for the deep pass.
    let log_bytes_per_col = 4 + h.next_power_of_two().trailing_zeros() as usize;
    let sub_log_cols = 20usize.saturating_sub(log_bytes_per_col).max(3);
    let n_top = log_d.saturating_sub(sub_log_cols).max(3);
    let num_threads = rayon::current_num_threads().max(1);

    // First pass: fuse message replication (layer 0) + layers `(1, 2)` directly from `msg` into
    // both half-blocks of `dst_u` in parallel chunks.
    let half_elems = msg.len();
    let q_elems = half_elems >> 2;
    let chunk_elems = q_elems.min(h * 16).max(h);
    let (s_ab, s_cd) = msg.split_at(2 * q_elems);
    let (sq0, sq1) = s_ab.split_at(q_elems);
    let (sq2, sq3) = s_cd.split_at(q_elems);

    for (blk, half_dst) in dst_u.chunks_exact_mut(half_elems).enumerate() {
        let t_out = f128_to_poly128(ntt.twiddle(1, blk));
        let t_lo = f128_to_poly128(ntt.twiddle(2, 2 * blk));
        let t_hi = f128_to_poly128(ntt.twiddle(2, 2 * blk + 1));
        let (d_ab, d_cd) = half_dst.split_at_mut(2 * q_elems);
        let (dq0, dq1) = d_ab.split_at_mut(q_elems);
        let (dq2, dq3) = d_cd.split_at_mut(q_elems);

        dq0.par_chunks_mut(chunk_elems)
            .zip(dq1.par_chunks_mut(chunk_elems))
            .zip(dq2.par_chunks_mut(chunk_elems))
            .zip(dq3.par_chunks_mut(chunk_elems))
            .zip(sq0.par_chunks(chunk_elems))
            .zip(sq1.par_chunks(chunk_elems))
            .zip(sq2.par_chunks(chunk_elems))
            .zip(sq3.par_chunks(chunk_elems))
            .for_each(|(((((((u0, u1), u2), u3), m0), m1), m2), m3)| {
                let len = u0.len();
                unsafe {
                    core::ptr::copy_nonoverlapping(m0.as_ptr(), u0.as_mut_ptr().cast(), len);
                    core::ptr::copy_nonoverlapping(m1.as_ptr(), u1.as_mut_ptr().cast(), len);
                    core::ptr::copy_nonoverlapping(m2.as_ptr(), u2.as_mut_ptr().cast(), len);
                    core::ptr::copy_nonoverlapping(m3.as_ptr(), u3.as_mut_ptr().cast(), len);
                    let r0 =
                        core::slice::from_raw_parts_mut(u0.as_mut_ptr().cast::<Poly128>(), len);
                    let r1 =
                        core::slice::from_raw_parts_mut(u1.as_mut_ptr().cast::<Poly128>(), len);
                    let r2 =
                        core::slice::from_raw_parts_mut(u2.as_mut_ptr().cast::<Poly128>(), len);
                    let r3 =
                        core::slice::from_raw_parts_mut(u3.as_mut_ptr().cast::<Poly128>(), len);
                    add_ntt_fused2_slices(r0, r1, r2, r3, t_out, t_lo, t_hi);
                }
            });
    }

    // SAFETY: Every element of `dst_u` was initialized by the fused copy + layers `(1, 2)` pass.
    let mut dst = {
        let mut raw = core::mem::ManuallyDrop::new(dst_u);
        unsafe {
            Vec::from_raw_parts(
                raw.as_mut_ptr().cast::<Poly128>(),
                raw.len(),
                raw.capacity(),
            )
        }
    };

    // Remaining top layers `3..n_top` (fused 2 layers per sweep; parallel across blocks whenever
    // `num_blocks >= num_threads`, and parallel within blocks otherwise).
    let mut layer = 3usize;
    while layer + 1 < n_top {
        let num_blocks = 1usize << layer;
        let block_cols = 1usize << (log_d - layer);
        let q_elems = (block_cols >> 2) * h;
        let block_elems = 4 * q_elems;
        let split_inner = num_blocks < num_threads && q_elems >= h * 8;
        let row_chunk = (q_elems / (num_threads * 2)).max(h);

        dst.par_chunks_exact_mut(block_elems)
            .enumerate()
            .for_each(|(blk, block)| {
                let t_out = f128_to_poly128(ntt.twiddle(layer, blk));
                let t_lo = f128_to_poly128(ntt.twiddle(layer + 1, 2 * blk));
                let t_hi = f128_to_poly128(ntt.twiddle(layer + 1, 2 * blk + 1));
                let (ab, cd) = block.split_at_mut(2 * q_elems);
                let (q0, q1) = ab.split_at_mut(q_elems);
                let (q2, q3) = cd.split_at_mut(q_elems);
                if split_inner {
                    q0.par_chunks_mut(row_chunk)
                        .zip(q1.par_chunks_mut(row_chunk))
                        .zip(q2.par_chunks_mut(row_chunk))
                        .zip(q3.par_chunks_mut(row_chunk))
                        .for_each(|(((a, b), c), d)| {
                            add_ntt_fused2_slices(a, b, c, d, t_out, t_lo, t_hi);
                        });
                } else {
                    add_ntt_fused2_slices(q0, q1, q2, q3, t_out, t_lo, t_hi);
                }
            });
        layer += 2;
    }

    if layer < n_top {
        let num_blocks = 1usize << layer;
        let block_cols = 1usize << (log_d - layer);
        let h_elems = (block_cols >> 1) * h;
        let block_elems = 2 * h_elems;
        let split_inner = num_blocks < num_threads && h_elems >= h * 8;
        let row_chunk = (h_elems / (num_threads * 2)).max(h);

        dst.par_chunks_exact_mut(block_elems)
            .enumerate()
            .for_each(|(blk, block)| {
                let tw = f128_to_poly128(ntt.twiddle(layer, blk));
                let (lo, hi) = block.split_at_mut(h_elems);
                if split_inner {
                    lo.par_chunks_mut(row_chunk)
                        .zip(hi.par_chunks_mut(row_chunk))
                        .for_each(|(l, r)| add_ntt_butterfly_slice(l, r, tw));
                } else {
                    add_ntt_butterfly_slice(lo, hi, tw);
                }
            });
    }

    // Deep layers `n_top..log_d`: each sub-group runs completely cache-resident in parallel.
    let sub_cols = 1usize << (log_d - n_top);
    let sub_elems = sub_cols * h;
    dst.par_chunks_exact_mut(sub_elems)
        .enumerate()
        .for_each(|(sub_idx, sub_data)| {
            let mut l = n_top;
            while l + 1 < log_d {
                let l_in_sub = l - n_top;
                let n_blk = 1usize << l_in_sub;
                let q_elems = (sub_cols >> (l_in_sub + 2)) * h;
                let blk_elems = 4 * q_elems;
                for local_blk in 0..n_blk {
                    let g_blk = sub_idx * n_blk + local_blk;
                    let t_out = f128_to_poly128(ntt.twiddle(l, g_blk));
                    let t_lo = f128_to_poly128(ntt.twiddle(l + 1, 2 * g_blk));
                    let t_hi = f128_to_poly128(ntt.twiddle(l + 1, 2 * g_blk + 1));
                    let off = local_blk * blk_elems;
                    let (ab, cd) = sub_data[off..off + blk_elems].split_at_mut(2 * q_elems);
                    let (q0, q1) = ab.split_at_mut(q_elems);
                    let (q2, q3) = cd.split_at_mut(q_elems);
                    add_ntt_fused2_slices(q0, q1, q2, q3, t_out, t_lo, t_hi);
                }
                l += 2;
            }
            if l < log_d {
                let l_in_sub = l - n_top;
                let n_blk = 1usize << l_in_sub;
                let h_elems = (sub_cols >> (l_in_sub + 1)) * h;
                let blk_elems = 2 * h_elems;
                for local_blk in 0..n_blk {
                    let g_blk = sub_idx * n_blk + local_blk;
                    let tw = f128_to_poly128(ntt.twiddle(l, g_blk));
                    let off = local_blk * blk_elems;
                    let (lo, hi) = sub_data[off..off + blk_elems].split_at_mut(h_elems);
                    add_ntt_butterfly_slice(lo, hi, tw);
                }
            }
        });

    dst
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::random_poly128_vec;

    #[test]
    fn wide_binius_encoder_matches_flock_ntt_bit_for_bit() {
        for &(log_k, h) in &[(7usize, 16usize), (8, 64), (9, 1024), (10, 1024)] {
            let k = 1usize << log_k;
            let msg = random_poly128_vec(h * k, 0xB101_0000 ^ (log_k as u64) ^ ((h as u64) << 8));
            let ntt = AdditiveNttF128::standard(log_k + 1);

            let mut expected = Poly128::zero_vec(2 * h * k);
            ntt.forward_transform_interleaved_from_message(
                poly128_slice_as_f128_mut(&mut expected),
                poly128_slice_as_f128(&msg),
                h,
            );
            let got = encode_interleaved_rate_half_wide(&ntt, &msg, h);
            assert_eq!(got, expected, "mismatch log_k={log_k} h={h}");
        }
    }

    #[test]
    fn binius_audit_meets_100_bit_target_up_to_2_30() {
        let cfg = PcsBackendConfig::default();
        for log_n in 17..=30 {
            let audit = audit_binius_sqrt(log_n, cfg);
            assert!(
                audit.achieved_rbr_bits >= 100.0,
                "log_n={log_n} RBR={:.2} < 100.0",
                audit.achieved_rbr_bits
            );
        }
    }
}
