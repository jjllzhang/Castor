//! Cubic spectral sumcheck with AVX-512 deferred reduction and fused bind+measure rounds.

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "vpclmulqdq"
))]
use core::any::TypeId;
use core::mem::MaybeUninit;

use p3_maybe_rayon::prelude::*;

use crate::alloc_util::{
    assume_init_vec, huge_uninit_vec, slice_as_uninit_mut, slice_assume_init_ref,
};
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "vpclmulqdq"
))]
use crate::field::F4Poly128;
use crate::field::{BinaryField, EmbedInto};
use crate::tensor_kernel::inverse_factors;
use crate::{ChallengeField as F, Transcript};

/// Three transmitted evaluations. The running claim also determines the value at one.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CubicMessage {
    pub at_zero: F,
    pub at_omega: F,
    pub leading: F,
}

impl CubicMessage {
    pub(crate) fn fields(self) -> [F; 3] {
        [self.at_zero, self.at_omega, self.leading]
    }

    fn coefficients(self, sum: F) -> [F; 4] {
        let c0 = self.at_zero;
        let c3 = self.leading;
        let sigma = sum + c3;
        let c2 = sigma.mul_omega() + c0 + self.at_omega + c3;
        let c1 = sigma + c2;
        [c0, c1, c2, c3]
    }

    pub(crate) fn evaluate(self, sum: F, point: F) -> F {
        let [c0, c1, c2, c3] = self.coefficients(sum);
        c0 + point * (c1 + point * (c2 + point * c3))
    }
}

/// Fold adjacent pairs `dst[i] = src[2i] + point * (src[2i] + src[2i+1])` with AVX-512.
#[cfg(test)]
pub(crate) fn fold_table(table: &[F], point: F) -> Vec<F> {
    let half = table.len() / 2;
    let mut out = F::zero_vec(half);
    fold_slice_into(table, &mut out, point);
    out
}

/// Fold `src` (length `2 * dst.len()`) into uninitialized `dst` with AVX-512 (parallel for large tables).
pub(crate) fn fold_slice_into_uninit(src: &[F], dst: &mut [MaybeUninit<F>], point: F) {
    debug_assert_eq!(src.len(), 2 * dst.len());
    if dst.len() >= 4096 {
        dst.par_chunks_mut(2048)
            .zip(src.par_chunks_exact(4096))
            .for_each(|(d, s)| fold_chunk_uninit(s, d, point));
    } else {
        fold_chunk_uninit(src, dst, point);
    }
}

/// Fold `src` (length `2 * dst.len()`) into `dst` with AVX-512 (parallel for large tables).
pub(crate) fn fold_slice_into(src: &[F], dst: &mut [F], point: F) {
    // SAFETY: `fold_slice_into_uninit` only writes initialized `F` values.
    fold_slice_into_uninit(src, unsafe { slice_as_uninit_mut(dst) }, point);
}

/// Fold `table[..2*half]` in-place into `table[..half]` (used by FRI sumcheck).
pub(crate) fn fold_slice_inplace(table: &mut [F], point: F) {
    let half = table.len() / 2;
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "vpclmulqdq"
    ))]
    if half >= 4 {
        use crate::field::simd::avx512::{
            broadcast_128x4, load_128x4, mul_128x4_prepped, prep_sum_128x4, store_128x4,
        };
        use core::arch::x86_64::*;
        unsafe {
            let r = broadcast_128x4(point);
            let rs = prep_sum_128x4(r);
            let idx_even = _mm512_set_epi64(13, 12, 9, 8, 5, 4, 1, 0);
            let idx_odd = _mm512_set_epi64(15, 14, 11, 10, 7, 6, 3, 2);
            let ptr = table.as_mut_ptr();
            let mut i = 0;
            while i + 4 <= half {
                let z0 = load_128x4(ptr.add(2 * i));
                let z1 = load_128x4(ptr.add(2 * i + 4));
                let ev = _mm512_permutex2var_epi64(z0, idx_even, z1);
                let od = _mm512_permutex2var_epi64(z0, idx_odd, z1);
                let diff = _mm512_xor_si512(ev, od);
                let folded = _mm512_xor_si512(ev, mul_128x4_prepped(diff, r, rs));
                store_128x4(ptr.add(i), folded);
                i += 4;
            }
            while i < half {
                let a = table[2 * i];
                let b = table[2 * i + 1];
                table[i] = a + point * (a + b);
                i += 1;
            }
        }
        return;
    }
    for i in 0..half {
        let a = table[2 * i];
        let b = table[2 * i + 1];
        table[i] = a + point * (a + b);
    }
}

#[inline]
fn fold_chunk_uninit(src: &[F], dst: &mut [MaybeUninit<F>], point: F) {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "vpclmulqdq"
    ))]
    if dst.len() >= 4 {
        use crate::field::simd::avx512::{
            broadcast_128x4, load_128x4, mul_128x4_prepped, prep_sum_128x4, store_128x4,
        };
        use core::arch::x86_64::*;
        let (dc, dt) = dst.as_chunks_mut::<4>();
        let (sc, st) = src.as_chunks::<8>();
        unsafe {
            let r = broadcast_128x4(point);
            let rs = prep_sum_128x4(r);
            let idx_even = _mm512_set_epi64(13, 12, 9, 8, 5, 4, 1, 0);
            let idx_odd = _mm512_set_epi64(15, 14, 11, 10, 7, 6, 3, 2);
            for (d, s) in dc.iter_mut().zip(sc) {
                let z0 = load_128x4(s.as_ptr());
                let z1 = load_128x4(s.as_ptr().add(4));
                let ev = _mm512_permutex2var_epi64(z0, idx_even, z1);
                let od = _mm512_permutex2var_epi64(z0, idx_odd, z1);
                let diff = _mm512_xor_si512(ev, od);
                let folded = _mm512_xor_si512(ev, mul_128x4_prepped(diff, r, rs));
                store_128x4(d.as_mut_ptr().cast::<F4Poly128>(), folded);
            }
        }
        for (d, pair) in dt.iter_mut().zip(st.chunks_exact(2)) {
            d.write(pair[0] + point * (pair[0] + pair[1]));
        }
        return;
    }
    for (d, pair) in dst.iter_mut().zip(src.chunks_exact(2)) {
        d.write(pair[0] + point * (pair[0] + pair[1]));
    }
}

fn tensor(factors: &[[F; 2]]) -> Vec<F> {
    let mut table = Vec::with_capacity(1 << factors.len());
    table.push(F::ONE);
    for &[lo, hi] in factors {
        let width = table.len();
        table.resize(width * 2, F::ZERO);
        let (lower, upper) = table.split_at_mut(width);
        for (x, y) in lower.iter_mut().zip(upper) {
            *y = *x * hi;
            *x *= lo;
        }
    }
    table
}

#[inline(always)]
fn add3(a: [F; 3], b: [F; 3]) -> [F; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "vpclmulqdq"
))]
mod avx512_sc {
    use core::arch::x86_64::*;

    use crate::field::F4Poly128;
    use crate::field::simd::avx512::{
        Acc128x4, load_128x4, mul_128x4_prepped, mul_omega_128x4, prep_sum_128x4, store_128x4,
    };

    /// Load 8 consecutive `F4Poly128` elements and deinterleave into `(even[0..4], odd[0..4])`.
    #[inline(always)]
    pub(crate) unsafe fn load_deinterleave_4pairs(ptr: *const F4Poly128) -> (__m512i, __m512i) {
        unsafe {
            let z0 = load_128x4(ptr);
            let z1 = load_128x4(ptr.add(4));
            let idx_even = _mm512_set_epi64(13, 12, 9, 8, 5, 4, 1, 0);
            let idx_odd = _mm512_set_epi64(15, 14, 11, 10, 7, 6, 3, 2);
            (
                _mm512_permutex2var_epi64(z0, idx_even, z1),
                _mm512_permutex2var_epi64(z0, idx_odd, z1),
            )
        }
    }

    /// Fold 16 consecutive `F4Poly128` elements by `(r, r_sum)`, store the 8 folded elements to
    /// `dst`, and return `(folded_even[0..4], folded_odd[0..4])` directly in registers!
    #[inline(always)]
    pub(crate) unsafe fn fold16_store_and_deinterleave(
        src: *const F4Poly128,
        dst: *mut F4Poly128,
        r: __m512i,
        r_sum: __m512i,
    ) -> (__m512i, __m512i) {
        unsafe {
            let idx_even = _mm512_set_epi64(13, 12, 9, 8, 5, 4, 1, 0);
            let idx_odd = _mm512_set_epi64(15, 14, 11, 10, 7, 6, 3, 2);

            let z0 = load_128x4(src);
            let z1 = load_128x4(src.add(4));
            let e0 = _mm512_permutex2var_epi64(z0, idx_even, z1);
            let o0 = _mm512_permutex2var_epi64(z0, idx_odd, z1);
            let f0 = _mm512_xor_si512(e0, mul_128x4_prepped(_mm512_xor_si512(e0, o0), r, r_sum));
            store_128x4(dst, f0);

            let z2 = load_128x4(src.add(8));
            let z3 = load_128x4(src.add(12));
            let e1 = _mm512_permutex2var_epi64(z2, idx_even, z3);
            let o1 = _mm512_permutex2var_epi64(z2, idx_odd, z3);
            let f1 = _mm512_xor_si512(e1, mul_128x4_prepped(_mm512_xor_si512(e1, o1), r, r_sum));
            store_128x4(dst.add(4), f1);

            (
                _mm512_permutex2var_epi64(f0, idx_even, f1),
                _mm512_permutex2var_epi64(f0, idx_odd, f1),
            )
        }
    }

    /// Accumulate 4 pairs `(w0, w1, h0_0, h0_1, spec_pairs, suffix)` into tile-level `Acc128x4`s
    /// with two-level deferred reduction.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn accum_4pairs(
        w0: __m512i,
        w1: __m512i,
        h0_0: __m512i,
        h0_1: __m512i,
        spec_at0: __m512i,
        spec_atw: __m512i,
        spec_lead: __m512i,
        suffix4: __m512i,
        tile_s0: &mut Acc128x4,
        tile_s1: &mut Acc128x4,
        tile_s2: &mut Acc128x4,
        tile_t0: &mut Acc128x4,
        tile_tw: &mut Acc128x4,
    ) {
        unsafe {
            let dw = _mm512_xor_si512(w0, w1);
            let ww = _mm512_xor_si512(w0, mul_omega_128x4(dw));
            let dh0 = _mm512_xor_si512(h0_0, h0_1);
            let hw0 = _mm512_xor_si512(h0_0, mul_omega_128x4(dh0));

            let at0 = _mm512_xor_si512(h0_0, spec_at0);
            let atw = _mm512_xor_si512(hw0, spec_atw);

            let w0_sum = prep_sum_128x4(w0);
            let ww_sum = prep_sum_128x4(ww);
            let dw_sum = prep_sum_128x4(dw);

            tile_s0.mac_prepped(at0, w0, w0_sum);
            tile_s1.mac_prepped(atw, ww, ww_sum);
            tile_s2.mac_prepped(spec_lead, dw, dw_sum);
            tile_t0.mac_prepped(suffix4, w0, w0_sum);
            tile_tw.mac_prepped(suffix4, ww, ww_sum);
        }
    }
}

/// Measure Round 0 directly from borrowed `witness`, `selectors`, and generic `spectra: &[M]`
/// (`M: EmbedInto<F>`), GFNI-embedding narrow `M` in L1 stack blocks.
fn measure_round0<M: EmbedInto<F>>(
    witness: &[F],
    selectors: &[Vec<F>],
    spectra: &[&[M]],
    factors: &[[F; 2]],
    prefix: F,
) -> CubicMessage {
    let n = witness.len();
    let [lo, hi] = factors[0];
    let d0 = prefix * lo;
    let dw = prefix * (lo + (lo + hi).mul_omega());
    let tail = &factors[1..];

    if n < 8 {
        return measure_scalar_generic(witness, selectors, spectra, tail, d0, dw);
    }

    let inner_bits = (tail.len() / 2).max(2);
    let (inner_f, outer_f) = tail.split_at(inner_bits);
    let inner = tensor(inner_f);
    let outer = tensor(outer_f);

    let eval_tile = |(tile, &factor): (usize, &F)| -> [F; 3] {
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq"
        ))]
        {
            use crate::field::simd::avx512::{Acc128x4, load_128x4, mul_omega_128x4};
            use avx512_sc::{accum_4pairs, load_deinterleave_4pairs};

            let is_full = TypeId::of::<M>() == TypeId::of::<F4Poly128>();
            let base = 2 * tile * inner.len();
            let mut tile_s0 = unsafe { Acc128x4::zero() };
            let mut tile_s1 = unsafe { Acc128x4::zero() };
            let mut tile_s2 = unsafe { Acc128x4::zero() };
            let mut tile_t0 = unsafe { Acc128x4::zero() };
            let mut tile_tw = unsafe { Acc128x4::zero() };

            let mut spec_buf = [[F::ZERO; 64]; 8]; // supports up to 8 parity blocks without alloc!
            let num_spec = spectra.len();
            let mut extra_buf: Vec<[F; 64]> = if !is_full && num_spec > 8 {
                vec![[F::ZERO; 64]; num_spec - 8]
            } else {
                Vec::new()
            };

            let mut offset = 0;
            while offset < inner.len() {
                if is_full {
                    let i = base + 2 * offset;
                    unsafe {
                        let (w0, w1) = load_deinterleave_4pairs(witness.as_ptr().add(i));
                        let (h0_0, h0_1) = load_deinterleave_4pairs(selectors[0].as_ptr().add(i));
                        let mut acc_at0 = Acc128x4::zero();
                        let mut acc_atw = Acc128x4::zero();
                        let mut acc_lead = Acc128x4::zero();
                        for (h, a) in selectors[1..].iter().zip(spectra) {
                            let (hk0, hk1) = load_deinterleave_4pairs(h.as_ptr().add(i));
                            let a_ptr = a.as_ptr().cast::<F4Poly128>().add(i);
                            let (ak0, ak1) = load_deinterleave_4pairs(a_ptr);
                            let dhk = core::arch::x86_64::_mm512_xor_si512(hk0, hk1);
                            let dak = core::arch::x86_64::_mm512_xor_si512(ak0, ak1);
                            let hkw =
                                core::arch::x86_64::_mm512_xor_si512(hk0, mul_omega_128x4(dhk));
                            let akw =
                                core::arch::x86_64::_mm512_xor_si512(ak0, mul_omega_128x4(dak));
                            acc_at0.mac(hk0, ak0);
                            acc_atw.mac(hkw, akw);
                            acc_lead.mac(dhk, dak);
                        }
                        let suffix4 = load_128x4(inner.as_ptr().add(offset));
                        accum_4pairs(
                            w0,
                            w1,
                            h0_0,
                            h0_1,
                            acc_at0.reduce(),
                            acc_atw.reduce(),
                            acc_lead.reduce(),
                            suffix4,
                            &mut tile_s0,
                            &mut tile_s1,
                            &mut tile_s2,
                            &mut tile_t0,
                            &mut tile_tw,
                        );
                    }
                    offset += 4;
                } else {
                    // Narrow `M`: batch up to 32 pairs = 64 elements for GFNI 64-elem embedding!
                    let batch_pairs = (inner.len() - offset).min(32);
                    let batch_elems = 2 * batch_pairs;
                    let i0 = base + 2 * offset;
                    for (k, a) in spectra.iter().enumerate() {
                        let dst = if k < 8 {
                            &mut spec_buf[k][..batch_elems]
                        } else {
                            &mut extra_buf[k - 8][..batch_elems]
                        };
                        M::embed_slice(&a[i0..i0 + batch_elems], dst);
                    }
                    let mut p = 0;
                    while p < batch_pairs {
                        let i = i0 + 2 * p;
                        unsafe {
                            let (w0, w1) = load_deinterleave_4pairs(witness.as_ptr().add(i));
                            let (h0_0, h0_1) =
                                load_deinterleave_4pairs(selectors[0].as_ptr().add(i));
                            let mut acc_at0 = Acc128x4::zero();
                            let mut acc_atw = Acc128x4::zero();
                            let mut acc_lead = Acc128x4::zero();
                            for (k, h) in selectors[1..].iter().enumerate() {
                                let (hk0, hk1) = load_deinterleave_4pairs(h.as_ptr().add(i));
                                let a_slice = if k < 8 {
                                    spec_buf[k].as_ptr()
                                } else {
                                    extra_buf[k - 8].as_ptr()
                                };
                                let (ak0, ak1) = load_deinterleave_4pairs(a_slice.add(2 * p));
                                let dhk = core::arch::x86_64::_mm512_xor_si512(hk0, hk1);
                                let dak = core::arch::x86_64::_mm512_xor_si512(ak0, ak1);
                                let hkw =
                                    core::arch::x86_64::_mm512_xor_si512(hk0, mul_omega_128x4(dhk));
                                let akw =
                                    core::arch::x86_64::_mm512_xor_si512(ak0, mul_omega_128x4(dak));
                                acc_at0.mac(hk0, ak0);
                                acc_atw.mac(hkw, akw);
                                acc_lead.mac(dhk, dak);
                            }
                            let suffix4 = load_128x4(inner.as_ptr().add(offset + p));
                            accum_4pairs(
                                w0,
                                w1,
                                h0_0,
                                h0_1,
                                acc_at0.reduce(),
                                acc_atw.reduce(),
                                acc_lead.reduce(),
                                suffix4,
                                &mut tile_s0,
                                &mut tile_s1,
                                &mut tile_s2,
                                &mut tile_t0,
                                &mut tile_tw,
                            );
                        }
                        p += 4;
                    }
                    offset += batch_pairs;
                }
            }

            unsafe {
                let s0 = tile_s0.reduce_horizontal() + tile_t0.reduce_horizontal() * (factor * d0);
                let s1 = tile_s1.reduce_horizontal() + tile_tw.reduce_horizontal() * (factor * dw);
                let s2 = tile_s2.reduce_horizontal();
                [s0, s1, s2]
            }
        }

        #[cfg(not(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq"
        )))]
        {
            let mut sums = [F::ZERO; 3];
            let mut target0 = F::ZERO;
            let mut targetw = F::ZERO;
            for (offset, &suffix) in inner.iter().enumerate() {
                let i = 2 * (tile * inner.len() + offset);
                let w0 = witness[i];
                let delta_w = w0 + witness[i + 1];
                let ww = w0 + delta_w.mul_omega();
                let h0 = selectors[0][i];
                let mut at0 = h0;
                let mut atw = h0 + (h0 + selectors[0][i + 1]).mul_omega();
                let mut leading = F::ZERO;
                for (h, a) in selectors[1..].iter().zip(spectra) {
                    let a0 = a[i].embed();
                    let a1 = a[i + 1].embed();
                    let dh = h[i] + h[i + 1];
                    let da = a0 + a1;
                    at0 += h[i] * a0;
                    atw += (h[i] + dh.mul_omega()) * (a0 + da.mul_omega());
                    leading += dh * da;
                }
                sums[0] += w0 * at0;
                sums[1] += ww * atw;
                sums[2] += delta_w * leading;
                target0 += w0 * suffix;
                targetw += ww * suffix;
            }
            sums[0] += target0 * (factor * d0);
            sums[1] += targetw * (factor * dw);
            sums
        }
    };

    let sums = if n >= 4096 {
        outer
            .par_iter()
            .enumerate()
            .with_min_len(2)
            .map(eval_tile)
            .par_fold_reduce(|| [F::ZERO; 3], add3, add3)
    } else {
        outer
            .iter()
            .enumerate()
            .map(eval_tile)
            .fold([F::ZERO; 3], add3)
    };

    CubicMessage {
        at_zero: sums[0],
        at_omega: sums[1],
        leading: sums[2],
    }
}

/// Fused `bind(r_prev)` (folding `2*m -> m`) + `measure(axis)` (on `m` elements) in ONE memory pass!
///
/// Initializes all `m` elements of each `dst_*` buffer while computing `CubicMessage` in registers.
#[allow(clippy::too_many_arguments)]
fn fused_bind_and_measure<M: EmbedInto<F>>(
    r_prev: F,
    src_w: &[F],
    dst_w: &mut [MaybeUninit<F>],
    src_sel: &[&[F]],
    dst_sel: &mut [&mut [MaybeUninit<F>]],
    src_spec: &[&[M]],
    dst_spec: &mut [&mut [MaybeUninit<F>]],
    factors: &[[F; 2]],
    prefix: F,
) -> CubicMessage {
    let m = dst_w.len();
    debug_assert_eq!(src_w.len(), 2 * m);
    let [lo, hi] = factors[0];
    let d0 = prefix * lo;
    let dw = prefix * (lo + (lo + hi).mul_omega());
    let tail = &factors[1..];

    if m < 8 {
        // Small tail (`m == 2` or `m == 4`): fold then measure in scalar.
        fold_chunk_uninit(src_w, dst_w, r_prev);
        for (s, d) in src_sel.iter().zip(dst_sel.iter_mut()) {
            fold_chunk_uninit(s, d, r_prev);
        }
        for (s, d) in src_spec.iter().zip(dst_spec.iter_mut()) {
            for (dst_val, pair) in d.iter_mut().zip(s.chunks_exact(2)) {
                let a0 = pair[0].embed();
                let a1 = pair[1].embed();
                dst_val.write(a0 + r_prev * (a0 + a1));
            }
        }
        // SAFETY: Every element of `dst_w`, `dst_sel`, and `dst_spec` was just initialized above.
        let w_ref = unsafe { slice_assume_init_ref(dst_w) };
        let sel_refs: Vec<&[F]> = dst_sel
            .iter()
            .map(|s| unsafe { slice_assume_init_ref(s) })
            .collect();
        let spec_refs: Vec<&[F]> = dst_spec
            .iter()
            .map(|s| unsafe { slice_assume_init_ref(s) })
            .collect();
        return measure_scalar_f(w_ref, &sel_refs, &spec_refs, tail, d0, dw);
    }

    let inner_bits = (tail.len() / 2).max(2);
    let (inner_f, outer_f) = tail.split_at(inner_bits);
    let inner = tensor(inner_f);
    let outer = tensor(outer_f);
    let tile_out = 2 * inner.len(); // folded elements per outer tile (multiple of 8)
    let tile_in = 2 * tile_out; // input elements per outer tile (multiple of 16)

    // Raw pointers for disjoint per-tile writes into `dst_*`.
    let dst_w_ptr = dst_w.as_mut_ptr().cast::<F>() as usize;
    let dst_sel_ptrs: Vec<usize> = dst_sel
        .iter_mut()
        .map(|s| s.as_mut_ptr().cast::<F>() as usize)
        .collect();
    let dst_spec_ptrs: Vec<usize> = dst_spec
        .iter_mut()
        .map(|s| s.as_mut_ptr().cast::<F>() as usize)
        .collect();

    let eval_tile = |(tile, &factor): (usize, &F)| -> [F; 3] {
        let out_base = tile * tile_out;
        let in_base = tile * tile_in;

        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq"
        ))]
        {
            use crate::field::simd::avx512::{
                Acc128x4, broadcast_128x4, load_128x4, mul_omega_128x4, prep_sum_128x4,
            };
            use avx512_sc::{accum_4pairs, fold16_store_and_deinterleave};

            let is_full = TypeId::of::<M>() == TypeId::of::<F4Poly128>();
            let mut tile_s0 = unsafe { Acc128x4::zero() };
            let mut tile_s1 = unsafe { Acc128x4::zero() };
            let mut tile_s2 = unsafe { Acc128x4::zero() };
            let mut tile_t0 = unsafe { Acc128x4::zero() };
            let mut tile_tw = unsafe { Acc128x4::zero() };

            let r_vec = unsafe { broadcast_128x4(r_prev) };
            let r_sum = unsafe { prep_sum_128x4(r_vec) };

            let mut spec_buf = [[F::ZERO; 64]; 8];
            let num_spec = src_spec.len();
            let mut extra_buf: Vec<[F; 64]> = if !is_full && num_spec > 8 {
                vec![[F::ZERO; 64]; num_spec - 8]
            } else {
                Vec::new()
            };

            let dw_ptr = dst_w_ptr as *mut F4Poly128;
            let mut offset = 0;
            while offset < inner.len() {
                if is_full {
                    let i_in = in_base + 4 * offset;
                    let i_out = out_base + 2 * offset;
                    unsafe {
                        let (w0, w1) = fold16_store_and_deinterleave(
                            src_w.as_ptr().add(i_in),
                            dw_ptr.add(i_out),
                            r_vec,
                            r_sum,
                        );
                        let (h0_0, h0_1) = fold16_store_and_deinterleave(
                            src_sel[0].as_ptr().add(i_in),
                            (dst_sel_ptrs[0] as *mut F4Poly128).add(i_out),
                            r_vec,
                            r_sum,
                        );
                        let mut acc_at0 = Acc128x4::zero();
                        let mut acc_atw = Acc128x4::zero();
                        let mut acc_lead = Acc128x4::zero();
                        for k in 0..num_spec {
                            let (hk0, hk1) = fold16_store_and_deinterleave(
                                src_sel[k + 1].as_ptr().add(i_in),
                                (dst_sel_ptrs[k + 1] as *mut F4Poly128).add(i_out),
                                r_vec,
                                r_sum,
                            );
                            let (ak0, ak1) = fold16_store_and_deinterleave(
                                src_spec[k].as_ptr().cast::<F4Poly128>().add(i_in),
                                (dst_spec_ptrs[k] as *mut F4Poly128).add(i_out),
                                r_vec,
                                r_sum,
                            );
                            let dhk = core::arch::x86_64::_mm512_xor_si512(hk0, hk1);
                            let dak = core::arch::x86_64::_mm512_xor_si512(ak0, ak1);
                            let hkw =
                                core::arch::x86_64::_mm512_xor_si512(hk0, mul_omega_128x4(dhk));
                            let akw =
                                core::arch::x86_64::_mm512_xor_si512(ak0, mul_omega_128x4(dak));
                            acc_at0.mac(hk0, ak0);
                            acc_atw.mac(hkw, akw);
                            acc_lead.mac(dhk, dak);
                        }
                        let suffix4 = load_128x4(inner.as_ptr().add(offset));
                        accum_4pairs(
                            w0,
                            w1,
                            h0_0,
                            h0_1,
                            acc_at0.reduce(),
                            acc_atw.reduce(),
                            acc_lead.reduce(),
                            suffix4,
                            &mut tile_s0,
                            &mut tile_s1,
                            &mut tile_s2,
                            &mut tile_t0,
                            &mut tile_tw,
                        );
                    }
                    offset += 4;
                } else {
                    // Narrow `M` (Round 1 only): embed 64 inputs (= 16 pairs after folding) at a time!
                    let batch_pairs = (inner.len() - offset).min(16);
                    let batch_in_elems = 4 * batch_pairs;
                    let i_in0 = in_base + 4 * offset;
                    for (k, a) in src_spec.iter().enumerate() {
                        let dst = if k < 8 {
                            &mut spec_buf[k][..batch_in_elems]
                        } else {
                            &mut extra_buf[k - 8][..batch_in_elems]
                        };
                        M::embed_slice(&a[i_in0..i_in0 + batch_in_elems], dst);
                    }
                    let mut p = 0;
                    while p < batch_pairs {
                        let i_in = i_in0 + 4 * p;
                        let i_out = out_base + 2 * (offset + p);
                        unsafe {
                            let (w0, w1) = fold16_store_and_deinterleave(
                                src_w.as_ptr().add(i_in),
                                dw_ptr.add(i_out),
                                r_vec,
                                r_sum,
                            );
                            let (h0_0, h0_1) = fold16_store_and_deinterleave(
                                src_sel[0].as_ptr().add(i_in),
                                (dst_sel_ptrs[0] as *mut F4Poly128).add(i_out),
                                r_vec,
                                r_sum,
                            );
                            let mut acc_at0 = Acc128x4::zero();
                            let mut acc_atw = Acc128x4::zero();
                            let mut acc_lead = Acc128x4::zero();
                            for k in 0..num_spec {
                                let (hk0, hk1) = fold16_store_and_deinterleave(
                                    src_sel[k + 1].as_ptr().add(i_in),
                                    (dst_sel_ptrs[k + 1] as *mut F4Poly128).add(i_out),
                                    r_vec,
                                    r_sum,
                                );
                                let a_src = if k < 8 {
                                    spec_buf[k].as_ptr()
                                } else {
                                    extra_buf[k - 8].as_ptr()
                                };
                                let (ak0, ak1) = fold16_store_and_deinterleave(
                                    a_src.add(4 * p),
                                    (dst_spec_ptrs[k] as *mut F4Poly128).add(i_out),
                                    r_vec,
                                    r_sum,
                                );
                                let dhk = core::arch::x86_64::_mm512_xor_si512(hk0, hk1);
                                let dak = core::arch::x86_64::_mm512_xor_si512(ak0, ak1);
                                let hkw =
                                    core::arch::x86_64::_mm512_xor_si512(hk0, mul_omega_128x4(dhk));
                                let akw =
                                    core::arch::x86_64::_mm512_xor_si512(ak0, mul_omega_128x4(dak));
                                acc_at0.mac(hk0, ak0);
                                acc_atw.mac(hkw, akw);
                                acc_lead.mac(dhk, dak);
                            }
                            let suffix4 = load_128x4(inner.as_ptr().add(offset + p));
                            accum_4pairs(
                                w0,
                                w1,
                                h0_0,
                                h0_1,
                                acc_at0.reduce(),
                                acc_atw.reduce(),
                                acc_lead.reduce(),
                                suffix4,
                                &mut tile_s0,
                                &mut tile_s1,
                                &mut tile_s2,
                                &mut tile_t0,
                                &mut tile_tw,
                            );
                        }
                        p += 4;
                    }
                    offset += batch_pairs;
                }
            }

            unsafe {
                let s0 = tile_s0.reduce_horizontal() + tile_t0.reduce_horizontal() * (factor * d0);
                let s1 = tile_s1.reduce_horizontal() + tile_tw.reduce_horizontal() * (factor * dw);
                let s2 = tile_s2.reduce_horizontal();
                [s0, s1, s2]
            }
        }

        #[cfg(not(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq"
        )))]
        {
            let fold2 = |a: F, b: F| a + r_prev * (a + b);
            let mut sums = [F::ZERO; 3];
            let mut target0 = F::ZERO;
            let mut targetw = F::ZERO;
            let dw_ptr = dst_w_ptr as *mut F;
            for (offset, &suffix) in inner.iter().enumerate() {
                let i_in = in_base + 4 * offset;
                let i_out = out_base + 2 * offset;
                let w0 = fold2(src_w[i_in], src_w[i_in + 1]);
                let w1 = fold2(src_w[i_in + 2], src_w[i_in + 3]);
                unsafe {
                    *dw_ptr.add(i_out) = w0;
                    *dw_ptr.add(i_out + 1) = w1;
                }
                let h0_0 = fold2(src_sel[0][i_in], src_sel[0][i_in + 1]);
                let h0_1 = fold2(src_sel[0][i_in + 2], src_sel[0][i_in + 3]);
                unsafe {
                    let ds0 = dst_sel_ptrs[0] as *mut F;
                    *ds0.add(i_out) = h0_0;
                    *ds0.add(i_out + 1) = h0_1;
                }
                let delta_w = w0 + w1;
                let ww = w0 + delta_w.mul_omega();
                let mut at0 = h0_0;
                let mut atw = h0_0 + (h0_0 + h0_1).mul_omega();
                let mut leading = F::ZERO;
                for k in 0..src_spec.len() {
                    let hk0 = fold2(src_sel[k + 1][i_in], src_sel[k + 1][i_in + 1]);
                    let hk1 = fold2(src_sel[k + 1][i_in + 2], src_sel[k + 1][i_in + 3]);
                    let ak0 = fold2(src_spec[k][i_in].embed(), src_spec[k][i_in + 1].embed());
                    let ak1 = fold2(src_spec[k][i_in + 2].embed(), src_spec[k][i_in + 3].embed());
                    unsafe {
                        let dsk = dst_sel_ptrs[k + 1] as *mut F;
                        *dsk.add(i_out) = hk0;
                        *dsk.add(i_out + 1) = hk1;
                        let dak = dst_spec_ptrs[k] as *mut F;
                        *dak.add(i_out) = ak0;
                        *dak.add(i_out + 1) = ak1;
                    }
                    let dh = hk0 + hk1;
                    let da = ak0 + ak1;
                    at0 += hk0 * ak0;
                    atw += (hk0 + dh.mul_omega()) * (ak0 + da.mul_omega());
                    leading += dh * da;
                }
                sums[0] += w0 * at0;
                sums[1] += ww * atw;
                sums[2] += delta_w * leading;
                target0 += w0 * suffix;
                targetw += ww * suffix;
            }
            sums[0] += target0 * (factor * d0);
            sums[1] += targetw * (factor * dw);
            sums
        }
    };

    let sums = if m >= 4096 {
        outer
            .par_iter()
            .enumerate()
            .with_min_len(2)
            .map(eval_tile)
            .par_fold_reduce(|| [F::ZERO; 3], add3, add3)
    } else {
        outer
            .iter()
            .enumerate()
            .map(eval_tile)
            .fold([F::ZERO; 3], add3)
    };

    CubicMessage {
        at_zero: sums[0],
        at_omega: sums[1],
        leading: sums[2],
    }
}

fn measure_scalar_generic<M: EmbedInto<F>>(
    witness: &[F],
    selectors: &[Vec<F>],
    spectra: &[&[M]],
    tail: &[[F; 2]],
    d0: F,
    dw: F,
) -> CubicMessage {
    let suffixes = tensor(tail);
    let mut sums = [F::ZERO; 3];
    let mut target0 = F::ZERO;
    let mut targetw = F::ZERO;
    for (offset, &suffix) in suffixes.iter().enumerate() {
        let i = 2 * offset;
        let w0 = witness[i];
        let delta_w = w0 + witness[i + 1];
        let ww = w0 + delta_w.mul_omega();
        let h0 = selectors[0][i];
        let mut at0 = h0;
        let mut atw = h0 + (h0 + selectors[0][i + 1]).mul_omega();
        let mut leading = F::ZERO;
        for (h, a) in selectors[1..].iter().zip(spectra) {
            let a0 = a[i].embed();
            let a1 = a[i + 1].embed();
            let dh = h[i] + h[i + 1];
            let da = a0 + a1;
            at0 += h[i] * a0;
            atw += (h[i] + dh.mul_omega()) * (a0 + da.mul_omega());
            leading += dh * da;
        }
        sums[0] += w0 * at0;
        sums[1] += ww * atw;
        sums[2] += delta_w * leading;
        target0 += w0 * suffix;
        targetw += ww * suffix;
    }
    sums[0] += target0 * d0;
    sums[1] += targetw * dw;
    CubicMessage {
        at_zero: sums[0],
        at_omega: sums[1],
        leading: sums[2],
    }
}

fn measure_scalar_f(
    witness: &[F],
    selectors: &[&[F]],
    spectra: &[&[F]],
    tail: &[[F; 2]],
    d0: F,
    dw: F,
) -> CubicMessage {
    let suffixes = tensor(tail);
    let mut sums = [F::ZERO; 3];
    let mut target0 = F::ZERO;
    let mut targetw = F::ZERO;
    for (offset, &suffix) in suffixes.iter().enumerate() {
        let i = 2 * offset;
        let w0 = witness[i];
        let delta_w = w0 + witness[i + 1];
        let ww = w0 + delta_w.mul_omega();
        let h0 = selectors[0][i];
        let mut at0 = h0;
        let mut atw = h0 + (h0 + selectors[0][i + 1]).mul_omega();
        let mut leading = F::ZERO;
        for (&h, &a) in selectors[1..].iter().zip(spectra) {
            let dh = h[i] + h[i + 1];
            let da = a[i] + a[i + 1];
            at0 += h[i] * a[i];
            atw += (h[i] + dh.mul_omega()) * (a[i] + da.mul_omega());
            leading += dh * da;
        }
        sums[0] += w0 * at0;
        sums[1] += ww * atw;
        sums[2] += delta_w * leading;
        target0 += w0 * suffix;
        targetw += ww * suffix;
    }
    sums[0] += target0 * d0;
    sums[1] += targetw * dw;
    CubicMessage {
        at_zero: sums[0],
        at_omega: sums[1],
        leading: sums[2],
    }
}

pub(crate) struct CubicOpening {
    pub(crate) messages: Vec<CubicMessage>,
    pub(crate) point: Vec<F>,
    pub(crate) endpoints: Vec<F>,
}

pub(crate) fn prove<M: EmbedInto<F>>(
    witness: &[F],
    mut selectors: Vec<Vec<F>>,
    spectra: &[M],
    target: &[F],
    power: F,
    transcript: &mut Transcript,
) -> CubicOpening {
    let bits = target.len();
    let n = witness.len();
    debug_assert_eq!(n, 1usize << bits);
    let num_spec = selectors.len() - 1;
    let spectra_chunks: Vec<&[M]> = spectra.chunks_exact(n).collect();
    debug_assert_eq!(spectra_chunks.len(), num_spec);

    let factors = inverse_factors(target);
    let mut prefix = power;
    let mut messages = Vec::with_capacity(bits);
    let mut point = Vec::with_capacity(bits);

    // Round 0: measure directly on borrowed `witness` and `spectra: &[M]`.
    let msg0 = measure_round0(witness, &selectors, &spectra_chunks, &factors, prefix);
    let mut r_prev = challenge(msg0, transcript);
    prefix *= factors[0][0] + r_prev * (factors[0][0] + factors[0][1]);
    messages.push(msg0);
    point.push(r_prev);

    if bits == 1 {
        let mut endpoints = Vec::with_capacity(1 + num_spec);
        endpoints.push(witness[0] + r_prev * (witness[0] + witness[1]));
        for a in &spectra_chunks {
            let a0 = a[0].embed();
            let a1 = a[1].embed();
            endpoints.push(a0 + r_prev * (a0 + a1));
        }
        return CubicOpening {
            messages,
            point,
            endpoints,
        };
    }

    // Round 1: allocate `n/2` ping-pong buffers via `MaybeUninit`, fill every slot in Round 1,
    // and promote to initialized `Vec<F>` with zero pre-memset.
    let half = n / 2;
    let mut w_a_uninit = huge_uninit_vec::<F>(half);
    let mut sel_b_uninit: Vec<Vec<MaybeUninit<F>>> = (0..selectors.len())
        .map(|_| huge_uninit_vec(half))
        .collect();
    let mut spec_a_uninit: Vec<Vec<MaybeUninit<F>>> =
        (0..num_spec).map(|_| huge_uninit_vec(half)).collect();

    {
        let src_sel_refs: Vec<&[F]> = selectors.iter().map(|s| s.as_slice()).collect();
        let mut dst_sel_refs: Vec<&mut [MaybeUninit<F>]> =
            sel_b_uninit.iter_mut().map(|s| s.as_mut_slice()).collect();
        let mut dst_spec_refs: Vec<&mut [MaybeUninit<F>]> =
            spec_a_uninit.iter_mut().map(|s| s.as_mut_slice()).collect();
        let msg1 = fused_bind_and_measure(
            r_prev,
            witness,
            &mut w_a_uninit,
            &src_sel_refs,
            &mut dst_sel_refs,
            &spectra_chunks,
            &mut dst_spec_refs,
            &factors[1..],
            prefix,
        );
        r_prev = challenge(msg1, transcript);
        prefix *= factors[1][0] + r_prev * (factors[1][0] + factors[1][1]);
        messages.push(msg1);
        point.push(r_prev);
    }

    // SAFETY: Round 1 initialized all `half` elements of `w_a_uninit`, `sel_b_uninit`, and `spec_a_uninit`.
    let mut w_a = unsafe { assume_init_vec(w_a_uninit) };
    let mut sel_b: Vec<Vec<F>> = sel_b_uninit
        .into_iter()
        .map(|v| unsafe { assume_init_vec(v) })
        .collect();
    let mut spec_a: Vec<Vec<F>> = spec_a_uninit
        .into_iter()
        .map(|v| unsafe { assume_init_vec(v) })
        .collect();

    // Round 2 (when `bits >= 3`): allocate `n/4` ping-pong buffers via `MaybeUninit`, fill every
    // slot in Round 2, and promote to initialized `Vec<F>`.
    let mut w_b: Vec<F> = Vec::new();
    let mut spec_b: Vec<Vec<F>> = Vec::new();
    let mut cur_len = half;
    let mut in_a = true;

    if bits >= 3 {
        let next_len = cur_len / 2;
        let mut w_b_uninit = huge_uninit_vec::<F>(next_len);
        let mut spec_b_uninit: Vec<Vec<MaybeUninit<F>>> =
            (0..num_spec).map(|_| huge_uninit_vec(next_len)).collect();
        {
            let src_sel_refs: Vec<&[F]> = sel_b.iter().map(|s| &s[..cur_len]).collect();
            let mut dst_sel_refs: Vec<&mut [MaybeUninit<F>]> = selectors
                .iter_mut()
                .map(|s| unsafe { slice_as_uninit_mut(&mut s[..next_len]) })
                .collect();
            let src_spec_refs: Vec<&[F]> = spec_a.iter().map(|s| &s[..cur_len]).collect();
            let mut dst_spec_refs: Vec<&mut [MaybeUninit<F>]> =
                spec_b_uninit.iter_mut().map(|s| s.as_mut_slice()).collect();
            let msg = fused_bind_and_measure(
                r_prev,
                &w_a[..cur_len],
                &mut w_b_uninit,
                &src_sel_refs,
                &mut dst_sel_refs,
                &src_spec_refs,
                &mut dst_spec_refs,
                &factors[2..],
                prefix,
            );
            r_prev = challenge(msg, transcript);
            prefix *= factors[2][0] + r_prev * (factors[2][0] + factors[2][1]);
            messages.push(msg);
            point.push(r_prev);
        }
        // SAFETY: Round 2 initialized all `next_len` elements of `w_b_uninit` and `spec_b_uninit`.
        w_b = unsafe { assume_init_vec(w_b_uninit) };
        spec_b = spec_b_uninit
            .into_iter()
            .map(|v| unsafe { assume_init_vec(v) })
            .collect();
        cur_len = next_len;
        in_a = false;
    }

    for axis in 3..bits {
        let next_len = cur_len / 2;
        let msg = if in_a {
            let src_sel_refs: Vec<&[F]> = sel_b.iter().map(|s| &s[..cur_len]).collect();
            let mut dst_sel_refs: Vec<&mut [MaybeUninit<F>]> = selectors
                .iter_mut()
                .map(|s| unsafe { slice_as_uninit_mut(&mut s[..next_len]) })
                .collect();
            let src_spec_refs: Vec<&[F]> = spec_a.iter().map(|s| &s[..cur_len]).collect();
            let mut dst_spec_refs: Vec<&mut [MaybeUninit<F>]> = spec_b
                .iter_mut()
                .map(|s| unsafe { slice_as_uninit_mut(&mut s[..next_len]) })
                .collect();
            fused_bind_and_measure(
                r_prev,
                &w_a[..cur_len],
                unsafe { slice_as_uninit_mut(&mut w_b[..next_len]) },
                &src_sel_refs,
                &mut dst_sel_refs,
                &src_spec_refs,
                &mut dst_spec_refs,
                &factors[axis..],
                prefix,
            )
        } else {
            let src_sel_refs: Vec<&[F]> = selectors.iter().map(|s| &s[..cur_len]).collect();
            let mut dst_sel_refs: Vec<&mut [MaybeUninit<F>]> = sel_b
                .iter_mut()
                .map(|s| unsafe { slice_as_uninit_mut(&mut s[..next_len]) })
                .collect();
            let src_spec_refs: Vec<&[F]> = spec_b.iter().map(|s| &s[..cur_len]).collect();
            let mut dst_spec_refs: Vec<&mut [MaybeUninit<F>]> = spec_a
                .iter_mut()
                .map(|s| unsafe { slice_as_uninit_mut(&mut s[..next_len]) })
                .collect();
            fused_bind_and_measure(
                r_prev,
                &w_b[..cur_len],
                unsafe { slice_as_uninit_mut(&mut w_a[..next_len]) },
                &src_sel_refs,
                &mut dst_sel_refs,
                &src_spec_refs,
                &mut dst_spec_refs,
                &factors[axis..],
                prefix,
            )
        };
        r_prev = challenge(msg, transcript);
        prefix *= factors[axis][0] + r_prev * (factors[axis][0] + factors[axis][1]);
        messages.push(msg);
        point.push(r_prev);
        cur_len = next_len;
        in_a = !in_a;
    }

    // Final bind (`cur_len == 2 -> 1`) to extract endpoints `[witness(r), spectra_0(r), ...]`.
    debug_assert_eq!(cur_len, 2);
    let mut endpoints = Vec::with_capacity(1 + num_spec);
    if in_a {
        endpoints.push(w_a[0] + r_prev * (w_a[0] + w_a[1]));
        for a in &spec_a {
            endpoints.push(a[0] + r_prev * (a[0] + a[1]));
        }
    } else {
        endpoints.push(w_b[0] + r_prev * (w_b[0] + w_b[1]));
        for a in &spec_b {
            endpoints.push(a[0] + r_prev * (a[0] + a[1]));
        }
    }

    CubicOpening {
        messages,
        point,
        endpoints,
    }
}

pub(crate) fn reduce(
    messages: &[CubicMessage],
    mut claim: F,
    transcript: &mut Transcript,
) -> (F, Vec<F>) {
    let point = messages
        .iter()
        .map(|&message| {
            let r = challenge(message, transcript);
            claim = message.evaluate(claim, r);
            r
        })
        .collect();
    (claim, point)
}

fn challenge(message: CubicMessage, transcript: &mut Transcript) -> F {
    transcript.absorb_fields(b"cubic-message", &message.fields());
    transcript.field(b"cubic-challenge")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::{F4Poly64, F4Poly128};
    use crate::tensor_kernel::inverse_kernel;
    use rand::{SeedableRng, rngs::StdRng};

    fn verify_cubic_proof<M: EmbedInto<F>>(bits: usize, num_spec: usize) {
        let mut rng = StdRng::seed_from_u64(0x55AA ^ ((bits as u64) << 8) ^ num_spec as u64);
        let n = 1usize << bits;
        let witness: Vec<F> = (0..n).map(|_| F::random(&mut rng)).collect();
        let selectors: Vec<Vec<F>> = (0..=num_spec)
            .map(|_| (0..n).map(|_| F::random(&mut rng)).collect())
            .collect();
        let spectra: Vec<M> = (0..num_spec * n).map(|_| M::random(&mut rng)).collect();
        let target: Vec<F> = (0..bits).map(|_| F::random(&mut rng)).collect();
        let power = F::random(&mut rng);

        // Compute direct initial sum over all `x in {0, 1}^bits`.
        let mut initial_sum = F::ZERO;
        for i in 0..n {
            let x: Vec<F> = (0..bits).map(|b| F::from_bool((i >> b) & 1 != 0)).collect();
            let mut weight = power * inverse_kernel(&target, &x) + selectors[0][i];
            for k in 0..num_spec {
                weight += selectors[k + 1][i] * spectra[k * n + i].embed();
            }
            initial_sum += witness[i] * weight;
        }

        let mut pt = Transcript::new(b"cubic-test");
        let opening = prove(
            &witness,
            selectors.clone(),
            &spectra,
            &target,
            power,
            &mut pt,
        );

        let mut vt = Transcript::new(b"cubic-test");
        let (final_sum, r) = reduce(&opening.messages, initial_sum, &mut vt);
        assert_eq!(r, opening.point);

        // Verify endpoints match multilinear evaluations of `witness` and `spectra` at `r`.
        let eq_r = crate::poly::eq_table(&r);
        assert_eq!(opening.endpoints[0], crate::poly::dot(&eq_r, &witness));
        for k in 0..num_spec {
            assert_eq!(
                opening.endpoints[1 + k],
                crate::poly::dot(&eq_r, &spectra[k * n..(k + 1) * n])
            );
        }

        // Verify final sumcheck equation.
        let mut eff = power * inverse_kernel(&target, &r) + crate::poly::dot(&eq_r, &selectors[0]);
        for k in 0..num_spec {
            eff += crate::poly::dot(&eq_r, &selectors[k + 1]) * opening.endpoints[1 + k];
        }
        assert_eq!(final_sum, opening.endpoints[0] * eff);
    }

    #[test]
    fn cubic_sumcheck_matches_direct_across_sizes_and_fields() {
        for bits in [1, 2, 3, 5, 8, 12] {
            verify_cubic_proof::<F4Poly128>(bits, 3);
            verify_cubic_proof::<F4Poly64>(bits, 3);
            verify_cubic_proof::<F4Poly64>(bits, 1);
        }
    }
}
