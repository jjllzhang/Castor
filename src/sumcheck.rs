//! Cubic spectral sumcheck with AVX-512 deferred reduction and fused bind+measure rounds.
//!
//! Because all quadratic terms (`H_1`, `tau^s * D̃(z_2, ·)`, and all `u` outer BEEP tag terms
//! `tau^(s+l) * D̃(zeta_l, ·)`) are folded into `selectors[0]` prior to Round 0, every round
//! measures purely `∑ w(x) * (H_1_eff(x) + ∑_{i=2}^c H_i(x) * a_i(x))` with zero extra cubic
//! multiplications and zero per-round suffix-tensor overhead.

use core::mem::MaybeUninit;

use p3_maybe_rayon::prelude::*;

use crate::alloc_util::{
    assume_init_vec, huge_uninit_vec, slice_as_uninit_mut, slice_assume_init_ref,
};
use crate::field::BinaryField;
use crate::{ChallengeField as F, Transcript};

/// Three transmitted evaluations `{g(0), g(ω), g(∞)}`. The running claim determines `g(1)`.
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

#[inline(always)]
fn add3(a: [F; 3], b: [F; 3]) -> [F; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn fold_chunk_uninit(src: &[F], dst: &mut [MaybeUninit<F>], point: F) {
    for (d, pair) in dst.iter_mut().zip(src.chunks_exact(2)) {
        d.write(pair[0] + point * (pair[0] + pair[1]));
    }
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
        Acc128x4, load_128x4, mul_128x4_prepped, mul_omega_128x4, store_128x4,
    };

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
        tile_s0: &mut Acc128x4,
        tile_s1: &mut Acc128x4,
        tile_s2: &mut Acc128x4,
    ) {
        unsafe {
            let dw = _mm512_xor_si512(w0, w1);
            let ww = _mm512_xor_si512(w0, mul_omega_128x4(dw));
            let dh0 = _mm512_xor_si512(h0_0, h0_1);
            let hw0 = _mm512_xor_si512(h0_0, mul_omega_128x4(dh0));

            let at0 = _mm512_xor_si512(h0_0, spec_at0);
            let atw = _mm512_xor_si512(hw0, spec_atw);

            tile_s0.mac(at0, w0);
            tile_s1.mac(atw, ww);
            tile_s2.mac(spec_lead, dw);
        }
    }
}

fn measure_round0(witness: &[F], selectors: &[Vec<F>], spectra: &[&[F]]) -> CubicMessage {
    let n = witness.len();
    if n < 8 {
        let sel_refs: Vec<&[F]> = selectors.iter().map(Vec::as_slice).collect();
        return measure_scalar(witness, &sel_refs, spectra);
    }

    let tile_elems = n.min(1024);
    let num_tiles = n / tile_elems;

    let eval_tile = |tile: usize| -> [F; 3] {
        let base = tile * tile_elems;
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq"
        ))]
        {
            use crate::field::simd::avx512::{Acc128x4, mul_omega_128x4};
            use avx512_sc::{accum_4pairs, load_deinterleave_4pairs};

            let mut tile_s0 = unsafe { Acc128x4::zero() };
            let mut tile_s1 = unsafe { Acc128x4::zero() };
            let mut tile_s2 = unsafe { Acc128x4::zero() };

            let mut offset = 0;
            while offset < tile_elems {
                let i = base + offset;
                unsafe {
                    let (w0, w1) = load_deinterleave_4pairs(witness.as_ptr().add(i));
                    let (h0_0, h0_1) = load_deinterleave_4pairs(selectors[0].as_ptr().add(i));
                    let mut acc_at0 = Acc128x4::zero();
                    let mut acc_atw = Acc128x4::zero();
                    let mut acc_lead = Acc128x4::zero();
                    for (h, &a) in selectors[1..].iter().zip(spectra) {
                        let (hk0, hk1) = load_deinterleave_4pairs(h.as_ptr().add(i));
                        let (ak0, ak1) = load_deinterleave_4pairs(a.as_ptr().add(i));
                        let dhk = core::arch::x86_64::_mm512_xor_si512(hk0, hk1);
                        let dak = core::arch::x86_64::_mm512_xor_si512(ak0, ak1);
                        let hkw = core::arch::x86_64::_mm512_xor_si512(hk0, mul_omega_128x4(dhk));
                        let akw = core::arch::x86_64::_mm512_xor_si512(ak0, mul_omega_128x4(dak));
                        acc_at0.mac(hk0, ak0);
                        acc_atw.mac(hkw, akw);
                        acc_lead.mac(dhk, dak);
                    }
                    accum_4pairs(
                        w0,
                        w1,
                        h0_0,
                        h0_1,
                        acc_at0.reduce(),
                        acc_atw.reduce(),
                        acc_lead.reduce(),
                        &mut tile_s0,
                        &mut tile_s1,
                        &mut tile_s2,
                    );
                }
                offset += 8;
            }

            unsafe {
                [
                    tile_s0.reduce_horizontal(),
                    tile_s1.reduce_horizontal(),
                    tile_s2.reduce_horizontal(),
                ]
            }
        }

        #[cfg(not(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq"
        )))]
        {
            let mut sums = [F::ZERO; 3];
            let mut offset = 0;
            while offset < tile_elems {
                let i = base + offset;
                let w0 = witness[i];
                let delta_w = w0 + witness[i + 1];
                let ww = w0 + delta_w.mul_omega();
                let h0 = selectors[0][i];
                let mut at0 = h0;
                let mut atw = h0 + (h0 + selectors[0][i + 1]).mul_omega();
                let mut leading = F::ZERO;
                for (h, &a) in selectors[1..].iter().zip(spectra) {
                    let dh = h[i] + h[i + 1];
                    let da = a[i] + a[i + 1];
                    at0 += h[i] * a[i];
                    atw += (h[i] + dh.mul_omega()) * (a[i] + da.mul_omega());
                    leading += dh * da;
                }
                sums[0] += w0 * at0;
                sums[1] += ww * atw;
                sums[2] += delta_w * leading;
                offset += 2;
            }
            sums
        }
    };

    let sums = if n >= 4096 {
        (0..num_tiles)
            .into_par_iter()
            .map(eval_tile)
            .par_fold_reduce(|| [F::ZERO; 3], add3, add3)
    } else {
        (0..num_tiles).map(eval_tile).fold([F::ZERO; 3], add3)
    };

    CubicMessage {
        at_zero: sums[0],
        at_omega: sums[1],
        leading: sums[2],
    }
}

#[allow(clippy::too_many_arguments)]
fn fused_bind_and_measure(
    r_prev: F,
    src_w: &[F],
    dst_w: &mut [MaybeUninit<F>],
    src_sel: &[&[F]],
    dst_sel: &mut [&mut [MaybeUninit<F>]],
    src_spec: &[&[F]],
    dst_spec: &mut [&mut [MaybeUninit<F>]],
) -> CubicMessage {
    let m = dst_w.len();
    debug_assert_eq!(src_w.len(), 2 * m);

    if m < 8 {
        fold_chunk_uninit(src_w, dst_w, r_prev);
        for (s, d) in src_sel.iter().zip(dst_sel.iter_mut()) {
            fold_chunk_uninit(s, d, r_prev);
        }
        for (s, d) in src_spec.iter().zip(dst_spec.iter_mut()) {
            fold_chunk_uninit(s, d, r_prev);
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
        return measure_scalar(w_ref, &sel_refs, &spec_refs);
    }

    let tile_out = m.min(512);
    let tile_in = 2 * tile_out;
    let num_tiles = m / tile_out;

    let dst_w_ptr = dst_w.as_mut_ptr().cast::<F>() as usize;
    let dst_sel_ptrs: Vec<usize> = dst_sel
        .iter_mut()
        .map(|s| s.as_mut_ptr().cast::<F>() as usize)
        .collect();
    let dst_spec_ptrs: Vec<usize> = dst_spec
        .iter_mut()
        .map(|s| s.as_mut_ptr().cast::<F>() as usize)
        .collect();

    let eval_tile = |tile: usize| -> [F; 3] {
        let out_base = tile * tile_out;
        let in_base = tile * tile_in;

        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq"
        ))]
        {
            use crate::field::F4Poly128;
            use crate::field::simd::avx512::{
                Acc128x4, broadcast_128x4, mul_omega_128x4, prep_sum_128x4,
            };
            use avx512_sc::{accum_4pairs, fold16_store_and_deinterleave};

            let mut tile_s0 = unsafe { Acc128x4::zero() };
            let mut tile_s1 = unsafe { Acc128x4::zero() };
            let mut tile_s2 = unsafe { Acc128x4::zero() };

            let r_vec = unsafe { broadcast_128x4(r_prev) };
            let r_sum = unsafe { prep_sum_128x4(r_vec) };
            let num_spec = src_spec.len();
            let dw_ptr = dst_w_ptr as *mut F4Poly128;

            let mut offset = 0;
            while offset < tile_out {
                let i_in = in_base + 2 * offset;
                let i_out = out_base + offset;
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
                            src_spec[k].as_ptr().add(i_in),
                            (dst_spec_ptrs[k] as *mut F4Poly128).add(i_out),
                            r_vec,
                            r_sum,
                        );
                        let dhk = core::arch::x86_64::_mm512_xor_si512(hk0, hk1);
                        let dak = core::arch::x86_64::_mm512_xor_si512(ak0, ak1);
                        let hkw = core::arch::x86_64::_mm512_xor_si512(hk0, mul_omega_128x4(dhk));
                        let akw = core::arch::x86_64::_mm512_xor_si512(ak0, mul_omega_128x4(dak));
                        acc_at0.mac(hk0, ak0);
                        acc_atw.mac(hkw, akw);
                        acc_lead.mac(dhk, dak);
                    }
                    accum_4pairs(
                        w0,
                        w1,
                        h0_0,
                        h0_1,
                        acc_at0.reduce(),
                        acc_atw.reduce(),
                        acc_lead.reduce(),
                        &mut tile_s0,
                        &mut tile_s1,
                        &mut tile_s2,
                    );
                }
                offset += 8;
            }

            unsafe {
                [
                    tile_s0.reduce_horizontal(),
                    tile_s1.reduce_horizontal(),
                    tile_s2.reduce_horizontal(),
                ]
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
            let dw_ptr = dst_w_ptr as *mut F;
            let mut offset = 0;
            while offset < tile_out {
                let i_in = in_base + 2 * offset;
                let i_out = out_base + offset;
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
                    let ak0 = fold2(src_spec[k][i_in], src_spec[k][i_in + 1]);
                    let ak1 = fold2(src_spec[k][i_in + 2], src_spec[k][i_in + 3]);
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
                offset += 2;
            }
            sums
        }
    };

    let sums = if m >= 4096 {
        (0..num_tiles)
            .into_par_iter()
            .map(eval_tile)
            .par_fold_reduce(|| [F::ZERO; 3], add3, add3)
    } else {
        (0..num_tiles).map(eval_tile).fold([F::ZERO; 3], add3)
    };

    CubicMessage {
        at_zero: sums[0],
        at_omega: sums[1],
        leading: sums[2],
    }
}

fn measure_scalar(witness: &[F], selectors: &[&[F]], spectra: &[&[F]]) -> CubicMessage {
    let mut sums = [F::ZERO; 3];
    for i in (0..witness.len()).step_by(2) {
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
    }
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

pub(crate) fn prove(
    witness: &[F],
    mut selectors: Vec<Vec<F>>,
    spectra: &[F],
    transcript: &mut Transcript,
) -> CubicOpening {
    let n = witness.len();
    assert!(n.is_power_of_two() && n >= 2);
    let bits = n.ilog2() as usize;
    let num_spec = selectors.len() - 1;
    let spectra_chunks: Vec<&[F]> = spectra.chunks_exact(n).collect();
    debug_assert_eq!(spectra_chunks.len(), num_spec);

    let mut messages = Vec::with_capacity(bits);
    let mut point = Vec::with_capacity(bits);

    let msg0 = measure_round0(witness, &selectors, &spectra_chunks);
    let mut r_prev = challenge(msg0, transcript);
    messages.push(msg0);
    point.push(r_prev);

    if bits == 1 {
        let mut endpoints = Vec::with_capacity(1 + num_spec);
        endpoints.push(witness[0] + r_prev * (witness[0] + witness[1]));
        for a in &spectra_chunks {
            endpoints.push(a[0] + r_prev * (a[0] + a[1]));
        }
        return CubicOpening {
            messages,
            point,
            endpoints,
        };
    }

    let half = n / 2;
    let mut w_a_uninit = huge_uninit_vec::<F>(half);
    let mut sel_b_uninit: Vec<Vec<MaybeUninit<F>>> = (0..selectors.len())
        .map(|_| huge_uninit_vec(half))
        .collect();
    let mut spec_a_uninit: Vec<Vec<MaybeUninit<F>>> =
        (0..num_spec).map(|_| huge_uninit_vec(half)).collect();

    {
        let src_sel_refs: Vec<&[F]> = selectors.iter().map(Vec::as_slice).collect();
        let mut dst_sel_refs: Vec<&mut [MaybeUninit<F>]> =
            sel_b_uninit.iter_mut().map(Vec::as_mut_slice).collect();
        let mut dst_spec_refs: Vec<&mut [MaybeUninit<F>]> =
            spec_a_uninit.iter_mut().map(Vec::as_mut_slice).collect();
        let msg1 = fused_bind_and_measure(
            r_prev,
            witness,
            &mut w_a_uninit,
            &src_sel_refs,
            &mut dst_sel_refs,
            &spectra_chunks,
            &mut dst_spec_refs,
        );
        r_prev = challenge(msg1, transcript);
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
                spec_b_uninit.iter_mut().map(Vec::as_mut_slice).collect();
            let msg = fused_bind_and_measure(
                r_prev,
                &w_a[..cur_len],
                &mut w_b_uninit,
                &src_sel_refs,
                &mut dst_sel_refs,
                &src_spec_refs,
                &mut dst_spec_refs,
            );
            r_prev = challenge(msg, transcript);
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

    for _ in 3..bits {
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
            )
        };
        r_prev = challenge(msg, transcript);
        messages.push(msg);
        point.push(r_prev);
        cur_len = next_len;
        in_a = !in_a;
    }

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
    use rand::{SeedableRng, rngs::StdRng};

    fn verify_cubic_proof(bits: usize, num_spec: usize) {
        let mut rng = StdRng::seed_from_u64(0x55AA ^ ((bits as u64) << 8) ^ num_spec as u64);
        let n = 1usize << bits;
        let witness: Vec<F> = (0..n).map(|_| F::random(&mut rng)).collect();
        let selectors: Vec<Vec<F>> = (0..=num_spec)
            .map(|_| (0..n).map(|_| F::random(&mut rng)).collect())
            .collect();
        let spectra: Vec<F> = (0..num_spec * n).map(|_| F::random(&mut rng)).collect();

        let mut initial_sum = F::ZERO;
        for i in 0..n {
            let mut weight = selectors[0][i];
            for k in 0..num_spec {
                weight += selectors[k + 1][i] * spectra[k * n + i];
            }
            initial_sum += witness[i] * weight;
        }

        let mut pt = Transcript::new(b"cubic-test");
        let opening = prove(&witness, selectors.clone(), &spectra, &mut pt);

        let mut vt = Transcript::new(b"cubic-test");
        let (final_sum, r) = reduce(&opening.messages, initial_sum, &mut vt);
        assert_eq!(r, opening.point);

        let eq_r = crate::poly::eq_table(&r);
        assert_eq!(opening.endpoints[0], crate::poly::dot(&eq_r, &witness));
        for k in 0..num_spec {
            assert_eq!(
                opening.endpoints[1 + k],
                crate::poly::dot(&eq_r, &spectra[k * n..(k + 1) * n])
            );
        }

        let mut eff = crate::poly::dot(&eq_r, &selectors[0]);
        for k in 0..num_spec {
            eff += crate::poly::dot(&eq_r, &selectors[k + 1]) * opening.endpoints[1 + k];
        }
        assert_eq!(final_sum, opening.endpoints[0] * eff);
    }

    #[test]
    fn cubic_sumcheck_matches_direct_across_sizes() {
        for bits in [1, 2, 3, 5, 8, 12] {
            verify_cubic_proof(bits, 1);
            verify_cubic_proof(bits, 3);
        }
    }
}
