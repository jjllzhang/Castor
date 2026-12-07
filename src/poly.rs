//! Multilinear tables and AVX-512 deferred-reduction evaluations / row folds.

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "vpclmulqdq"
))]
use core::any::TypeId;

use p3_maybe_rayon::prelude::*;

use crate::ChallengeField as F;
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "vpclmulqdq"
))]
use crate::field::F4Poly128;
use crate::field::{BinaryField, EmbedInto};

/// Compute the multilinear equality table `eq(point, ·)` in increasing index order
/// (first variable in the low bit), accelerated with AVX-512 and Rayon for large tables.
pub(crate) fn eq_table(point: &[F]) -> Vec<F> {
    let total = 1usize << point.len();
    let mut weights = F::zero_vec(total);
    weights[0] = F::ONE;
    for (axis, &coordinate) in point.iter().enumerate() {
        let width = 1usize << axis;
        let (low, high) = weights[..2 * width].split_at_mut(width);
        if width >= 4096 {
            low.par_chunks_mut(2048)
                .zip(high.par_chunks_mut(2048))
                .for_each(|(lo, hi)| eq_expand_slice(lo, hi, coordinate));
        } else {
            eq_expand_slice(low, high, coordinate);
        }
    }
    weights
}

#[inline]
fn eq_expand_slice(low: &mut [F], high: &mut [F], coord: F) {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "vpclmulqdq"
    ))]
    {
        use crate::field::simd::avx512::{
            broadcast_128x4, load_128x4, mul_128x4_prepped, prep_sum_128x4, store_128x4,
        };
        use core::arch::x86_64::*;
        let (lo_c, lo_t) = low.as_chunks_mut::<4>();
        let (hi_c, hi_t) = high.as_chunks_mut::<4>();
        unsafe {
            let right = broadcast_128x4(coord);
            let right_sum = prep_sum_128x4(right);
            for (lo, hi) in lo_c.iter_mut().zip(hi_c) {
                let lv = load_128x4(lo.as_ptr());
                let hv = mul_128x4_prepped(lv, right, right_sum);
                store_128x4(hi.as_mut_ptr(), hv);
                store_128x4(lo.as_mut_ptr(), _mm512_xor_si512(lv, hv));
            }
        }
        for (lo, hi) in lo_t.iter_mut().zip(hi_t) {
            *hi = *lo * coord;
            *lo += *hi;
        }
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "vpclmulqdq"
    )))]
    for (lo, hi) in low.iter_mut().zip(high) {
        *hi = *lo * coord;
        *lo += *hi;
    }
}

#[cfg(test)]
pub(crate) fn eq_index(point: &[F], index: usize) -> F {
    point
        .iter()
        .enumerate()
        .map(|(var, &x)| {
            if (index >> var) & 1 == 0 {
                F::ONE + x
            } else {
                x
            }
        })
        .product()
}

pub(crate) fn eq_points(left: &[F], right: &[F]) -> F {
    assert_eq!(left.len(), right.len());
    left.iter()
        .zip(right)
        .map(|(&x, &y)| F::ONE + x + y)
        .product()
}

/// Inner product `∑ weights[i] * embed(values[i])` using AVX-512 deferred reduction
/// and GFNI 64-element batch embedding for narrow fields.
pub(crate) fn dot<S: EmbedInto<F>>(weights: &[F], values: &[S]) -> F {
    assert_eq!(weights.len(), values.len());
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "vpclmulqdq"
    ))]
    {
        if TypeId::of::<S>() == TypeId::of::<F4Poly128>() {
            let vals = unsafe {
                core::slice::from_raw_parts(values.as_ptr().cast::<F4Poly128>(), values.len())
            };
            return unsafe { dot_128_avx512(weights, vals) };
        }
        unsafe { dot_narrow_avx512(weights, values) }
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "vpclmulqdq"
    )))]
    weights
        .iter()
        .zip(values)
        .map(|(&w, &x)| w * x.embed())
        .sum()
}

/// Compute `(dot(a, values), dot(b, values))` in a single pass over `values`, embedding `values`
/// once and sharing `prep_sum_128x4(val)` across both accumulators.
pub(crate) fn dot_pair<S: EmbedInto<F>>(a: &[F], b: &[F], values: &[S]) -> (F, F) {
    assert_eq!(a.len(), values.len());
    assert_eq!(b.len(), values.len());
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "vpclmulqdq"
    ))]
    {
        if TypeId::of::<S>() == TypeId::of::<F4Poly128>() {
            let vals = unsafe {
                core::slice::from_raw_parts(values.as_ptr().cast::<F4Poly128>(), values.len())
            };
            return unsafe { dot_pair_128_avx512(a, b, vals) };
        }
        unsafe { dot_pair_narrow_avx512(a, b, values) }
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "vpclmulqdq"
    )))]
    {
        let mut s0 = F::ZERO;
        let mut s1 = F::ZERO;
        for ((&wa, &wb), &v) in a.iter().zip(b).zip(values) {
            let ve = v.embed();
            s0 += wa * ve;
            s1 += wb * ve;
        }
        (s0, s1)
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "vpclmulqdq"
))]
#[inline]
unsafe fn dot_128_avx512(weights: &[F4Poly128], values: &[F4Poly128]) -> F4Poly128 {
    use crate::field::simd::avx512::{Acc128x4, load_128x4};
    let (wc, wt) = weights.as_chunks::<4>();
    let (vc, vt) = values.as_chunks::<4>();
    unsafe {
        let mut acc = Acc128x4::zero();
        for (w, v) in wc.iter().zip(vc) {
            acc.mac(load_128x4(w.as_ptr()), load_128x4(v.as_ptr()));
        }
        let mut sum = acc.reduce_horizontal();
        for (&w, &v) in wt.iter().zip(vt) {
            sum += w * v;
        }
        sum
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "vpclmulqdq"
))]
#[inline]
unsafe fn dot_narrow_avx512<S: EmbedInto<F4Poly128>>(
    weights: &[F4Poly128],
    values: &[S],
) -> F4Poly128 {
    use crate::field::simd::avx512::{Acc128x4, load_128x4};
    let mut acc = unsafe { Acc128x4::zero() };
    let mut buf = [F4Poly128::ZERO; 64];
    let (wc, wt) = weights.as_chunks::<64>();
    let (vc, vt) = values.as_chunks::<64>();
    for (w_blk, v_blk) in wc.iter().zip(vc) {
        S::embed_slice(v_blk, &mut buf);
        unsafe {
            for i in 0..16 {
                let off = i * 4;
                acc.mac(
                    load_128x4(w_blk.as_ptr().add(off)),
                    load_128x4(buf.as_ptr().add(off)),
                );
            }
        }
    }
    let rem = wt.len();
    if rem > 0 {
        S::embed_slice(vt, &mut buf[..rem]);
        let full = rem / 4;
        unsafe {
            for i in 0..full {
                let off = i * 4;
                acc.mac(
                    load_128x4(wt.as_ptr().add(off)),
                    load_128x4(buf.as_ptr().add(off)),
                );
            }
        }
        let mut sum = unsafe { acc.reduce_horizontal() };
        for i in (full * 4)..rem {
            sum += wt[i] * buf[i];
        }
        sum
    } else {
        unsafe { acc.reduce_horizontal() }
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "vpclmulqdq"
))]
#[inline]
unsafe fn dot_pair_128_avx512(
    a: &[F4Poly128],
    b: &[F4Poly128],
    values: &[F4Poly128],
) -> (F4Poly128, F4Poly128) {
    use crate::field::simd::avx512::{Acc128x4, load_128x4, prep_sum_128x4};
    let (ac, at) = a.as_chunks::<4>();
    let (bc, bt) = b.as_chunks::<4>();
    let (vc, vt) = values.as_chunks::<4>();
    unsafe {
        let mut acc_a = Acc128x4::zero();
        let mut acc_b = Acc128x4::zero();
        for ((av, bv), vv) in ac.iter().zip(bc).zip(vc) {
            let v = load_128x4(vv.as_ptr());
            let v_sum = prep_sum_128x4(v);
            acc_a.mac_prepped(load_128x4(av.as_ptr()), v, v_sum);
            acc_b.mac_prepped(load_128x4(bv.as_ptr()), v, v_sum);
        }
        let mut sa = acc_a.reduce_horizontal();
        let mut sb = acc_b.reduce_horizontal();
        for ((&wa, &wb), &v) in at.iter().zip(bt).zip(vt) {
            sa += wa * v;
            sb += wb * v;
        }
        (sa, sb)
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "vpclmulqdq"
))]
#[inline]
unsafe fn dot_pair_narrow_avx512<S: EmbedInto<F4Poly128>>(
    a: &[F4Poly128],
    b: &[F4Poly128],
    values: &[S],
) -> (F4Poly128, F4Poly128) {
    use crate::field::simd::avx512::{Acc128x4, load_128x4, prep_sum_128x4};
    let mut acc_a = unsafe { Acc128x4::zero() };
    let mut acc_b = unsafe { Acc128x4::zero() };
    let mut buf = [F4Poly128::ZERO; 64];
    let (ac, at) = a.as_chunks::<64>();
    let (bc, bt) = b.as_chunks::<64>();
    let (vc, vt) = values.as_chunks::<64>();
    for ((a_blk, b_blk), v_blk) in ac.iter().zip(bc).zip(vc) {
        S::embed_slice(v_blk, &mut buf);
        unsafe {
            for i in 0..16 {
                let off = i * 4;
                let v = load_128x4(buf.as_ptr().add(off));
                let v_sum = prep_sum_128x4(v);
                acc_a.mac_prepped(load_128x4(a_blk.as_ptr().add(off)), v, v_sum);
                acc_b.mac_prepped(load_128x4(b_blk.as_ptr().add(off)), v, v_sum);
            }
        }
    }
    let rem = vt.len();
    if rem > 0 {
        S::embed_slice(vt, &mut buf[..rem]);
        let full = rem / 4;
        unsafe {
            for i in 0..full {
                let off = i * 4;
                let v = load_128x4(buf.as_ptr().add(off));
                let v_sum = prep_sum_128x4(v);
                acc_a.mac_prepped(load_128x4(at.as_ptr().add(off)), v, v_sum);
                acc_b.mac_prepped(load_128x4(bt.as_ptr().add(off)), v, v_sum);
            }
        }
        let mut sa = unsafe { acc_a.reduce_horizontal() };
        let mut sb = unsafe { acc_b.reduce_horizontal() };
        for i in (full * 4)..rem {
            sa += at[i] * buf[i];
            sb += bt[i] * buf[i];
        }
        (sa, sb)
    } else {
        unsafe { (acc_a.reduce_horizontal(), acc_b.reduce_horizontal()) }
    }
}

/// Fold the contiguous columns of a column-interleaved matrix by `weights`.
///
/// Batches columns for GFNI embedding (when `S != F4Poly128`) and precomputes `prep_sum_128x4`
/// of `weights` once outside the parallel loop.
pub(crate) fn fold_row<S: EmbedInto<F>>(matrix: &[S], weights: &[F]) -> Vec<F> {
    let height = weights.len();
    assert_eq!(matrix.len() % height, 0);
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "vpclmulqdq"
    ))]
    let width = matrix.len() / height;

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "vpclmulqdq"
    ))]
    if height.is_multiple_of(4) && width >= 4 {
        use crate::field::simd::avx512::{Acc128x4, load_128x4, prep_sum_128x4};
        use core::arch::x86_64::*;

        let w_vecs = height / 4;
        let w_prepped: Vec<(__m512i, __m512i)> = (0..w_vecs)
            .map(|i| unsafe {
                let w = load_128x4(weights.as_ptr().add(i * 4));
                (w, prep_sum_128x4(w))
            })
            .collect();

        let mut out = F::zero_vec(width);
        if TypeId::of::<S>() == TypeId::of::<F4Poly128>() {
            let mat128 = unsafe {
                core::slice::from_raw_parts(matrix.as_ptr().cast::<F4Poly128>(), matrix.len())
            };
            out.par_chunks_mut(256)
                .zip(mat128.par_chunks(256 * height))
                .for_each(|(dst_chunk, src_chunk)| {
                    for (dst, col) in dst_chunk.iter_mut().zip(src_chunk.chunks_exact(height)) {
                        unsafe {
                            let mut acc = Acc128x4::zero();
                            for (i, &(w, ws)) in w_prepped.iter().enumerate() {
                                acc.mac_prepped(load_128x4(col.as_ptr().add(i * 4)), w, ws);
                            }
                            *dst = acc.reduce_horizontal();
                        }
                    }
                });
            return out;
        }

        // Narrow witness `S` (`F4Poly16 / F4Poly32 / F4Poly64`):
        // Embed 64 elements at once via AVX-512 GFNI into a stack buffer!
        if height <= 64 && 64 % height == 0 {
            let cols_per_batch = 64 / height;
            let chunk_cols = (256 / cols_per_batch).max(1) * cols_per_batch;
            out.par_chunks_mut(chunk_cols)
                .zip(matrix.par_chunks(chunk_cols * height))
                .for_each(|(dst_chunk, src_chunk)| {
                    let mut buf = [F::ZERO; 64];
                    let mut col_idx = 0;
                    while col_idx + cols_per_batch <= dst_chunk.len() {
                        let src_off = col_idx * height;
                        S::embed_slice(&src_chunk[src_off..src_off + 64], &mut buf);
                        for b in 0..cols_per_batch {
                            let b_off = b * height;
                            unsafe {
                                let mut acc = Acc128x4::zero();
                                for (i, &(w, ws)) in w_prepped.iter().enumerate() {
                                    acc.mac_prepped(
                                        load_128x4(buf.as_ptr().add(b_off + i * 4)),
                                        w,
                                        ws,
                                    );
                                }
                                dst_chunk[col_idx + b] = acc.reduce_horizontal();
                            }
                        }
                        col_idx += cols_per_batch;
                    }
                    while col_idx < dst_chunk.len() {
                        let src_off = col_idx * height;
                        S::embed_slice(&src_chunk[src_off..src_off + height], &mut buf[..height]);
                        unsafe {
                            let mut acc = Acc128x4::zero();
                            for (i, &(w, ws)) in w_prepped.iter().enumerate() {
                                acc.mac_prepped(load_128x4(buf.as_ptr().add(i * 4)), w, ws);
                            }
                            dst_chunk[col_idx] = acc.reduce_horizontal();
                        }
                        col_idx += 1;
                    }
                });
            return out;
        }

        // Tall narrow columns (`height > 64`, e.g., `128`, `4096`):
        out.par_chunks_mut(64)
            .zip(matrix.par_chunks(64 * height))
            .for_each(|(dst_chunk, src_chunk)| {
                let mut buf = [F::ZERO; 64];
                for (dst, col) in dst_chunk.iter_mut().zip(src_chunk.chunks_exact(height)) {
                    unsafe {
                        let mut acc = Acc128x4::zero();
                        let mut row = 0;
                        while row + 64 <= height {
                            S::embed_slice(&col[row..row + 64], &mut buf);
                            for j in 0..16 {
                                let (w, ws) = w_prepped[row / 4 + j];
                                acc.mac_prepped(load_128x4(buf.as_ptr().add(j * 4)), w, ws);
                            }
                            row += 64;
                        }
                        if row < height {
                            let rem = height - row;
                            S::embed_slice(&col[row..], &mut buf[..rem]);
                            for j in 0..(rem / 4) {
                                let (w, ws) = w_prepped[row / 4 + j];
                                acc.mac_prepped(load_128x4(buf.as_ptr().add(j * 4)), w, ws);
                            }
                        }
                        *dst = acc.reduce_horizontal();
                    }
                }
            });
        return out;
    }

    matrix
        .par_chunks_exact(height)
        .with_min_len(32)
        .map(|column| dot(weights, column))
        .collect()
}

/// Apply two row combinations `(rho, chi)` in one pass over the witness (used by Brakedown Eval).
pub(crate) fn fold_rows<S: EmbedInto<F>>(matrix: &[S], rho: &[F], chi: &[F]) -> [Vec<F>; 2] {
    let height = rho.len();
    assert_eq!(chi.len(), height);
    assert_eq!(matrix.len() % height, 0);
    let width = matrix.len() / height;
    let mut v = F::zero_vec(width);
    let mut p = F::zero_vec(width);
    v.par_iter_mut()
        .zip(p.par_iter_mut())
        .zip(matrix.par_chunks_exact(height))
        .with_min_len(16)
        .for_each(|((v_dst, p_dst), column)| {
            let (rv, pv) = dot_pair(rho, chi, column);
            *v_dst = rv;
            *p_dst = pv;
        });
    [v, p]
}

/// Evaluate each message row at `col_point` using **2D Split-Eq** (`eq_hi ⊗ eq_lo`) and
/// AVX-512 deferred-reduction `Acc128x4`, completely eliminating the large `eq_table(col_point)`
/// allocation and single-threaded build!
pub(crate) fn evaluate_rows_at_point<S: EmbedInto<F>>(
    matrix: &[S],
    height: usize,
    col_point: &[F],
) -> Vec<F> {
    let cols = 1usize << col_point.len();
    assert_eq!(matrix.len(), height * cols);

    // Split `col_point` into L1-resident `eq_lo` (up to 10 bits = 1024 elems = 16 KiB) and `eq_hi`.
    let lo_bits = col_point.len().min(10);
    let (lo_pt, hi_pt) = col_point.split_at(lo_bits);
    let eq_lo = eq_table(lo_pt);
    let eq_hi = eq_table(hi_pt);
    let lo_len = eq_lo.len();

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "vpclmulqdq"
    ))]
    if height.is_multiple_of(4) && lo_len >= 4 {
        use crate::field::simd::avx512::{
            Acc128x4, broadcast_128x4, load_128x4, prep_sum_128x4, store_128x4,
        };
        use core::arch::x86_64::*;

        let h_vecs = height / 4;
        // Precompute broadcast `(w, w_sum)` for every `lo` weight (only <= 1024 entries).
        let eq_lo_prepped: Vec<(__m512i, __m512i)> = eq_lo
            .iter()
            .map(|&w| unsafe {
                let wb = broadcast_128x4(w);
                (wb, prep_sum_128x4(wb))
            })
            .collect();

        let is_full = TypeId::of::<S>() == TypeId::of::<F4Poly128>();

        return matrix
            .par_chunks_exact(lo_len * height)
            .zip(eq_hi.par_iter())
            .par_fold_reduce(
                || F::zero_vec(height),
                |mut totals, (tile, &hi_w)| {
                    let mut accs = vec![unsafe { Acc128x4::zero() }; h_vecs];
                    if is_full {
                        let tile128 = unsafe {
                            core::slice::from_raw_parts(
                                tile.as_ptr().cast::<F4Poly128>(),
                                tile.len(),
                            )
                        };
                        for (col, &(wb, ws)) in tile128.chunks_exact(height).zip(&eq_lo_prepped) {
                            unsafe {
                                for (r, acc) in accs.iter_mut().enumerate() {
                                    acc.mac_prepped(load_128x4(col.as_ptr().add(r * 4)), wb, ws);
                                }
                            }
                        }
                    } else if height <= 64 && 64 % height == 0 {
                        let cols_per_batch = 64 / height;
                        let mut buf = [F::ZERO; 64];
                        let mut c = 0;
                        while c + cols_per_batch <= lo_len {
                            let off = c * height;
                            S::embed_slice(&tile[off..off + 64], &mut buf);
                            unsafe {
                                for b in 0..cols_per_batch {
                                    let (wb, ws) = eq_lo_prepped[c + b];
                                    let b_off = b * height;
                                    for (r, acc) in accs.iter_mut().enumerate() {
                                        acc.mac_prepped(
                                            load_128x4(buf.as_ptr().add(b_off + r * 4)),
                                            wb,
                                            ws,
                                        );
                                    }
                                }
                            }
                            c += cols_per_batch;
                        }
                        while c < lo_len {
                            let off = c * height;
                            S::embed_slice(&tile[off..off + height], &mut buf[..height]);
                            let (wb, ws) = eq_lo_prepped[c];
                            unsafe {
                                for (r, acc) in accs.iter_mut().enumerate() {
                                    acc.mac_prepped(load_128x4(buf.as_ptr().add(r * 4)), wb, ws);
                                }
                            }
                            c += 1;
                        }
                    } else {
                        let mut buf = [F::ZERO; 64];
                        for (col, &(wb, ws)) in tile.chunks_exact(height).zip(&eq_lo_prepped) {
                            let mut row = 0;
                            while row + 64 <= height {
                                S::embed_slice(&col[row..row + 64], &mut buf);
                                unsafe {
                                    for j in 0..16 {
                                        accs[row / 4 + j].mac_prepped(
                                            load_128x4(buf.as_ptr().add(j * 4)),
                                            wb,
                                            ws,
                                        );
                                    }
                                }
                                row += 64;
                            }
                            if row < height {
                                let rem = height - row;
                                S::embed_slice(&col[row..], &mut buf[..rem]);
                                unsafe {
                                    for j in 0..(rem / 4) {
                                        accs[row / 4 + j].mac_prepped(
                                            load_128x4(buf.as_ptr().add(j * 4)),
                                            wb,
                                            ws,
                                        );
                                    }
                                }
                            }
                        }
                    }

                    // Reduce each 4-row lane once per tile, scale by `hi_w`, and XOR into `totals`.
                    unsafe {
                        let hb = broadcast_128x4(hi_w);
                        let hs = prep_sum_128x4(hb);
                        for (r, acc) in accs.into_iter().enumerate() {
                            let red = acc.reduce();
                            let scaled = crate::field::simd::avx512::mul_128x4_prepped(red, hb, hs);
                            let prev = load_128x4(totals.as_ptr().add(r * 4));
                            store_128x4(
                                totals.as_mut_ptr().add(r * 4),
                                _mm512_xor_si512(prev, scaled),
                            );
                        }
                    }
                    totals
                },
                |mut left, right| {
                    for (a, b) in left.iter_mut().zip(right) {
                        *a += b;
                    }
                    left
                },
            );
    }

    // Portable fallback (still uses 2D split-eq!).
    matrix
        .par_chunks_exact(lo_len * height)
        .zip(eq_hi.par_iter())
        .par_fold_reduce(
            || F::zero_vec(height),
            |mut totals, (tile, &hi_w)| {
                let mut local = F::zero_vec(height);
                for (col, &lo_w) in tile.chunks_exact(height).zip(&eq_lo) {
                    for (sum, &val) in local.iter_mut().zip(col) {
                        *sum += lo_w * val.embed();
                    }
                }
                for (t, l) in totals.iter_mut().zip(local) {
                    *t += hi_w * l;
                }
                totals
            },
            |mut left, right| {
                for (a, b) in left.iter_mut().zip(right) {
                    *a += b;
                }
                left
            },
        )
}

/// Evaluate a column-interleaved multilinear witness at `(row_point, col_point)`.
pub(crate) fn evaluate<S: EmbedInto<F>>(matrix: &[S], row: &[F], column: &[F]) -> F {
    assert_eq!(matrix.len(), row.len() * column.len());
    matrix
        .par_chunks_exact(row.len())
        .zip(column.par_iter())
        .with_min_len(16)
        .map(|(values, &weight)| weight * dot(row, values))
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::{F4Poly16, F4Poly32, F4Poly64, F4Poly128};
    use rand::{SeedableRng, rngs::StdRng};

    #[test]
    fn equality_tables_match_scalar_products() {
        let point = [F::from_repr(2), F::from_repr(9), F::from_repr(11)];
        let weights = eq_table(&point);
        assert_eq!(weights.len(), 8);
        for (index, weight) in weights.into_iter().enumerate() {
            assert_eq!(weight, eq_index(&point, index));
            let boolean: Vec<_> = (0..3)
                .map(|i| F::from_bool((index >> i) & 1 == 1))
                .collect();
            assert_eq!(weight, eq_points(&point, &boolean));
        }
        let [x, y, _] = point;
        assert_eq!(eq_points(&[x], &[y]), x * y + (F::ONE + x) * (F::ONE + y));
    }

    #[test]
    fn mixed_fold_and_split_eq_match_naive() {
        let mut rng = StdRng::seed_from_u64(4242);
        // Test across small and multi-tile sizes (`height = 32, cols = 2048` exercises split-eq!)
        let height = 32;
        let log_cols = 11;
        let cols = 1usize << log_cols;
        let witness16: Vec<F4Poly16> = (0..height * cols)
            .map(|_| F4Poly16::random(&mut rng))
            .collect();
        let witness32: Vec<F4Poly32> = (0..height * cols)
            .map(|_| F4Poly32::random(&mut rng))
            .collect();
        let witness64: Vec<F4Poly64> = (0..height * cols)
            .map(|_| F4Poly64::random(&mut rng))
            .collect();
        let witness128: Vec<F4Poly128> = (0..height * cols)
            .map(|_| F4Poly128::random(&mut rng))
            .collect();

        let row_pt: Vec<F> = (0..5).map(|_| F::random(&mut rng)).collect();
        let col_pt: Vec<F> = (0..log_cols).map(|_| F::random(&mut rng)).collect();
        let row_w = eq_table(&row_pt);
        let col_w = eq_table(&col_pt);
        let rev_row_w: Vec<F> = row_w.iter().copied().rev().collect();

        fn check_all<S: EmbedInto<F>>(
            witness: &[S],
            height: usize,
            row_w: &[F],
            rev_row_w: &[F],
            col_pt: &[F],
            col_w: &[F],
        ) {
            let expected_fold: Vec<F> = witness
                .chunks_exact(height)
                .map(|col| col.iter().zip(row_w).map(|(&x, &r)| x.embed() * r).sum())
                .collect();
            assert_eq!(fold_row(witness, row_w), expected_fold);
            let [f0, f1] = fold_rows(witness, row_w, rev_row_w);
            assert_eq!(f0, expected_fold);
            assert_eq!(f1, fold_row(witness, rev_row_w));

            let row_evals = evaluate_rows_at_point(witness, height, col_pt);
            let mut expected_rows = vec![F::ZERO; height];
            for (col, &cw) in witness.chunks_exact(height).zip(col_w) {
                for (dst, &x) in expected_rows.iter_mut().zip(col) {
                    *dst += cw * x.embed();
                }
            }
            assert_eq!(row_evals, expected_rows);
            assert_eq!(dot(row_w, &row_evals), evaluate(witness, row_w, col_w));
            assert_eq!(dot(col_w, &expected_fold), dot(row_w, &row_evals));
        }

        check_all(&witness16, height, &row_w, &rev_row_w, &col_pt, &col_w);
        check_all(&witness32, height, &row_w, &rev_row_w, &col_pt, &col_w);
        check_all(&witness64, height, &row_w, &rev_row_w, &col_pt, &col_w);
        check_all(&witness128, height, &row_w, &rev_row_w, &col_pt, &col_w);
    }
}
