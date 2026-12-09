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
        if width >= 16384 {
            low.par_chunks_mut(4096)
                .zip(high.par_chunks_mut(4096))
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

#[cfg(test)]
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

/// Compute the rank-1 tensor product `⊗_k [lo_k, hi_k]` in increasing index order
/// (first factor in the low bit).
pub(crate) fn tensor_product(factors: &[[F; 2]]) -> Vec<F> {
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

/// Evaluate all `height` rows of a column-interleaved witness at `points.len()` points in a
/// **single parallel pass** over the witness using 2D split-eq and L2-resident tile embedding.
///
/// Output layout is tag-major: `out[p * height + row] = row_eval(points[p])`.
pub(crate) fn evaluate_rows_at_points<S: EmbedInto<F>>(
    matrix: &[S],
    height: usize,
    points: &[Vec<F>],
) -> Vec<F> {
    let num_pts = points.len();
    if num_pts == 0 {
        return Vec::new();
    }
    let log_cols = points[0].len();
    let cols = 1usize << log_cols;
    assert_eq!(matrix.len(), height * cols);
    for p in points {
        assert_eq!(p.len(), log_cols);
    }

    let lo_bits = log_cols.min(10);
    let lo_len = 1usize << lo_bits;
    let eq_los: Vec<Vec<F>> = points.iter().map(|p| eq_table(&p[..lo_bits])).collect();
    let eq_his: Vec<Vec<F>> = points.iter().map(|p| eq_table(&p[lo_bits..])).collect();

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "vpclmulqdq"
    ))]
    if height.is_multiple_of(4) && lo_len >= 4 {
        use crate::field::simd::avx512::{
            Acc128x4, broadcast_128x4, load_128x4, mul_128x4_prepped, prep_sum_128x4, store_128x4,
        };
        use core::arch::x86_64::*;

        let h_vecs = height / 4;
        let eq_lo_prepped: Vec<Vec<(__m512i, __m512i)>> = eq_los
            .iter()
            .map(|elo| {
                elo.iter()
                    .map(|&w| unsafe {
                        let wb = broadcast_128x4(w);
                        (wb, prep_sum_128x4(wb))
                    })
                    .collect()
            })
            .collect();
        let is_full = TypeId::of::<S>() == TypeId::of::<F4Poly128>();
        let tile_elems = lo_len * height;

        return matrix
            .par_chunks_exact(tile_elems)
            .enumerate()
            .par_fold_reduce(
                || (F::zero_vec(num_pts * height), Vec::<F>::new()),
                |(mut totals, mut tile_buf), (tile_id, tile)| {
                    let tile128: &[F4Poly128] = if is_full {
                        unsafe {
                            core::slice::from_raw_parts(
                                tile.as_ptr().cast::<F4Poly128>(),
                                tile.len(),
                            )
                        }
                    } else {
                        if tile_buf.len() != tile_elems {
                            tile_buf = F::zero_vec(tile_elems);
                        }
                        S::embed_slice(tile, &mut tile_buf);
                        &tile_buf
                    };

                    let mut accs = vec![unsafe { Acc128x4::zero() }; h_vecs];
                    for (p_idx, prepped) in eq_lo_prepped.iter().enumerate() {
                        for acc in &mut accs {
                            *acc = unsafe { Acc128x4::zero() };
                        }
                        for (col, &(wb, ws)) in tile128.chunks_exact(height).zip(prepped) {
                            unsafe {
                                for (r, acc) in accs.iter_mut().enumerate() {
                                    acc.mac_prepped(load_128x4(col.as_ptr().add(r * 4)), wb, ws);
                                }
                            }
                        }
                        let hi_w = eq_his[p_idx][tile_id];
                        let dst_off = p_idx * height;
                        unsafe {
                            let hb = broadcast_128x4(hi_w);
                            let hs = prep_sum_128x4(hb);
                            for (r, acc) in accs.iter().enumerate() {
                                let red = acc.reduce();
                                let scaled = mul_128x4_prepped(red, hb, hs);
                                let prev = load_128x4(totals.as_ptr().add(dst_off + r * 4));
                                store_128x4(
                                    totals.as_mut_ptr().add(dst_off + r * 4),
                                    _mm512_xor_si512(prev, scaled),
                                );
                            }
                        }
                    }
                    (totals, tile_buf)
                },
                |(mut left, buf), (right, _)| {
                    for (a, b) in left.iter_mut().zip(right) {
                        *a += b;
                    }
                    (left, buf)
                },
            )
            .0;
    }

    // Portable single-pass 2D split-eq fallback.
    matrix
        .par_chunks_exact(lo_len * height)
        .enumerate()
        .par_fold_reduce(
            || F::zero_vec(num_pts * height),
            |mut totals, (tile_id, tile)| {
                let mut tile128 = F::zero_vec(tile.len());
                S::embed_slice(tile, &mut tile128);
                let mut local = F::zero_vec(height);
                for (p_idx, elo) in eq_los.iter().enumerate() {
                    local.fill(F::ZERO);
                    for (col, &lo_w) in tile128.chunks_exact(height).zip(elo) {
                        for (sum, &val) in local.iter_mut().zip(col) {
                            *sum += lo_w * val;
                        }
                    }
                    let hi_w = eq_his[p_idx][tile_id];
                    let dst = &mut totals[p_idx * height..(p_idx + 1) * height];
                    for (t, &l) in dst.iter_mut().zip(&local) {
                        *t += hi_w * l;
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
        )
}

/// Evaluate a flat multilinear table `table` (`1 << vars`) at `points` in a single parallel 2D split-eq pass.
pub(crate) fn eval_mle_points(table: &[F], points: &[&[F]]) -> Vec<F> {
    let num_pts = points.len();
    if num_pts == 0 {
        return Vec::new();
    }
    let n = table.len();
    assert!(n.is_power_of_two());
    let vars = n.ilog2() as usize;
    for p in points {
        assert_eq!(p.len(), vars);
    }
    if vars == 0 {
        return vec![table[0]; num_pts];
    }
    if n <= 1024 {
        return points.iter().map(|p| dot(&eq_table(p), table)).collect();
    }

    let lo_bits = (vars / 2).clamp(4, 10);
    let lo_len = 1usize << lo_bits;
    let eq_los: Vec<Vec<F>> = points.iter().map(|p| eq_table(&p[..lo_bits])).collect();
    let eq_his: Vec<Vec<F>> = points.iter().map(|p| eq_table(&p[lo_bits..])).collect();

    if n >= 32768 {
        table
            .par_chunks_exact(lo_len)
            .enumerate()
            .par_fold_reduce(
                || F::zero_vec(num_pts),
                |mut acc, (tile_id, slice)| {
                    for (p_idx, (elo, ehi)) in eq_los.iter().zip(&eq_his).enumerate() {
                        acc[p_idx] += ehi[tile_id] * dot(elo, slice);
                    }
                    acc
                },
                |mut left, right| {
                    for (a, b) in left.iter_mut().zip(right) {
                        *a += b;
                    }
                    left
                },
            )
    } else {
        let mut acc = F::zero_vec(num_pts);
        for (tile_id, slice) in table.chunks_exact(lo_len).enumerate() {
            for (p_idx, (elo, ehi)) in eq_los.iter().zip(&eq_his).enumerate() {
                acc[p_idx] += ehi[tile_id] * dot(elo, slice);
            }
        }
        acc
    }
}

/// Compute both the quadratic sumcheck message `[g(0) = <m0, u0>, c2 = <m0 + m1, u0 + u1>]`
/// and half-table evaluations `[(m0(z_j), m1(z_j))]` in a single parallel pass.
pub(crate) fn eval_halves_and_quad_step(
    m0: &[F],
    m1: &[F],
    u0: &[F],
    u1: &[F],
    points: &[&[F]],
) -> ([F; 2], Vec<[F; 2]>) {
    let n = m0.len();
    assert_eq!(m1.len(), n);
    assert_eq!(u0.len(), n);
    assert_eq!(u1.len(), n);
    assert!(n.is_power_of_two());
    let vars = n.ilog2() as usize;
    let num_pts = points.len();
    for p in points {
        assert_eq!(p.len(), vars);
    }

    if n < 256 {
        let mut g0 = F::ZERO;
        let mut c2 = F::ZERO;
        for i in 0..n {
            g0 += m0[i] * u0[i];
            c2 += (m0[i] + m1[i]) * (u0[i] + u1[i]);
        }
        let tags = points
            .iter()
            .map(|p| {
                let eq = eq_table(p);
                [dot(&eq, m0), dot(&eq, m1)]
            })
            .collect();
        return ([g0, c2], tags);
    }

    let lo_bits = (vars / 2).clamp(4, 10);
    let lo_len = 1usize << lo_bits;
    let eq_los: Vec<Vec<F>> = points.iter().map(|p| eq_table(&p[..lo_bits])).collect();
    let eq_his: Vec<Vec<F>> = points.iter().map(|p| eq_table(&p[lo_bits..])).collect();
    let num_tiles = n / lo_len;

    let accum_tile = |mut acc: ([F; 2], Vec<[F; 2]>), tile_id: usize| -> ([F; 2], Vec<[F; 2]>) {
        let off = tile_id * lo_len;
        let m0_s = &m0[off..off + lo_len];
        let m1_s = &m1[off..off + lo_len];
        let u0_s = &u0[off..off + lo_len];
        let u1_s = &u1[off..off + lo_len];

        let [g0, c2] = {
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx512f",
                target_feature = "vpclmulqdq"
            ))]
            {
                use crate::field::simd::avx512::{Acc128x4, load_128x4};
                use core::arch::x86_64::_mm512_xor_si512;
                unsafe {
                    let mut acc0 = Acc128x4::zero();
                    let mut acc2 = Acc128x4::zero();
                    let mut i = 0;
                    while i < lo_len {
                        let a0 = load_128x4(m0_s.as_ptr().add(i));
                        let a1 = load_128x4(m1_s.as_ptr().add(i));
                        let b0 = load_128x4(u0_s.as_ptr().add(i));
                        let b1 = load_128x4(u1_s.as_ptr().add(i));
                        acc0.mac(a0, b0);
                        acc2.mac(_mm512_xor_si512(a0, a1), _mm512_xor_si512(b0, b1));
                        i += 4;
                    }
                    [acc0.reduce_horizontal(), acc2.reduce_horizontal()]
                }
            }
            #[cfg(not(all(
                target_arch = "x86_64",
                target_feature = "avx512f",
                target_feature = "vpclmulqdq"
            )))]
            {
                let mut s0 = F::ZERO;
                let mut s2 = F::ZERO;
                for i in 0..lo_len {
                    s0 += m0_s[i] * u0_s[i];
                    s2 += (m0_s[i] + m1_s[i]) * (u0_s[i] + u1_s[i]);
                }
                [s0, s2]
            }
        };

        acc.0[0] += g0;
        acc.0[1] += c2;
        for (p_idx, (elo, ehi)) in eq_los.iter().zip(&eq_his).enumerate() {
            let hi_w = ehi[tile_id];
            acc.1[p_idx][0] += hi_w * dot(elo, m0_s);
            acc.1[p_idx][1] += hi_w * dot(elo, m1_s);
        }
        acc
    };

    let merge = |mut a: ([F; 2], Vec<[F; 2]>), b: ([F; 2], Vec<[F; 2]>)| {
        a.0[0] += b.0[0];
        a.0[1] += b.0[1];
        for (x, y) in a.1.iter_mut().zip(b.1) {
            x[0] += y[0];
            x[1] += y[1];
        }
        a
    };

    if n >= 32768 {
        (0..num_tiles)
            .into_par_iter()
            .par_fold_reduce(
                || ([F::ZERO; 2], vec![[F::ZERO; 2]; num_pts]),
                accum_tile,
                merge,
            )
    } else {
        (0..num_tiles).fold(([F::ZERO; 2], vec![[F::ZERO; 2]; num_pts]), accum_tile)
    }
}

/// High-bit binary fold: `dst[i] = lo[i] + alpha * (lo[i] + hi[i])`.
#[cfg(test)]
pub(crate) fn fold_high_bit_into(lo: &[F], hi: &[F], alpha: F, dst: &mut [F]) {
    let n = dst.len();
    assert_eq!(lo.len(), n);
    assert_eq!(hi.len(), n);

    let fold_chunk = |(d, (l, h)): (&mut [F], (&[F], &[F]))| {
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq"
        ))]
        if d.len() >= 4 {
            use crate::field::simd::avx512::{
                broadcast_128x4, load_128x4, mul_128x4_prepped, prep_sum_128x4, store_128x4,
            };
            use core::arch::x86_64::_mm512_xor_si512;
            let (dc, dt) = d.as_chunks_mut::<4>();
            let (lc, lt) = l.as_chunks::<4>();
            let (hc, ht) = h.as_chunks::<4>();
            unsafe {
                let a = broadcast_128x4(alpha);
                let a_sum = prep_sum_128x4(a);
                for (dv, (lv, hv)) in dc.iter_mut().zip(lc.iter().zip(hc)) {
                    let lo_v = load_128x4(lv.as_ptr());
                    let hi_v = load_128x4(hv.as_ptr());
                    let diff = _mm512_xor_si512(lo_v, hi_v);
                    let out = _mm512_xor_si512(lo_v, mul_128x4_prepped(diff, a, a_sum));
                    store_128x4(dv.as_mut_ptr(), out);
                }
            }
            for (dv, (&lv, &hv)) in dt.iter_mut().zip(lt.iter().zip(ht)) {
                *dv = lv + alpha * (lv + hv);
            }
            return;
        }
        for (dv, (&lv, &hv)) in d.iter_mut().zip(l.iter().zip(h)) {
            *dv = lv + alpha * (lv + hv);
        }
    };

    if n >= 32768 {
        dst.par_chunks_mut(4096)
            .zip(lo.par_chunks(4096).zip(hi.par_chunks(4096)))
            .for_each(fold_chunk);
    } else {
        fold_chunk((dst, (lo, hi)));
    }
}

/// In-place high-bit binary fold: `values[i] = values[i] + alpha * (values[i] + values[half + i])`,
/// then truncates `values` to `half` without heap reallocation or `munmap` TLB shootdowns.
pub(crate) fn fold_high_bit_inplace(values: &mut Vec<F>, alpha: F) {
    let total = values.len();
    assert!(total >= 2 && total.is_multiple_of(2));
    let half = total / 2;
    let (lo, hi) = values.split_at_mut(half);

    let fold_chunk = |(l, h): (&mut [F], &[F])| {
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq"
        ))]
        if l.len() >= 4 {
            use crate::field::simd::avx512::{
                broadcast_128x4, load_128x4, mul_128x4_prepped, prep_sum_128x4, store_128x4,
            };
            use core::arch::x86_64::_mm512_xor_si512;
            let (lc, lt) = l.as_chunks_mut::<4>();
            let (hc, ht) = h.as_chunks::<4>();
            unsafe {
                let a = broadcast_128x4(alpha);
                let a_sum = prep_sum_128x4(a);
                for (lv, hv) in lc.iter_mut().zip(hc) {
                    let lo_v = load_128x4(lv.as_ptr());
                    let hi_v = load_128x4(hv.as_ptr());
                    let diff = _mm512_xor_si512(lo_v, hi_v);
                    let out = _mm512_xor_si512(lo_v, mul_128x4_prepped(diff, a, a_sum));
                    store_128x4(lv.as_mut_ptr(), out);
                }
            }
            for (lv, &hv) in lt.iter_mut().zip(ht) {
                *lv = *lv + alpha * (*lv + hv);
            }
            return;
        }
        for (lv, &hv) in l.iter_mut().zip(h) {
            *lv = *lv + alpha * (*lv + hv);
        }
    };

    if half >= 32768 {
        lo.par_chunks_mut(4096)
            .zip(hi.par_chunks(4096))
            .for_each(fold_chunk);
    } else {
        fold_chunk((lo, hi));
    }
    values.truncate(half);
}

/// Update `dst[i] = scale_prev * dst[i] + ∑_j weights[j] * eq(points[j], i)` in a single
/// L1-tiled parallel pass using AVX-512 deferred reduction.
pub(crate) fn scale_and_add_eq_tables(
    dst: &mut [F],
    scale_prev: F,
    points: &[&[F]],
    weights: &[F],
) {
    assert_eq!(points.len(), weights.len());
    let n = dst.len();
    assert!(n.is_power_of_two());
    let vars = n.ilog2() as usize;
    for p in points {
        assert_eq!(p.len(), vars);
    }

    if points.is_empty() {
        if scale_prev != F::ONE {
            F::scale_slice_inplace(dst, scale_prev);
        }
        return;
    }
    if vars == 0 {
        let mut v = scale_prev * dst[0];
        for &w in weights {
            v += w;
        }
        dst[0] = v;
        return;
    }

    let inner_bits = vars.min(9);
    let inner_len = 1usize << inner_bits;
    let inner_tables: Vec<Vec<F>> = points.iter().map(|p| eq_table(&p[..inner_bits])).collect();
    let outer_tables: Vec<Vec<F>> = points
        .iter()
        .zip(weights)
        .map(|(p, &w)| {
            let mut t = eq_table(&p[inner_bits..]);
            for v in &mut t {
                *v *= w;
            }
            t
        })
        .collect();

    let process_tile = |(tile_id, slice): (usize, &mut [F])| {
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "vpclmulqdq"
        ))]
        if inner_len >= 4 {
            use crate::field::simd::avx512::{
                Acc128x4, broadcast_128x4, load_128x4, prep_sum_128x4, store_128x4,
            };
            unsafe {
                let sp = broadcast_128x4(scale_prev);
                let sp_sum = prep_sum_128x4(sp);
                let mut prepped_stack = [(sp, sp_sum); 8];
                let prepped_heap: Vec<_>;
                let prepped: &[_] = if outer_tables.len() <= prepped_stack.len() {
                    for (slot, o) in prepped_stack.iter_mut().zip(&outer_tables) {
                        let b = broadcast_128x4(o[tile_id]);
                        *slot = (b, prep_sum_128x4(b));
                    }
                    &prepped_stack[..outer_tables.len()]
                } else {
                    prepped_heap = outer_tables
                        .iter()
                        .map(|o| {
                            let b = broadcast_128x4(o[tile_id]);
                            (b, prep_sum_128x4(b))
                        })
                        .collect();
                    &prepped_heap
                };
                let mut i = 0;
                while i < inner_len {
                    let mut acc = Acc128x4::zero();
                    if scale_prev != F::ZERO {
                        acc.mac_prepped(load_128x4(slice.as_ptr().add(i)), sp, sp_sum);
                    }
                    for (inner, &(b, s)) in inner_tables.iter().zip(prepped) {
                        acc.mac_prepped(load_128x4(inner.as_ptr().add(i)), b, s);
                    }
                    store_128x4(slice.as_mut_ptr().add(i), acc.reduce());
                    i += 4;
                }
            }
            return;
        }

        for d in slice.iter_mut() {
            *d *= scale_prev;
        }
        for (inner, outer) in inner_tables.iter().zip(&outer_tables) {
            let scale = outer[tile_id];
            for (d, &v) in slice.iter_mut().zip(inner) {
                *d += scale * v;
            }
        }
    };

    if n >= 32768 {
        dst.par_chunks_exact_mut(inner_len)
            .enumerate()
            .for_each(process_tile);
    } else {
        dst.chunks_exact_mut(inner_len)
            .enumerate()
            .for_each(process_tile);
    }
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

        fn check_all<S: EmbedInto<F>>(
            witness: &[S],
            height: usize,
            row_w: &[F],
            col_pt: &[F],
            col_w: &[F],
        ) {
            let expected_fold: Vec<F> = witness
                .chunks_exact(height)
                .map(|col| col.iter().zip(row_w).map(|(&x, &r)| x.embed() * r).sum())
                .collect();
            assert_eq!(fold_row(witness, row_w), expected_fold);

            let row_evals = evaluate_rows_at_point(witness, height, col_pt);
            let mut expected_rows = vec![F::ZERO; height];
            for (col, &cw) in witness.chunks_exact(height).zip(col_w) {
                for (dst, &x) in expected_rows.iter_mut().zip(col) {
                    *dst += cw * x.embed();
                }
            }
            assert_eq!(row_evals, expected_rows);
            assert_eq!(dot(col_w, &expected_fold), dot(row_w, &row_evals));
        }

        check_all(&witness16, height, &row_w, &col_pt, &col_w);
        check_all(&witness32, height, &row_w, &col_pt, &col_w);
        check_all(&witness64, height, &row_w, &col_pt, &col_w);
        check_all(&witness128, height, &row_w, &col_pt, &col_w);

        // Verify batched `evaluate_rows_at_points` matches per-point `evaluate_rows_at_point`.
        let pts: Vec<Vec<F>> = (0..5)
            .map(|_| (0..log_cols).map(|_| F::random(&mut rng)).collect())
            .collect();
        let batched32 = evaluate_rows_at_points(&witness32, height, &pts);
        let batched128 = evaluate_rows_at_points(&witness128, height, &pts);
        for (idx, pt) in pts.iter().enumerate() {
            assert_eq!(
                &batched32[idx * height..(idx + 1) * height],
                evaluate_rows_at_point(&witness32, height, pt).as_slice()
            );
            assert_eq!(
                &batched128[idx * height..(idx + 1) * height],
                evaluate_rows_at_point(&witness128, height, pt).as_slice()
            );
        }
    }

    #[test]
    fn beep_fold_and_eq_update_kernels_match_naive() {
        let mut rng = StdRng::seed_from_u64(0xBEEF_1234);
        for vars in [3usize, 11] {
            let n = 1usize << vars;
            let m0: Vec<F> = (0..n).map(|_| F::random(&mut rng)).collect();
            let m1: Vec<F> = (0..n).map(|_| F::random(&mut rng)).collect();
            let u0: Vec<F> = (0..n).map(|_| F::random(&mut rng)).collect();
            let u1: Vec<F> = (0..n).map(|_| F::random(&mut rng)).collect();
            let pts: Vec<Vec<F>> = (0..5)
                .map(|_| (0..vars).map(|_| F::random(&mut rng)).collect())
                .collect();
            let pt_refs: Vec<&[F]> = pts.iter().map(Vec::as_slice).collect();

            let ([g0, c2], tags) = eval_halves_and_quad_step(&m0, &m1, &u0, &u1, &pt_refs);
            let exp_g0: F = m0.iter().zip(&u0).map(|(&a, &b)| a * b).sum();
            let exp_c2: F = (0..n).map(|i| (m0[i] + m1[i]) * (u0[i] + u1[i])).sum();
            assert_eq!((g0, c2), (exp_g0, exp_c2));

            let m0_evals = eval_mle_points(&m0, &pt_refs);
            for (idx, pt) in pt_refs.iter().enumerate() {
                let eq = eq_table(pt);
                let e0 = dot(&eq, &m0);
                let e1 = dot(&eq, &m1);
                assert_eq!(tags[idx], [e0, e1]);
                assert_eq!(m0_evals[idx], e0);
            }

            let alpha = F::random(&mut rng);
            let mut folded_m = F::zero_vec(n);
            let mut folded_u = F::zero_vec(n);
            fold_high_bit_into(&m0, &m1, alpha, &mut folded_m);
            fold_high_bit_into(&u0, &u1, alpha, &mut folded_u);
            let mut inplace_m = [m0.as_slice(), m1.as_slice()].concat();
            fold_high_bit_inplace(&mut inplace_m, alpha);
            assert_eq!(inplace_m, folded_m);
            let mu = exp_g0 + dot(&m1, &u1);
            let g_alpha = g0 + alpha * (mu + c2 + alpha * c2);
            assert_eq!(dot(&folded_m, &folded_u), g_alpha);

            let scale_prev = F::random(&mut rng);
            let weights: Vec<F> = (0..pts.len()).map(|_| F::random(&mut rng)).collect();
            let mut updated_u = folded_u.clone();
            scale_and_add_eq_tables(&mut updated_u, scale_prev, &pt_refs, &weights);
            let mut exp_mu = scale_prev * g_alpha;
            for (idx, &w) in weights.iter().enumerate() {
                exp_mu += w * (tags[idx][0] + alpha * (tags[idx][0] + tags[idx][1]));
            }
            assert_eq!(dot(&folded_m, &updated_u), exp_mu);
        }
    }
}
