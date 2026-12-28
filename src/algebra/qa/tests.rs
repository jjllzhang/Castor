use rand::{SeedableRng, rngs::StdRng};

use super::{
    fft::{alg1_fwd_inner_bytes, alg1_inv_inner_bytes, run_layer_range},
    *,
};
use crate::{
    algebra::fields::{BinaryField, Poly128},
    hash::{Blake3Hash, Sha256Hash, TreeDomain},
    protocols::merkle::MerkleTree,
};

fn naive_tensor_transform<const FORWARD: bool>(values: &mut [Poly128], width: usize) {
    let n = values.len() / width;
    let log_n = n.ilog2() as usize;
    for layer in 0..log_n {
        let stride = 1usize << layer;
        let step = stride << 1;
        let stride_elems = stride * width;
        for blk in (0..n).step_by(step) {
            for j in 0..stride {
                let base = (blk + j) * width;
                let (left, right) = values.split_at_mut(base + stride_elems);
                let lo = &mut left[base..base + width];
                let hi = &mut right[..width];
                if FORWARD {
                    for (x, y) in lo.iter_mut().zip(hi) {
                        let wy = y.mul_omega();
                        let xn = *x + wy;
                        *y = xn + *y;
                        *x = xn;
                    }
                } else {
                    for (x, y) in lo.iter_mut().zip(hi) {
                        let s = *x + *y;
                        *x += s.mul_omega();
                        *y = s;
                    }
                }
            }
        }
    }
}

#[test]
fn alg1_matches_tensor_definition_across_sizes_and_widths() {
    let mut rng = StdRng::seed_from_u64(0xA161_0001);
    for &(n, w) in &[
        (2, 1),
        (4, 1),
        (8, 1),
        (16, 1),
        (32, 1),
        (64, 1),
        (1024, 1),
        (4, 4),
        (16, 8),
        (64, 32),
        (256, 32),
        (128, 64),
    ] {
        let input: Vec<Poly128> = (0..n * w).map(|_| Poly128::random(&mut rng)).collect();
        let mut got_fwd = input.clone();
        forward_transform(&mut got_fwd, w);
        let mut ref_fwd = input.clone();
        naive_tensor_transform::<true>(&mut ref_fwd, w);
        assert_eq!(got_fwd, ref_fwd, "fwd mismatch n={n} w={w}");

        let mut got_inv = got_fwd.clone();
        inverse_transform(&mut got_inv, w);
        assert_eq!(got_inv, input, "inv roundtrip mismatch n={n} w={w}");

        if w == 1 {
            let mut got_tr = input.clone();
            transpose_inverse_transform(&mut got_tr);
            // Check <F^{-1} x, y> == <x, (F^{-1})^T y>
            let x: Vec<Poly128> = (0..n).map(|_| Poly128::random(&mut rng)).collect();
            let mut inv_x = x.clone();
            inverse_transform(&mut inv_x, 1);
            let lhs: Poly128 = inv_x.iter().zip(&input).map(|(&a, &b)| a * b).sum();
            let rhs: Poly128 = x.iter().zip(&got_tr).map(|(&a, &b)| a * b).sum();
            assert_eq!(lhs, rhs, "transpose adjoint mismatch n={n}");
        }
    }
}

#[test]
fn alg1_cache_blocked_inner_matches_direct_across_eta_and_widths() {
    use rand::Rng;
    let mut rng = StdRng::seed_from_u64(0xA161_F05E);
    for &col_bytes in &[1usize, 15, 16, 48, 64, 80, 128, 512] {
        for start_eta in 2..=4 {
            let max_end = if col_bytes >= 128 { 8 } else { 7 };
            for end_eta in start_eta..=max_end {
                let n_cols = (1usize << end_eta).max(16);
                let mut input = vec![0u8; n_cols * col_bytes];
                rng.fill_bytes(&mut input);

                let mut got_fwd = input.clone();
                let mut ref_fwd = input.clone();
                alg1_fwd_inner_bytes(&mut got_fwd, n_cols, col_bytes, start_eta, end_eta);
                unsafe {
                    run_layer_range::<true>(
                        ref_fwd.as_mut_ptr(),
                        n_cols,
                        col_bytes,
                        start_eta,
                        end_eta,
                    );
                }
                assert_eq!(
                    got_fwd, ref_fwd,
                    "fwd inner mismatch col_bytes={col_bytes} eta={start_eta}..={end_eta}"
                );

                let mut got_inv = got_fwd.clone();
                let mut ref_inv = got_fwd.clone();
                alg1_inv_inner_bytes(&mut got_inv, n_cols, col_bytes, end_eta, start_eta);
                unsafe {
                    run_layer_range::<false>(
                        ref_inv.as_mut_ptr(),
                        n_cols,
                        col_bytes,
                        start_eta,
                        end_eta,
                    );
                }
                assert_eq!(
                    got_inv, ref_inv,
                    "inv inner mismatch col_bytes={col_bytes} eta={end_eta}..={start_eta}"
                );
                assert_eq!(
                    got_inv, input,
                    "roundtrip inner mismatch col_bytes={col_bytes} eta={start_eta}..={end_eta}"
                );
            }
        }
    }
}

#[test]
fn alg1_tiled_pure_and_fused_merkle_match_row_encode() {
    let mut rng = StdRng::seed_from_u64(0xA161_0002);
    for &(log_cols, log_inv_rate, rows, forced) in &[
        (6usize, 1usize, 8usize, None),
        (8, 2, 16, Some((16, 16))),
        (9, 2, 32, Some((32, 16))),
        (12, 1, 32, None),
        (12, 2, 32, None),
    ] {
        let cols = 1usize << log_cols;
        let inv_rate = 1usize << log_inv_rate;
        let spectra: Vec<Poly128> = (0..(inv_rate - 1) * cols)
            .map(|_| Poly128::random(&mut rng))
            .collect();
        let witness: Vec<Poly128> = (0..cols * rows)
            .map(|_| Poly128::random(&mut rng))
            .collect();
        let enc = QaEncoder::new(log_cols, log_inv_rate, spectra);
        let domain = TreeDomain::outer_main(Poly128::NUM_BYTES, rows);

        let (parity, tree_b3) = if let Some((tc, nt)) = forced {
            enc.encode_and_commit_tiled::<Blake3Hash>(&witness, rows, tc, nt, domain)
        } else {
            enc.encode_and_commit::<Blake3Hash>(&witness, rows, domain)
        };
        let pure_parity = if let Some((tc, nt)) = forced {
            enc.encode_tiled_parity_only(&witness, rows, tc, nt)
        } else {
            enc.encode_parity(&witness, rows)
        };
        assert_eq!(&*parity, &*pure_parity);

        // Check against row-by-row reference encoding
        let mut expected_parity = Poly128::zero_vec((inv_rate - 1) * cols * rows);
        for r in 0..rows {
            let row: Vec<Poly128> = (0..cols).map(|c| witness[c * rows + r]).collect();
            let encoded = enc.encode_row(&row);
            for (c, &val) in encoded.iter().enumerate().skip(cols) {
                expected_parity[(c - cols) * rows + r] = val;
            }
        }
        assert_eq!(&*parity, &expected_parity);

        // Fused tree root equals fresh split tree root for both BLAKE3 and SHA-256
        let ref_b3 = MerkleTree::<Blake3Hash>::new_split(&witness, &expected_parity, rows, domain);
        assert_eq!(tree_b3.root(), ref_b3.root());

        let (_, tree_sha) = if let Some((tc, nt)) = forced {
            enc.encode_and_commit_tiled::<Sha256Hash>(&witness, rows, tc, nt, domain)
        } else {
            enc.encode_and_commit::<Sha256Hash>(&witness, rows, domain)
        };
        let ref_sha = MerkleTree::<Sha256Hash>::new_split(&witness, &expected_parity, rows, domain);
        assert_eq!(tree_sha.root(), ref_sha.root());
    }
}
