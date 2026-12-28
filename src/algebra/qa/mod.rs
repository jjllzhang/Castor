//! Algorithm 1 multivariate FFT / IFFT and systematic binary quasi-abelian (QA) code encoder (§4.2).
//!
//! Computes `F = F_2^{\otimes \mu_2}` and `F^{-1} = (F_2^{-1})^{\otimes \mu_2}` using conjugate-pair
//! recursion `(a, b)`, where the inner `\mu_2 - 1` layers perform pure XORs and only the top layer
//! performs `k / 2` multiplications by `ω ∈ F_4`.

mod encoder;
mod fft;
#[cfg(test)]
mod tests;

pub use encoder::QaEncoder;
pub use fft::{forward_transform, inverse_transform, transpose_inverse_transform};

#[inline]
pub(super) fn rayon_threads() -> usize {
    #[cfg(feature = "parallel")]
    {
        rayon::current_num_threads()
    }
    #[cfg(not(feature = "parallel"))]
    {
        1
    }
}
