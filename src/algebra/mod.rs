//! Field algebra, polynomial codes, additive NTTs, and multilinear vector arithmetic.

pub mod fields;
pub(crate) mod multilinear;
pub mod ntt;
pub mod qa;
pub mod tensor_kernel;

pub use fields::{BinaryField, Poly128};
pub use qa::{QaEncoder, forward_transform, inverse_transform, transpose_inverse_transform};
pub use tensor_kernel::{forward_kernel, inverse_kernel};
