//! Reusable interactive sub-protocols for Castor.
//!
//! - [`merkle`]: domain-separated Merkle trees and shared multiproofs.
//! - [`sumcheck`]: cubic spectral sumcheck (Protocol 1 Step 5).
//! - [`rs_beep`]: multi-stage rate-reducing interleaved additive Reed–Solomon IOPP (Protocol 2).
//! - [`ring_switch`]: standalone Ring-Switching reduction for narrow binary-field witnesses.

pub mod merkle;
pub mod ring_switch;
pub mod rs_beep;
pub mod sumcheck;
