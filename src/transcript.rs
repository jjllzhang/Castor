//! Framed BLAKE3 Fiat-Shamir transcript with batch XOF challenge squeezing and zero-copy absorption.

use std::collections::HashMap;

use crate::field::BinaryField;
use crate::{ChallengeField, merkle::update_fields};

#[derive(Clone)]
pub struct Transcript {
    state: blake3::Hasher,
}

impl Transcript {
    pub fn new(label: &[u8]) -> Self {
        let mut transcript = Self {
            state: blake3::Hasher::new(),
        };
        transcript.absorb(b"castor/transcript/v2", label);
        transcript
    }

    pub fn absorb(&mut self, label: &[u8], bytes: &[u8]) {
        self.frame(label, bytes.len());
        self.state.update(bytes);
    }

    pub(crate) fn absorb_fields<F: BinaryField>(&mut self, label: &[u8], values: &[F]) {
        self.frame(label, values.len() * F::NUM_BYTES);
        update_fields(&mut self.state, values);
    }

    pub(crate) fn absorb_main_columns<W: BinaryField, E: BinaryField>(
        &mut self,
        columns: &crate::MainOpening<W, E>,
    ) {
        self.frame(b"opened-columns", columns.values_bytes());
        update_fields(&mut self.state, &columns.systematic);
        update_fields(&mut self.state, &columns.parity);
    }

    #[allow(dead_code)]
    pub(crate) fn absorb_opening_values<T: BinaryField>(
        &mut self,
        label: &[u8],
        opening: &crate::MultiOpening<T>,
    ) {
        self.frame(label, opening.values_bytes());
        update_fields(&mut self.state, &opening.values);
    }

    fn frame(&mut self, label: &[u8], len: usize) {
        self.state.update(&(label.len() as u64).to_le_bytes());
        self.state.update(label);
        self.state.update(&(len as u64).to_le_bytes());
    }

    /// Squeeze `out.len()` pseudorandom bytes using BLAKE3's XOF (16-way AVX-512 internally)
    /// and ratchet the transcript state once.
    fn squeeze_xof(&mut self, label: &[u8], out: &mut [u8]) {
        self.frame(b"sample-xof", label.len() + 8);
        self.state.update(label);
        self.state.update(&(out.len() as u64).to_le_bytes());
        let mut reader = self.state.finalize_xof();
        let mut ratchet = [0u8; 32];
        reader.fill(&mut ratchet);
        reader.fill(out);
        self.absorb(b"sample-ratchet", &ratchet);
    }

    pub(crate) fn field(&mut self, label: &[u8]) -> ChallengeField {
        let mut bytes = [0u8; 16];
        self.squeeze_xof(label, &mut bytes);
        ChallengeField::from_le_bytes(bytes)
    }

    /// Squeeze `count` challenge fields in a single XOF pass.
    pub(crate) fn fields(&mut self, label: &[u8], count: usize) -> Vec<ChallengeField> {
        let mut out = ChallengeField::zero_vec(count);
        self.squeeze_xof(label, ChallengeField::as_bytes_mut(&mut out));
        out
    }

    pub(crate) fn sorted_columns(
        &mut self,
        label: &[u8],
        count: usize,
        width: usize,
    ) -> Vec<usize> {
        let mut indices = self.columns(label, count, width);
        indices.sort_unstable();
        indices
    }

    /// Sample `count` distinct column indices uniformly without replacement using a batched XOF stream.
    pub(crate) fn columns(&mut self, label: &[u8], count: usize, width: usize) -> Vec<usize> {
        assert!(count <= width);
        self.frame(b"sample-columns", label.len() + 16);
        self.state.update(label);
        self.state.update(&(count as u64).to_le_bytes());
        self.state.update(&(width as u64).to_le_bytes());
        let mut reader = self.state.finalize_xof();
        let mut ratchet = [0u8; 32];
        reader.fill(&mut ratchet);

        let mut buf = [0u8; 512];
        let mut pos = buf.len();
        let mut next_u64 = || -> u64 {
            if pos >= buf.len() {
                reader.fill(&mut buf);
                pos = 0;
            }
            let val = u64::from_le_bytes(buf[pos..pos + 8].try_into().unwrap());
            pos += 8;
            val
        };

        let mut positions = HashMap::with_capacity(count);
        let result: Vec<usize> = (width + 1 - count..=width)
            .rev()
            .map(|remaining| {
                let bound = remaining as u64;
                let threshold = bound.wrapping_neg() % bound;
                let draw = loop {
                    let candidate = next_u64();
                    if candidate >= threshold {
                        break (candidate % bound) as usize;
                    }
                };
                let picked = positions.remove(&draw).unwrap_or(draw);
                let last = remaining - 1;
                if draw != last {
                    let replacement = positions.remove(&last).unwrap_or(last);
                    positions.insert(draw, replacement);
                }
                picked
            })
            .collect();

        self.absorb(b"sample-ratchet", &ratchet);
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn framing_and_sampling_are_reproducible() {
        let mut a = Transcript::new(b"brakedown");
        let mut b = a.clone();
        a.absorb(b"commitment", b"test");
        b.absorb(b"commitment", b"test");
        let first = a.columns(b"columns", 8, 8);
        assert_eq!(first, b.columns(b"columns", 8, 8));
        let mut sorted = first;
        sorted.sort_unstable();
        assert_eq!(sorted, (0..8).collect::<Vec<_>>());
        assert_eq!(a.field(b"challenge"), b.field(b"challenge"));
        assert_eq!(a.fields(b"rho", 128), b.fields(b"rho", 128));
        a.absorb(b"a", b"bc");
        b.absorb(b"ab", b"c");
        assert_ne!(a.field(b"challenge"), b.field(b"challenge"));
    }
}
