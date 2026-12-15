//! Content-independent operations on guarded values. Lengths are public.

use subtle::{Choice, ConditionallySelectable, ConstantTimeEq};

use crate::{GuardedBytes, GuardedKey};

impl ConstantTimeEq for GuardedBytes {
    /// Scan the longer length without short-circuiting at a differing byte.
    /// Runtime can depend on both lengths and storage modes.
    fn ct_eq(&self, other: &Self) -> Choice {
        let lhs = self.read();
        let rhs = other.read();
        let a = lhs.as_bytes();
        let b = rhs.as_bytes();
        // Keep the byte loop used by SecretString. Per-byte calls to subtle's
        // slice comparison showed position-dependent timing.
        let mut diff = 0u8;
        for i in 0..a.len().max(b.len()) {
            let x = a.get(i).copied().unwrap_or(0);
            let y = b.get(i).copied().unwrap_or(0);
            diff |= std::hint::black_box(x) ^ std::hint::black_box(y);
        }
        // Compare full widths before narrowing, including for zero suffixes.
        diff.ct_eq(&0) & Choice::from(u8::from(a.len() == b.len()))
    }
}

impl<const N: usize> ConstantTimeEq for GuardedKey<N> {
    /// Compare two keys without exposing either to the caller.
    fn ct_eq(&self, other: &Self) -> Choice {
        self.bytes.ct_eq(&other.bytes)
    }
}

impl GuardedBytes {
    /// Overwrite this buffer with `a` for choice zero or `b` for choice one.
    /// Read both inputs and write every output byte. Returns `None` without
    /// touching the destination if the three public lengths differ.
    #[must_use]
    pub fn ct_select(&mut self, a: &Self, b: &Self, choice: Choice) -> Option<()> {
        if self.len() != a.len() || self.len() != b.len() {
            return None;
        }
        let a = a.read();
        let b = b.read();
        let mut out = self.write();
        for ((dest, x), y) in out.as_bytes_mut().iter_mut().zip(a.as_bytes()).zip(b.as_bytes()) {
            *dest = u8::conditional_select(x, y, choice);
        }
        Some(())
    }
}

impl<const N: usize> GuardedKey<N> {
    /// Overwrite this key with `a` for choice zero or `b` for choice one.
    /// Both inputs are read regardless of the selected key.
    pub fn ct_select(&mut self, a: &Self, b: &Self, choice: Choice) {
        // All three lengths are N by construction.
        self.bytes
            .ct_select(&a.bytes, &b.bytes, choice)
            .unwrap_or_else(|| std::process::abort());
    }
}
