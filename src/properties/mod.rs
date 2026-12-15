//! Property tests of the crate's documented contracts. Each module states its
//! contract as an oracle independent of the code it checks: a rule restated
//! from the documentation, a model the implementation must track, or a
//! reference implementation from another crate.

mod guarded_bytes;
mod guarded_read;
mod hardening;
mod secret_string;

use proptest::prelude::*;

use crate::canary::CANARY_LEN;
use crate::platform;
use crate::pool::MAX_SLAB_LEN;

/// The runner's configuration: the environment's settings (`PROPTEST_CASES`
/// and the rest) natively; under Miri, where every byte of a guarded value is
/// interpreted and a case costs seconds, three cases, and no failure
/// persistence: Miri refuses the `getcwd` it calls under isolation.
pub(super) fn config() -> ProptestConfig {
    let mut config = ProptestConfig::default();
    if cfg!(miri) {
        config.cases = 3;
        config.failure_persistence = None;
    }
    config
}

/// An operation count for a sequence property: short under Miri, where each
/// operation guards memory through the interpreted model.
pub(super) fn ops(native: usize) -> usize {
    if cfg!(miri) { native / 6 } else { native }
}

/// Secret lengths around every edge of the frame layout: the page edge a
/// canary can straddle (the longest secret whose frame is one page, and one
/// byte more), the two-page edge, the largest slab slot and the first byte past
/// it, and arbitrary lengths up to three pages.
pub(super) fn length() -> impl Strategy<Value = usize> {
    let page = platform::page_size();
    let full_page = page - 2 * CANARY_LEN;
    prop_oneof![
        2 => 0usize..=page,
        1 => full_page - 2..=full_page + 2,
        1 => 2 * full_page - 2..=2 * full_page + 2,
        1 => MAX_SLAB_LEN - 2..=MAX_SLAB_LEN + 2,
        1 => page..=3 * page + 64,
    ]
}

/// Content for a secret of `len` bytes: a pattern that repeats every 251
/// bytes under a per-case seed, so shrinkage keeps the length edge and the
/// content short.
pub(super) fn pattern(len: usize, seed: u8) -> Vec<u8> {
    (0..len).map(|index| (index % 251) as u8 ^ seed).collect()
}

/// Require a value to hold exactly `expected`, through a scoped read.
pub(super) fn holds(value: &crate::GuardedBytes, expected: &[u8]) -> Result<(), TestCaseError> {
    prop_assert_eq!(value.len(), expected.len());
    prop_assert_eq!(value.is_empty(), expected.is_empty());
    value.with_bytes(|bytes| {
        prop_assert_eq!(bytes, expected);
        Ok(())
    })
}
