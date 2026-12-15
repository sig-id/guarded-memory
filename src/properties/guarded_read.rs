//! Property tests of the bounded guarded readers against the crate's shared
//! contract model: for any input, initial capacity, limit, chunking,
//! interruption schedule and failure point, `read_from` and
//! `read_from_limited` end in the model's outcome, with the exact prefix, the
//! final capacity of the doubling rule, a zero sentinel past the prefix, every
//! byte the reader served accounted for, and no buffer larger than the first
//! region.

use std::io;

use proptest::prelude::*;

use super::{config, ops};
use crate::GuardedBytes;
use crate::guarded_read_model::{self, Scenario, ScriptedReader};

fn scenario() -> impl Strategy<Value = Scenario> {
    (
        prop::collection::vec(any::<u8>(), 0..=ops(600)),
        prop::collection::vec(1usize..=64, 1..=4),
        prop::collection::vec(any::<bool>(), 1..=6),
        prop::option::of((
            0usize..=ops(600),
            prop::sample::select(
                [
                    io::ErrorKind::PermissionDenied,
                    io::ErrorKind::ConnectionReset,
                    io::ErrorKind::FileTooLarge,
                ]
                .as_slice(),
            ),
        )),
    )
        .prop_filter(
            "a reader interrupted on every call is retried forever",
            |(_, _, interrupts, _)| interrupts.iter().any(|&interrupted| !interrupted),
        )
        .prop_map(|(input, chunks, interrupts, fail_after)| Scenario {
            input,
            chunks,
            interrupts,
            fail_after,
        })
}

fn initial_capacity() -> impl Strategy<Value = usize> {
    prop_oneof![Just(0usize), Just(1usize), 0usize..=ops(600)]
}

fn limit() -> impl Strategy<Value = Option<usize>> {
    prop::option::of(prop_oneof![Just(0usize), 1usize..=ops(600)])
}

#[test]
fn both_readers_end_in_the_outcome_of_the_region_and_limit_rules() {
    proptest!(config(), |(scenario in scenario(), initial in initial_capacity(), limit in limit())| {
        if let Err(violation) = guarded_read_model::check(&scenario, initial, limit) {
            prop_assert!(false, "{}", violation);
        }
    });
}

/// The unlimited reader is the limited one at the largest limit: the same
/// scenario gives the same bytes, the same region or the same refusal.
#[test]
fn the_unlimited_reader_is_the_limited_one_at_the_largest_limit() {
    proptest!(config(), |(scenario in scenario(), initial in initial_capacity())| {
        let plain = GuardedBytes::read_from(ScriptedReader::new(&scenario), initial);
        let limited = GuardedBytes::read_from_limited(ScriptedReader::new(&scenario), initial, usize::MAX);
        match (plain, limited) {
            (Ok((plain, plain_len)), Ok((limited, limited_len))) => {
                prop_assert_eq!(plain_len, limited_len);
                prop_assert_eq!(plain.len(), limited.len());
                let bytes = plain.read().as_bytes().to_vec();
                limited.with_bytes(|bytes_limited| {
                    prop_assert_eq!(bytes_limited, bytes.as_slice());
                    Ok(())
                })?;
            }
            (Err(plain), Err(limited)) => prop_assert_eq!(plain.kind(), limited.kind()),
            (plain, limited) => {
                // `GuardedBytes` has no `Debug`: the outcomes are compared by kind.
                let plain = plain.as_ref().map(|_| "read").map_err(std::io::Error::kind);
                let limited = limited.as_ref().map(|_| "read").map_err(std::io::Error::kind);
                prop_assert!(false, "{plain:?} vs {limited:?}");
            }
        }
    });
}
