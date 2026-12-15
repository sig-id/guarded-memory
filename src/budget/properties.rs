//! Property tests of the process-wide lock budget: under any sequence of
//! charges and releases, with or without a limit, the budget's totals equal
//! its live charges overall and per placement, never exceed the limit, admit
//! exactly the charges that fit it, and reserve half of a finite limit for new
//! work.

use std::sync::atomic::Ordering::Relaxed;

use proptest::prelude::*;

use crate::properties::{config, ops};

use super::{Budget, Charge, ChargeKind, guarded_cache_admission_limit};

const PLACEMENTS: [ChargeKind; 3] = [ChargeKind::Dedicated, ChargeKind::Pool, ChargeKind::Fallback];

/// Charge sizes: small ones, whole pages' worth, and the two values whose sum
/// with anything overflows.
fn bytes() -> impl Strategy<Value = usize> {
    prop_oneof![
        1 => Just(usize::MAX),
        1 => Just(usize::MAX - 1),
        2 => 0usize..=64,
        4 => 65usize..=1 << 14,
    ]
}

#[test]
fn the_budget_tracks_its_live_charges_under_any_sequence() {
    proptest!(
        config(),
        |(limit in prop::option::of(0usize..=1 << 15), ops in prop::collection::vec((any::<bool>(), bytes(), 0u8..3), 1..=ops(160)))| {
            let budget = Budget::new();
            let mut live: Vec<(Charge<'_>, usize, ChargeKind)> = Vec::new();
            for (charge, bytes, placement) in ops {
                let placement = PLACEMENTS[usize::from(placement)];
                if charge || live.is_empty() {
                    let used = budget.used.load(Relaxed);
                    let admitted = used.checked_add(bytes).is_some_and(|sum| limit.is_none_or(|limit| sum <= limit));
                    let taken = budget.acquire(bytes, placement, limit);
                    prop_assert_eq!(taken.is_some(), admitted, "{} bytes over {} under {:?}", bytes, used, limit);
                    if let Some(taken) = taken {
                        live.push((taken, bytes, placement));
                    }
                } else {
                    live.swap_remove(bytes % live.len());
                }
                let total: usize = live.iter().map(|(_, bytes, _)| *bytes).sum();
                prop_assert_eq!(budget.used.load(Relaxed), total);
                for placement in PLACEMENTS {
                    let placed: usize = live
                        .iter()
                        .filter(|(_, _, at)| *at as usize == placement as usize)
                        .map(|(_, bytes, _)| *bytes)
                        .sum();
                    prop_assert_eq!(budget.placements[placement as usize].load(Relaxed), placed);
                }
                prop_assert!(limit.is_none_or(|limit| total <= limit), "{total} charged under {limit:?}");
                prop_assert_eq!(budget.can_retain(limit), limit.is_none_or(|limit| total <= guarded_cache_admission_limit(limit)));
            }
            drop(live);
            prop_assert_eq!(budget.used.load(Relaxed), 0, "every release is accounted");
            prop_assert!(budget.placements.iter().all(|placed| placed.load(Relaxed) == 0));
        }
    );
}

/// The cache admission limit is half the soft limit, rounded down, for every
/// limit an OS may report.
#[test]
fn the_cache_admission_limit_is_half_the_soft_limit() {
    proptest!(config(), |(soft in prop_oneof![0usize..=1 << 20, (usize::MAX - 1024)..=usize::MAX])| {
        prop_assert_eq!(guarded_cache_admission_limit(soft), soft / 2);
    });
}
