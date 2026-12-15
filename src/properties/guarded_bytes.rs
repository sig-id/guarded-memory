//! Property tests of [`GuardedBytes`] and [`GuardedKey`]: every constructor
//! yields exactly the bytes it was given and wipes the source it took over, a
//! write scope changes exactly the bytes written, emergency zeroization keeps
//! the frame usable, a resident value stays readable through every access, the
//! placement of a transient value follows its documented rule unless the pool
//! refused, `locked_bytes_for_len` is the page-rounded frame of the value, and
//! the fixed-length key keeps its laws from one byte to a multi-page key.

use std::sync::atomic::Ordering;

use proptest::prelude::*;

use super::{config, holds, length, pattern};
use crate::canary::CANARY_LEN;
use crate::pool::{self, LARGEST_CLASS, MAX_SLAB_LEN, SLOT_CAPACITIES};
use crate::{GuardedBytes, GuardedKey, SecretString, Storage, transient_arena_locked_bytes};

#[test]
fn every_constructor_yields_exactly_the_bytes_it_was_given() {
    let _serial = LARGEST_CLASS.lock().expect("the largest class's lock");
    proptest!(config(), |(len in length(), seed in any::<u8>())| {
        let secret = pattern(len, seed);
        let zeros = vec![0u8; len];
        let mut source = secret.clone();
        let taken = GuardedBytes::new(&mut source);
        prop_assert!(source.iter().all(|&byte| byte == 0), "the caller's buffer is wiped");
        holds(&taken, &secret)?;
        holds(&GuardedBytes::from_vec(secret.clone()), &secret)?;
        holds(&GuardedBytes::try_from_vec(secret.clone()).expect("a dedicated region"), &secret)?;
        holds(&GuardedBytes::from_slice(&secret), &secret)?;
        holds(&GuardedBytes::zeroed(len), &zeros)?;
        holds(&GuardedBytes::try_zeroed(len).expect("a dedicated region"), &zeros)?;
        let mut transient = GuardedBytes::try_zeroed_transient(len).expect("a transient region");
        holds(&transient, &zeros)?;
        transient.with_bytes_mut(|bytes| bytes.copy_from_slice(&secret));
        holds(&transient, &secret)?;

        // Nested reads share one exposure, whichever guard drops first.
        let first = transient.read();
        let second = transient.read();
        prop_assert_eq!(first.as_bytes(), second.as_bytes());
        drop(first);
        prop_assert_eq!(second.as_bytes(), secret.as_slice());
        drop(second);

        // An owned read hands a transport the same bytes for as long as it lives.
        let owner = taken.into_owned_read();
        let carried: &[u8] = owner.as_ref();
        prop_assert_eq!(carried, secret.as_slice());
        drop(owner);
    });
}

#[test]
fn a_write_scope_changes_exactly_the_bytes_written() {
    let _serial = LARGEST_CLASS.lock().expect("the largest class's lock");
    proptest!(
        config(),
        |(len in length(), index in any::<usize>(), byte in any::<u8>(), transient in any::<bool>())| {
            let mut value = if transient {
                GuardedBytes::try_zeroed_transient(len).expect("a transient region")
            } else {
                GuardedBytes::try_zeroed(len).expect("a dedicated region")
            };
            if len > 0 {
                let index = index % len;
                value.with_bytes_mut(|bytes| bytes[index] = byte);
                let mut expected = vec![0u8; len];
                expected[index] = byte;
                holds(&value, &expected)?;
            }
            // Through the guard's `DerefMut` as well.
            value.with_bytes_mut(|bytes| bytes.fill(0xee));
            holds(&value, &vec![0xee; len])?;
        }
    );
}

#[test]
fn emergency_zeroization_keeps_the_frame_usable() {
    let _serial = LARGEST_CLASS.lock().expect("the largest class's lock");
    proptest!(config(), |(len in length(), seed in any::<u8>())| {
        let secret = pattern(len, seed);
        let again = pattern(len, !seed);
        let zeros = vec![0u8; len];
        for transient in [true, false] {
            let mut value = if transient {
                GuardedBytes::try_zeroed_transient(len).expect("a transient region")
            } else {
                GuardedBytes::try_zeroed(len).expect("a dedicated region")
            };
            value.with_bytes_mut(|bytes| bytes.copy_from_slice(&secret));
            holds(&value, &secret)?;
            value.zeroize();
            holds(&value, &zeros)?;
            value.with_bytes_mut(|bytes| bytes.copy_from_slice(&again));
            holds(&value, &again)?;
            let mut value = value.into_resident();
            value.zeroize();
            holds(&value, &zeros)?;
            value.with_bytes_mut(|bytes| bytes.copy_from_slice(&secret));
            holds(&value, &secret)?;
        }
        // Teardown verifies the canaries: a zeroization that broke a frame
        // would abort above.
    });
}

#[test]
fn a_resident_value_stays_readable_through_every_access() {
    proptest!(config(), |(len in length(), seed in any::<u8>())| {
        let secret = pattern(len, seed);
        let replacement = pattern(len, !seed);
        let zeros = vec![0u8; len];
        let mut value = GuardedBytes::from_slice(&secret).into_resident();
        prop_assert!(value.is_resident());
        prop_assert_eq!(value.active_reads.load(Ordering::Relaxed), 1, "only the resident read remains");
        {
            let first = value.read();
            let second = value.read();
            prop_assert_eq!(first.as_bytes(), second.as_bytes());
            drop(second);
            let third = value.read();
            prop_assert_eq!(third.as_bytes(), secret.as_slice());
            drop(first);
            prop_assert_eq!(third.as_bytes(), secret.as_slice());
        }
        prop_assert_eq!(value.active_reads.load(Ordering::Relaxed), 1);
        value.with_bytes_mut(|bytes| bytes.copy_from_slice(&replacement));
        let read = value.read();
        prop_assert_eq!(read.as_bytes(), replacement.as_slice());
        drop(read);
        value.zeroize();
        let read = value.read();
        prop_assert_eq!(read.as_bytes(), zeros.as_slice());
        drop(read);

        // Residency is idempotent, and an owned read carries it.
        let value = value.into_resident();
        prop_assert!(value.is_resident());
        prop_assert_eq!(value.active_reads.load(Ordering::Relaxed), 1);
        let owner = value.into_owned_read();
        let carried: &[u8] = owner.as_ref();
        prop_assert_eq!(carried, zeros.as_slice());
        drop(owner);

        // A slab slot is already readable for its whole life: residency only
        // marks it, and the value stays usable.
        let text = pattern(32, 0x5a);
        let mut pooled = GuardedBytes::try_zeroed_transient(32).expect("a slab slot").into_resident();
        prop_assert!(pooled.is_resident());
        prop_assert_eq!(pooled.active_reads.load(Ordering::Relaxed), 1);
        pooled.with_bytes_mut(|bytes| bytes.copy_from_slice(&text));
        holds(&pooled, &text)?;
        pooled.zeroize();
        holds(&pooled, &[0u8; 32])?;
    });
}

#[test]
fn a_transient_value_takes_the_pool_unless_it_refused() {
    let _serial = LARGEST_CLASS.lock().expect("the largest class's lock");
    proptest!(config(), |(len in length())| {
        let page = crate::platform::page_size();
        let value = GuardedBytes::try_zeroed_transient(len).expect("a transient region");
        match &value.region {
            Storage::Pooled(slot) => {
                prop_assert!(len <= MAX_SLAB_LEN, "only a secret that fits a slot is pooled");
                prop_assert_eq!(
                    slot.capacity(),
                    SLOT_CAPACITIES.iter().copied().find(|capacity| *capacity >= len).expect("a class"),
                    "the smallest class that holds the secret"
                );
            }
            // A span's page count for a given length is pinned in the pool's
            // own tests, which can read it.
            Storage::PageSlot(_) => prop_assert!(len > MAX_SLAB_LEN, "a pooled secret fits a slot"),
            Storage::Dedicated(_) => {
                // The pool serves nothing only when the kernel refused its
                // reservation: a page it refuses to lock is a host condition.
                #[cfg(all(target_os = "linux", not(miri)))]
                prop_assert!(pool::reserved_pages().is_none(), "the pool fell back although it reserved its arena");
            }
        }
        prop_assert!(!value.is_resident());
        let value = value.into_resident();
        prop_assert!(value.is_resident());
        holds(&value, &vec![0u8; len])?;

        // A dedicated constructor never takes the pool, and reports the frame.
        let dedicated = GuardedBytes::try_zeroed(len).expect("a dedicated region");
        prop_assert!(matches!(dedicated.region, Storage::Dedicated(_)));
        let frame = page * (len + 2 * CANARY_LEN).div_ceil(page);
        prop_assert_eq!(GuardedBytes::locked_bytes_for_len(len), Some(frame));
        prop_assert_eq!(SecretString::locked_bytes_for_len(len), Some(frame));
        prop_assert_eq!(transient_arena_locked_bytes(), pool::ARENA_PAGES * page);
    });
}

/// The laws of the fixed-length key at one length.
fn key_law<const N: usize>() {
    proptest!(config(), |(seed in any::<u8>(), byte in any::<u8>())| {
        prop_assert_eq!(GuardedKey::<N>::LEN, N);
        let raw: [u8; N] = core::array::from_fn(|index| (index % 251) as u8 ^ seed);
        let zeros = [0u8; N];
        let mut source = raw;
        let key = GuardedKey::<N>::new(&mut source);
        prop_assert_eq!(source, zeros, "the caller's buffer is wiped");
        let read = key.read();
        prop_assert_eq!(read.as_bytes(), &raw);
        drop(read);
        let copied = GuardedKey::<N>::from_slice(&raw);
        let read = copied.read();
        prop_assert_eq!(read.as_bytes(), &raw);
        drop(read);
        for zero in [
            GuardedKey::<N>::zeroed(),
            GuardedKey::<N>::try_zeroed().expect("a dedicated region"),
            GuardedKey::<N>::try_zeroed_transient().expect("a transient region"),
        ] {
            let read = zero.read();
            prop_assert_eq!(read.as_bytes(), &zeros);
        }

        let mut key = key.into_resident();
        prop_assert!(key.is_resident());
        key.with_key_bytes_mut(|bytes| bytes[0] = byte);
        let mut expected = raw;
        expected[0] = byte;
        let read = key.read();
        prop_assert_eq!(read.as_bytes(), &expected);
        drop(read);
        key.zeroize();
        let read = key.read();
        prop_assert_eq!(read.as_bytes(), &zeros);
        drop(read);

        // The transfer to a variable-length buffer is a move of the region.
        let bytes = key.into_guarded_bytes();
        prop_assert_eq!(bytes.len(), N);
        prop_assert!(bytes.is_resident());
        let read = bytes.read();
        prop_assert_eq!(read.as_bytes(), &zeros);
    });
}

/// Any fixed length, from one byte to a multi-page post-quantum key: 4081 is
/// the length whose trailing canary straddles a 4 KiB page edge.
#[test]
fn guarded_keys_keep_their_laws_at_every_fixed_length() {
    key_law::<1>();
    key_law::<8>();
    key_law::<32>();
    key_law::<2400>();
    key_law::<4081>();
    key_law::<4896>();
}
