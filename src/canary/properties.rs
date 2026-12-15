//! Property tests of the canaries: the hand-written SipHash-2-4 agrees with
//! the `siphasher` reference for every key and message drawn; a frame's two
//! canaries are the hashes of its own start and end positions, whatever the
//! capacity; and a frame stays intact until a byte outside its secret changes.

use std::hash::Hasher;

use proptest::prelude::*;

use crate::properties::config;

use super::{CANARY_LEN, Canary, at, intact, pair, siphash24, write};

/// The reference SipHash-2-4 of one 8-byte message under a key, as `siphasher`
/// spells it: the message's little-endian bytes, then the standard finish.
fn reference(k0: u64, k1: u64, message: u64) -> u64 {
    let mut hasher = siphasher::sip::SipHasher24::new_with_keys(k0, k1);
    hasher.write(&message.to_le_bytes());
    hasher.finish()
}

#[test]
fn the_canary_hash_is_the_reference_siphash_2_4() {
    proptest!(config(), |(k0 in any::<u64>(), k1 in any::<u64>(), message in any::<u64>())| {
        prop_assert_eq!(siphash24(k0, k1, message), reference(k0, k1, message));
        // Another message and another key move both the same way.
        prop_assert_eq!(siphash24(k0, k1, !message), reference(k0, k1, !message));
        prop_assert_eq!(siphash24(k1, k0, message), reference(k1, k0, message));
    });
}

#[test]
fn a_frames_canaries_are_the_hashes_of_its_own_positions() {
    proptest!(
        config(),
        |(seed in any::<usize>(), capacity in prop_oneof![0usize..=1 << 14, (usize::MAX - 4096)..=usize::MAX])| {
            let (before, after) = pair(seed, capacity);
            prop_assert_eq!(before, at(seed));
            prop_assert_eq!(after, at(seed.wrapping_add(CANARY_LEN).wrapping_add(capacity)));
            prop_assert_eq!(at(seed), at(seed), "stable for one position");
        }
    );
}

/// A frame of any capacity up to 64 bytes holding a secret of any length up to
/// it is intact once written, and exactly the bytes of its secret may change
/// without that being noticed: a change to either canary or to the padding
/// past the secret is detected, whichever byte and value.
#[test]
fn a_frame_detects_every_change_outside_its_secret() {
    proptest!(
        config(),
        |(capacity in 0usize..=64, len in any::<u8>(), material in any::<[u8; 64 + 2 * CANARY_LEN]>(), flip in 1u8..=255)| {
            let len = usize::from(len) % (capacity + 1);
            let before: Canary = material[..CANARY_LEN].try_into().expect("eight bytes");
            let after: Canary = material[CANARY_LEN..2 * CANARY_LEN].try_into().expect("eight bytes");
            let framed = capacity + 2 * CANARY_LEN;
            let mut frame = [0u8; 64 + 2 * CANARY_LEN];
            frame[CANARY_LEN..CANARY_LEN + len].copy_from_slice(&material[2 * CANARY_LEN..2 * CANARY_LEN + len]);
            let frame = &mut frame[..framed];
            // SAFETY: `frame` holds one whole frame of `capacity` secret bytes.
            #[allow(unsafe_code)]
            unsafe {
                write(frame.as_mut_ptr().add(CANARY_LEN), capacity, &before, &after);
            }
            // SAFETY: as above, for as long as the case holds `frame`.
            #[allow(unsafe_code)]
            let intact_now = |frame: &[u8]| unsafe { intact(frame.as_ptr().add(CANARY_LEN), len, capacity, &before, &after) };
            prop_assert!(intact_now(frame), "a fresh frame");
            for index in 0..framed {
                frame[index] ^= flip;
                prop_assert_eq!(
                    intact_now(frame),
                    (CANARY_LEN..CANARY_LEN + len).contains(&index),
                    "byte {} of a {}-byte secret in a {}-byte slot, ^ {:#x}",
                    index,
                    len,
                    capacity,
                    flip
                );
                frame[index] ^= flip;
            }
            prop_assert!(intact_now(frame), "a restored frame");
        }
    );
}
